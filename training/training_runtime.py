"""GPU selection, portable COCO paths and recoverable local/Drive checkpoints."""
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_dataset(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    for image in data['images']:
        p = Path(image['file_name'])
        if not p.is_absolute(): image['file_name'] = str((path.parent / p).resolve())
    return data


def gpu_device(requested='auto'):
    import torch
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'mps'
    available = torch.cuda.is_available() if requested == 'cuda' else torch.backends.mps.is_available()
    if not available: raise RuntimeError(f'{requested.upper()} GPU unavailable. CPU training fallback is disabled.')
    return torch.device(requested)


def move_tensors(value, device):
    import torch
    if isinstance(value, torch.Tensor): return value.to(device)
    if isinstance(value, Mapping): return {k: move_tensors(v, device) for k, v in value.items()}
    if isinstance(value, list): return [move_tensors(v, device) for v in value]
    if isinstance(value, tuple): return tuple(move_tensors(v, device) for v in value)
    return value


def synchronize(device):
    import torch
    if device.type == 'cuda': torch.cuda.synchronize(device)
    else: torch.mps.synchronize()


def capture_rng(device):
    import torch
    return dict(random_state=random.getstate(), torch_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state() if device.type == 'cuda' else torch.mps.get_rng_state())


def restore_rng(state, device):
    import torch
    random.setstate(state['random_state']); torch.set_rng_state(state['torch_rng'])
    rng = state.get('gpu_rng', state.get('mps_rng'))
    if device.type == 'cuda': torch.cuda.set_rng_state(rng)
    else: torch.mps.set_rng_state(rng)


def epoch_records(images, parent_sampling, rng=None, repeat=None, whole_share=None):
    """One crop per parent scene per epoch. With `repeat` (from repeat_factors), parents holding rare
    classes are drawn extra times. Extra draws use crops not yet drawn this epoch, preferring ones
    containing the rare class, so an epoch never repeats a crop. With `whole_share`, a parent's first draw is
    its whole-scene record with that probability (the view used at validation and deployment), otherwise one
    of its native-resolution crops."""
    rng = rng or random
    records = list(images)
    if parent_sampling:
        parents = defaultdict(list)
        for record in records: parents[record.get('parent_image_id', record['id'])].append(record)
        def first(v):
            if whole_share is None or len(v) < 2: return rng.choice(v)
            whole = max(v, key=lambda r: r['width']*r['height'])
            if whole['width']*whole['height'] < .8*whole.get('parent_width', whole['width'])*whole.get('parent_height', whole['height']): return rng.choice(v)
            return whole if rng.random() < whole_share else rng.choice([r for r in v if r is not whole])
        records = [first(v) for v in parents.values()]
        if repeat:
            factors, preferred = repeat
            by_id = {r['id']: r for r in images}
            used = {r['id'] for r in records}
            for parent, crops in parents.items():
                r = factors.get(parent, 1.)
                extra = int(r) - 1 + (rng.random() < r - int(r))
                for _ in range(extra):
                    choices = [by_id[i] for i in preferred.get(parent, []) if i not in used] \
                              or [c for c in crops if c['id'] not in used]
                    if not choices: break
                    pick = rng.choice(choices); used.add(pick['id']); records.append(pick)
    rng.shuffle(records)
    return records


def repeat_factors(images, annotations, threshold):
    """LVIS-style repeat-factor sampling over parent scenes: class c with scene frequency f_c gets
    r_c = max(1, sqrt(threshold / f_c)); a scene uses its rarest class's factor."""
    parent = {r['id']: r.get('parent_image_id', r['id']) for r in images}
    scene_classes, crop_classes = defaultdict(set), defaultdict(set)
    for a in annotations:
        scene_classes[parent[a['image_id']]].add(a['category_id']); crop_classes[a['image_id']].add(a['category_id'])
    n = len(set(parent.values()))
    freq = defaultdict(int)
    for classes in scene_classes.values():
        for c in classes: freq[c] += 1
    class_factor = {c: max(1., math.sqrt(threshold / (k / n))) for c, k in freq.items()}
    crops_of = defaultdict(list)
    for i, p in parent.items(): crops_of[p].append(i)
    factors, preferred = {}, {}
    for p, classes in scene_classes.items():
        rarest = max(classes, key=lambda c: class_factor[c])
        if class_factor[rarest] > 1:
            factors[p] = class_factor[rarest]
            preferred[p] = sorted(i for i in crops_of[p] if rarest in crop_classes[i])
    return (factors, preferred), class_factor


def recover_epoch(images, progress):
    """Recover the exact sampled crop order and next unseen sample after interruption."""
    by_id = {r['id']: r for r in images}
    ids = progress['image_ids']
    if len(ids) != len(set(ids)) or any(i not in by_id for i in ids):
        raise ValueError('Invalid saved epoch image IDs')
    offset = progress['next_offset']
    if not 0 <= offset <= len(ids): raise ValueError('Invalid checkpoint cursor')
    return [by_id[i] for i in ids], offset


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or member.filename.startswith('/'):
                raise ValueError(f'Unsafe archive path: {member.filename}')
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symlinks are not accepted in archives')
        z.extractall(destination)


def verify_checkpoint(path):
    path = Path(path)
    marker = path / 'complete.json'
    if not marker.is_file(): raise ValueError(f'Checkpoint is incomplete: {path}')
    for name, digest in json.loads(marker.read_text())['files'].items():
        if sha256(path / name) != digest: raise ValueError(f'Checkpoint checksum mismatch: {name}')
    return path


def save_checkpoint(dest, model, processor, state):
    import torch
    dest = Path(dest)
    temp = dest.with_name(dest.name + '.writing'); old = dest.with_name(dest.name + '.previous')
    if temp.exists(): shutil.rmtree(temp)
    temp.mkdir(parents=True)
    model.save_pretrained(temp); processor.save_pretrained(temp)
    torch.save(state, temp / 'training_state.pt')
    files = {p.name: sha256(p) for p in temp.iterdir() if p.is_file()}
    (temp / 'complete.json').write_text(json.dumps({'files': files, 'global_step': state['global_step']}))
    if old.exists(): shutil.rmtree(old)
    if dest.exists(): dest.rename(old)
    temp.rename(dest)
    # Retain one preceding local checkpoint as a recovery option.


def backup_checkpoint(run, kind, backup, step):
    """Upload one closed ZIP, then its checksum receipt; keep two recoverable generations."""
    run, backup = Path(run), Path(backup)
    verify_checkpoint(run / kind)
    backup.mkdir(parents=True, exist_ok=True)
    name = f'{kind}-{step:012d}.zip'
    dest = backup / name
    if dest.exists() and dest.with_suffix('.json').is_file(): return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / name
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for path in sorted((run / kind).iterdir()):
                if path.is_file(): z.write(path, 'checkpoint/' + path.name)
            for name2 in ('config.json', 'environment.json', 'history.jsonl', 'validation_selection.json'):
                if (run / name2).is_file(): z.write(run / name2, 'run/' + name2)
            for path in sorted((run / 'metrics').glob('*.json')):
                z.write(path, 'run/metrics/' + path.name)
        digest = sha256(archive)
        # A disconnected transfer has no valid checksum receipt and is ignored at restore.
        shutil.copyfile(archive, dest)
        if sha256(dest) != digest: raise IOError('Backup transfer checksum mismatch')
        receipt = {'file': dest.name, 'sha256': digest, 'global_step': step, 'kind': kind}
        dest.with_suffix('.json').write_text(json.dumps(receipt))
    receipts = sorted(backup.glob(f'{kind}-*.json'), reverse=True)
    for old in receipts[2:]:
        old.with_suffix('.zip').unlink(missing_ok=True); old.unlink()
    print(f'Backed up {kind}, step {step}, to {backup}', flush=True)


def restore_backup(backup, output):
    """Restore latest intact last and best snapshots. Never overwrite an existing run."""
    backup, output = Path(backup), Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    chosen = {}
    for kind in ('last', 'best'):
        for receipt in sorted(backup.glob(f'{kind}-*.json'), reverse=True):
            try:
                meta = json.loads(receipt.read_text()); archive = receipt.with_suffix('.zip')
                if sha256(archive) != meta['sha256']: raise ValueError('Bad archive checksum')
                with tempfile.TemporaryDirectory() as tmp:
                    safe_extract(archive, tmp); verify_checkpoint(Path(tmp) / 'checkpoint')
                    output.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(Path(tmp) / 'checkpoint', output / kind)
                    if kind == 'last': shutil.copytree(Path(tmp) / 'run', output, dirs_exist_ok=True)
                chosen[kind] = meta
                break
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                print(f'Skipping invalid backup {receipt.name}: {exc}', flush=True)
        if kind == 'last' and kind not in chosen:
            raise FileNotFoundError('No complete last checkpoint backup available')
    return chosen


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--restore', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); print(json.dumps(restore_backup(a.restore, a.output), indent=2))
