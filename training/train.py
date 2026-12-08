"""GPU-only Deformable DETR fine-tuning on NVIDIA CUDA or Apple MPS.
CPU image loading, SciPy assignment in the loss, and metric bookkeeping remain normal.
"""
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
from pathlib import Path
P = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(P / '.hf-cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import argparse, hashlib, json, math, random, shutil, time
from collections import defaultdict
from collections.abc import Mapping
import torch
from PIL import Image
from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor, DeformableDetrConfig
from detection_utils import load_image, augment_image, predict_image, nms, shift_crop
from training_runtime import (load_dataset, gpu_device, move_tensors, synchronize,
    capture_rng, restore_rng, epoch_records, recover_epoch, save_checkpoint,
    backup_checkpoint, verify_checkpoint, repeat_factors)
from contextlib import nullcontext
import platform, statistics
import importlib.metadata


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=P,
                   help='Directory containing train.json and validation.json')
    p.add_argument('--epochs', type=int, default=30, help='Total epochs, including resumed epochs')
    p.add_argument('--batch-size', type=int, default=1, help='Images per forward pass (micro-batch); limited by GPU memory')
    p.add_argument('--effective-batch', type=int, default=0, help='Images per optimizer update via gradient accumulation; must be a multiple of --batch-size. Recorded instead of --batch-size, so a run can resume on a different GPU. 0 = --batch-size')
    p.add_argument('--image-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, default=P / 'runs' / 'baseline')
    p.add_argument('--resume', type=Path, help='Trusted local last/ checkpoint directory')
    p.add_argument('--check', action='store_true', help='Only two training and two validation batches')
    p.add_argument('--score-threshold', type=float, default=0.3)
    p.add_argument('--augmentation', choices=['none','flip','aerial'], default='flip')
    p.add_argument('--init-from', type=Path, help='Warm-start local weights, with a NEW optimizer/run; same class mapping required unless --class-groups')
    p.add_argument('--class-groups', type=Path, help='With --init-from: JSON {"groups": {new class: [checkpoint classes]}}; each new class head starts as the mean of its members')
    p.add_argument('--parent-sampling', action='store_true', help='Choose one crop per source image per epoch')
    p.add_argument('--rare-sampling', type=float, default=0., help='Repeat-factor threshold t (e.g. 0.15): scenes with classes in fewer than t of scenes are drawn more often; 0 disables. Needs --parent-sampling')
    p.add_argument('--ignore-mode', choices=['mask','loss'], default='mask', help="How ignore regions are kept out of training. mask: blacked out in the image (earlier runs). loss: the image is intact and detections on ignore regions or inside labelled substations get no background penalty (ignore_loss.py)")
    p.add_argument('--whole-scene-share', type=float, default=0., help='With --parent-sampling: probability that a scene is shown whole (as at validation) instead of as a native-resolution crop; 0 = uniform over crop options')
    p.add_argument('--shift-crop', type=float, default=0., help='Share of training scenes shown as a random window at unchanged scale (detection_utils.shift_crop), so obstacles are not always in the middle of the picture; 0 disables. Needs --batch-size 1')
    p.add_argument('--shift-range', type=float, nargs=2, default=[.5, .85], help='Window side as a fraction of the scene side, drawn uniformly between these two')
    p.add_argument('--match-ground', type=float, default=0., help='Reference scene side in metres (e.g. 128). Scenes smaller on the ground than this (e.g. the round-3 90 m windows) are shown at the SAME ground resolution as a reference scene instead of being stretched to the full input size, whole or shift-cropped; 0 disables (earlier runs). Needs --batch-size 1')
    p.add_argument('--scale-jitter', type=float, default=0., help='Random zoom, log-uniform in [1/(1+j), 1+j], e.g. 0.25 -> 0.8x..1.25x; 0 disables')
    p.add_argument('--detection-metrics', action='store_true', help='Compute COCO AP and threshold/error diagnostics')
    p.add_argument('--select-metric', choices=['loss','map','usable'], default='loss', help="usable = mean location-level recall at 2 and 5 false alarms per km2 (the agreed target)")
    p.add_argument('--lr-backbone', type=float, default=0., help='Learning rate for the backbone; 0 = same as --lr. Standard practice is 0.1 x --lr')
    p.add_argument('--warmup-steps', type=int, default=0, help='Linear learning-rate warm-up over the first N optimizer updates of a new run')
    p.add_argument('--lr-drop-epoch', type=int, default=0, help='Multiply learning rates by 0.1 from this epoch (1-based) onwards; 0 disables')
    p.add_argument('--aux-loss', action='store_true', help='Deep supervision: also apply the loss to every intermediate decoder layer (standard for Deformable DETR)')
    p.add_argument('--validation-tiles', type=int, default=0, help='Tile entire validation scenes at this source-pixel size')
    p.add_argument('--tile-overlap', type=float, default=.25)
    p.add_argument('--validation-limit', type=int, default=0, help='Seeded fixed validation subset; 0 uses all')
    p.add_argument('--eval-every', type=int, default=1)
    p.add_argument('--patience', type=int, default=0, help='Stop after this many evaluation rounds without improvement; 0 disables')
    p.add_argument('--device', choices=['auto','cuda','mps'], default='auto')
    p.add_argument('--precision', choices=['fp32','fp16'], default='fp32', help='fp16 uses CUDA autocast and loss scaling; benchmark it first')
    p.add_argument('--prefetch', action='store_true', help='Prepare the next micro-batch on the CPU (image decoding, window, flip, processor) in a background thread while the GPU works on the current one. Same images, same random draws, same updates and the same resume state as without it; only faster. A hardware setting, so not part of the run configuration: a run can resume with or without it')
    p.add_argument('--tf32', action='store_true', help='CUDA only: TF32 tensor cores for float32 matrix products on Ampere and newer GPUs (A100, L4, H100); faster, slightly less exact arithmetic. Changes the numbers, so it is part of the run configuration (a run resumes only with the same setting)')
    p.add_argument('--checkpoint-every', type=int, default=200, help='Save last checkpoint every N optimizer steps; 0 means epoch end only')
    p.add_argument('--backup-dir', type=Path, help='Persist verified checkpoint ZIPs, e.g. on mounted Google Drive')
    p.add_argument('--benchmark-steps', type=int, default=0, help='Train only this many disposable steps; no checkpoint or validation')
    p.add_argument('--benchmark-warmup', type=int, default=5)
    a = p.parse_args()
    if a.match_ground and a.batch_size != 1: p.error('--match-ground needs --batch-size 1 (inputs differ in size); use --effective-batch')
    if min(a.epochs, a.batch_size, a.image_size) < 1 or a.lr <= 0:
        p.error('Epochs, batch size, image size and learning rate must be positive')
    if not 0 <= a.score_threshold <= 1:
        p.error('Score threshold must be between zero and one')
    if a.resume and a.init_from:p.error('Use resume OR init-from')
    if a.effective_batch and (a.effective_batch<a.batch_size or a.effective_batch%a.batch_size):p.error('--effective-batch must be a multiple of --batch-size')
    if a.class_groups and not a.init_from:p.error('--class-groups requires --init-from')
    if a.rare_sampling and not a.parent_sampling:p.error('--rare-sampling requires --parent-sampling')
    if not (0<=a.rare_sampling<1 and 0<=a.scale_jitter<1):p.error('--rare-sampling and --scale-jitter must be in [0, 1)')
    if a.select_metric in ('map','usable') and not a.detection_metrics:p.error('--select-metric map/usable requires --detection-metrics')
    if min(a.lr_backbone,a.warmup_steps,a.lr_drop_epoch)<0:p.error('Invalid learning-rate settings')
    if min(a.validation_tiles,a.validation_limit,a.patience)<0 or a.eval_every<1 or not 0<=a.tile_overlap<1:p.error('Invalid evaluation settings')
    if min(a.checkpoint_every,a.benchmark_steps,a.benchmark_warmup)<0:p.error('Invalid checkpoint/benchmark settings')
    if a.benchmark_steps and (a.check or a.resume or a.benchmark_steps<=a.benchmark_warmup):p.error('Benchmark must exceed warmup and cannot use check/resume')
    return a


def scene_side_m(record):
    """Longer ground side of a whole scene in metres from its lon/lat bounds; None when unknown."""
    b = record.get('bounds_lonlat')
    if not b: return None
    return max(abs(b[2]-b[0])*111320*math.cos(math.radians((b[1]+b[3])/2)), abs(b[3]-b[1])*110574)


def batch(data, records, processor, mapping, augment=False, augmentation='flip', device='mps', scale_jitter=0., spare=None, shift=None, ground=None):
    """spare = (sentinel class index, substation class index or None) switches to --ignore-mode loss: the image
    is not blacked out. Ignore regions go through augmentation and the processor as boxes of the sentinel
    class and come back as labels[i]['ignore_boxes']; labelled substations are repeated in
    labels[i]['zone_boxes'] (see ignore_loss.py)."""
    images, targets = [], []; frame = None
    for record in records:
        image = load_image(record, mask_ignored=augment and spare is None)   # blacking out: training batches only
        anns = []
        for a in data['_by_image'][record['id']]:
            x, y, w, h = a['bbox']
            anns.append({'bbox': [x, y, w, h], 'category_id': mapping[a['category_id']],
                         'area': w*h, 'iscrowd': a.get('iscrowd', 0)})
        if spare is not None:
            for x0, y0, x1, y1 in record.get('ignore_regions') or []:
                anns.append({'bbox': [x0, y0, x1-x0, y1-y0], 'category_id': spare[0], 'area': (x1-x0)*(y1-y0), 'iscrowd': 0, 'ignore': True})
        # ground = (reference side in metres, input size of a reference scene): a smaller scene gets a proportionally smaller input
        side_m = scene_side_m(record) if ground else None
        eff = ground[1]*min(1., side_m/ground[0]) if side_m else (shift[3] if shift else None)
        if augment and shift and random.random() < shift[0]:
            # shift = (share, smallest fraction, largest fraction, input size of a whole scene)
            # The window's input size is a multiple of 128 px: three or four shapes instead of a new one every step.
            # Apple GPUs prepare and cache each shape separately (15 s a step and 19 GB without this).
            q = 32 if ground else 128
            frame = q*random.randint(max(1, math.ceil(shift[1]*eff/q)), max(1, math.floor(shift[2]*eff/q)))
            v = record.get('valid_region') or [0, 0, *image.size]; full = max(image.size)
            image, anns, side = shift_crop(image, anns, frame/eff*full/min(v[2]-v[0], v[3]-v[1]), v, sentinel=spare[0] if spare else None)   # same ground resolution as a whole scene
        elif ground and eff and eff < .95*ground[1]:
            frame = 32*max(1, round(eff/32))   # whole small scene at the reference ground resolution
        if augment:image,anns=augment_image(image,anns,augmentation,scale_jitter=scale_jitter)
        anns=[{k:v for k,v in a.items() if k!='ignore'} for a in anns if not a.get('ignore') or min(a['bbox'][2:])>=1]
        images.append(image); targets.append({'image_id': record['id'], 'annotations': anns})
    if frame and len(images) > 1: raise ValueError('--shift-crop needs --batch-size 1 (windows differ in size); use --effective-batch for larger updates')
    encoded = processor(images=images, annotations=targets, return_tensors='pt', **({'size': {'shortest_edge': frame, 'longest_edge': frame}} if frame else {}))
    if spare is not None:
        import torch
        for t in encoded['labels']:
            sentinel = t['class_labels'] == spare[0]; count = len(sentinel)
            t['ignore_boxes'] = t['boxes'][sentinel]
            for key in list(t.keys()):
                if key != 'ignore_boxes' and isinstance(t[key], torch.Tensor) and t[key].ndim and len(t[key]) == count and key not in ('orig_size', 'size', 'image_id'):
                    t[key] = t[key][~sentinel]
            t['zone_boxes'] = t['boxes'][t['class_labels'] == spare[1]] if spare[1] is not None else t['boxes'][:0]
    return move_tensors(encoded, device)


class Inputs:
    """Micro-batch inputs, made in order by make(rows, device). With enabled, the next micro-batch is made on the CPU
    in one background thread while the GPU works on the current one. That thread is then the only user of Python's
    `random` during the loop (the windows and flips), and it makes the micro-batches in the same order, so the
    images and every random draw are the same as without it. `waited` counts the seconds the GPU loop waited."""
    def __init__(self, make, device, enabled):
        self.make, self.device, self.enabled, self.pending, self.waited = make, device, enabled, None, 0.
        if enabled:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(1, thread_name_prefix='inputs')
    def take(self, offset, rows, next_offset=None, next_rows=None):
        started = time.perf_counter()
        if not self.enabled:
            inputs = self.make(rows, self.device); self.waited += time.perf_counter()-started; return inputs
        if self.pending is None or self.pending[0] != offset:
            if self.pending is not None: self.pending[2].result()   # not the one needed: let it finish, then discard
            self.pending = (offset, random.getstate(), self.pool.submit(self.make, rows, torch.device('cpu')))
        inputs = self.pending[2].result()   # the thread is idle from here, so random.getstate() is exact
        self.pending = (next_offset, random.getstate(), self.pool.submit(self.make, next_rows, torch.device('cpu'))) if next_rows else None
        inputs = move_tensors(inputs, self.device); self.waited += time.perf_counter()-started
        return inputs
    def random_state_before_next(self):
        """Python's random state as if the prepared next micro-batch had not been made yet (for mid-epoch checkpoints)."""
        if self.pending is None: return random.getstate()
        self.pending[2].result(); return self.pending[1]
    def finish(self):
        if self.pending is not None: self.pending[2].result(); self.pending = None


def iou(a, b):
    inter =max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0


def match_counts(prediction, truth):
    """Score-ordered, one-to-one matches at IoU 0.5; not COCO mAP."""
    matched = set(); counts = defaultdict(lambda: [0, 0, 0])
    for label, coords, score in sorted(prediction, key=lambda x: -x[2]):
        possible = [(iou(coords, b), i) for i, (c, b) in enumerate(truth) if c == label and i not in matched]
        overlap, idx = max(possible, default=(0, -1))
        if overlap >= .5: matched.add(idx); counts[label][0] += 1
        else: counts[label][1] += 1
    for i, (label, _) in enumerate(truth):
        if i not in matched: counts[label][2] += 1
    return counts


def summarize(counts, names):
    def row(v):
        tp, fp, fn = v
        return {'tp': tp, 'fp': fp, 'fn': fn,
                'precision': tp/(tp+fp) if tp+fp else None,
                'recall': tp/(tp+fn) if tp+fn else None}
    return {'micro': row([sum(v[j] for v in counts.values()) for j in range(3)]),
            'per_class': {names[i]: row(counts.get(i, [0, 0, 0])) for i in names}}


def main():
    args = arguments()
    if args.resume:
        args.resume = args.resume.resolve()
        required = ('config.json', 'preprocessor_config.json', 'training_state.pt')
        if not args.resume.is_dir() or any(not (args.resume / name).is_file() for name in required):
            raise FileNotFoundError(
                f'No complete resumable checkpoint at {args.resume}. '
                'Use a complete last/ checkpoint or restore its backup. To start fresh, '
                'omit --resume and choose a new --output directory.')
    if args.resume and (args.resume/'complete.json').is_file(): verify_checkpoint(args.resume)
    if args.init_from and not (args.init_from/'config.json').is_file():raise FileNotFoundError(args.init_from)
    device = gpu_device(args.device)
    if args.tf32:
        if device.type != 'cuda': raise ValueError('--tf32 is for CUDA GPUs')
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if args.precision == 'fp16' and device.type != 'cuda':
        raise ValueError('fp16 is supported only on CUDA; use fp32 on MPS')
    def autocast():
        return torch.autocast(device_type='cuda', dtype=torch.float16) if args.precision=='fp16' else nullcontext()
    scaler = torch.amp.GradScaler('cuda', enabled=args.precision=='fp16')
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(args.seed)
    else: torch.mps.manual_seed(args.seed)
    data = {}; signatures = {}
    for name in ('train', 'validation'):
        path = args.data_dir / f'{name}.json'; signatures[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        data[name] = load_dataset(path); index = defaultdict(list)
        for ann in data[name]['annotations']: index[ann['image_id']].append(ann)
        data[name]['_by_image'] = index
        if not data[name]['images']: raise ValueError(f'Empty {name} split')
    categories = data['train']['categories']
    if categories != data['validation']['categories']: raise ValueError('Category mappings differ')
    names = {i: c['name'] for i, c in enumerate(categories)}
    mapping = {c['id']: i for i, c in enumerate(categories)}
    class_groups = json.loads(args.class_groups.read_text())['groups'] if args.class_groups else None
    if class_groups and list(class_groups) != list(names.values()):
        raise ValueError('--class-groups order/names must match the dataset categories')
    accum = args.effective_batch//args.batch_size if args.effective_batch else 1
    # With accumulation the effective batch defines training; the micro-batch is a hardware detail.
    config = {'dataset_hashes': signatures, 'image_size': args.image_size, 'batch_size': args.effective_batch or args.batch_size,
              'lr': args.lr, 'weight_decay': args.weight_decay, 'seed': args.seed,
              'score_threshold': args.score_threshold, 'check': args.check, 'device': device.type, 'precision': args.precision,
              'fallback': False, 'pretrained': 'SenseTime/deformable-detr'}
    if args.effective_batch:config['gradient_accumulation']='effective batch; micro-batch chosen per GPU'
    if args.tf32:config['tf32']=True   # recorded only when on, so earlier runs still resume
    # Keep legacy default config/resume compatibility; record every new experiment setting.
    enhanced=(args.augmentation!='flip' or args.init_from or args.parent_sampling or args.detection_metrics
              or args.validation_tiles or args.validation_limit or args.eval_every!=1 or args.patience)
    if enhanced:
        config['experiment']={k:getattr(args,k) for k in ('augmentation','parent_sampling','detection_metrics','select_metric','validation_tiles','tile_overlap','validation_limit','eval_every','patience')}
        config['experiment']['init_from']=str(args.init_from.resolve()) if args.init_from else None
        if class_groups:config['experiment']['class_groups']=class_groups
        # Recorded only when enabled, so earlier runs still resume with their saved configuration.
        if args.rare_sampling:config['experiment']['rare_sampling']=args.rare_sampling
        if args.scale_jitter:config['experiment']['scale_jitter']=args.scale_jitter
        if args.shift_crop:config['experiment']['shift_crop']=[args.shift_crop,*args.shift_range]
        if args.match_ground:config['experiment']['match_ground']=args.match_ground
        for key in ('lr_backbone','warmup_steps','lr_drop_epoch','aux_loss','whole_scene_share'):
            if getattr(args,key):config['experiment'][key]=getattr(args,key)
        if args.ignore_mode!='mask':config['experiment']['ignore_mode']=args.ignore_mode
        if args.resume:
            run_config_path=args.resume.parent/'config.json'
            if run_config_path.is_file():
                saved=json.loads(run_config_path.read_text()).get('experiment',{})
                config['experiment']['init_from']=saved.get('init_from')
                if 'class_groups' in saved:config['experiment']['class_groups']=saved['class_groups']
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError('Output already contains a run. Use --resume or choose a new --output.')
    args.output.mkdir(parents=True, exist_ok=True)
    source = str((args.resume or args.init_from).resolve()) if (args.resume or args.init_from) else 'SenseTime/deformable-detr'
    processor = DeformableDetrImageProcessor.from_pretrained(source, size={'shortest_edge': args.image_size, 'longest_edge': args.image_size})
    # Configure the class mapping explicitly: Transformers 5 no longer accepts
    # use_pretrained_backbone as a model-constructor argument.
    model_config = DeformableDetrConfig.from_pretrained(source)
    old_labels = dict(model_config.id2label)
    if (args.resume or args.init_from) and old_labels != names and not class_groups:
        raise ValueError('Checkpoint label mapping differs from the dataset')
    if class_groups and old_labels == names: class_groups_used = False
    elif class_groups:
        old_index = {v: int(k) for k, v in old_labels.items()}
        missing = {m for ms in class_groups.values() for m in ms} - set(old_index)
        if missing: raise ValueError(f'--class-groups members not in checkpoint: {sorted(missing)}')
        class_groups_used = True
    else: class_groups_used = False
    model_config.id2label = names
    model_config.label2id = {v: k for k, v in names.items()}
    model_config.disable_custom_kernels = True
    if args.aux_loss: model_config.auxiliary_loss = True
    if hasattr(model_config, 'use_pretrained_backbone'):
        model_config.use_pretrained_backbone = False
    model = DeformableDetrForObjectDetection.from_pretrained(
        source, config=model_config, ignore_mismatched_sizes=not bool(args.resume))
    if class_groups_used:
        # Start each grouped class from the average of its member classes' trained head rows.
        from safetensors.torch import load_file
        state_dict = load_file(str(args.init_from / 'model.safetensors'))
        with torch.no_grad():
            for layer, head in enumerate(model.class_embed):
                key = f'class_embed.{layer}' if f'class_embed.{layer}.weight' in state_dict else 'class_embed.0'
                W, B = state_dict[key + '.weight'], state_dict[key + '.bias']
                for j, name in names.items():
                    rows = [old_index[m] for m in class_groups[name]]
                    head.weight[j] = W[rows].mean(0).to(head.weight); head.bias[j] = B[rows].mean(0).to(head.bias)
        print(f'Class head remapped from {len(old_labels)} checkpoint classes to {len(names)} groups', flush=True)
    if not args.resume and not args.init_from:
        seen = set()
        for head in model.class_embed:
            if id(head) in seen: continue
            seen.add(id(head)); torch.nn.init.normal_(head.weight, std=model.config.init_std)
            torch.nn.init.constant_(head.bias, -math.log(99))
    spare = None
    if args.ignore_mode == 'loss':
        from ignore_loss import sparing_loss
        model.loss_function = sparing_loss
        spare = (len(names), next((k for k, v in names.items() if v == 'electrical substation'), None))
        print('Ignore regions and labelled substation interiors are spared in the loss; images are not blacked out', flush=True)
    model.to(device)
    if args.lr_backbone:
        backbone = [q for n, q in model.named_parameters() if q.requires_grad and 'backbone' in n]
        rest = [q for n, q in model.named_parameters() if q.requires_grad and 'backbone' not in n]
        groups = [{'params': rest, 'lr': args.lr, 'base_lr': args.lr}, {'params': backbone, 'lr': args.lr_backbone, 'base_lr': args.lr_backbone}]
        print(f'Learning rates: {args.lr:g} for {sum(q.numel() for q in rest)/1e6:.1f}M transformer/head parameters, {args.lr_backbone:g} for {sum(q.numel() for q in backbone)/1e6:.1f}M backbone parameters', flush=True)
    else: groups = [{'params': [q for q in model.parameters()], 'lr': args.lr, 'base_lr': args.lr}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    def set_learning_rate(epoch_index, step):
        # Depends only on the epoch and the update count, so a resumed run continues on the same schedule.
        scale = (.1 if args.lr_drop_epoch and epoch_index+1 >= args.lr_drop_epoch else 1.) * (min(1., (step+1)/args.warmup_steps) if args.warmup_steps else 1.)
        for g in optimizer.param_groups: g['lr'] = g['base_lr']*scale
    def main_loss(out):
        # The final decoder layer's loss, comparable between runs with and without --aux-loss.
        d = out.loss_dict
        return (d['loss_ce'] + model.config.bbox_loss_coefficient*d['loss_bbox'] + model.config.giou_loss_coefficient*d['loss_giou']).item() if args.aux_loss else out.loss.item()
    start_epoch, best, global_step = 0, float('inf'), 0
    best_ap, stale = -1., 0
    resume_progress = None
    if args.resume:
        state = torch.load(args.resume / 'training_state.pt', map_location='cpu', weights_only=False)
        state['config'].setdefault('precision','fp32')
        if state['config'] != config: raise ValueError('Resume configuration/data differ from saved run. Keep the same settings, or use --init-from for a NEW experiment.')
        optimizer.load_state_dict(state['optimizer'])
        for g, base in zip(optimizer.param_groups, groups): g['base_lr'] = base['base_lr']
        start_epoch, best, global_step = state['epoch'], state['best_validation_loss'], state['global_step']
        best_ap,stale=state.get('best_map',-1.),state.get('stale_evaluations',0)
        if state.get('scaler'): scaler.load_state_dict(state['scaler'])
        resume_progress = state.get('epoch_progress')
        restore_rng(state, device)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    environment = {'python':platform.python_version(), 'device':str(device),
                   'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else 'Apple MPS',
                   'cuda':torch.version.cuda, 'precision':args.precision,
                   'packages':{n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','timm','pycocotools')}}
    (args.output/'environment.json').write_text(json.dumps(environment,indent=2))
    def checkpoint_state(completed_epoch, progress=None, random_state=None):
        rng = capture_rng(device)
        if random_state is not None: rng['random_state'] = random_state   # --prefetch: before the prepared next micro-batch
        return dict(epoch=completed_epoch, global_step=global_step, best_validation_loss=best,
                    optimizer=optimizer.state_dict(), config=config, best_map=best_ap,
                    stale_evaluations=stale, epoch_progress=progress, scaler=scaler.state_dict(),
                    **rng)
    def persist(kind, state):
        save_checkpoint(args.output/kind, model, processor, state)
        if args.backup_dir: backup_checkpoint(args.output,kind,args.backup_dir,global_step)
    stop_epoch = start_epoch + 1 if args.check else args.epochs
    if args.patience and stale >= args.patience:
        print('This run already met its early-stopping criterion. Start a new experiment to extend it.', flush=True); return
    if start_epoch >= stop_epoch: raise ValueError('Checkpoint already reached requested epochs')
    print(f'Training on {device.type.upper()} GPU; {args.precision}; input {args.image_size}px; CPU fallback disabled', flush=True)
    val_records=list(data['validation']['images'])
    if args.validation_limit:
        val_records=sorted(random.Random(args.seed).sample(val_records,min(args.validation_limit,len(val_records))),key=lambda r:r['id'])
    (args.output/'validation_selection.json').write_text(json.dumps({'image_ids':[r['id'] for r in val_records],'subset':len(val_records)<len(data['validation']['images'])},indent=2))
    repeat=None
    if args.rare_sampling:
        repeat,class_factor=repeat_factors(data['train']['images'],data['train']['annotations'],args.rare_sampling)
        cat_name={c['id']:c['name'] for c in categories}
        scenes=len({r.get('parent_image_id',r['id']) for r in data['train']['images']})
        print('Rare-class sampling, scene repeat factor per class:',
              {cat_name[c]:round(f,2) for c,f in sorted(class_factor.items(),key=lambda x:-x[1])},
              f'| about {round(scenes+sum(f-1 for f in repeat[0].values()))} scenes per epoch instead of {scenes}', flush=True)
    timings=[]; benchmark_images=0
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, stop_epoch):
        started = time.time(); model.train()
        if resume_progress:
            records, next_offset = recover_epoch(data['train']['images'], resume_progress)
            train_loss=resume_progress['train_loss_sum']; ntrain=resume_progress['train_images']
            resume_progress=None
        else:
            records=epoch_records(data['train']['images'],args.parent_sampling,repeat=repeat,whole_share=args.whole_scene_share or None)
            next_offset=0; train_loss=0.; ntrain=0
        if args.benchmark_steps > math.ceil(len(records)/args.batch_size):
            raise ValueError('Benchmark steps exceed one training epoch')
        nsteps=math.ceil(len(records)/args.batch_size)
        if next_offset%(args.batch_size*accum):raise ValueError('Resume offset is not on an update boundary')
        feed = Inputs(lambda rows, where: batch(data['train'], rows, processor, mapping, True, args.augmentation, where, args.scale_jitter, spare=spare, shift=(args.shift_crop, *args.shift_range, args.image_size) if args.shift_crop else None, ground=(args.match_ground, args.image_size) if args.match_ground else None),
                      device, args.prefetch)
        for offset in range(next_offset, len(records), args.batch_size):
            step=offset//args.batch_size
            if args.check and step>=2*accum: break
            group_start=step-step%accum; group_end=min(group_start+accum,nsteps); first=step==group_start; last=step+1==group_end
            if args.benchmark_steps: synchronize(device)
            step_started=time.perf_counter()
            rows = records[offset:offset+args.batch_size]; following = offset+args.batch_size
            final_step = (args.check and step+1 >= 2*accum) or (args.benchmark_steps and step+1 >= args.benchmark_steps)   # nothing to prepare after it
            inputs = feed.take(offset, rows, following, None if final_step else records[following:following+args.batch_size])
            if first: optimizer.zero_grad(set_to_none=True); set_learning_rate(epoch, global_step)
            with autocast(): out = model(**inputs)
            loss_value=main_loss(out)
            if not math.isfinite(loss_value): raise RuntimeError('Nonfinite loss. Try fp32 if using fp16; last complete checkpoint is intact.')
            # Each micro-batch loss is a per-batch mean; dividing by the group size averages over the update.
            scaler.scale(out.loss/(group_end-group_start)).backward()
            train_loss += loss_value*len(rows); ntrain += len(rows)
            del out, inputs
            if args.shift_crop and device.type == 'mps': torch.mps.empty_cache()   # shapes vary: do not let cached blocks pile up
            if last:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
                if not torch.isfinite(norm).item(): raise RuntimeError('Nonfinite gradient. Try fp32 if using fp16; last complete checkpoint is intact.')
                scaler.step(optimizer); scaler.update(); global_step += 1
                optimizer.zero_grad(set_to_none=True)
            if step % 10 == 0: print(f'epoch={epoch+1} batch={step+1}/{math.ceil(len(records)/args.batch_size)} loss={loss_value:.4f}', flush=True)
            if args.benchmark_steps:
                synchronize(device)
                if step>=args.benchmark_warmup:
                    timings.append(time.perf_counter()-step_started); benchmark_images+=len(rows)
                if step+1>=args.benchmark_steps:
                    report=dict(environment,steps=step+1,warmup_steps=args.benchmark_warmup,
                        mean_seconds_per_step=statistics.mean(timings),median_seconds_per_step=statistics.median(timings),
                        images_per_second=benchmark_images/sum(timings),
                        estimated_training_epoch_minutes=statistics.mean(timings)*math.ceil(len(records)/args.batch_size)/60,
                        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None,
                        batch_size=args.batch_size,effective_batch=args.effective_batch or args.batch_size,image_size=args.image_size,finite_steps=True,
                        note='Timing includes loading and augmentation, excludes validation/checkpoint writes. Disposable weights; no production checkpoint.')
                    (args.output/'benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return
            elif last and args.checkpoint_every and global_step%args.checkpoint_every==0 and offset+len(rows)<len(records) and not args.check:
                progress={'image_ids':[r['id'] for r in records], 'next_offset':offset+len(rows),
                          'train_loss_sum':train_loss, 'train_images':ntrain}
                persist('last',checkpoint_state(epoch,progress,random_state=feed.random_state_before_next() if args.prefetch else None))
        feed.finish(); input_wait = feed.waited
        model.eval(); val_loss = 0.; nval = 0; counts = defaultdict(lambda: [0,0,0])
        prediction_rows=[];evaluate=(args.check or (epoch+1)%args.eval_every==0 or epoch+1==stop_epoch)
        with torch.no_grad():
            records = val_records if evaluate else []
            feed = Inputs(lambda rows, where: batch(data['validation'], rows, processor, mapping, device=where, spare=spare), device, args.prefetch)
            for step, offset in enumerate(range(0, len(records), args.batch_size)):
                if args.check and step >= 2: break
                rows = records[offset:offset+args.batch_size]; following = offset+args.batch_size
                out = model(**feed.take(offset, rows, following, None if args.check and step+1 >= 2 else records[following:following+args.batch_size]))
                if not torch.isfinite(out.loss).item(): raise RuntimeError('Nonfinite validation loss')
                val_loss += main_loss(out)*len(rows); nval += len(rows)
                sizes = torch.tensor([[r['height'],r['width']] for r in rows], device=device)
                preds = processor.post_process_object_detection(out, threshold=args.score_threshold, target_sizes=sizes)
                for r, pred in zip(rows, preds):
                    if not torch.isfinite(pred['boxes']).all().item(): raise RuntimeError('Nonfinite predictions')
                    detections = list(zip(pred['labels'].cpu().tolist(), pred['boxes'].cpu().tolist(), pred['scores'].cpu().tolist()))
                    if args.detection_metrics:
                        if args.validation_tiles:
                            all_detections=predict_image(model,processor,r,args.validation_tiles,args.tile_overlap)
                        else:
                            low=processor.post_process_object_detection(out,threshold=.001,target_sizes=sizes)[rows.index(r)]
                            all_detections=nms(list(zip(low['labels'].cpu().tolist(),low['boxes'].cpu().tolist(),low['scores'].cpu().tolist())))
                        prediction_rows.append({'image_id':r['id'],'predictions':all_detections})
                        detections=[d for d in all_detections if d[2]>=args.score_threshold]
                    truth = []
                    for a in data['validation']['_by_image'][r['id']]:
                        x,y,w,h = a['bbox']; truth.append((mapping[a['category_id']], [x,y,x+w,y+h]))
                    for label, values in match_counts(detections, truth).items():
                        counts[label] = [a+b for a,b in zip(counts[label], values)]
        val_loss = val_loss/nval if nval else None
        loss_improved=val_loss is not None and val_loss<best
        if val_loss is not None:best=min(best,val_loss)
        detection_report=None;ap_improved=False
        if prediction_rows:
            from detection_metrics import report_metrics
            ids={r['image_id'] for r in prediction_rows}
            metric_data=dict(data['validation'],images=[r for r in val_records if r['id'] in ids],annotations=[a for a in data['validation']['annotations'] if a['image_id'] in ids])
            detection_report=report_metrics(metric_data,prediction_rows,[c['id'] for c in categories])
            ap=detection_report['location'].get('usable_score') if args.select_metric=='usable' else detection_report['coco']['map']
            ap_improved=ap is not None and ap>best_ap
            if ap_improved:best_ap=ap
            metrics_dir=args.output/'metrics';metrics_dir.mkdir(exist_ok=True)
            (metrics_dir/f'epoch_{epoch+1:03d}.json').write_text(json.dumps(detection_report,indent=2))
        improved=ap_improved if args.select_metric in ('map','usable') else loss_improved
        if evaluate:stale=0 if improved else stale+1
        record = {'epoch': epoch+1, 'global_step': global_step, 'train_loss': train_loss/ntrain,
                  'validation_loss': val_loss, 'train_images': ntrain, 'validation_images': nval,
                  'seconds': time.time()-started, 'best_validation_loss': best,
                  'metrics_iou_0_5': summarize(counts,names), 'check_only': args.check}
        record.update(evaluated=evaluate,validation_subset=len(val_records)<len(data['validation']['images']),map=detection_report['coco']['map'] if detection_report else None,best_map=best_ap,selection_metric=args.select_metric,
                      recall_at_false_alarms_per_km2=detection_report['location']['recall_at_false_alarms_per_km2'] if detection_report else None,
                      map50=detection_report['coco']['map50'] if detection_report else None,   # for the notebook's charts (2026-12-05)
                      per_class_found_at_2=(detection_report['location'].get('per_class_recall_at') or {}).get('2') if detection_report else None,
                      learning_rate=optimizer.param_groups[0]['lr'],
                      input_wait_seconds=round(input_wait, 1))   # training time the GPU loop spent waiting for images
        state = checkpoint_state(epoch+1)
        with (args.output/'history.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        if improved: persist('best',state)
        persist('last',state)
        print(json.dumps(record), flush=True)
        if args.patience and stale>=args.patience:
            print(f'Early stop: no {args.select_metric} improvement for {stale} evaluation rounds.',flush=True);break
    print('Completed. Best and resumable last checkpoints saved. Test split untouched.', flush=True)

if __name__ == '__main__': 
    main()
