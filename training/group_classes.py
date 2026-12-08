"""Regroup the 20-class whole/crop manifests into user-agreed groups.

Agreed with the user (2026-11-22): guyed towers join lattice and monopole towers in one
communication-tower group; every class not in a named group becomes "other"; cranes are deferred
into "other". Version v2 (same day, after the first 8-class run): water towers and storage tanks
form one "storage tank" class, because the model confused tanks (then in "other") with water towers.
Images, splits and boxes are unchanged; only category ids change. Each annotation keeps its
original id in source_category_id.

Version v3 (2026-11-23): "other" is dropped. Its members are not background: their boxes become
ignore regions on the image record (`ignore_regions`, [x0, y0, x1, y1] in that record's pixels), together
with the regions in the source version's ignore_regions.json (label repair). Ignore regions are blacked
out in training and not counted in scoring.

Usage: python group_classes.py --data-root experiments/data-v4 --version v2
Writes whole-<variant>/ and crops-<variant>/ (v1 -> "8", v2 -> "8v2", v3 -> "7") and class_groups-<variant>.json.
"""
import argparse, json, copy
from collections import Counter
from pathlib import Path

GROUPS_V1 = {
    'power transmission tower': ['high voltage tower', 'extra high voltage tower', 'ultra high voltage tower'],
    'communication tower': ['guyed cell tower', 'lattice cell tower', 'monopole cell tower'],
    'light mast': ['high mast lighting tower', 'stadium light/flood light'],
    'lightning rod tower': ['lightning rod tower'],
    'stack or steeple': ['smokestack', 'large church steeple with spire'],
    'water tower': ['water tower'],
    'electrical substation': ['electrical_substation'],
    'other': ['billboard', 'communication antenna', 'communication pole', 'crane', 'flagpole',
              'storage tank', 'utility telemetry pole'],
}
GROUPS_V2 = {
    'power transmission tower': GROUPS_V1['power transmission tower'],
    'communication tower': GROUPS_V1['communication tower'],
    'light mast': GROUPS_V1['light mast'],
    'lightning rod tower': ['lightning rod tower'],
    'stack or steeple': GROUPS_V1['stack or steeple'],
    'storage tank': ['water tower', 'storage tank'],
    'electrical substation': ['electrical_substation'],
    'other': ['billboard', 'communication antenna', 'communication pole', 'crane', 'flagpole',
              'utility telemetry pole'],
}
GROUPS_V3 = {k: v for k, v in GROUPS_V2.items() if k != 'other'}
IGNORED_V3 = GROUPS_V2['other']
VERSIONS = {'v1': ('8', GROUPS_V1, '2026-11-22 user: dropped classes grouped as other; guyed towers merged with '
                   'lattice (communication tower); cranes deferred (in other)'),
            'v2': ('8v2', GROUPS_V2, '2026-11-22 user: as v1, plus water towers and storage tanks merged as '
                   '"storage tank" (removed from other)'),
            'v3': ('7', GROUPS_V3, '2026-11-23 user: as v2, with "other" dropped; its members and unconfirmed objects are '
                   'ignore regions (not trained on, not scored), not background')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--source-variant', default='20')
    ap.add_argument('--version', choices=sorted(VERSIONS), default='v1')
    ap.add_argument('--extra-ignore', type=Path, nargs='*', default=[], help='v3: JSON files {parent image id: [[x0,y0,x1,y1], ...]} of further ignore regions')
    a = ap.parse_args()
    variant, GROUPS, decision = VERSIONS[a.version]
    ignored = set(IGNORED_V3) if a.version == 'v3' else set()
    source_ignore = {}
    if a.version == 'v3':
        source = Path(json.loads((a.data_root / 'validation_report.json').read_text())['source'])
        if (source / 'ignore_regions.json').is_file():
            source_ignore = {int(k): [r['bbox_xyxy'] for r in v] for k, v in json.loads((source / 'ignore_regions.json').read_text()).items()}
        for extra in a.extra_ignore:
            for k, v in json.loads(extra.read_text()).items(): source_ignore.setdefault(int(k), []).extend(v)
    categories = [{'id': i + 1, 'name': n} for i, n in enumerate(GROUPS)]
    new_id = {old: i + 1 for i, members in enumerate(GROUPS.values()) for old in members}
    mapping, report = None, {}
    for kind in ('whole', 'crops'):
        for split in ('train', 'validation'):
            src = a.data_root / f'{kind}-{a.source_variant}' / f'{split}.json'
            data = json.loads(src.read_text())
            names = {c['id']: c['name'] for c in data['categories']}
            if set(names.values()) != set(new_id) | ignored:
                raise ValueError(f'{src}: classes not covered exactly by GROUPS: '
                                 f'{set(names.values()) ^ set(new_id)}')
            m = {cid: new_id[n] for cid, n in names.items() if n in new_id}
            if mapping not in (None, m): raise ValueError('Category ids differ between manifests')
            mapping = m
            out = copy.deepcopy(data)
            out['categories'] = categories
            out.setdefault('info', {})['class_groups'] = GROUPS
            regions = {im['id']: [] for im in out['images']}
            for im in out['images']:       # label-repair regions, moved into this record's pixel frame
                ox, oy = (im['crop_xyxy'][:2] if im.get('crop_xyxy') else (0, 0))
                for b in source_ignore.get(im.get('parent_image_id', im['id']), []):
                    r = [max(0, b[0] - ox), max(0, b[1] - oy), min(im['width'], b[2] - ox), min(im['height'], b[3] - oy)]
                    if r[2] - r[0] > 1 and r[3] - r[1] > 1: regions[im['id']].append(r)
            kept = []
            for ann in out['annotations']:
                if ann['category_id'] not in m:      # ignored class: keep the place, drop the label
                    x, y, w, h = ann['bbox']; regions[ann['image_id']].append([x, y, x + w, y + h]); continue
                ann['source_category_id'] = ann['category_id']; ann['category_id'] = m[ann['category_id']]; kept.append(ann)
            out['annotations'] = kept
            if a.version == 'v3':
                for im in out['images']: im['ignore_regions'] = [[round(v, 1) for v in r] for r in regions[im['id']]]
                report.setdefault('ignore_regions', {})[f'{kind}/{split}'] = sum(len(v) for v in regions.values())
            dest = a.data_root / f'{kind}-{variant}' / f'{split}.json'
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(json.dumps(out, indent=2) + '\n')
            if kind == 'whole':
                report[split] = dict(Counter(categories[x['category_id'] - 1]['name'] for x in out['annotations']))
                report[split + '_scenes'] = len(out['images'])
    name = 'class_groups.json' if a.version == 'v1' else f'class_groups-{variant}.json'
    (a.data_root / name).write_text(json.dumps(
        {'groups': GROUPS, 'categories': categories,
         'source_to_group': {str(k): v for k, v in sorted(mapping.items())},
         'parent_box_counts': report,
         'decision': decision, 'extra_ignore': [str(x) for x in a.extra_ignore]}, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
