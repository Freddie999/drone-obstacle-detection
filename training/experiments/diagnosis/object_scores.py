"""Per-object view of the usable-model metric: for every labelled obstacle, the score of the detection that
finds it, plus the list of false alarms (detection_metrics.match_locations, after ignore regions are dropped).

Usage: python object_scores.py MANIFEST PREDICTIONS OUT.json [IDS.json] [--zones] [--agreed] [--no-reviewed] [--max-box-m=60]
--agreed scores by the reading agreed on 2026-11-25 (detection_metrics.AGREED): alerts within 12 m of a labelled
obstacle are not false alarms, and obstacles inside a substation the model finds are covered (counted as found).
Predictions use the manifest's class indices (as written by evaluate_improved.py with --class-groups)."""
import json, sys, os
sys.path.insert(0, '.')
from detection_metrics import match_locations, location_metrics, metres_per_pixel, AGREED
from detection_utils import drop_ignored

_DIR = os.environ.get('FA_REVIEW_DIR') or 'experiments/missing-boxes/fa-review'   # another scene set keeps its own verdict folder
REVIEWED = _DIR + '/real_regions.json'   # reviewed real structures without a label
SAME = _DIR + '/same_parts.json'          # reviewed detections on another part of a labelled obstacle

def cap_boxes(rows, data, max_m):
    """Drop non-substation boxes longer than max_m metres: a scene-sized box carries no usable location."""
    ims = {i['id']: i for i in data['images']}; names = [c['name'] for c in data['categories']]
    out = []
    for r in rows:
        im = ims.get(r['image_id'])
        if im is None: continue
        g = metres_per_pixel(im)
        out.append(dict(r, predictions=[p for p in r['predictions'] if p[0] >= len(names) or names[p[0]].startswith('electrical') or max(p[1][2]-p[1][0], p[1][3]-p[1][1])*g <= max_m]))
    return out

def run(data, rows, zones=False, reviewed=True, agreed=False):
    if reviewed and os.path.exists(REVIEWED):
        extra = json.load(open(REVIEWED))
        data = dict(data, images=[dict(i, ignore_regions=list(i.get('ignore_regions') or []) + extra[str(i['id'])]) if str(i['id']) in extra else i for i in data['images']])
        also = json.load(open(SAME)) if os.path.exists(SAME) else {}
        if also: data = dict(data, annotations=[dict(x, also=also[str(x['id'])]) if str(x['id']) in also else x for x in data['annotations']])
    ims = {i['id']: i for i in data['images']}; n = len(data['categories'])
    rows = [r for r in rows if r['image_id'] in ims]; ids = {r['image_id'] for r in rows}
    data = dict(data, images=[i for i in data['images'] if i['id'] in ids], annotations=[a for a in data['annotations'] if a['image_id'] in ids])
    by = {r['image_id']: [p for p in r['predictions'] if p[0] < n] for r in rows}
    extra = AGREED if agreed else {}
    return match_locations(data, by, substation_zones=zones, **extra), location_metrics(data, by, substation_zones=zones, **extra)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; zones = '--zones' in sys.argv
    d = json.load(open(args[0])); rows = json.load(open(args[1]))
    if len(args) > 3: keep = set(json.load(open(args[3]))); rows = [r for r in rows if r['image_id'] in keep]
    cap = next((float(a.split('=')[1]) for a in sys.argv if a.startswith('--max-box-m=')), None)
    if cap: rows = cap_boxes(rows, d, cap)
    m, L = run(d, rows, zones, '--no-reviewed' not in sys.argv, '--agreed' in sys.argv); json.dump(dict(m, location=L), open(args[2], 'w'))
    print(f"{args[2].split('/')[-1]:<34} scenes {len(rows)}  required {L['obstacles']}  optional {L['optional_obstacles']}")
    print('   found at false alarms/km2:', '  '.join(f"{k}: {v:.2f}" for k, v in L['recall_at_false_alarms_per_km2'].items()), f"| score {L['usable_score']:.3f} | max {L['max_recall']:.2f}")
    if L.get('covered_obstacles'): print(f"   with the {L['covered_obstacles']} obstacles covered by a model-found substation counted as found:", '  '.join(f"{k}: {v:.2f}" for k, v in L['recall_with_covered'].items()))
    for t in ('2', '5'): print(f'   per class @{t}:', '  '.join(f"{k[:12]} {v:.2f}" for k, v in sorted(L['per_class_recall_at'][t].items())))
