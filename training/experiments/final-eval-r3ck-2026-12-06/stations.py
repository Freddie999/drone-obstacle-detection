"""Substation detections judged NOT a substation lose their obstacle zone (user review, 2026-12-06).

Under the agreed reading (detection_metrics.AGREED, 2026-11-25) a substation the model reports with score >= 0.2 is an
obstacle zone: alerts inside it are not false positives, and the obstacles inside it are out of scope (since 2026-12-03).
CVAT task 88 (fp-review-cvat/build_substation_review.py) listed every such detection that does not overlap a labelled
substation on the scored sets: validation 21, Humble 3, round-3 test 2. The user reviewed them and answered in chat (verdicts
not set in CVAT): "frame 18 ... this was the only FP for the substations review in 88", so substation-validation-018 (image
101073, a chemical plant) is not a substation and the other 25 are real substations (fp-review-cvat/decisions.json
'substations' -> substation-verdicts.json). A detection whose verdict is anything but 'real obstacle'
is removed from the predictions before scoring. Substation detections are never alerts in the scoring (they all score
0.21-0.42, far below the cut-offs, and match_locations leaves substation predictions out), so removing one changes only
its zone: the alerts it hid are scored again and the obstacles it covered return to recall.

drop_rejected(rows, data) is called by eval_final.py's evaluate (r3ck) and, through places.patch, by the winter system's
copy (rescore_winter_same_verdicts.py); eval_seasonal.py and eval_round3_r3ck.py run eval_final.py's evaluate."""
import json
from pathlib import Path

VERDICTS = Path(__file__).resolve().parent/'fp-review-cvat'/'substation-verdicts.json'
DROPPED = {}   # manifest-free log: file_name -> boxes removed (for the reports)

def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.
    i = w*h; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

def rejected():
    if not VERDICTS.exists(): return {}
    out = {}
    for v in json.loads(VERDICTS.read_text())['verdicts'].values():
        if v['verdict'] != 'real obstacle': out.setdefault(v['file_name'], []).append(v['box'])
    return out

def drop_rejected(rows, data):
    """rows with every substation detection judged not a substation removed (matched by image file and box, IoU >= 0.9)."""
    bad = rejected()
    if not bad: return rows
    names = [c['name'] for c in data['categories']]; fn = {i['id']: i['file_name'] for i in data['images']}; out = []
    for r in rows:
        B = bad.get(fn.get(r['image_id']), [])
        if not B: out.append(r); continue
        keep = []
        for p in r['predictions']:
            if p[0] < len(names) and names[p[0]].startswith('electrical') and any(_iou(p[1], b) >= .9 for b in B):
                DROPPED.setdefault(fn[r['image_id']], []).append([round(v, 1) for v in p[1]]); continue
            keep.append(p)
        out.append(dict(r, predictions=keep))
    return out
