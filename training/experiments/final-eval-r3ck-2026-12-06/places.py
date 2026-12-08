"""False positives counted PER PLACE (user decision 2026-12-06, after seeing the system fire several boxes on one structure
in the CVAT review: "it fires multiple times on the same obstacle"; chosen: "Per place, credit all its alerts").

The delivered system (detect.py, step 5b one_per_place, since 2026-12-01) writes ONE alert per place: an alert whose centre
lies within 12 m of a higher-scoring alert and whose box overlaps it is merged into it (substations are kept apart). The
tests had been scored per raw alert, so every duplicate box on a non-obstacle counted as another false positive. Now:
  recall      unchanged: a place finds every obstacle that any of its alerts points at (location matching as before);
  false positive   a PLACE, at cut-off t, when its top alert scores >= t and every one of its alerts scoring >= t is a false
              positive under the per-alert matching (an alert on an obstacle, beside one within 12 m, on a region reviewed
              as real or in a substation zone makes the place not a false positive).
Places are formed exactly as detect.one_per_place forms them (checked by self_test()). Greedy by score, so the places at a
cut-off t are the same whether the merge runs before or after thresholding. A place-level false positive is stored as the
kept alert with 'lo' = the highest score of its non-false-positive alerts (-1 if none): it counts at t when score >= t > lo.

patch(src) applies this to an eval_final.py source (the r3ck copy and the system-winter one used by
rescore_winter_same_verdicts.py), keeping the per-alert numbers in each operating point's 'per_alert' entry. It also applies stations.drop_rejected
(substation detections judged not a substation lose their zone; user review 2026-12-06), and puts lightning rods out of
scope as eval_final.py's OUT_OF_SCOPE does (user 2026-12-06)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # training/, for detect and detection_metrics
from detection_metrics import metres_per_pixel

NEAR_M = 12.   # detect.one_per_place's near_m

def groups(preds, names, mpp, near_m=NEAR_M):
    """index -> index of the place's kept alert, as detect.one_per_place merges (substations: each its own place)."""
    out, gid = [], {}
    centre = lambda b: ((b[0]+b[2])/2, (b[1]+b[3])/2)
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][2]):
        c, b = preds[i][0], preds[i][1]
        if names[c].startswith('electrical'): gid[i] = i; continue
        hit = None
        for k in out:
            y = preds[k][1]
            if math.dist(centre(b), centre(y))*mpp <= near_m and min(b[2], y[2]) > max(b[0], y[0]) and min(b[3], y[3]) > max(b[1], y[1]): hit = k; break
        if hit is not None: gid[i] = hit; continue
        out.append(i); gid[i] = i
    return gid

def per_place(rows, data, fa, floor=.02):
    """rows: the predictions exactly as scored (after OS.cap_boxes); fa: match_locations' per-alert false alarms."""
    names = [c['name'] for c in data['categories']]; ims = {i['id']: i for i in data['images']}
    fpk = {(f['image_id'], tuple(f['box']), f['score']) for f in fa}; out = []
    for r in rows:
        im = ims.get(r['image_id'])
        if im is None: continue
        mpp = metres_per_pixel(im); P = [p for p in r['predictions'] if p[0] < len(names) and p[2] >= floor]
        gid = groups(P, names, mpp); members = {}
        for i, k in gid.items(): members.setdefault(k, []).append(i)
        for k, ms in members.items():
            if names[P[k][0]].startswith('electrical'): continue
            ms.sort(key=lambda i: -P[i][2]); isfp = [(r['image_id'], tuple(P[i][1]), P[i][2]) in fpk for i in ms]
            if not isfp[0]: continue   # the kept alert itself is not a false positive: never a false-positive place
            lo = max((P[i][2] for i, f in zip(ms, isfp) if not f), default=-1.)
            out.append(dict(image_id=r['image_id'], box=list(P[k][1]), score=P[k][2], lo=lo, label=names[P[k][0]], metres_per_px=mpp,
                            alerts=len(ms), fp_alerts=sum(isfp)))
    out.sort(key=lambda f: -f['score']); return out

def count(fa, t): return sum(f['score'] >= t > f.get('lo', -1.) for f in fa)

def patch(src):
    """eval_final.py source -> the same with false positives per place (per-alert numbers kept under 'per_alert')."""
    rep = [
        ("import object_scores as OS\n", "import object_scores as OS\nsys.path.insert(0, 'experiments/final-eval-r3ck-2026-12-06'); import places as PLACES; PER_ALERT = {}\nimport stations as STATIONS\n"),
        ("    m, _ = OS.run(d, OS.cap_boxes(rows, d, 60), True, True, True)", "    cr = STATIONS.drop_rejected(OS.cap_boxes(rows, d, 60), d); m, _ = OS.run(d, cr, True, True, True)"),   # stations.py (user review 2026-12-06)
        ("    fa = m['false_alarms']; ord_ids", "    fa = PLACES.per_place(cr, d, m['false_alarms']); fa_alerts = m['false_alarms']; ord_ids"),
        ("    return list(objs.values()), fa, fa_ord, area",
         "    PER_ALERT[man] = (fa_alerts, fa_alerts if ord_ids is None else [f for f in fa_alerts if f['image_id'] in ord_ids])\n    return list(objs.values()), fa, fa_ord, area"),
        ("fp_all = sum(f['score'] >= t for f in fa); fp_o = sum(f['score'] >= t for f in fa_ord)", "fp_all = PLACES.count(fa, t); fp_o = PLACES.count(fa_ord, t)"),
        ("FP_per_km2_ci95=[round(v, 3) for v in poisson(fp_o, area)] if area else None)\n",
         "FP_per_km2_ci95=[round(v, 3) for v in poisson(fp_o, area)] if area else None)\n"
         "        pa, pao = PER_ALERT[man]; a_all = sum(f['score'] >= t for f in pa); a_o = sum(f['score'] >= t for f in pao); a_prec = tp/(tp+a_all) if tp+a_all else float('nan')\n"
         "        case['points'][p]['per_alert'] = dict(FP_all_scenes=a_all, FP_ordinary=a_o, FP_per_km2=round(a_o/area, 3) if area else None, precision=round(a_prec, 4), F1=round(2*a_prec*rec/(a_prec+rec), 4) if a_prec+rec else 0.)\n"),
        ("fprs = [sum(f['score'] >= t for f in fa)/area for t in sw]", "fprs = [PLACES.count(fa, t)/area for t in sw]"),
        ("fps = [sum(f['score'] >= t for f in fa) for t in sw]", "fps = [PLACES.count(fa, t) for t in sw]"),
        ("        if o['optional']: continue   # 2026-12-03 (user): obstacles inside electrical substations are out of scope, found or not\n",
         "        if o['optional']: continue   # 2026-12-03 (user): obstacles inside electrical substations are out of scope, found or not\n"
         "        if o['cls'] == 'lightning rod tower': continue   # 2026-12-06 (user): lightning rods out of scope, as the r3ck eval_final.py\n"),
        ("matching='location (agreed reading), see docstring'", "matching='location (agreed reading), see docstring; false positives per place (places.py, user 2026-12-06), per-alert numbers under per_alert'"),
    ]
    for a, b in rep:
        assert src.count(a) == 1, f'patch target not found exactly once: {a[:70]!r}'
        src = src.replace(a, b)
    return src

def self_test(rows, data):
    """places formed here == detect.one_per_place's, on every scene of a scored set."""
    import detect
    names = [c['name'] for c in data['categories']]; ims = {i['id']: i for i in data['images']}; n = 0
    for r in rows:
        if r['image_id'] not in ims: continue
        mpp = metres_per_pixel(ims[r['image_id']]); P = [p for p in r['predictions'] if p[0] < len(names)]
        gid = groups(P, names, mpp); mine = sorted(tuple(P[k][1]) for k in set(gid.values()))
        kept, cnt = detect.one_per_place([(names[p[0]], p[1], p[2], p[2], None) for p in P], mpp)
        assert mine == sorted(tuple(x[1]) for x in kept), r['image_id']
        sizes = sorted(list(gid.values()).count(k) for k in set(gid.values())); assert sizes == sorted(cnt), r['image_id']; n += 1
    return n
