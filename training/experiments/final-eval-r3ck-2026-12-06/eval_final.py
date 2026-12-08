"""ADOPTED system r3ck (2026-12-06): a copy of experiments/final-eval-2026-12-02/eval_final.py (which scored system-winter
and stays as it was), changed only in which system and which saved predictions it reads:
  system       experiments/round3-checker-2026-12-05/system-r3ck.json (e13 + checkers run7r3/run8r3 routed; mix and cut-offs
               from validation; adopted by the user 2026-12-06 before any test was scored with it)
  validation   e13routedr3-detector-mix-val.json (cross-validated mix, as system-winter's e13routedw file)
  light-mast tests   test-r3ck-predictions.json written by score_lm_test.py r3ck
  Katy, Humble       rebuilt here from the r3ck routed probabilities (round3-checker-2026-12-05/{katy,humble}-probabilities-r3ck.json);
                     the rebuilt predictions are saved next to this file for the false-alarm review
Matching, intervals and everything else are unchanged.
2026-12-06 (user, after the CVAT false-positive review): false positives are counted PER PLACE as the delivered system
outputs them (detect.py one_per_place: one alert per place), each place credited with what any of its alerts found;
see places.py. Per-alert numbers stay in each operating point's 'per_alert'.
2026-12-06 (user review, CVAT task 88): substation detections judged not a substation (1 of the 26 unlabelled
ones: a chemical plant in validation) no longer make an obstacle zone; see stations.py.
2026-12-06 (user, after seeing rod examples: "we need to remove rod cos most of the time it's covered within an electrical
substation"): LIGHTNING RODS ARE OUT OF SCOPE (OUT_OF_SCOPE), found or not, on every set. 81% of the training rods (508 of 630)
sit inside a substation, which is already one obstacle zone; the rest are mostly under 30 m (clear shadow readings: median
24 m) and their listed heights are typed round numbers. Their labels stay, so an alert on a rod is still not a false
positive, and the system keeps the alerts its detector labels as rods (detect.py writes them as 'pole or mast
(unclassified)'): deleting them would lose 6 real validation finds of other classes. Decided after the tests were scored;
the with-rods results are kept in with-rods/ (OUT_OF_SCOPE = set() reproduces them). The original docstring follows.

Standard detection metrics for the FINAL system (system-winter, frozen 2026-12-01), for the academic report (2026-12-02).
Nothing is re-tuned: the system's own operating points (thresholds on the mixed score) are applied to saved predictions.

Matching (unchanged from the reported results; detection_metrics.match_locations with the agreed reading): an obstacle is a
true positive (TP) when an alert of the same group lies on it (location matching, not box IoU); alerts within 12 m of a
labelled obstacle are not false positives; obstacles inside electrical substations (labelled or detected) are out of scope (excluded, found or not); reviewed
real structures without a label and ignore regions are excluded. FN = labelled obstacles not matched; FP = alerts not matched.

Per dataset and operating point:
  recall = TP / (TP + FN), 95% cluster-bootstrap interval (obstacles within 300 m form a cluster, 10,000 resamples)
  FP per km2 on ordinary (randomly placed) ground, exact Poisson (Garwood) 95% interval
  precision = TP / (TP + FP) over all scenes of the set, Wilson 95% interval (prevalence-dependent: the scenes are
  obstacle-centred, so this precision is NOT the precision on unselected ground; see the Atlanta full review for that)
  F1 = harmonic mean of the two
Plus, on validation: the FROC curve (recall vs FP/km2 over a threshold sweep, cluster-bootstrap band) and per-class recall.

  PY experiments/final-eval-2026-12-02/eval_final.py      (from training/; writes metrics.json next to this file)"""
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, '.'); sys.path.insert(0, 'experiments/diagnosis')
from detection_utils import box_iou
from detection_metrics import metres_per_pixel
import object_scores as OS
sys.path.insert(0, 'experiments/final-eval-r3ck-2026-12-06'); import places as PLACES; PER_ALERT = {}
import stations as STATIONS   # 2026-12-06: substation detections judged not a substation lose their zone (stations.py)
OUT_OF_SCOPE = {'lightning rod tower'}   # 2026-12-06 (user): rods not scored, found or not; set() = the with-rods numbers (with-rods/)

OUT = Path(__file__).resolve().parent
W = 'experiments/winter-2026-11-30/'; F27 = 'experiments/final-2026-11-27/'; L29 = 'experiments/lightmast-2026-11-29/'; L30 = 'experiments/lightmast-2026-11-30/'
R3 = 'experiments/round3-checker-2026-12-05/'; SYS = json.load(open(R3+'system-r3ck.json')); THR = {k: float(v) for k, v in SYS['thresholds'].items()}
LINK, B = 300., 10000; rng = np.random.default_rng(20261202)
lg = lambda v: np.log(np.clip(v, 1e-4, 1-1e-4)/(1-np.clip(v, 1e-4, 1-1e-4)))

def final_predictions_regression(test, scenes):
    """Humble / Katy: final-system predictions rebuilt exactly as score_regression_w.py does for 'winter'."""
    dh = json.load(open(F27+scenes+'/validation.json')); order = [c['name'] for c in dh['categories']]
    R = json.load(open(F27+test+'-items/items.json')); qw = np.array(json.load(open(R3+test+'-probabilities-r3ck.json')))
    stn = {r['image_id']: [d for d in r['predictions'] if order[d[0]].startswith('electrical')] for r in json.load(open(F27+test+'-detector.json'))}
    z = SYS['mix']['coef'][0]*lg(np.array([r['score'] for r in R])) + SYS['mix']['coef'][1]*lg(qw) + SYS['mix']['intercept']; s = 1/(1+np.exp(-z))
    by = {}
    for r, v in zip(R, s):
        if r.get('source', 'alert') == 'alert': by.setdefault(r['image_id'], []).append((order.index(r['cls']), r['box'], float(v)))
    rows = []
    for i in set(by) | set(stn):
        kept = []
        for a in sorted(by.get(i, []), key=lambda a: -a[2]):
            if all(box_iou(a[1], k[1]) < .5 for k in kept): kept.append(a)
        rows.append({'image_id': i, 'predictions': kept + stn.get(i, [])})
    return rows

CASES = [  # name, manifest, predictions (list or loader), verdict dir, ordinary-ground ids, restrict-to ids, role
    ('Validation (5 cities)', 'experiments/data-v10/validation-stadium-rule.json', R3+'e13routedr3-detector-mix-val.json', 'experiments/missing-boxes/fa-review/', None, 'experiments/diagnosis/val856_ids.json', 'validation'),
    ('Fresh light-mast test', '../lightmasts/round2/scenes/test/validation.json', L30+'test-r3ck-predictions.json', L30+'test-review/', '../lightmasts/round2/scenes/test/ordinary_ids.json', None, 'test (scored once)'),
    ('Light-mast test 1', '../lightmasts/scenes/test/validation.json', L29+'test-r3ck-predictions.json', L29+'test-review/', '../lightmasts/scenes/test/ordinary_ids.json', None, 'test (reused)'),
    ('Katy', F27+'katy-test/validation.json', ('katy', 'katy-test'), F27+'katy-review/', F27+'katy-test/ordinary_ids.json', None, 'test (reused)'),
    ('Humble', F27+'humble-test-reviewed/validation.json', ('humble', 'humble-test-reviewed'), F27+'review/', F27+'humble-test/ordinary_ids.json', None, 'test (reused)'),
]

def km2(im): g = metres_per_pixel(im); return im['width']*im['height']*g*g/1e6

def evaluate(man, preds, vdir, ordn, ids):
    d = json.load(open(man)); ims = {i['id']: i for i in d['images']}; amap = {a['id']: a for a in d['annotations']}
    rows = json.load(open(preds)) if isinstance(preds, str) else final_predictions_regression(*preds)
    if not isinstance(preds, str): json.dump(rows, open(OUT/f'{preds[0]}-r3ck-predictions.json', 'w'))
    if ids: keep = set(json.load(open(ids))); rows = [r for r in rows if r['image_id'] in keep]
    OS.REVIEWED = vdir+'real_regions.json'; OS.SAME = vdir+'same_parts.json'
    cr = STATIONS.drop_rejected(OS.cap_boxes(rows, d, 60), d); m, _ = OS.run(d, cr, True, True, True)   # substation_zones: obstacles inside labelled substations are not required
    objs = {}
    for o in m['objects']:
        cov = o['optional'] == 'covered by a substation the model finds'
        if o['optional']: continue   # 2026-12-03 (user): obstacles inside electrical substations are out of scope, found or not
        if o['cls'] in OUT_OF_SCOPE: continue   # 2026-12-06 (user): lightning rods out of scope (labels kept: alerts on them are not false positives)
        im = ims[o['image_id']]; w, s, e, n = im['bounds_lonlat']; b = o['box']
        lon = w + (b[0]+b[2])/2/im['width']*(e-w); lat = n - (b[1]+b[3])/2/im['height']*(n-s)
        key = amap.get(o['id'], {}).get('database_id') or ('ann', o['id'])
        sc = 1.0 if cov else (o['score'] or 0.)
        if key in objs: objs[key]['score'] = max(objs[key]['score'], sc); objs[key]['covered'] = objs[key]['covered'] and cov
        else: objs[key] = dict(score=sc, lon=lon, lat=lat, cls=o['cls'], covered=cov)
    fa = PLACES.per_place(cr, d, m['false_alarms']); fa_alerts = m['false_alarms']; ord_ids = set(json.load(open(ordn))) if ordn else None
    scene_ids = {r['image_id'] for r in rows if r['image_id'] in ims}
    if ord_ids is None:   # validation: FP rate over all validation scenes, as the operating points were set
        fa_ord = fa; area = m['km2']
    else:
        fa_ord = [f for f in fa if f['image_id'] in ord_ids]; area = sum(km2(ims[i]) for i in scene_ids & ord_ids)
    PER_ALERT[man] = (fa_alerts, fa_alerts if ord_ids is None else [f for f in fa_alerts if f['image_id'] in ord_ids])
    return list(objs.values()), fa, fa_ord, area

def clusters(objs):
    x = np.array([o['lon']*111320*math.cos(math.radians(o['lat'])) for o in objs]); y = np.array([o['lat']*110574 for o in objs])
    parent = list(range(len(objs)))
    def root(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(len(objs)):
        for j in np.where(np.hypot(x-x[i], y-y[i]) <= LINK)[0]: parent[root(i)] = root(int(j))
    return np.array([root(i) for i in range(len(objs))])

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    p = k/n; c = (p + z*z/(2*n))/(1+z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n); return (c-h, c+h)

def poisson(k, a):
    lo = chi2.ppf(0.025, 2*k)/2 if k > 0 else 0.; hi = chi2.ppf(0.975, 2*k+2)/2; return (lo/a, hi/a)

def recall_ci(objs, thr_list, lab):
    """Cluster bootstrap for several thresholds at once (same resamples)."""
    uc = np.unique(lab); idx = {c: i for i, c in enumerate(uc)}; ci_ = np.array([idx[c] for c in lab]); sc = np.array([o['score'] for o in objs])
    n_c = np.bincount(ci_, minlength=len(uc)).astype(float); pick = rng.integers(0, len(uc), size=(B, len(uc)))
    out = []
    for t in thr_list:
        k_c = np.bincount(ci_, weights=(sc >= t).astype(float), minlength=len(uc)); share = k_c[pick].sum(1)/n_c[pick].sum(1)
        out.append(tuple(float(v) for v in np.percentile(share, [2.5, 97.5])))
    return out

res = dict(system='system-r3ck (adopted and frozen 2026-12-06)', thresholds=THR, matching='location (agreed reading), see docstring; false positives per place (places.py, user 2026-12-06), per-alert numbers under per_alert', cases=[])
for name, man, preds, vdir, ordn, ids, role in CASES:
    objs, fa, fa_ord, area = evaluate(man, preds, vdir, ordn, ids); lab = clusters(objs)
    pts = ('2', '5'); cis = recall_ci(objs, [THR[p] for p in pts], lab); case = dict(name=name, role=role, obstacles=len(objs), clusters=int(len(set(lab))), ordinary_km2=round(area, 2), points={})
    for p, rc in zip(pts, cis):
        t = THR[p]; tp = sum(o['score'] >= t for o in objs); fn = len(objs)-tp; fp_all = PLACES.count(fa, t); fp_o = PLACES.count(fa_ord, t)
        rec = tp/len(objs); prec = tp/(tp+fp_all) if tp+fp_all else float('nan'); f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.
        case['points'][p] = dict(threshold=t, TP=tp, FN=fn, recall=round(rec, 4), recall_ci95=[round(rc[0], 4), round(rc[1], 4)],
                                 FP_all_scenes=fp_all, precision=round(prec, 4), precision_ci95=[round(v, 4) for v in wilson(tp, tp+fp_all)], F1=round(f1, 4),
                                 FP_ordinary=fp_o, FP_per_km2=round(fp_o/area, 3) if area else None, FP_per_km2_ci95=[round(v, 3) for v in poisson(fp_o, area)] if area else None)
        pa, pao = PER_ALERT[man]; a_all = sum(f['score'] >= t for f in pa); a_o = sum(f['score'] >= t for f in pao); a_prec = tp/(tp+a_all) if tp+a_all else float('nan')
        case['points'][p]['per_alert'] = dict(FP_all_scenes=a_all, FP_ordinary=a_o, FP_per_km2=round(a_o/area, 3) if area else None, precision=round(a_prec, 4), F1=round(2*a_prec*rec/(a_prec+rec), 4) if a_prec+rec else 0.)
    if role == 'validation':
        # FROC: sweep thresholds; recall (cluster band) vs FP per km2 over the validation scenes
        sw = np.unique(np.quantile([f['score'] for f in fa], np.linspace(0, 1, 400)))
        sw = sorted(set(list(sw) + list(THR.values())))
        recs = [sum(o['score'] >= t for o in objs)/len(objs) for t in sw]; fprs = [PLACES.count(fa, t)/area for t in sw]
        band = recall_ci(objs, sw, lab)
        tps = [sum(o['score'] >= t for o in objs) for t in sw]; fps = [PLACES.count(fa, t) for t in sw]
        case['froc'] = [dict(threshold=round(float(t), 6), recall=round(r, 4), lo=round(b[0], 4), hi=round(b[1], 4), FP_per_km2=round(fr, 3),
                             precision=round(tp/(tp+fp), 4) if tp+fp else None) for t, r, fr, b, tp, fp in zip(sw, recs, fprs, band, tps, fps)]
        pc = {}
        for c in sorted({o['cls'] for o in objs}):
            sel = [o for o in objs if o['cls'] == c and not o['covered']]; lc = clusters(sel); r2 = recall_ci(sel, [THR['2']], lc)[0]; k = sum(o['score'] >= THR['2'] for o in sel)
            pc[c] = dict(TP=k, N=len(sel), recall=round(k/len(sel), 4), recall_ci95=[round(r2[0], 4), round(r2[1], 4)])
        case['per_class_at_2'] = pc; case['covered_by_detected_substation'] = sum(o['covered'] for o in objs)   # per-class: individually detected obstacles only
    res['cases'].append(case)
    p2 = case['points']['2']
    print(f"{name:24s} N={len(objs):4d} recall {p2['recall']:.3f} [{p2['recall_ci95'][0]:.3f}-{p2['recall_ci95'][1]:.3f}]  precision {p2['precision']:.3f}  F1 {p2['F1']:.3f}  FP/km2 {p2['FP_per_km2']} {p2['FP_per_km2_ci95']}  ({p2['FP_ordinary']} FP on {case['ordinary_km2']} km2)")
json.dump(res, open(OUT/'metrics.json', 'w'), indent=1); print('->', OUT/'metrics.json')
