"""Report metrics for the round-4 new-city test (Memphis, Oklahoma City, Portland; key frozen 2026-12-07; PREREGISTRATION.md),
like experiments/round3-test-2026-12-05/eval_round3_r3ck.py: eval_final.py's own functions (location matching under the
agreed reading, substation zones out of scope, 60 m cap, lightning rods out of scope, false positives per place), recall per
obstacle (database id) with a 300 m cluster bootstrap, FP/km2 on the 300 random ordinary-ground windows with an exact
Poisson interval, precision over all scenes; per class and per city at the default (2/km2) cut-off.
False-positive verdicts: shared/test-review/ (the user's blind CVAT review; before it exists every unmatched alert counts).
  NAME   r3ck (primary), leafoff (system-winter.json), r4ck (only if adopted): each with its own mix and cut-offs
  season the secondary reading: per city, leafoff if the city's test windows were captured December-March
         (detect.py LEAF_OFF_MONTHS), r3ck otherwise; default cut-off only
  PY experiments/round4-test-2026-12-07/eval_round4.py NAME|season      (from training/; writes metrics-round4-NAME.json)"""
import json, sys
from collections import Counter
from pathlib import Path
src = Path('experiments/final-eval-r3ck-2026-12-06/eval_final.py').read_text()
exec(compile(src[:src.index('res = dict(')], 'eval_final.py', 'exec'))   # evaluate, clusters, recall_ci, wilson, poisson, PLACES, km2, THR
HERE = Path('experiments/round4-test-2026-12-07'); S = '../round4/scenes/test-reviewed/'; V = str(HERE/'shared/test-review')+'/'
SYSF = {'r3ck': 'experiments/round3-checker-2026-12-05/system-r3ck.json', 'leafoff': 'experiments/winter-2026-11-30/system-winter.json',
        'r4ck': 'experiments/r4ck-2026-12-07/system-r4ck.json'}
LEAF_OFF = {12, 1, 2, 3}
K = json.load(open(S+'validation.json')); ims = {i['id']: i for i in K['images']}; ordn = set(json.load(open(S+'ordinary_ids.json')))
draft = {i['id']: i for i in json.load(open('../round4/scenes/test/validation.json'))['images']}
def capture_month(iid):
    im = draft[iid]; p = Path('../round4/imagery')/im['window']/im['plan']/'plan.json'; return int(json.load(open(p))['capture_date'][5:7])
months = {}
for iid, im in ims.items(): months.setdefault(im['city'], Counter())[capture_month(iid)] += 1
city_of_lon = lambda lon: 'memphis' if lon > -93 else 'portland' if lon < -110 else 'oklahoma-city'
area_all = sum(km2(ims[i]) for i in ordn)

def run(name):
    T = {k: json.load(open(SYSF[name]))['thresholds'][k] for k in ('2', '5')}
    objs, fa, fa_ord, area = evaluate(S+'validation.json', str(HERE/name/f'test-{name}-predictions.json'), V, S+'ordinary_ids.json', None)
    for o in objs: o['city'] = city_of_lon(o['lon'])
    return T, objs, fa, fa_ord, area

def summarise(name, T, objs, fa, fa_ord, area, pts=('2', '5')):
    lab = clusters(objs); case = dict(system=name, obstacles=len(objs), clusters=int(len(set(lab))), ordinary_km2=round(area, 3), ordinary_km2_all_random=round(area_all, 3), points={})
    cis = recall_ci(objs, [T[p] for p in pts], lab)
    for p, rc in zip(pts, cis):
        t = T[p]; tp = sum(o['score'] >= t for o in objs); fp_all = PLACES.count(fa, t); fp_o = PLACES.count(fa_ord, t)
        rec = tp/len(objs); prec = tp/(tp+fp_all) if tp+fp_all else float('nan'); f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.
        case['points'][p] = dict(threshold=t, TP=tp, FN=len(objs)-tp, recall=round(rec, 4), recall_ci95=[round(rc[0], 4), round(rc[1], 4)], FP_all_scenes=fp_all,
                                 precision=round(prec, 4), precision_ci95=[round(v, 4) for v in wilson(tp, tp+fp_all)], F1=round(f1, 4),
                                 FP_ordinary=fp_o, FP_per_km2=round(fp_o/area, 3), FP_per_km2_ci95=[round(v, 3) for v in poisson(fp_o, area)])
    t2 = T['2']
    def by(key, sel_objs):
        out = {}
        for k in sorted({key(o) for o in sel_objs}):
            sel = [o for o in sel_objs if key(o) == k]; lc = clusters(sel); r = recall_ci(sel, [t2], lc)[0]; n = sum(o['score'] >= t2 for o in sel)
            out[k] = dict(TP=n, N=len(sel), recall=round(n/len(sel), 4), recall_ci95=[round(r[0], 4), round(r[1], 4)])
        return out
    case['per_class_at_2'] = by(lambda o: o['cls'], objs); case['per_city_at_2'] = by(lambda o: o['city'], objs)
    for c in case['per_city_at_2']:
        ids = {i for i in ordn if ims[i]['city'] == c}; a = sum(km2(ims[i]) for i in ids); f = PLACES.count([x for x in fa_ord if x['image_id'] in ids], t2)
        case['per_city_at_2'][c].update(FP_ordinary=f, ordinary_km2=round(a, 3), FP_per_km2=round(f/a, 3), FP_per_km2_ci95=[round(v, 3) for v in poisson(f, a)])
    case['missed_at_2'] = [dict(cls=o['cls'], city=o['city'], score=round(o['score'], 4), lon=round(o['lon'], 6), lat=round(o['lat'], 6)) for o in objs if o['score'] < t2]
    return case

name = sys.argv[1]
if name == 'season':
    leaf = {c for c, m in months.items() if sum(n for k, n in m.items() if k in LEAF_OFF) > sum(m.values())/2}
    R = {n: run(n) for n in ('r3ck', 'leafoff')}; use = lambda city: 'leafoff' if city in leaf else 'r3ck'
    # per city, the system the season rule picks; scores (and a place's 'lo', when it has a real alert) divided by that
    # system's own default cut-off, so 1.0 is each system's default point
    div = lambda v, t: v/t if v > 0 else v
    objs = [dict(o, score=o['score']/R[n][0]['2']) for n in R for o in R[n][1] if use(o['city']) == n]
    fa = [dict(f, score=f['score']/R[n][0]['2'], lo=div(f.get('lo', -1.), R[n][0]['2'])) for n in R for f in R[n][2] if use(ims[f['image_id']]['city']) == n]
    fa_ord = [f for f in fa if f['image_id'] in ordn]
    assert len(objs) == len(R['r3ck'][1]) and R['r3ck'][4] == R['leafoff'][4]
    case = summarise('season (leafoff for ' + ', '.join(sorted(leaf)) + ')', {'2': 1.0}, objs, fa, fa_ord, R['r3ck'][4], pts=('2',))
    case['leaf_off_cities'] = sorted(leaf)
else:
    case = summarise(name, *run(name))
case['capture_months_by_city'] = {c: dict(m) for c, m in months.items()}
case['false_positive_review'] = 'applied' if Path(V+'real_regions.json').exists() else 'not yet: every unmatched alert counts'
json.dump(case, open(HERE/f'metrics-round4-{name}.json', 'w'), indent=1)
for p, q in case['points'].items():
    print(f"{name} @{p}/km2 (s >= {q['threshold']:.4f}): N={case['obstacles']} ({case['clusters']} clusters) TP {q['TP']} recall {q['recall']:.3f} {q['recall_ci95']} | "
          f"FP ordinary {q['FP_ordinary']} on {case['ordinary_km2']:.2f} km2 = {q['FP_per_km2']} {q['FP_per_km2_ci95']} | precision {q['precision']:.3f} F1 {q['F1']:.3f}")
print('by class:', {k: f"{v['TP']}/{v['N']}" for k, v in case['per_class_at_2'].items()})
print('by city :', {k: f"{v['TP']}/{v['N']} {v['recall_ci95']} FP {v['FP_per_km2']}/km2" for k, v in case['per_city_at_2'].items()})
print('capture months:', case['capture_months_by_city'], '|', case['false_positive_review'])
