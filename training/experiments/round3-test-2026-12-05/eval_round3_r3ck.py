"""(r3ck copy 2026-12-06: reads the r3ck eval_final copy, so THR are system-r3ck's; the test-review folder is shared with current
via a symlink.) Report metrics (Table 2 style) for the CURRENT system on the round-3 test (Tampa + south Atlanta), scored once.

Reuses eval_final.py's own functions unchanged (its definitions are executed, not its report loop): location matching
under the agreed reading, obstacles inside electrical substations out of scope, the 60 m box cap, recall with a 300 m
cluster bootstrap, FP/km2 on the 99 random ordinary-ground tiles with an exact Poisson interval, precision over all
scenes. Adds per-class and per-city recall at the default (2/km2) threshold. Writes metrics-round3.json beside this file.

  PY experiments/round3-test-2026-12-05/eval_round3.py [NAME]      (from training/; NAME defaults to current)"""
import json, sys
from pathlib import Path

src = Path('experiments/final-eval-r3ck-2026-12-06/eval_final.py').read_text()   # r3ck copy: system-r3ck cut-offs
exec(compile(src[:src.index('res = dict(')], 'eval_final.py', 'exec'))   # imports, SYS/THR, evaluate, clusters, wilson, poisson, recall_ci

name = sys.argv[1] if len(sys.argv) > 1 else 'r3ck'
HERE = Path('experiments/round3-test-2026-12-05'); D = HERE/name; S = '../round3/scenes/test-reviewed/'
objs, fa, fa_ord, area = evaluate(S+'validation.json', str(D/f'test-{name}-predictions.json'), str(D/'test-review')+'/', S+'ordinary_ids.json', None)
lab = clusters(objs)
case = dict(name='Round-3 test (Tampa + south Atlanta)', role='test (scored once)', system=name, obstacles=len(objs), clusters=int(len(set(lab))),
            ordinary_km2=round(area, 2), points={})
pts = ('2', '5'); cis = recall_ci(objs, [THR[p] for p in pts], lab)
for p, rc in zip(pts, cis):
    t = THR[p]; tp = sum(o['score'] >= t for o in objs); fn = len(objs)-tp; fp_all = PLACES.count(fa, t); fp_o = PLACES.count(fa_ord, t)   # per place (2026-12-06, places.py)
    rec = tp/len(objs); prec = tp/(tp+fp_all) if tp+fp_all else float('nan'); f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.
    case['points'][p] = dict(threshold=t, TP=tp, FN=fn, recall=round(rec, 4), recall_ci95=[round(rc[0], 4), round(rc[1], 4)],
                             FP_all_scenes=fp_all, precision=round(prec, 4), precision_ci95=[round(v, 4) for v in wilson(tp, tp+fp_all)], F1=round(f1, 4),
                             FP_ordinary=fp_o, FP_per_km2=round(fp_o/area, 3), FP_per_km2_ci95=[round(v, 3) for v in poisson(fp_o, area)])
t2 = THR['2']
def recall_by(key):
    out = {}
    for k in sorted({key(o) for o in objs}):
        sel = [o for o in objs if key(o) == k]; lc = clusters(sel); r = recall_ci(sel, [t2], lc)[0]; n = sum(o['score'] >= t2 for o in sel)
        out[k] = dict(TP=n, N=len(sel), recall=round(n/len(sel), 4), recall_ci95=[round(r[0], 4), round(r[1], 4)], clusters=int(len(set(lc))))
    return out
case['per_class_at_2'] = recall_by(lambda o: o['cls'])
case['per_city_at_2'] = recall_by(lambda o: 'Tampa' if o['lon'] > -83 else 'south Atlanta')
case['missed_at_2'] = [dict(cls=o['cls'], score=round(o['score'], 4), lon=round(o['lon'], 6), lat=round(o['lat'], 6)) for o in objs if o['score'] < t2]
json.dump(case, open(HERE/f'metrics-round3-{name}.json', 'w'), indent=1)
for p in pts:
    q = case['points'][p]
    print(f"@{p}/km2 (s >= {q['threshold']:.4f}): N={len(objs)} ({case['clusters']} clusters) TP {q['TP']} recall {q['recall']:.3f} {q['recall_ci95']} | "
          f"FP ordinary {q['FP_ordinary']} on {area:.2f} km2 = {q['FP_per_km2']} {q['FP_per_km2_ci95']} | precision {q['precision']:.3f} F1 {q['F1']:.3f}")
print('by class:', {k: f"{v['TP']}/{v['N']}" for k, v in case['per_class_at_2'].items()})
print('by city :', {k: f"{v['TP']}/{v['N']} {v['recall_ci95']}" for k, v in case['per_city_at_2'].items()})
