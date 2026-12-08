"""Leave-one-city-out height accuracy on the FAA check (2026-12-06, user: "Make the height numbers out-of-sample").

The FAA numbers in heights/README.md are in-sample: the estimator's variant and the best-estimate rule were picked on the
same 216-234 FAA obstacles they are scored on. This replays those choices inside a leave-one-city-out loop:
for each metro area (FAA objects linked within 60 km; areas with < 10 objects pooled as 'other'), using only the
OTHER areas it picks
  - the variant: one of the stored runs with all 234 objects (work/faa_v3 ... faa_v7, the variants tried 2026-11-29..12-01);
  - the reporting rule: a shadow reading is reported if it is clear (not truncated, date certain, not implausibly short,
    direction margin >= M) or, optionally, if it already says 'at least 30 m'; otherwise the class prior.
    M in {0.3, 0.4, 0.5, 0.6, 0.7, never}; yes-rule on/off; or 'always report the shadow' (heights-v1);
  - the class priors: median FAA height per class over the other areas (overall median for a class not seen there);
by the lowest median absolute % error, and scores the held-out area with them. Every object is scored once, while held
out. The same selection on all areas at once gives the in-sample figure, so the two are like for like.
Not replayed (fixed as in the code): the sd floor and band of the 30 m call, the shadow-map constants inside each run.
Runs from before the current disk (faa_v8_neighbours/*) are reported alongside, not selected among.
  python3 heights/loco_heights.py           (from training/; writes heights/work/loco/loco.json)"""
import json, math, statistics as st, collections
from pathlib import Path

W = Path(__file__).resolve().parent/'work'
VARIANTS = ['faa_v3', 'faa_v4', 'faa_v5_noext', 'faa_v6_tol25', 'faa_v7']
EXTRA = ['faa_v8_neighbours/control_no_new_tiles', 'faa_v8_neighbours/run']
MARGINS = [0.3, 0.4, 0.5, 0.6, 0.7, None]      # None = never clear
LINK_KM, MIN_AREA = 60., 10


def load(run):
    out = {}
    for x in json.load(open(W/run/'estimates.geojson'))['features']:
        p = x['properties']
        if not p.get('faa_oas'): continue
        fl = set(p.get('height_flags') or [])
        if p['height_method'] == 'shadow': hs = p['obstacle_height_m']
        else: hs = p.get('shadow_height_m')
        c = x['geometry']['coordinates']
        while isinstance(c[0], list): c = c[0]
        lon = p.get('base_lon') or c[0]; lat = p.get('base_lat') or c[1]
        out[p['faa_oas']] = dict(faa=p['faa_agl_m'], cls=p.get('cls'), hs=hs, fl=fl, call=p.get('at_least_30m'),
                                 margin=(p.get('shadow_quality') or {}).get('margin') or 0., lon=lon, lat=lat,
                                 reported=p['obstacle_height_m'])
    return out


def areas(objs):
    ids = sorted(objs); par = {i: i for i in ids}
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a in ids:
        for b in ids:
            if a < b:
                A, B = objs[a], objs[b]
                d = math.hypot((A['lon']-B['lon'])*111.32*math.cos(math.radians(A['lat'])), (A['lat']-B['lat'])*110.57)
                if d <= LINK_KM: par[root(a)] = root(b)
    G = collections.defaultdict(list)
    for i in ids: G[root(i)].append(i)
    name = {}
    for k, v in G.items():
        lon = st.mean(objs[i]['lon'] for i in v); lat = st.mean(objs[i]['lat'] for i in v)
        label = NAMES.get((round(lon), round(lat)), f'{lat:.1f},{lon:.1f}') if len(v) >= MIN_AREA else 'other'
        for i in v: name[i] = label
    return name

NAMES = {(-95, 30): 'Houston', (-98, 30): 'Austin', (-112, 33): 'Phoenix', (-97, 33): 'Dallas-Fort Worth',
         (-122, 38): 'SF Bay Area', (-98, 29): 'San Antonio'}


def clear(o, m):
    return (m is not None and o['hs'] is not None and 'truncated' not in o['fl'] and 'capture_date_uncertain' not in o['fl']
            and 'shadow_implausibly_short' not in o['fl'] and o['margin'] >= m)


def estimate(o, rule, prior):
    kind, m, yes = rule
    if o['hs'] is not None and (kind == 'always' or clear(o, m) or (yes and o['call'] == 'yes')): return o['hs'], 'shadow'
    return prior.get(o['cls'], prior[None]), 'prior'


def priors(objs, ids):
    by = collections.defaultdict(list)
    for i in ids: by[objs[i]['cls']].append(objs[i]['faa'])
    P = {k: st.median(v) for k, v in by.items()}; P[None] = st.median(objs[i]['faa'] for i in ids); return P


def err(o, h): return abs(h-o['faa'])/o['faa']*100


def table3(rows):
    """the long report's Table 3 measures (make_report_figures.stats), from rows with est and faa"""
    e = [r['est']-r['faa'] for r in rows]; ape = [abs(x)/r['faa']*100 for x, r in zip(e, rows)]
    return dict(n=len(rows), median_abs_error_m=round(st.median(abs(x) for x in e), 2), MAE_m=round(st.mean(abs(x) for x in e), 2),
                RMSE_m=round(math.sqrt(st.mean(x*x for x in e)), 2), MdAPE_pct=round(st.median(ape), 1), MAPE_pct=round(st.mean(ape), 1),
                bias_median_m=round(st.median(e), 2), within_10pct=round(sum(a <= 10 for a in ape)/len(ape), 3),
                within_20pct=round(sum(a <= 20 for a in ape)/len(ape), 3))


def _by_cls(objs, ids):
    by = collections.defaultdict(list)
    for i in ids: by[objs[i]['cls']].append(objs[i]['faa'])
    return by

RULES = [('always', None, False)] + [('clear', m, y) for m in MARGINS for y in (True, False)]


def select(runs, ids):
    """(variant, rule) with the lowest median abs % error on ids, priors from ids."""
    best = None
    for v in VARIANTS:
        P = priors(runs[v], ids)
        for r in RULES:
            e = st.median(err(runs[v][i], estimate(runs[v][i], r, P)[0]) for i in ids)
            if best is None or e < best[0]: best = (e, v, r)
    return best


def summary(rows):
    e = [r['err'] for r in rows]; sh = [r for r in rows if r['how'] == 'shadow']
    yes = [r for r in rows if r['call'] == 'yes']
    return dict(n=len(rows), median_abs_pct=round(st.median(e), 1),
                median_abs_m=round(st.median(r['abs_m'] for r in rows), 2) if all('abs_m' in r for r in rows) else None, within_20pct=round(sum(x <= 20 for x in e)/len(e), 3),
                shadow_reported=len(sh), shadow_median_abs_pct=round(st.median(r['err'] for r in sh), 1) if sh else None,
                prior_median_abs_pct=round(st.median(r['err'] for r in rows if r['how'] == 'prior'), 1) if len(sh) < len(rows) else None,
                yes_calls=len(yes), yes_precision=round(sum(r['faa'] >= 30 for r in yes)/len(yes), 3) if yes else None)


def main():
    runs = {v: load(v) for v in VARIANTS+EXTRA}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    A = areas({i: runs['faa_v7'][i] for i in ids})
    folds = sorted(set(A.values())); out = dict(objects=len(ids), areas={f: sum(A[i] == f for i in ids) for f in folds})
    held = []; picks = {}
    for f in folds:
        tr = [i for i in ids if A[i] != f]; te = [i for i in ids if A[i] == f]
        e, v, r = select(runs, tr); P = priors(runs[v], tr); picks[f] = dict(variant=v, rule=list(r), train_median=round(e, 1))
        for i in te:
            h, how = estimate(runs[v][i], r, P); o = runs[v][i]
            held.append(dict(id=i, area=f, err=err(o, h), abs_m=abs(h-o['faa']), est=h, how=how, faa=o['faa'], call=o['call']))
    e, v, r = select(runs, ids); P = priors(runs[v], ids)
    ins = []
    for i in ids:
        h, how = estimate(runs[v][i], r, P); o = runs[v][i]; ins.append(dict(id=i, area=A[i], err=err(o, h), abs_m=abs(h-o['faa']), how=how, faa=o['faa'], call=o['call']))
    # the report's height table uses the 216 objects of work/faa_v2 (make_report_figures.py): the same subset here
    base = {r['oas'] for r in json.load(open(W/'faa_v2'/'faa_validation.json'))['rows']}
    out['report_subset_216'] = dict(out_of_sample=summary([x for x in held if x['id'] in base]), in_sample=summary([x for x in ins if x['id'] in base]),
                                    out_of_sample_table3=table3([x for x in held if x['id'] in base]))
    out['held_out_estimates'] = [dict(oas=x['id'], area=x['area'], est=round(x['est'], 2), faa=x['faa'], how=x['how']) for x in held]
    out['out_of_sample'] = summary(held); out['out_of_sample_by_area'] = {f: summary([x for x in held if x['area'] == f]) for f in folds}
    out['picks'] = picks
    out['in_sample'] = dict(summary(ins), variant=v, rule=list(r))
    # decomposition: the shipped variant and rule (faa_v7, margin 0.5 + yes-rule) with (a) the code's priors (as reported),
    # (b) priors from the other areas only, (c) priors from all areas: which choice does not carry over to a new city
    CODE = {'communication tower': 45., 'light mast': 24., 'power transmission tower': 35., 'lightning rod tower': 30.,
            'stack or steeple': 30., 'storage tank': 30., None: 30.}
    def shipped(prior_fn):
        rows = []
        for f in folds:
            tr = [i for i in ids if A[i] != f]; P = prior_fn(tr)
            for i in ids:
                if A[i] == f:
                    o = runs['faa_v7'][i]; h, how = estimate(o, ('clear', 0.5, True), P)
                    rows.append(dict(err=err(o, h), how=how, faa=o['faa'], call=o['call'], area=f))
        return rows
    held_p = shipped(lambda tr: priors(runs['faa_v7'], tr))
    out['shipped_rule'] = dict(code_priors=summary(shipped(lambda tr: CODE)), priors_from_other_areas=summary(held_p),
                               priors_from_all_areas=summary(shipped(lambda tr: priors(runs['faa_v7'], ids))),
                               priors_from_other_areas_by_area={f: summary([x for x in held_p if x['area'] == f]) for f in folds})
    out['faa_height_by_area_and_class'] = {f: {c: dict(n=len(v), median=round(st.median(v), 1)) for c, v in sorted(
        _by_cls(runs['faa_v7'], [i for i in ids if A[i] == f]).items())} for f in folds}
    out['as_reported'] = {}
    for run in VARIANTS+EXTRA:
        rows = [dict(err=err(runs[run][i], runs[run][i]['reported']), how='shadow' if runs[run][i]['hs'] is not None and runs[run][i]['reported'] == runs[run][i]['hs'] else 'prior',
                     faa=runs[run][i]['faa'], call=runs[run][i]['call']) for i in ids]
        out['as_reported'][run] = summary(rows)
    (W/'loco').mkdir(exist_ok=True); json.dump(out, open(W/'loco'/'loco.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('objects', 'areas', 'in_sample', 'out_of_sample', 'picks')}, indent=1))
    for k in ('code_priors', 'priors_from_other_areas', 'priors_from_all_areas'): print('shipped rule,', f'{k:24s}', out['shipped_rule'][k])
    for f, s in out['out_of_sample_by_area'].items(): print(f'{f:20s}', s)
    for run, s in out['as_reported'].items(): print(f'{run:42s}', s)


if __name__ == '__main__':
    main()
