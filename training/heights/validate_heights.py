#!/usr/bin/env python
"""Validate estimate_heights.py against the FAA Digital Obstacle File (heights above ground).

Truth: FAA DOF obstacles with vertical accuracy A-C (+-3/10/20 ft), horizontal code 1-4 (+-20..250 ft), not buildings
(BLDG*, bridges, solar, fences, dams), not cranes (temporary), at least 10 m tall, inside imagery already on disk.

Seeds (what the height module is given in place of a detection box):
  label     a validation label box (training/experiments/data-v7/whole-7/validation.json) of a compatible class whose
            centre lies within the FAA horizontal tolerance + 10 m: realistic detection boxes (visible structure + lean)
  faa_point FAA codes 1-2 without a label: a square box of +-7 m (code 1) or +-16 m (code 2) around the FAA point
  (codes 3-4 without a label are skipped: the tower may be 30-75 m from the FAA point)

    python heights/validate_heights.py [--out heights/work/faa] [--workers N] [--review]
Writes seeds.geojson, estimates.geojson, faa_validation.json (metrics) under --out.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # outputs/drone-obstacle-proposal
sys.path.insert(0, str(HERE))
import estimate_heights as E                    # noqa: E402

MIN_AGL = 10.    # FAA obstacles lower than this (utility boxes, short poles) are not useful truth
HTOL = {1: 6.1, 2: 15.2, 3: 30.5, 4: 76.2}
EXCLUDE = ('BLDG', 'BRIDGE', 'SOLAR', 'FENCE', 'DAM', 'CRANE', 'NAVAID', 'SIGN')
TYPE2CLS = {'TOWER': 'communication tower', 'T-L TWR': 'power transmission tower', 'POLE': 'light mast',
            'UTILITY POLE': 'power transmission tower', 'STACK': 'stack or steeple', 'TANK': 'storage tank',
            'ELEVATOR': 'storage tank', 'SPIRE': 'stack or steeple', 'STEEPLE': 'stack or steeple', 'ANTENNA': 'communication tower'}
COMPAT = {'communication tower': {'communication tower', 'light mast', 'lightning rod tower', 'power transmission tower'},
          'light mast': {'light mast', 'communication tower', 'lightning rod tower'},
          'power transmission tower': {'power transmission tower', 'communication tower', 'light mast'},
          'stack or steeple': {'stack or steeple', 'communication tower', 'storage tank'},
          'storage tank': {'storage tank', 'stack or steeple'}}


def load_faa():
    rows = []
    for r in csv.DictReader(open(ROOT/'faa-dof/extracted/DOF.CSV', newline='', encoding='latin-1')):
        acc = r['ACCURACY'].strip(); typ = r['TYPE'].strip()
        if len(acc) < 2 or not acc[0].isdigit() or acc[-1] not in 'ABC' or int(acc[0]) > 4: continue
        if any(x in typ for x in EXCLUDE): continue
        if float(r['AGL'])*0.3048 < MIN_AGL: continue
        try: rows.append(dict(oas=r['OAS'].strip(), lon=float(r['LONDEC']), lat=float(r['LATDEC']), agl=float(r['AGL'])*0.3048,
                              type=typ, hcode=int(acc[0]), vcode=acc[-1], cls=TYPE2CLS.get(typ, 'communication tower')))
        except ValueError: pass
    return rows


def labels_lonlat():
    v = json.loads((HERE.parent/'experiments/data-v7/whole-7/validation.json').read_text())
    cats = {c['id']: c['name'] for c in v['categories']}; ims = {i['id']: i for i in v['images']}
    to_ll = Transformer.from_crs(3857, 4326, always_xy=True).transform
    out = []
    for a in v['annotations']:
        im = ims[a['image_id']]; t = im['pixel_transform']; x, y, w, h = a['bbox']
        X = [t[2]+t[0]*c for c in (x, x+w)]; Y = [t[5]+t[4]*r for r in (y, y+h)]
        ll = [to_ll(xx, yy) for xx in X for yy in Y]
        out.append(dict(cls=cats[a['category_id']], lons=[p[0] for p in ll], lats=[p[1] for p in ll]))
    return out


def ring(lon0, lon1, lat0, lat1):
    return [[lon0, lat1], [lon1, lat1], [lon1, lat0], [lon0, lat0], [lon0, lat1]]


def make_seeds(tiles):
    faa = load_faa()
    # FAA points inside tiles on disk (vectorised per CRS)
    by = defaultdict(list)
    for t in tiles: by[t.crs].append(t.bounds)
    inside = np.zeros(len(faa), bool)
    lon = np.array([f['lon'] for f in faa]); lat = np.array([f['lat'] for f in faa])
    for crs, bs in by.items():
        B = np.array(bs); x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        sel = np.where(~inside)[0]
        for j in sel:
            if ((B[:, 0] <= x[j]) & (B[:, 2] >= x[j]) & (B[:, 1] <= y[j]) & (B[:, 3] >= y[j])).any(): inside[j] = True
    faa = [f for f, ok in zip(faa, inside) if ok]
    labs = labels_lonlat()
    lc = np.array([[np.mean(l['lons']), np.mean(l['lats'])] for l in labs])
    feats, skipped = [], Counter()
    for f in faa:
        k = 111320*math.cos(math.radians(f['lat']))
        dist = np.hypot((lc[:, 0]-f['lon'])*k, (lc[:, 1]-f['lat'])*110574)
        tol = HTOL[f['hcode']]+10
        cand = [i for i in np.argsort(dist)[:5] if dist[i] <= tol and labs[i]['cls'] in COMPAT.get(f['cls'], {f['cls']})]
        props = dict(faa_oas=f['oas'], faa_agl_m=round(f['agl'], 2), faa_type=f['type'], faa_acc=f"{f['hcode']}{f['vcode']}", score=1.0)
        if cand:
            l = labs[cand[0]]
            feats.append(dict(type='Feature', geometry=dict(type='Polygon', coordinates=[ring(min(l['lons']), max(l['lons']), min(l['lats']), max(l['lats']))]),
                              properties=dict(props, cls=l['cls'], seed='label', seed_dist_m=round(float(dist[cand[0]]), 1))))
        elif f['hcode'] <= 2:
            r = 7. if f['hcode'] == 1 else 16.
            dl, dp = r/k, r/110574
            feats.append(dict(type='Feature', geometry=dict(type='Polygon', coordinates=[ring(f['lon']-dl, f['lon']+dl, f['lat']-dp, f['lat']+dp)]),
                              properties=dict(props, cls=f['cls'], seed='faa_point', centre_lon=f['lon'], centre_lat=f['lat'])))
        else:
            skipped['code3-4 without label'] += 1
    # context: the other labelled obstacles within 3 km of a seed. In real use the other detections around an object
    # supply the neighbourhood shadow-direction consensus; labels play that role here (they are not scored).
    used = {(round(min(f['geometry']['coordinates'][0], key=lambda c: c[0])[0], 7)) for f in feats}
    sl = np.array([[np.mean([c[0] for c in f['geometry']['coordinates'][0][:4]]), np.mean([c[1] for c in f['geometry']['coordinates'][0][:4]])] for f in feats])
    for l in labs:
        if l['cls'] == 'electrical substation' or round(min(l['lons']), 7) in used: continue
        cx, cy = np.mean(l['lons']), np.mean(l['lats']); k = 111320*math.cos(math.radians(cy))
        if np.min(np.hypot((sl[:, 0]-cx)*k, (sl[:, 1]-cy)*110574)) > 3000: continue
        feats.append(dict(type='Feature', geometry=dict(type='Polygon', coordinates=[ring(min(l['lons']), max(l['lons']), min(l['lats']), max(l['lats']))]),
                          properties=dict(cls=l['cls'], score=0.5, seed='context')))
    return feats, skipped


def metrics(rows):
    if not rows: return dict(n=0)
    e = np.array([r['est']-r['faa'] for r in rows]); t = np.array([r['faa'] for r in rows]); rel = e/t
    out = dict(n=len(rows), median_abs_err_m=round(float(np.median(np.abs(e))), 2), mean_abs_err_m=round(float(np.mean(np.abs(e))), 2),
               median_abs_pct=round(float(np.median(np.abs(rel))*100), 1), within_10pct=round(float(np.mean(np.abs(rel) <= .1)), 3),
               within_20pct=round(float(np.mean(np.abs(rel) <= .2)), 3), bias_median_m=round(float(np.median(e)), 2),
               bias_median_pct=round(float(np.median(rel)*100), 1))
    return out


def confusion(rows):
    c = Counter()
    for r in rows: c[(r['call'], 'FAA>=30' if r['faa'] >= 30 else 'FAA<30')] += 1
    return {f'{a} | {b}': n for (a, b), n in sorted(c.items())}


def evaluate(est_path):
    F = [f for f in json.loads(Path(est_path).read_text())['features'] if f['properties'].get('faa_oas')]
    rows = []
    for f in F:
        p = f['properties']
        rows.append(dict(oas=p['faa_oas'], faa=p['faa_agl_m'], est=p['obstacle_height_m'], sd=p['obstacle_height_sd_m'], method=p['height_method'],
                         call=p['at_least_30m'], flags=p['height_flags'], cls=p['cls'], seed=p['seed'], acc=p['faa_acc'], type=p['faa_type'],
                         canopy='shadow_on_canopy' in p['height_flags'], L=p.get('shadow_length_m'), el=p.get('sun_elevation_deg'),
                         date=p.get('capture_date'), margin=(p.get('shadow_quality') or {}).get('margin')))
    sh = [r for r in rows if r['method'] == 'shadow']
    rep = dict(n_faa=len(rows), best_estimate_all=metrics(rows),
               shadow_read=len(sh), failure_rate=round(1-len(sh)/max(1, len(rows)), 3),
               shadow_all=metrics(sh), shadow_not_truncated=metrics([r for r in sh if 'truncated' not in r['flags']]),
               shadow_clear_direction=metrics([r for r in sh if 'truncated' not in r['flags'] and 'capture_date_uncertain' not in r['flags'] and (r['margin'] or 0) >= E.NO_MARGIN]),
               shadow_truncated_lower_bound_ok=round(float(np.mean([r['est'] <= 1.1*r['faa'] for r in sh if 'truncated' in r['flags']] or [np.nan])), 3),
               class_prior_all=metrics([r for r in rows if r['method'] != 'shadow']),
               by_seed={s: metrics([r for r in sh if r['seed'] == s]) for s in ('label', 'faa_point')},
               by_seed_clear_direction={s: metrics([r for r in sh if r['seed'] == s and 'truncated' not in r['flags'] and 'capture_date_uncertain' not in r['flags'] and (r['margin'] or 0) >= E.NO_MARGIN]) for s in ('label', 'faa_point')},
               by_class={c: metrics([r for r in sh if r['cls'] == c]) for c in sorted({r['cls'] for r in sh})},
               by_terrain={'open': metrics([r for r in sh if not r['canopy']]), 'trees (shadow_on_canopy)': metrics([r for r in sh if r['canopy']])},
               by_faa_type={c: metrics([r for r in sh if r['type'] == c]) for c in sorted({r['type'] for r in sh})},
               confusion_30m_all=confusion(rows), confusion_30m_shadow_only=confusion(sh),
               flags=dict(Counter(fl for r in rows for fl in r['flags'])))
    return rep, rows


def match_detections(est_path):
    """End-to-end check: match real detections (estimate_heights output) to FAA truth. A detection matches an FAA
    obstacle if its base lies within the FAA horizontal tolerance + 10 m and the classes are compatible; one-to-one,
    nearest first."""
    faa = load_faa(); F = json.loads(Path(est_path).read_text())['features']
    if not F: return dict(n=0), []
    lon = np.array([f['lon'] for f in faa]); lat = np.array([f['lat'] for f in faa])
    pairs = []
    for i, f in enumerate(F):
        p = f['properties']; bl, bt = p.get('base_lon'), p.get('base_lat')
        if bl is None: continue
        k = 111320*math.cos(math.radians(bt))
        near = np.where((np.abs(lon-bl)*k < 100) & (np.abs(lat-bt)*110574 < 100))[0]
        for j in near:
            d = math.hypot((lon[j]-bl)*k, (lat[j]-bt)*110574)
            if d <= HTOL[faa[j]['hcode']]+10 and p.get('cls') in COMPAT.get(faa[j]['cls'], {faa[j]['cls']}):
                pairs.append((d, i, j))
    used_i, used_j, rows = set(), set(), []
    for d, i, j in sorted(pairs):
        if i in used_i or j in used_j: continue
        used_i.add(i); used_j.add(j); p = F[i]['properties']; t = faa[j]
        rows.append(dict(oas=t['oas'], faa=round(t['agl'], 2), est=p['obstacle_height_m'], sd=p['obstacle_height_sd_m'], method=p['height_method'],
                         call=p['at_least_30m'], flags=p['height_flags'], cls=p.get('cls'), type=t['type'], acc=f"{t['hcode']}{t['vcode']}",
                         dist_m=round(d, 1), canopy='shadow_on_canopy' in p['height_flags'], seed='detection', merged=p.get('merged_detections', 1)))
    sh = [r for r in rows if r['method'] == 'shadow']
    return dict(matched_faa=len(rows), best_estimate_all=metrics(rows), shadow_read=len(sh), shadow=metrics(sh), class_prior=metrics([r for r in rows if r['method'] != 'shadow']),
                confusion_30m_all=confusion(rows)), rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=HERE/'work/faa'); ap.add_argument('--workers', type=int)
    ap.add_argument('--review', action='store_true'); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--match-detections', type=Path, help='instead: match an estimate_heights output of real detections to FAA')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if a.match_detections:
        rep, rows = match_detections(a.match_detections)
        (a.out/'faa_detections.json').write_text(json.dumps(dict(report=rep, rows=rows), indent=1))
        print(json.dumps(rep, indent=1)); return
    if not a.eval_only:
        tiles = E.index_tiles(ROOT)
        feats, skipped = make_seeds(tiles)
        print(f'{len(feats)} FAA seeds ({Counter(f["properties"]["seed"] for f in feats)}); skipped {dict(skipped)}')
        (a.out/'seeds.geojson').write_text(json.dumps(dict(type='FeatureCollection', features=feats)))
        E.run(a.out/'seeds.geojson', ROOT, a.out/'estimates.geojson', a.out/'run_summary.json', a.workers,
              a.out/'review' if a.review else None)
    rep, rows = evaluate(a.out/'estimates.geojson')
    (a.out/'faa_validation.json').write_text(json.dumps(dict(report=rep, rows=rows), indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
