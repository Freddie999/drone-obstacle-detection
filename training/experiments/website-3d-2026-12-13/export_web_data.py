"""Data for the interactive 3D results explorer (web/explorer/, also served on the portfolio). Exports only coordinates,
classes, scores, heights and review verdicts: no imagery (licence: the explorer shows OpenStreetMap-based maps only).

  test3.json   the second new-city test (Memphis, Oklahoma City, Portland; round 4, key frozen 2026-12-07, scored once with
               r3ck): every scored obstacle (FAA DOF records + boxes added in blind review) with its system score, FAA
               height and the shipped estimator's height; every false-positive PLACE after the blind review (score
               and 'lo' as places.py, so the page counts false positives at any cut-off exactly as eval_final does); the
               places reviewed as real structures missing from the key; the random-ground windows and their area.
  atlanta.json the 298 places r3ck flagged at the default cut-off on 91 km2 of south-east Atlanta, with the review verdicts
               and the estimator's heights, plus the quadrant outline.
The page recomputes recall, false positives per km2 and precision at the slider's cut-off; check() asserts that this
recomputation equals metrics-round4-r3ck.json at both cut-offs.
  PY experiments/website-3d-2026-12-13/export_web_data.py OUT_DIR      (from training/)"""
import json, math, sys
from pathlib import Path
src = Path('experiments/final-eval-r3ck-2026-12-06/eval_final.py').read_text()
exec(compile(src[:src.index('res = dict(')], 'eval_final.py', 'exec'))   # evaluate, PLACES, km2, THR, metres_per_pixel
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
R4 = Path('experiments/round4-test-2026-12-07'); S = '../round4/scenes/test-reviewed/'; V = str(R4/'shared/test-review')+'/'
city_of_lon = lambda lon: 'Memphis' if lon > -93 else 'Portland' if lon < -110 else 'Oklahoma City'
r6 = lambda v: round(float(v), 6)

K = json.load(open(S+'validation.json')); ims = {i['id']: i for i in K['images']}; ordn = set(json.load(open(S+'ordinary_ids.json')))
def lonlat(iid, b):
    w, s, e, n = ims[iid]['bounds_lonlat']; W, H = ims[iid]['width'], ims[iid]['height']
    return w + (b[0]+b[2])/2/W*(e-w), n - (b[1]+b[3])/2/H*(n-s)
objs, fa, fa_ord, area = evaluate(S+'validation.json', str(R4/'r3ck/test-r3ck-predictions.json'), V, S+'ordinary_ids.json', None)

# FAA height and the estimator's height per obstacle: the annotation whose centre is where evaluate() put the object
ann = []
for a in K['annotations']:
    x, y, w, h = a['bbox']; lon, lat = lonlat(a['image_id'], [x, y, x+w, y+h]); ann.append((lon, lat, a))
est = {f['properties']['faa_oas']: f['properties'] for f in json.load(open(R4/'heights/estimates.geojson'))['features']}
obstacles = []
for o in objs:
    d, a = min(((math.hypot((lon-o['lon'])*111320*math.cos(math.radians(o['lat'])), (lat-o['lat'])*110574), a) for lon, lat, a in ann), key=lambda z: z[0])
    assert d < 1.0, f'no annotation under an object ({d:.2f} m)'
    e = est.get(a.get('database_id')) or {}
    obstacles.append(dict(lon=r6(o['lon']), lat=r6(o['lat']), cls=o['cls'], score=round(float(o['score']), 4), city=city_of_lon(o['lon']),
                          h_faa=a.get('height_m'), source='FAA record' if str(a.get('database_id', '')).startswith('faa:') else 'added in review',
                          h_est=e.get('obstacle_height_m'), h_method=e.get('height_method')))
fps = []
for f in fa:
    lon, lat = lonlat(f['image_id'], f['box'])
    fps.append(dict(lon=r6(lon), lat=r6(lat), label=f['label'], score=round(float(f['score']), 4), lo=round(float(f.get('lo', -1.)), 4),
                    random_ground=f['image_id'] in ordn, city=city_of_lon(lon)))
real = []
for v in json.load(open(V+'verdicts.json')):
    if v['verdict'] != 'real': continue
    lon, lat = lonlat(v['image_id'], v['box']); real.append(dict(lon=r6(lon), lat=r6(lat), label=v['label'], city=city_of_lon(lon)))
windows = [[r6(x) for x in ims[i]['bounds_lonlat']] for i in sorted(ordn) if i in ims]
T = {'default': THR['2'], 'looser': THR['5']}
# the blind review covered places at or above the looser cut-off; the page's slider stops there, so lower places never count
fps = [f for f in fps if f['score'] >= T['looser']]
test3 = dict(meta=dict(name='Second new-city test (Memphis, Oklahoma City, Portland)', system='r3ck', cutoffs=T, slider_min=T['looser'], random_km2=round(area, 4),
                       obstacles=len(obstacles), note='FAA DOF obstacles at least 30 m tall plus obstacles added in blind review; scored once; '
                       'false positives counted per place after a blind review; heights from FAA (truth) and from the shadow estimator'),
             obstacles=obstacles, false_positives=fps, real_not_in_key=real, random_windows=windows)

def check():
    M = json.load(open(R4/'metrics-round4-r3ck.json'))
    for p, name in (('2', 'default'), ('5', 'looser')):
        t = T[name]; q = M['points'][p]; tp = sum(o['score'] >= t for o in obstacles)
        fp_all = sum(f['score'] >= t > f['lo'] for f in fps); fp_o = sum(f['score'] >= t > f['lo'] for f in fps if f['random_ground'])
        assert tp == q['TP'] and fp_all == q['FP_all_scenes'] and fp_o == q['FP_ordinary'], (name, tp, fp_all, fp_o, q)
        assert abs(t - q['threshold']) < 1e-9 and len(obstacles) == M['obstacles']
        print(f"{name} {t:.4f}: recall {tp}/{len(obstacles)} = {tp/len(obstacles):.3f} | FP random {fp_o} / {area:.2f} km2 = {fp_o/area:.2f} | precision {tp/(tp+fp_all):.3f}  (matches metrics-round4-r3ck.json)")
check()
(OUT/'test3.json').write_text(json.dumps(test3, separators=(',', ':')))

# Atlanta
A = Path('../atlanta-r3ck'); VA = json.load(open(A/'review-rate2/verdicts.json'))
H = {(round(f['properties']['centre_lon'], 6), round(f['properties']['centre_lat'], 6)): f['properties'] for f in json.load(open(A/'atlanta-r3ck-heights-rate2.geojson'))['features']}
places = []
for p in VA['places']:
    h = H.get((round(p['lon'], 6), round(p['lat'], 6))) or {}
    places.append(dict(lon=r6(p['lon']), lat=r6(p['lat']), cls=p['cls'], score=round(float(p['score']), 4), verdict=p['verdict'],
                       h_est=h.get('obstacle_height_m'), h_method=h.get('height_method')))
matched = sum(p['h_est'] is not None for p in places)
import rasterio
from pyproj import Transformer
from shapely.geometry import box, mapping
from shapely.ops import unary_union, transform as stransform
boxes = []
for t in sorted(Path('../atlanta-test/se-quadrant/a84afa036ecea440').glob('Vert_*.tif')):
    with rasterio.open(t) as s: boxes.append(box(*s.bounds)); crs = s.crs
quad = unary_union(boxes).buffer(1).buffer(-1).simplify(20)
quad = stransform(Transformer.from_crs(crs, 4326, always_xy=True).transform, quad)
atl = dict(meta=dict(name='South-east Atlanta, 91 km2, every place r3ck flagged at the default cut-off', system='r3ck', area_km2=VA.get('area_km2'),
                     summary=VA.get('summary'), heights_matched=matched, note='verdicts from the user\'s review; heights from the shadow estimator '
                     '(winter imagery: most fall back to the typical height of the class)'),
           places=places, outline=json.loads(json.dumps(mapping(quad), default=float)))
(OUT/'atlanta.json').write_text(json.dumps(atl, separators=(',', ':')))
from collections import Counter
print('atlanta', len(places), dict(Counter(p['verdict'] for p in places)), '| heights matched', matched, '| methods', dict(Counter(p['h_method'] for p in places)))
print('test3', len(obstacles), 'obstacles |', len(fps), 'false-positive places |', len(real), 'real not in key |', len(windows), 'random windows')
print({p.name: p.stat().st_size for p in OUT.glob('*.json')})
