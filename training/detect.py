"""Find drone obstacles in aerial GeoTIFFs (detector + full-resolution checker) and write them as GeoJSON.

  python detect.py INPUT OUTPUT.geojson [--rate 2|5] [--work DIR] [--keep-pictures] [--season all|leaf-off|auto] [--system SYSTEM.json]

INPUT is a GeoTIFF or a folder of GeoTIFFs (any projection; about 3-6 cm per pixel, tiles of about 100-125 m,
as downloaded by nearmap/download_native.py). Run from training/ with the pinned uv environment (README.md; the
old geoai conda env is broken since 2026-12-03).

The settings file (detector, checker(s), mix, cut-offs). Default (--season all): the R3CK system
(experiments/round3-checker-2026-12-05/system-r3ck.json, adopted 2026-12-06) on all imagery: detector e13; checkers
retrained on the winter checkers' pictures plus e13's alerts on the 2,406 round-3 training scenes, run8r3 for light-mast
and lightning-rod alerts, run7r3 for every other class.
Option for leaf-off imagery (user decision 2026-12-06): --season leaf-off uses the WINTER system
(experiments/winter-2026-11-30/system-winter.json, 2026-12-01: e13 + checkers run7w / run8w). On leaf-off ground it raises
far fewer false positives (winter-suburb test 0.8 vs 3.9 per km2; Atlanta SE quadrant about 2.5x fewer mistakes) but finds
fewer real obstacles (new-city test, south Atlanta, January imagery: 72 vs 80 of 86): use it when false positives cost more
than misses. --season auto picks it from each tile's capture date (manifest.json next to the tiles, as the Nearmap
downloaders write it) for captures in December-March (LEAF_OFF_MONTHS), r3ck otherwise; one run must not mix the two.
--system SYSTEM.json overrides both. Earlier systems: experiments/lightmast-2026-11-29/system-routed.json (routed, v8 / v7)
and experiments/final-2026-11-27/frozen.json.

What it does, using exactly the settings in the system file:
  1. detector (Deformable DETR, centrefix-v1 epoch 13) on every whole tile        predict_scenes.py
  2. two full-resolution pictures (18 m and 54 m) around every alert >= 0.03      verifier_data.py
  3. checker(s) (ResNet-50) on those pictures, read in large chunks; with a routed system each checker scores
     all pictures once and each alert takes the probability of the checker for its class   checker_chunked.py
  4. final score = logistic mix of detector score and checker probability; overlapping duplicates
     removed (any class, IoU >= 0.5); boxes over 60 m (not substations) dropped; electrical-substation boxes
     keep the detector score and are reported at 0.2 or more (STATION_MIN), the rule the scoring used
  5b. one alert per place: alerts whose centre is within 12 m of a higher-scoring one are merged into it (the 12 m rule
     the scoring used; the detector often puts several boxes of different sizes on one object). alerts_merged says how many
     (2026-12-01; boxes must also overlap, so two poles 10 m apart stay two). Effect on the scored tests: Katy 169/200
     found either way, alerts 716 -> 277; fresh light-mast test 245 -> 244 of 267 objects, alerts 1,003 -> 299. The reported
     numbers were scored before this merge.
  5c. lightning rods are no longer an obstacle class (user, 2026-12-06): most stand inside substations, which are reported
     as one obstacle zone, and the rest are mostly under 30 m. The detector still has the class; its rod alerts are
     written as 'pole or mast (unclassified)' (OUTPUT_NAME; detector_class keeps the detector's label), not dropped:
     on validation 6 real obstacles of other classes (3 tanks, a communication tower, a power tower, a light mast) were
     found only through alerts the detector had labelled as rods.
  5. keep alerts at or above the cut-off for --rate (2 = the 2 false alarms/km2 setting, default; 5 = the looser
     5/km2 setting, finds more but raises more false alarms) and write them with their positions on the ground

Each feature is the alert's box as a lon/lat polygon, with class, final score, detector score, checker
probability, size in metres, the source tile and the centre point. Steps already done in --work are reused,
so an interrupted run can be restarted with the same command. Reuse is checked: --work/fingerprint.json records,
for each step, what its outputs were made from (the input tiles by path, size and modification time; the
detector and checker files; the picture floor; the code of the step's scripts). If any of that changed, the step
and every step after it are redone and their old outputs removed. A --work folder with outputs but no
fingerprint.json is refused, since nothing says what made them. Checker pictures take about 0.5 MB per alert
(about 1 GB per km2 of ordinary ground) and are deleted at the end unless --keep-pictures is given.

Measured performance, cut-off for --rate 2. An alert is a candidate for review, not a confirmed obstacle.
  r3ck (default, 2026-12-06; experiments/final-eval-r3ck-2026-12-06/metrics.json; substation obstacles and lightning
    rods out of scope; every false positive reviewed by eye and counted per place; 95% intervals resample clusters of
    obstacles within 300 m): validation 89.0% of 729 (86-92%), 0.52 false positives/km2; fresh light-mast test 93.2% of
    266 (89-97%), 0/km2; new-city test (Tampa + south Atlanta, labels reviewed blind) 91.5% of 129 (86-96%), 1.4/km2;
    light-mast test 1 88.9% (0.6/km2); Katy 86.7% (1.1/km2); Humble 80.7% (0.4/km2). --rate 5: validation 92.2%
    (1.9/km2). Same verdicts, winter system: 86.0 / 92.1 / 85.3 / 87.9 / 85.2 / 80.7%. Counting rods: with-rods/ there.
  winter (2026-12-01; all false alarms reviewed; 95% intervals resample clusters of obstacles within 300 m):
    validation 87.9% found (stadium-rule labels; routed 89.1%). Fresh light-mast test 2 (training cities, 500 m from
    training tiles, scored once): 91.8% of 267 obstacles (88-95%), light masts 91.1% (routed 67.8%), 4.0 false
    alarms/km2 on 1.25 km2 of random tiles (routed 1.6). Leaf-off winter suburbs (Birmingham, Richmond, 3.8 km2):
    0.8 false alarms/km2 (routed 4.5). Regression checks on used tests: light-mast test 1 87.9% (1.9/km2),
    Humble 82.6%, Katy 84.5% (new false alarms there not reviewed).
  routed (2026-11-29): fresh light-mast test (22 held-out sites) 88.9% of light masts found at 2.5 false
    alarms/km2 after review (frozen system on the same test: 71.7%, 2.5/km2); validation 89.8% (old labels).
    Rechecked on the used Humble / Katy tests: 84% / 86% found (frozen 71% / 51%), other classes unchanged,
    false alarms 1.0 / 4.9 per km2 before reviewing the new ones (frozen 0 / 2.3 after review).
  frozen (2026-11-27): about 87% of obstacles over 30 m found outside light masts and 47% of light masts on
    Humble and Katy; 0-2.3 false alarms per km2 on ordinary ground after review.
"""
import argparse, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
SYSTEMS = {'all': HERE/'experiments/round3-checker-2026-12-05/system-r3ck.json',         # default (adopted 2026-12-06)
           'leaf-off': HERE/'experiments/winter-2026-11-30/system-winter.json'}         # option for leaf-off imagery (2026-12-06)
LEAF_OFF_MONTHS = {12, 1, 2, 3}
CATEGORIES = HERE/'experiments/data-v7/whole-7/validation.json'
MAX_BOX_M = 60.
FLOOR = 0.03          # checker pictures for every detector alert at or above this score
STATION_MIN = 0.2     # substations: reported at this detector score (the agreed scoring rule, detection_metrics.AGREED);
                      # their scores never reach the obstacle cut-off (validation max 0.45). Fixed 2026-12-01: before, no
                      # substation was ever written. None reach 0.2 on summer ground, the winter test or the fresh test's tiles.
OUTPUT_NAME = {'lightning rod tower': 'pole or mast (unclassified)'}   # step 5c: rods are not an obstacle class (user, 2026-12-06)
SCENES_FORMAT = 1     # raise when scenes() changes what it writes
CHECKER_SCRIPT = 'experiments/final-2026-11-27/checker_chunked.py'
CODE = {'detector': ['predict_scenes.py', 'detection_utils.py', 'training_runtime.py'],
        'items': ['verifier_data.py', 'detection_metrics.py', 'detection_utils.py'],
        'checker': [CHECKER_SCRIPT, 'verifier_train.py']}


def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]
def file_id(p): st = p.stat(); return [str(p.resolve()), st.st_size, st.st_mtime_ns]
def folder_id(d): return [file_id(f) for f in sorted(Path(d).rglob('*')) if f.is_file()]
def code_id(names): return {n: hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}


def one_per_place(kept, mpp, near_m=12.):
    """Several boxes on one object (tight, with shadow, larger) overlap too little for the IoU rule. Keep the highest-scoring
    alert per place and drop alerts whose box overlaps a kept one with centres within near_m (the 12 m rule the scoring used,
    detection_metrics.AGREED); substations are kept apart (they contain other obstacles). Returns (kept, merged counts)."""
    out, n = [], []
    for x in sorted(kept, key=lambda x: -x[2]):
        if not x[0].startswith('electrical'):
            c = ((x[1][0]+x[1][2])/2, (x[1][1]+x[1][3])/2); hit = None
            for k, y in enumerate(out):
                if (not y[0].startswith('electrical') and math.dist(c, ((y[1][0]+y[1][2])/2, (y[1][1]+y[1][3])/2))*mpp <= near_m
                        and min(x[1][2], y[1][2]) > max(x[1][0], y[1][0]) and min(x[1][3], y[1][3]) > max(x[1][1], y[1][1])): hit = k; break   # and the boxes overlap: two poles 10 m apart stay two
            if hit is not None: n[hit] += 1; continue
        out.append(x); n.append(1)
    return out, n


def capture_months(tifs):
    """{tile: capture month} from manifest.json next to the tiles (Nearmap downloaders); tiles without one are left out."""
    out = {}
    for d in sorted({t.parent for t in tifs}):
        m = d/'manifest.json'
        if not m.exists(): continue
        man = json.loads(m.read_text())
        for t in tifs:
            if t.parent == d and isinstance(man.get(t.name), dict) and str(man[t.name].get('capture_date', ''))[5:7].isdigit():
                out[t] = int(man[t.name]['capture_date'][5:7])
    return out


def pick_system(tifs, season, system):
    """(system file, season used, capture months seen). --system wins; else --season; else the tiles' capture months."""
    months = capture_months(tifs)
    if system: return system, 'set by --system', sorted(set(months.values()))
    if season != 'auto': return SYSTEMS[season], season, sorted(set(months.values()))
    kinds = {'leaf-off' if m in LEAF_OFF_MONTHS else 'all' for m in months.values()}
    if len(kinds) > 1: sys.exit(f'tiles mix leaf-on and leaf-off captures (months {sorted(set(months.values()))}): split them by survey or pass --season')
    if not months:
        print('WARNING: --season auto found no capture date (no manifest.json next to the tiles): using the default system. '
              'Pass --season leaf-off for winter imagery.', flush=True); return SYSTEMS['all'], 'all (no capture date)', []
    if len(months) < len(tifs): print(f'WARNING: capture date known for {len(months)} of {len(tifs)} tiles', flush=True)
    k = kinds.pop(); return SYSTEMS[k], k, sorted(set(months.values()))


def checkers(F):
    """{class name or 'other classes': checker folder}; a single checker serves every class."""
    c = F['checker']
    return {'other classes': c} if isinstance(c, str) else dict(c)


def fingerprints(tifs, F):
    """One fingerprint per step; each includes the one before it, so a change upstream reaches every later step."""
    fp = {'scenes': digest(dict(format=SCENES_FORMAT, tiles=[file_id(t) for t in tifs], categories=file_id(CATEGORIES)))}
    fp['detector'] = digest(dict(prev=fp['scenes'], weights=folder_id(HERE/F['detector']), code=code_id(CODE['detector'])))
    fp['items'] = digest(dict(prev=fp['detector'], floor=FLOOR, code=code_id(CODE['items'])))
    C = checkers(F)
    fp['checker'] = digest(dict(prev=fp['items'], routing=C, weights={d: folder_id(HERE/d) for d in sorted(set(C.values()))}, code=code_id(CODE['checker'])))
    return fp


def check_work(work, fp, outputs):
    """Keep a step's outputs (finished or partial) only if they were made with the same fingerprint as now;
    otherwise remove them and those of every later step. The record is written before a step runs, so the
    partial results of an interrupted step are kept for resuming."""
    rec_path = work/'fingerprint.json'
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else None
    if rec is None and any(p.exists() for ps in outputs.values() for p in ps):
        sys.exit(f'{work} holds earlier outputs but no fingerprint.json, so it is unknown what they were made from. '
                 'Use a new --work folder, or delete this one.')
    rec = rec or {}; stale = False
    for step in fp:
        if not stale and rec.get(step) == fp[step]: continue
        if not stale and any(p.exists() for p in outputs[step]):
            print(f'  {step}: input, model, setting or code changed since the last run; redoing it and the steps after it')
        stale = True; rec.pop(step, None)
        for p in outputs[step]:
            if p.is_dir(): shutil.rmtree(p)
            elif p.exists(): p.unlink()
    return rec_path, rec


def run(cmd, log):
    print('  ' + ' '.join(str(c) for c in cmd[1:3]), '...', flush=True)
    with open(log, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONPATH': str(HERE)})
    if r.returncode: sys.exit(f'step failed, see {log}')


def scenes(tifs, out):
    """A scene list in the format the detector and checker tools read."""
    cats = json.loads(CATEGORIES.read_text())['categories']; images = []
    for n, t in enumerate(tifs):
        with rasterio.open(t) as src:
            if src.crs is None or src.count < 3: print(f'  skipped {t.name}: no projection or fewer than 3 bands'); continue
            w, s, e, nn = transform_bounds(src.crs, 'EPSG:4326', *src.bounds); W, H = src.width, src.height
        images.append(dict(id=n+1, file_name=str(t.resolve()), width=W, height=H, valid_region=[0, 0, W, H], bounds_lonlat=[w, s, e, nn], ignore_regions=[]))
    out.write_text(json.dumps(dict(info={'source': 'detect.py'}, categories=cats, images=images, annotations=[])))
    return images, cats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--rate', choices=['2', '5'], default='2'); p.add_argument('--work', type=Path)
    p.add_argument('--keep-pictures', action='store_true'); p.add_argument('--system', type=Path)
    p.add_argument('--season', choices=['all', 'leaf-off', 'auto'], default='all')
    a = p.parse_args()
    tifs = sorted(a.input.glob('*.tif')) if a.input.is_dir() else [a.input]
    if not tifs: sys.exit('no .tif files found')
    a.system, season, months = pick_system(tifs, a.season, a.system)
    print(f'season: {season} (capture months {months or "unknown"}) -> {a.system}', flush=True)
    F = json.loads(a.system.read_text()); py = sys.executable
    C = checkers(F); tags = {d: Path(d).name for d in sorted(set(C.values()))}   # checker folder -> sub-folder name
    work = (a.work or a.output.with_suffix('')).resolve(); work.mkdir(parents=True, exist_ok=True)
    print(f'{len(tifs)} tiles -> {work}', flush=True)
    sc = work/'scenes.json'; det = work/'detector.json'; items = work/'items'
    fp = fingerprints(tifs, F)
    outputs = {'scenes': [sc], 'detector': [det, work/'detector.log'], 'items': [items, work/'items.log'],
               'checker': [items/f'ck-{t}' for t in tags.values()] + [work/f'checker-{t}.log' for t in tags.values()]}
    probs = {d: items/f'ck-{t}'/'probabilities.json' for d, t in tags.items()}
    rec_path, rec = check_work(work, fp, outputs)
    def start(step): rec[step] = fp[step]; rec_path.write_text(json.dumps(rec, indent=1))
    start('scenes')
    if not sc.exists(): scenes(tifs, sc)
    data = json.loads(sc.read_text()); images = {i['id']: i for i in data['images']}; order = [c['name'] for c in data['categories']]
    start('detector')
    if not det.exists(): run([py, 'predict_scenes.py', HERE/F['detector'], sc, det], work/'detector.log')
    start('items')
    if (items/'items.json').exists() and not all(q.exists() for q in probs.values()) and not (items/'pixels.npy').exists():
        print('  checker must be rerun but its pictures were deleted after the last run; rebuilding them')
        shutil.rmtree(items)
    if not (items/'items.json').exists(): run([py, 'verifier_data.py', '--manifest', sc, '--predictions', det, '--output', items, '--floor', str(FLOOR)], work/'items.log')
    start('checker')
    for d, t in tags.items():   # each checker scores every picture in its own sub-folder (own resumable progress file)
        sub = items/f'ck-{t}'
        if probs[d].exists(): continue
        sub.mkdir(exist_ok=True)
        for f in ('items.json', 'pixels.npy'):
            if not (sub/f).exists(): (sub/f).symlink_to(items/f)
        run([py, CHECKER_SCRIPT, sub, HERE/d], work/f'checker-{t}.log')
    # 4. route, mix, duplicates, substations, size cap
    R = json.loads((items/'items.json').read_text()); P = {d: json.loads(q.read_text()) for d, q in probs.items()}
    Q = np.array([P[C.get(r['cls'], C['other classes'])][k] for k, r in enumerate(R)])
    lg = lambda v: np.log(np.clip(v, 1e-4, 1-1e-4)/(1-np.clip(v, 1e-4, 1-1e-4)))
    c = F['mix']['coef']; z = c[0]*lg(np.array([r['score'] for r in R], float)) + c[1]*lg(Q) + F['mix']['intercept']; S = 1/(1+np.exp(-z))
    iou = lambda u, v: max(0., min(u[2], v[2])-max(u[0], v[0]))*max(0., min(u[3], v[3])-max(u[1], v[1])) / max(1e-9, (u[2]-u[0])*(u[3]-u[1])+(v[2]-v[0])*(v[3]-v[1])-max(0., min(u[2], v[2])-max(u[0], v[0]))*max(0., min(u[3], v[3])-max(u[1], v[1])))
    by = {}
    for r, s, q in zip(R, S, Q):
        if r.get('source', 'alert') == 'alert': by.setdefault(r['image_id'], []).append((r['cls'], r['box'], float(s), float(r['score']), float(q)))
    T = F['thresholds'][a.rate]; feats = []
    for d in json.loads(det.read_text()):
        im = images[d['image_id']]; b = im['bounds_lonlat']
        mpp = math.sqrt(abs(b[2]-b[0])*111320*math.cos(math.radians((b[1]+b[3])/2))*abs(b[3]-b[1])*110574/(im['width']*im['height']))
        kept = []   # as in the frozen scoring: duplicates removed across classes first, then boxes over 60 m dropped
        for x in sorted(by.get(d['image_id'], []), key=lambda x: -x[2]):
            if all(iou(x[1], k[1]) < .5 for k in kept): kept.append(x)
        kept = [x for x in kept if max(x[1][2]-x[1][0], x[1][3]-x[1][1])*mpp <= MAX_BOX_M]
        kept += [(order[k], box, float(s), float(s), None) for k, box, s in d['predictions'] if order[k].startswith('electrical')]
        kept = [x for x in kept if x[2] >= (STATION_MIN if x[0].startswith('electrical') else T)]
        if not kept: continue
        kept, merged = one_per_place(kept, mpp)
        with rasterio.open(im['file_name']) as src: tr = src.transform; to_ll = Transformer.from_crs(src.crs, 4326, always_xy=True).transform
        ll = lambda px, py_: to_ll(*(tr * (px, py_)))
        for (cls, box, s, ds, q), nm in zip(kept, merged):
            ring = [ll(box[0], box[1]), ll(box[2], box[1]), ll(box[2], box[3]), ll(box[0], box[3])]; ring.append(ring[0])
            cx, cy = ll((box[0]+box[2])/2, (box[1]+box[3])/2)
            feats.append(dict(type='Feature', geometry=dict(type='Polygon', coordinates=[[[round(x, 7), round(y, 7)] for x, y in ring]]),
                              properties=dict(cls=OUTPUT_NAME.get(cls, cls), detector_class=cls, score=round(s, 4), detector_score=round(ds, 4), checker_probability=None if q is None else round(q, 4),
                                              width_m=round((box[2]-box[0])*mpp, 1), height_m=round((box[3]-box[1])*mpp, 1),
                                              centre_lon=round(cx, 7), centre_lat=round(cy, 7), tile=Path(im['file_name']).name, alerts_merged=nm)))
    feats.sort(key=lambda f: -f['properties']['score'])
    a.output.write_text(json.dumps(dict(type='FeatureCollection', name='drone obstacles (%s, cut-off for %s false alarms/km2)' % (a.system.stem, a.rate),
                                        system=dict(file=str(a.system), season=season, capture_months=months, detector=F['detector'], checker=F['checker'], threshold=T), run_fingerprint=fp['checker'], features=feats)))
    if not a.keep_pictures and (items/'pixels.npy').exists(): (items/'pixels.npy').unlink()
    from collections import Counter
    print(f'{len(feats)} obstacles written to {a.output}:', dict(Counter(f['properties']['cls'] for f in feats)))


if __name__ == '__main__':
    main()
