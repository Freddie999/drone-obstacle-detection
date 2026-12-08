#!/usr/bin/env python
"""Fast synthetic tests for estimate_heights.py (a few seconds, CPU, no network, writes only to a temp folder).

    python heights/test_estimate_heights.py          (or: pytest heights/test_estimate_heights.py)

1. Sun: shadow azimuth 203.1 deg on 2025-01-17 at 33.87N 84.71W -> sun elevation 32.1 deg (checked by hand earlier).
2. A 2 x 2 tile mosaic (one survey, 5 cm, EPSG:3857) with a 40 m pole whose leaning image is cut by the vertical tile
   edge and whose shadow runs across the horizontal tile edge into the next tile. detect.py-style detections: the pole
   twice (one half box in each tile), a second pole 9 m away in the same tile as one half (must stay separate), and a
   tank far away. Checks: the two halves merge into one object, the neighbour pole does not, height within 10 %,
   base found within 1 m of the true base, and output fields present.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimate_heights as E   # noqa: E402

LAT0, LON0, DATE = 33.87, -84.71, '2025-01-17'


def test_sun():
    sd = E.SunDay(DATE, 33.8703, -84.7105)
    el, _, _ = sd.for_shadow(23.1)          # shadow 23.1 deg = sun 203.1 deg
    assert abs(el-32.09) < 0.15, el


def render(tmp, H=40., shadow_az=23.1, seed=0):
    rng = np.random.default_rng(seed)
    k = 1/math.cos(math.radians(LAT0)); gsd = 0.05; res = gsd*k; n = 1200          # 60 m tiles
    x0, y0 = Transformer.from_crs(4326, 3857, always_xy=True).transform(LON0, LAT0)
    W = 2*n
    # ground: smooth brightness variation + noise; a few dark bushes
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    g = 150+15*np.sin(xx/170.)+10*np.cos(yy/230.)+rng.normal(0, 6, (W, W))
    for _ in range(25):
        cx, cy, r = rng.uniform(0, W, 3); r = 10+r % 30
        g[(xx-cx)**2+(yy-cy)**2 < r*r] *= 0.75
    shade = np.zeros((W, W), bool)                                     # shadows are lit by blue skylight only
    el = E.SunDay(DATE, LAT0, LON0).for_shadow(shadow_az)[0]
    L = H/math.tan(math.radians(el))
    def seg_dist(ax, ay, bx_, by_):
        vx, vy = bx_-ax, by_-ay; t = np.clip(((xx-ax)*vx+(yy-ay)*vy)/(vx*vx+vy*vy), 0, 1)
        return np.hypot(xx-ax-t*vx, yy-ay-t*vy)
    def draw_pole(bx, by):   # base in mosaic pixels (col, row); shadow towards shadow_az, lean towards east
        u = (math.sin(math.radians(shadow_az)), -math.cos(math.radians(shadow_az)))
        tx, ty = bx+u[0]*L/gsd, by+u[1]*L/gsd
        m = (seg_dist(bx, by, tx, ty) < 0.25/gsd) | (np.hypot(xx-tx, yy-ty) < 0.9/gsd)   # pole + lamp-head shadow
        g[m] *= 0.45; shade[m] = True
        g[seg_dist(bx, by, bx+4/gsd, by) < 0.2/gsd] = 215               # leaning visible pole (bright)
    base_px = (n-1.5/gsd, n+20/gsd)        # 1.5 m west of the vertical tile edge, 20 m south of the horizontal edge
    other_px = (n-1.5/gsd-9/gsd, n+20/gsd)  # a second pole 9 m further west
    draw_pole(*base_px); draw_pole(*other_px)
    rgb = np.clip(np.stack([g*0.98*np.where(shade, 0.85, 1), g, g*1.05*np.where(shade, 1.2, 1)]), 0, 255).astype(np.uint8)
    folder = Path(tmp)/'imagery'/'abcd'; folder.mkdir(parents=True)
    manifest = {}
    left, top = x0, y0+W*res
    for j in range(2):
        for i in range(2):
            name = f'Vert_{j*2+i:06d}.tif'
            tr = from_origin(left+i*n*res, top-j*n*res, res, res)
            with rasterio.open(folder/name, 'w', driver='GTiff', width=n, height=n, count=3, dtype='uint8', crs='EPSG:3857', transform=tr) as d:
                d.write(rgb[:, j*n:(j+1)*n, i*n:(i+1)*n])
            manifest[name] = dict(survey_id='synthetic-survey', capture_date=DATE, native_gsd_m=gsd)
    (folder/'manifest.json').write_text(json.dumps(manifest))
    to_ll = Transformer.from_crs(3857, 4326, always_xy=True).transform
    P = lambda c, r: to_ll(left+c*res, top-r*res)
    def feat(c0, r0, c1, r1, cls, tile, score):
        (lo0, la1), (lo1, la0) = P(c0, r0), P(c1, r1)
        ring = [[lo0, la1], [lo1, la1], [lo1, la0], [lo0, la0], [lo0, la1]]
        return dict(type='Feature', geometry=dict(type='Polygon', coordinates=[ring]),
                    properties=dict(cls=cls, score=score, detector_score=score, checker_probability=None, width_m=0, height_m=0,
                                    centre_lon=(lo0+lo1)/2, centre_lat=(la0+la1)/2, tile=tile))
    bx, by = base_px; m = 0.6/gsd
    feats = [feat(bx-m, by-m, n-1, by+m, 'light mast', 'Vert_000002.tif', 0.9),             # left half (bottom-left tile)
             feat(n+1, by-m, bx+4/gsd+m, by+m, 'communication tower', 'Vert_000003.tif', 0.7),  # right half (bottom-right tile)
             feat(other_px[0]-m, by-m, other_px[0]+4/gsd+m, by+m, 'light mast', 'Vert_000002.tif', 0.8),
             feat(300, 300, 500, 500, 'storage tank', 'Vert_000000.tif', 0.6)]
    det = Path(tmp)/'detections.geojson'; det.write_text(json.dumps(dict(type='FeatureCollection', features=feats)))
    return det, Path(tmp)/'imagery', P(*base_px), H


def test_cross_tile():
    with tempfile.TemporaryDirectory() as tmp:
        det, img, base_ll, H = render(tmp)
        out = Path(tmp)/'out.geojson'
        res, summ = E.run(det, img, out, workers=2, log=lambda *a: None)
        F = json.loads(out.read_text())['features']
        assert len(F) == 3, [f['properties']['source_tiles'] for f in F]
        pole = [f for f in F if f['properties']['merged_detections'] == 2]
        assert len(pole) == 1, 'the two halves of the cut pole must merge'
        p = pole[0]['properties']
        assert p['source_tiles'] == ['Vert_000002.tif', 'Vert_000003.tif'] and p['score'] == 0.9
        assert p['height_method'] == 'shadow', p
        assert abs(p['obstacle_height_m']-H) <= 0.1*H, (p['obstacle_height_m'], H)
        assert p['at_least_30m'] in ('yes', 'uncertain'), p      # 40 m with a 20 % sd floor: never 'no'
        d = math.hypot((p['base_lon']-base_ll[0])*111320*math.cos(math.radians(LAT0)), (p['base_lat']-base_ll[1])*110574)
        assert d < 1.0, f'base off by {d:.2f} m'
        for key in ('obstacle_height_sd_m', 'height_flags', 'sun_elevation_deg', 'sun_azimuth_deg', 'base_lon', 'source_tiles', 'cls', 'width_m'):
            assert key in p
        other = [f['properties'] for f in F if f['properties']['merged_detections'] == 1 and f['properties']['cls'] == 'light mast']
        assert len(other) == 1 and abs(other[0]['obstacle_height_m']-H) <= 0.15*H, other


if __name__ == '__main__':
    import time
    t = time.time()
    test_sun(); print('sun ok')
    test_cross_tile(); print(f'cross-tile merge + shadow height ok ({time.time()-t:.1f}s)')
