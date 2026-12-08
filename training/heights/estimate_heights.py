#!/usr/bin/env python
"""Estimate the height of every obstacle that detect.py found, from its shadow in Nearmap vertical imagery.

    python heights/estimate_heights.py DETECTIONS.geojson IMAGERY_DIR OUT.geojson [--report REPORT.json]
           [--workers N] [--review DIR] [--dem DEM.tif]

DETECTIONS.geojson  detect.py output (box polygons in lon/lat; properties cls, score, ..., tile = tile file name)
IMAGERY_DIR         the GeoTIFF tiles detect.py ran on; searched recursively. Survey id / capture date are read from
                    the nearest manifest.json / plan.json (download_native.py layout). Tiles with no metadata are grouped
                    by identical CRS + pixel size + capture date (no date -> no shadow heights, class prior only).
OUT.geojson         same features, with detections of one object in several tiles merged, plus obstacle_height_m,
                    obstacle_height_sd_m, height_method (shadow | class_prior), height_flags, sun_elevation_deg,
                    sun_azimuth_deg, at_least_30m (yes | no | uncertain), base_lon, base_lat, source_tiles, ...

Method (README.md has the details): per survey, tiles are read as one virtual mosaic (never across surveys), so boxes,
bases and shadows may cross tile edges. Per object: shadow direction from the object's own shadow, guided by the
dominant direction of thin straight shadows in its tile and the 8 neighbouring tiles; sun elevation from capture date +
that direction (NOAA solar position); base = start of the shadow line inside the box (not the box centre, not the
leaning top); shadow tip from a darkness-contrast profile along the shadow with gap tolerance;
height = length x tan(sun elevation) (+ optional terrain slope). If no shadow can be read: class prior, 'uncertain'.
CPU only. No network access.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from pyproj import Geod, Transformer
from scipy import ndimage as ndi

GEOD = Geod(ellps='WGS84')
VERSION = 'heights-v3 2026-12-01'

# ---------------------------------------------------------------- constants (tuned on FAA DOF, see README)
RES = 0.10            # finest ground metres per sample used for shadow analysis
MIN_SUN_EL = 12.      # sun elevations below this are not considered
H_CAP = {'communication tower': 160., 'power transmission tower': 90.}   # tallest height searched (m); longer = truncated
H_CAP_DEFAULT = 80.
L_ABS_MAX = 320.      # longest shadow followed (m)
DARK_SCALE = 3.0      # dark features narrower than this (m) count as shadow of a thin structure
TAU = 0.22            # shadow-map threshold for 'in shadow'
BLUE0, BLUE_FLOOR, BLUE_SCALE = 0.10, 0.0, 3.0   # blue-shift factor = clip(FLOOR + shift / BLUE0, 0, 1); local scale (m)
MAX_HOURS_FROM_NOON = 4.5   # Nearmap captures: within this many hours of solar noon
GAP0, GAP1 = 5.0, 0.25  # a run may cross gaps up to max(GAP0, GAP1 * length so far) m (tree shadows, lattice holes)
MIN_EVIDENCE = 0.6    # dark-map integral (m) needed to accept a shadow
N_CANDS = 4           # directions refined at full resolution
TIP_MODE = 'cp'       # 'run': end of the gap-tolerant run; 'cp': change point of the shadow profile
MIN_PLAUSIBLE_M = 10.   # every class searched for is taller than this; a shorter shadow reading is a failed tip (FAA: 1 of 1 wrong)
WINDOW_DAYS, DATE_TOL = 3, float(os.environ.get('HEIGHTS_DATE_TOL', '0.15'))  # survey photo windows longer than this use the middle day; >15 % height spread = uncertain
def _windows():
    """survey_id -> (first photo date, last photo date, days) from survey_times.json (Nearmap coverage metadata)."""
    try: s = json.loads((Path(__file__).resolve().parent/'survey_times.json').read_text())
    except (OSError, ValueError): return {}
    out = {}
    for k, v in s.items():
        try:
            a = datetime.fromisoformat(v['firstPhotoTime'].replace('Z', '+00:00')); b = datetime.fromisoformat(v['lastPhotoTime'].replace('Z', '+00:00'))
            out[k] = (a.strftime('%Y-%m-%d'), b.strftime('%Y-%m-%d'), (b-a).total_seconds()/86400)
        except (KeyError, ValueError, AttributeError): pass
    return out
WINDOWS = _windows()
EXTEND = os.environ.get('HEIGHTS_EXTEND', '1') == '1'       # tip extension across a faint stretch to a strong head/top shadow (2026-12-01, see scan())
EXT_LO, EXT_GAP = 0.4, 1.5     # faint = shadow map >= EXT_LO x TAU; a faint-free stretch longer than EXT_GAP m ends the search
EXT_MIN, EXT_REL = 6.0, 0.5    # search up to max(EXT_MIN m, EXT_REL x current length) past the tip
FILL_POW = 1.0       # run score = evidence x fill^FILL_POW (fill = share of the run in shadow): favours continuous shadows
PRIOR_W = 0.3         # weight of the tile-neighbourhood shadow-axis histogram in the direction scan
CONS_W, CONS_MIN, CONSENSUS_KM = 0.5, 3, 2.0   # pass-2 consensus prior: weight, min. neighbours, radius (km)
BAND = 1.5            # at_least_30m is 'uncertain' if 30 m lies within +-BAND sd
CAL_REL, CAL_REL_AMBIG, AMBIG_MARGIN = 0.20, 0.40, 0.30   # sd floor (share of height); larger if the direction is ambiguous
ALLOW_NO = False      # FAA validation: both shadow-based 'no' calls were wrong (README), so 'no' is off by default
NO_MARGIN = 0.50      # if ALLOW_NO: 'no' needs a clear shadow direction (margin) and no flag that could hide a longer shadow
# Best estimate: a shadow height is reported only if the reading is clear (not truncated, direction margin >= CLEAR_MARGIN)
# or the shadow alone already says 'at least 30 m'; otherwise the class prior is reported and the shadow reading is kept in
# shadow_height_m. FAA validation (216 obstacles): median error 40 % -> 32.5 %; unclear shadow readings were worse than
# the class prior (51 % vs 41 %), while their 'yes' calls were right 52 of 58 times.
CLEAR_MARGIN = 0.50
NO_BLOCKERS = {'truncated', 'shadow_on_canopy', 'shadow_on_structure', 'direction_from_neighbourhood', 'edge_incomplete', 'overlapping'}
# class priors (median, sd in m); from FAA DOF heights of inventory objects matched to FAA (faa-dof/matches.json)
PRIOR = {'communication tower': (45., 25.), 'light mast': (24., 9.), 'power transmission tower': (35., 15.),
         'lightning rod tower': (30., 12.), 'stack or steeple': (30., 15.), 'storage tank': (30., 15.)}
PRIOR['pole or mast (unclassified)'] = PRIOR['lightning rod tower']   # detect.py's name for rod alerts since 2026-12-06
PRIOR_DEFAULT = (30., 15.)
GROUPS = {'communication tower': 'mast', 'light mast': 'mast', 'lightning rod tower': 'mast',
          'power transmission tower': 'mast', 'stack or steeple': 'mast', 'storage tank': 'tank', 'pole or mast (unclassified)': 'mast'}


def group_of(cls):
    return 'substation' if str(cls).startswith('electrical') else GROUPS.get(cls, 'other')


# ---------------------------------------------------------------- sun (NOAA solar position, vectorised)
def solar_position(t, lat, lon):
    """t: unix seconds (array). Returns (elevation, azimuth) in degrees, azimuth clockwise from north."""
    jd = np.asarray(t, float)/86400 + 2440587.5; T = (jd-2451545)/36525
    L0 = (280.46646+T*(36000.76983+T*0.0003032)) % 360; M = 357.52911+T*(35999.05029-0.0001537*T)
    e = 0.016708634-T*(0.000042037+0.0000001267*T); Mr = np.radians(M)
    C = np.sin(Mr)*(1.914602-T*(0.004817+0.000014*T))+np.sin(2*Mr)*(0.019993-0.000101*T)+np.sin(3*Mr)*0.000289
    om = np.radians(125.04-1934.136*T); lam = L0+C-0.00569-0.00478*np.sin(om)
    eps = 23+(26+(21.448-T*(46.815+T*(0.00059-T*0.001813)))/60)/60 + 0.00256*np.cos(om)
    dec = np.arcsin(np.sin(np.radians(eps))*np.sin(np.radians(lam)))
    y = np.tan(np.radians(eps/2))**2; L0r = np.radians(L0)
    eot = 4*np.degrees(y*np.sin(2*L0r)-2*e*np.sin(Mr)+4*e*y*np.sin(Mr)*np.cos(2*L0r)-0.5*y*y*np.sin(4*L0r)-1.25*e*e*np.sin(2*Mr))
    mins = (np.asarray(t, float) % 86400)/60; ha = np.radians((mins+eot+4*lon)/4-180)
    la = math.radians(lat)
    cz = np.clip(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha), -1, 1); z = np.arccos(cz)
    az = (np.degrees(np.arctan2(np.sin(ha), np.cos(ha)*np.sin(la)-np.tan(dec)*np.cos(la)))+180) % 360
    return 90-np.degrees(z), az


class SunDay:
    """Sun track over one local day; maps shadow azimuth -> sun elevation."""
    def __init__(self, date, lat, lon):
        d0 = datetime.strptime(date, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()
        noon = d0 + (12 - lon/15)*3600
        self.t = noon + np.arange(-8*3600, 8*3600+1, 30.)
        self.el, self.az = solar_position(self.t, lat, lon)
        self.date, self.lat, self.lon = date, lat, lon

    def for_shadow(self, shadow_az):
        """(elevation, unix time, d elevation / d azimuth) for the sun opposite this shadow; None if unreachable."""
        sun = (shadow_az+180) % 360; ok = self.el > 2
        diff = np.abs((self.az-sun+180) % 360-180); diff[~ok] = 999
        i = int(np.argmin(diff))
        if diff[i] > 1.0: return None
        j0, j1 = max(i-4, 0), min(i+4, len(self.t)-1)
        daz = ((self.az[j1]-self.az[j0]+180) % 360)-180
        slope = (self.el[j1]-self.el[j0])/daz if abs(daz) > 1e-6 else 0.
        return float(self.el[i]), float(self.t[i]), float(slope)

    def plausible(self, step=1.):
        """{shadow azimuth: sun elevation} for shadow directions whose sun is above MIN_SUN_EL and within
        MAX_HOURS_FROM_NOON of solar noon (aerial surveys are flown around midday)."""
        noon = self.t[int(np.argmax(self.el))]
        out = {}
        for phi in np.arange(0, 360, step):
            r = self.for_shadow(phi)
            if r and r[0] >= MIN_SUN_EL and abs(r[1]-noon) <= MAX_HOURS_FROM_NOON*3600: out[float(phi)] = r[0]
        return out


# ---------------------------------------------------------------- tiles, surveys, virtual mosaics
class Tile:
    __slots__ = ('path', 'name', 'crs', 'tr', 'w', 'h', 'bounds', 'res', 'survey', 'survey_id', 'date', 'gsd')


def _meta_for(path, root, cache):
    """Survey id / capture date / GSD for a tile from the nearest manifest.json or plan.json."""
    out = {}
    for d in [path.parent, *path.parent.parents]:
        for fn in ('manifest.json', 'plan.json'):
            f = d/fn
            if f not in cache:
                try: cache[f] = json.loads(f.read_text()) if f.exists() else None
                except (OSError, ValueError): cache[f] = None
            m = cache[f]
            if not isinstance(m, dict): continue
            e = m.get(path.name) if fn == 'manifest.json' else None
            src = e if isinstance(e, dict) else (m if fn == 'plan.json' else {})
            for k_out, k_in in (('survey_id', 'survey_id'), ('date', 'capture_date'), ('gsd', 'native_gsd_m')):
                if out.get(k_out) is None and src.get(k_in) is not None: out[k_out] = src[k_in]
        if out.get('survey_id') and out.get('date'): break
        if d == root: break
    return out


def index_tiles(root):
    root = Path(root).resolve()
    paths = sorted(p for p in root.rglob('*.tif') if not p.name.endswith('.part'))
    cache = {}
    metas = [_meta_for(p, root, cache) for p in paths]

    def head(p):
        try:
            with rasterio.open(p) as s:
                if s.count < 3 or s.dtypes[0] != 'uint8': return None
                return s.crs.to_string() if s.crs else None, s.transform, s.width, s.height
        except Exception:
            return None
    with ThreadPoolExecutor(8) as ex: heads = list(ex.map(head, paths))
    tiles = []
    for p, m, hd in zip(paths, metas, heads):
        if hd is None or hd[0] is None or hd[1].b != 0 or hd[1].d != 0: continue   # need north-up georeferenced
        t = Tile(); t.path = str(p); t.name = p.name; t.crs, t.tr, t.w, t.h = hd
        t.bounds = (t.tr.c, t.tr.f+t.tr.e*t.h, t.tr.c+t.tr.a*t.w, t.tr.f); t.res = abs(t.tr.a)
        t.survey_id, t.date, t.gsd = m.get('survey_id'), m.get('date'), m.get('gsd')
        t.survey = t.survey_id or f'{t.crs}|{t.res:.6f}|{t.date}'
        tiles.append(t)
    return tiles


class Survey:
    def __init__(self, key, tiles):
        self.key, self.tiles = key, tiles
        self.crs = tiles[0].crs; self.res = float(np.median([t.res for t in tiles]))
        dates = sorted({t.date for t in tiles if t.date}); self.date = dates[len(dates)//2] if dates else None
        self.B = np.array([t.bounds for t in tiles])
        self._ds = {}

    def ds(self, i):
        if i not in self._ds:
            if len(self._ds) > 64:
                for k in list(self._ds)[:32]: self._ds.pop(k).close()
            self._ds[i] = rasterio.open(self.tiles[i].path)
        return self._ds[i]

    def close(self):
        for d in self._ds.values():
            try: d.close()
            except Exception: pass
        self._ds = {}

    def __getstate__(self):          # open datasets are not sent to worker processes
        st = dict(self.__dict__); st['_ds'] = {}; return st

    def tiles_in(self, b, pad=0.):
        B = self.B
        return np.where((B[:, 0] < b[2]+pad) & (B[:, 2] > b[0]-pad) & (B[:, 1] < b[3]+pad) & (B[:, 3] > b[1]-pad))[0]

    def covered(self, x, y):
        B = self.B
        return bool(((B[:, 0] <= x) & (B[:, 2] >= x) & (B[:, 1] <= y) & (B[:, 3] >= y)).any())

    def read(self, b, res):
        """RGB float32 (3,H,W) and valid mask for bounds b=(x0,y0,x1,y1) on a grid of cell size res (CRS units).
        Tiles of this survey are pasted in turn (first tile wins), so the result is one seamless mosaic."""
        W = max(1, int(round((b[2]-b[0])/res))); H = max(1, int(round((b[3]-b[1])/res)))
        out = np.zeros((3, H, W), np.float32); valid = np.zeros((H, W), bool)
        for i in self.tiles_in(b):
            t = self.tiles[i]; tb = t.bounds
            ix0, ix1 = max(b[0], tb[0]), min(b[2], tb[2]); iy0, iy1 = max(b[1], tb[1]), min(b[3], tb[3])
            # output pixels whose centres fall inside this tile
            c0 = int(math.ceil((ix0-b[0])/res-0.5)); c1 = int(math.floor((ix1-b[0])/res-0.5))+1
            r0 = int(math.ceil((b[3]-iy1)/res-0.5)); r1 = int(math.floor((b[3]-iy0)/res-0.5))+1
            c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, W), min(r1, H)
            if c1 <= c0 or r1 <= r0: continue
            if valid[r0:r1, c0:c1].all(): continue
            X0, X1 = b[0]+c0*res, b[0]+c1*res; Y1, Y0 = b[3]-r0*res, b[3]-r1*res
            col0 = (X0-t.tr.c)/t.tr.a; col1 = (X1-t.tr.c)/t.tr.a; row0 = (Y1-t.tr.f)/t.tr.e; row1 = (Y0-t.tr.f)/t.tr.e
            win = Window(col0, row0, col1-col0, row1-row0)
            try:
                a = self.ds(i).read([1, 2, 3], window=win, out_shape=(3, r1-r0, c1-c0), resampling=Resampling.average,
                                    boundless=True, fill_value=0).astype(np.float32)
            except Exception:
                continue
            ok = a.sum(0) > 0
            sub_v = valid[r0:r1, c0:c1]; put = ok & ~sub_v
            o = out[:, r0:r1, c0:c1]; o[:, put] = a[:, put]; sub_v |= put
        return out, valid


def ground_scale(crs, x, y):
    """CRS units per ground metre at (x, y)."""
    to_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
    lon0, lat0 = to_ll(x, y); lon1, lat1 = to_ll(x+100., y)
    return 100./GEOD.inv(lon0, lat0, lon1, lat1)[2]


# ---------------------------------------------------------------- shadow direction prior from one tile
def tile_axis_hist(args):
    """Histogram (180 x 1 degree, axis of shadow direction mod 180) of thin straight dark features in one tile.
    Pole, trunk and fence shadows dominate; computed at 0.15 m."""
    path, crs = args
    try:
        with rasterio.open(path) as s:
            k = ground_scale(crs, s.transform.c+s.transform.a*s.width/2, s.transform.f+s.transform.e*s.height/2)
            f = max(1, int(round(0.15*k/abs(s.transform.a))))
            a = s.read([1, 2, 3], out_shape=(3, max(8, s.height//f), max(8, s.width//f)), resampling=Resampling.average).astype(np.float32)
    except Exception:
        return path, None
    g = a.mean(0); px = abs(s.transform.a)*f/k   # ground metres per pixel
    if g.max() <= 0: return path, None
    size = max(3, int(round(1.2/px)) | 1)
    th = ndi.grey_closing(g, size=(size, size)) - g
    loc = ndi.uniform_filter(g, size=max(5, int(6/px))) + 5
    s_ = th/loc; s_[s_ < 0.08] = 0
    gx = ndi.sobel(s_, 1); gy = ndi.sobel(s_, 0)
    sig = max(1., 0.3/px); rho = max(2., 1.0/px)
    jxx = ndi.gaussian_filter(gx*gx, rho); jyy = ndi.gaussian_filter(gy*gy, rho); jxy = ndi.gaussian_filter(gx*gy, rho)
    tr = jxx+jyy+1e-9; coh = ((jxx-jyy)**2+4*jxy**2)/tr**2
    tg = 0.5*np.arctan2(2*jxy, jxx-jyy)           # gradient angle in image coords (x=col, y=row down)
    tl = tg+np.pi/2                                # line direction
    az = (np.degrees(np.arctan2(np.cos(tl), -np.sin(tl)))) % 180
    w = (ndi.gaussian_filter(s_, sig)*coh)
    m = w > 0.02
    h, _ = np.histogram(az[m], bins=180, range=(0, 180), weights=w[m])
    return path, h.astype(np.float32)


def smooth_circ(h, sigma=2.):
    return ndi.gaussian_filter1d(h.astype(float), sigma, mode='wrap')


# ---------------------------------------------------------------- shadow geometry
def frame(phi):
    """Unit vectors (x east, y north) along shadow azimuth phi and to its right."""
    p = math.radians(phi); return np.array([math.sin(p), math.cos(p)]), np.array([math.cos(p), -math.sin(p)])


class Region:
    """RGB / grey raster of one survey (seamless across tiles) around an object, plus its thin-dark-feature map."""
    def __init__(self, survey, b, px, k):
        self.b, self.px, self.k = b, px, k; self.res = px*k
        self.rgb, self.valid = survey.read(b, self.res)
        self.g = self.rgb.mean(0)
        self.T = darkness(self.rgb, px)
        self.T[~self.valid] = 0
        self._coarse = {}

    def coarse(self, size_m):
        if size_m not in self._coarse:
            n = max(1, int(round(size_m/self.px)))
            self._coarse[size_m] = ndi.maximum_filter(self.T, size=n) if n > 1 else self.T
        return self._coarse[size_m]

    def sample(self, X, Y, arr):
        c = (X-self.b[0])/self.res-0.5; r = (self.b[3]-Y)/self.res-0.5
        v = ndi.map_coordinates(arr, [r, c], order=1, mode='constant', cval=0.)
        ok = ndi.map_coordinates(self.valid.astype(np.float32), [r, c], order=0, mode='constant', cval=0.) > 0.5
        return v, ok


def darkness(rgb, px):
    """Shadow map 0..1: relative darkness of features narrower than DARK_SCALE m (black top-hat / local brightness)
    times a blue-shift factor. Shadows are lit only by blue skylight, so their blue/red ratio rises relative to the
    surroundings; painted lines, cracks, asphalt seams and dark objects do not. Pole, lattice and lamp shadows score
    high; wide building or tree-mass shadows and flat ground score ~0."""
    g = rgb.mean(0)
    n = max(3, int(round(DARK_SCALE/px)) | 1)
    clo = ndi.grey_closing(g, size=(n, n))
    T = np.clip((clo-g)/(clo+8.), 0, 1)
    if BLUE0 > 0:
        lbr = np.log((rgb[2]+3.)/(rgb[0]+3.))
        bs = lbr-ndi.uniform_filter(lbr, max(3, int(round(BLUE_SCALE/px))))
        T = T*np.clip(BLUE_FLOOR+bs/BLUE0, 0, 1)
    return ndi.uniform_filter(T, 3).astype(np.float32)


def grid(region, origin, phi, d, l):
    u, v = frame(phi); k = region.k
    D, L = np.meshgrid(d, l)
    return origin[0]+k*(D*u[0]+L*v[0]), origin[1]+k*(D*u[1]+L*v[1])


def scan(region, arr, origin, phi, box_d, box_l, dmax, px, tau, gap0=GAP0, gap1=GAP1):
    """Follow dark runs along phi for every lateral offset through the box.
    A run starts at the first dark sample inside the box (the base) and continues while gaps stay below
    max(gap0, gap1 * length). Returns the best run as dict(ev, l, d0, d1, truncated) or None."""
    l = np.arange(box_l[0]-0.4, box_l[1]+0.4+1e-9, px)
    d = np.arange(box_d[0]-0.4, dmax+1e-9, px)
    X, Y = grid(region, origin, phi, d, l)
    S, V = region.sample(X, Y, arr)
    on = (S >= tau) & V
    nb = max(1, int(round(1.0/px)))
    ahead = ndi.uniform_filter1d(on.astype(np.float32), nb, axis=1, origin=-(nb//2)) >= 0.5   # mostly dark for 1 m
    inbox = (d >= box_d[0]-0.4) & (d <= box_d[1]+0.4)
    cand = on & ahead & inbox[None, :]
    has = cand.any(1)
    if not has.any(): return None
    start = np.where(has, cand.argmax(1), len(d))
    n_rows = len(l); alive = np.zeros(n_rows, bool); last = np.full(n_rows, -1e9); first = np.full(n_rows, np.nan)
    ev = np.zeros(n_rows); trunc = np.zeros(n_rows, bool); cnt = np.zeros(n_rows)
    j0 = int(start.min())
    for j in range(j0, len(d)):
        st = start == j
        if st.any(): alive |= st; last[st] = d[j]; first[st] = d[j]
        if not alive.any(): 
            if j > start[has].max(): break
            continue
        oj = on[:, j] & alive
        last[oj] = d[j]; ev[oj] += S[oj, j]*px; cnt[oj] += 1
        gap = d[j]-last; length = last-first
        dead = alive & ~oj & (gap > np.maximum(gap0, gap1*np.nan_to_num(length)))
        inval = alive & ~V[:, j] & ~dead
        trunc[inval] = True; alive &= ~dead & ~inval
    trunc |= alive          # still in shadow at dmax
    length = np.nan_to_num(last-first, nan=0.)
    fill = np.clip(cnt*px/np.maximum(length+px, px), 0, 1)     # share of the run that is actually in shadow
    score = ev*fill**FILL_POW
    i = int(np.argmax(score))
    if score[i] <= 0: return None
    out = dict(ev=float(ev[i]), score=float(score[i]), fill=float(fill[i]), l=float(l[i]), d0=float(first[i]),
               d1=float(last[i]), truncated=bool(trunc[i]))
    if TIP_MODE == 'cp' and not trunc[i]:
        # tip = change point of the shadow profile along this line: where shadow density drops most (robust to gaps
        # in faint lattice shadows and to clutter after the tip). Search up to the run end + max(10 m, 50 %).
        nl = max(0, int(round(0.3/px)))
        p = S[max(0, i-nl):i+nl+1].max(0); vv = V[max(0, i-nl):i+nl+1].any(0)
        j0 = int(start[i]); L_run = out['d1']-out['d0']
        j1 = min(len(d), int(np.searchsorted(d, out['d1']+max(10., 0.5*L_run)))+1)
        q = (p[j0:j1] >= tau).astype(float); ok = vv[j0:j1]
        if ok.all() and len(q) > 10:
            c = np.concatenate([[0.], np.cumsum(q)]); n = len(q); t = np.arange(3, n-2)
            m1 = c[t]/t; m2 = (c[n]-c[t])/(n-t)
            sc = t*(n-t)/n*(m1-m2)**2*(m1 > m2)
            if sc.max() > 0:
                tt = int(t[np.argmax(sc)]); out['d1_run'] = out['d1']; out['d1'] = float(d[j0+tt-1])
    if EXTEND and not trunc[i]:
        # tip extension (2026-12-01): a thin pole's shadow often fades halfway while the lamp head / antenna top casts a
        # dark blob further on (SFO apron mast: read 25.9 m, real tip 34.8 m). Past the tip, follow faint shadow
        # (>= EXT_LO x tau, no faint-free stretch over EXT_GAP m) and, if it reaches a strong block (mostly >= tau for 1 m),
        # move the tip to the end of that block; repeat. Never past the search limit; stops at missing imagery.
        nl = max(0, int(round(0.3/px)))
        p = S[max(0, i-nl):i+nl+1].max(0); vv = V[max(0, i-nl):i+nl+1].all(0)
        strong = p >= tau; weak = p >= EXT_LO*tau; nb1 = max(1, int(round(1.0/px))); gapn = max(1, int(round(EXT_GAP/px)))
        dense = ndi.uniform_filter1d(strong.astype(np.float32), nb1, origin=-(nb1//2)) >= 0.6     # mostly strong for the next 1 m
        for _ in range(3):
            j = int(np.searchsorted(d, out['d1'])); reach = out['d1'] + max(EXT_MIN, EXT_REL*(out['d1']-out['d0']))
            jr = min(len(d), int(np.searchsorted(d, reach)) + 1); k = None; miss = 0
            for jj in range(j+1, jr):
                if not vv[jj]: break
                if dense[jj] and jj > j + nb1: k = jj; break
                miss = 0 if weak[jj] else miss + 1
                if miss > gapn: break
            if k is None: break
            e = k
            while e+1 < len(d) and vv[e+1] and (strong[e+1] or (e+gapn < len(d) and strong[e+1:e+1+max(1, nb1//2)].any())): e += 1
            while e > k and not strong[e]: e -= 1
            out.setdefault('d1_before_ext', out['d1']); out['d1'] = float(d[e]); out['extended'] = True
    return out


def canopy_fraction(region, base, phi, L, w=0.6):
    """Share of ground beside the shadow that looks like tree canopy (green, or strongly textured)."""
    if L < 2: return 0.
    d = np.arange(1., L, 0.5); l = np.concatenate([np.arange(-(w+3.), -(w+0.8), 0.3), np.arange(w+0.8, w+3., 0.3)])
    X, Y = grid(region, base, phi, d, l)
    R, ok = region.sample(X, Y, region.rgb[0]); G, _ = region.sample(X, Y, region.rgb[1]); B, _ = region.sample(X, Y, region.rgb[2])
    if '_tex' not in region.__dict__: region._tex = texture(region.g)
    tex, _ = region.sample(X, Y, region._tex)
    if ok.sum() < 10: return 0.
    exg = (2*G-R-B)/(R+G+B+1)
    return float((((exg > 0.06) | (tex > 0.16)) & ok).sum()/ok.sum())


def structure_steps(region, base, phi, L):
    """True if the ground beside the shadow changes brightness abruptly (roof edges, walls): shadow may fall on a
    structure, which shortens it."""
    if L < 4: return False
    d = np.arange(0.5, L, region.px); l = np.array([-3., -2.5, 2.5, 3.])
    X, Y = grid(region, base, phi, d, l)
    G, ok = region.sample(X, Y, region.g)
    G = np.where(ok, G, np.nan); s = np.nanmax(G, 0)
    s = s[np.isfinite(s)]
    if len(s) < 40: return False
    sm = ndi.median_filter(s, max(5, int(1.5/region.px))); n = max(3, int(1.0/region.px))
    step = np.abs(sm[n:]-sm[:-n])
    return bool(step.max() > 0.5*np.median(sm))


def texture(g):
    m = ndi.uniform_filter(g, 5); s = np.sqrt(np.clip(ndi.uniform_filter(g*g, 5)-m*m, 0, None))
    return s/(m+10)


# ---------------------------------------------------------------- per-object estimation
def class_prior(cls):
    return PRIOR.get(cls, PRIOR_DEFAULT)


def circ_diff(a, b, period=360.):
    return abs((a-b+period/2) % period-period/2)


def estimate_one(job):
    """Height of one (merged) object from its shadow. job: survey_obj, box (CRS), cls, hist (neighbourhood axis
    histogram or None), consensus (optional 360-value direction prior from nearby objects), others."""
    t0 = time.time()
    sv = job['survey_obj']; box = job['box']; cls = job['cls']
    res = dict(flags=[], method='class_prior')
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    k = ground_scale(sv.crs, cx, cy)
    to_ll = Transformer.from_crs(sv.crs, 4326, always_xy=True).transform
    lon, lat = to_ll(cx, cy)
    if not sv.date:
        res['flags'].append('no_capture_date'); return res
    sun = SunDay(sv.date, lat, lon)
    plaus = sun.plausible(1.)
    cons = job.get('consensus')        # mean direction-score curve of other objects nearby (pass 2), or None
    win = cons is not None
    if not plaus:
        res['flags'].append('sun_too_low'); return res
    hcap = H_CAP.get(cls, H_CAP_DEFAULT)
    half = max(box[2]-box[0], box[3]-box[1])/k/2
    Lmax = min(hcap/math.tan(math.radians(min(plaus.values()))), L_ABS_MAX)
    px = max(RES, (half+Lmax)/1800.)
    # region: box plus the sector of plausible shadow directions
    pts = [(cx, cy)]+[(cx+k*(half+Lmax+3)*frame(p)[0][0], cy+k*(half+Lmax+3)*frame(p)[0][1]) for p in plaus]
    xs, ys = zip(*pts); m = k*(half+4)
    reg = Region(sv, (min(xs)-m, min(ys)-m, max(xs)+m, max(ys)+m), px, k)
    bc = ((np.array([box[0], box[2]])-reg.b[0])/reg.res).astype(int); br = ((reg.b[3]-np.array([box[3], box[1]]))/reg.res).astype(int)
    if reg.valid[max(br[0], 0):br[1]+1, max(bc[0], 0):bc[1]+1].mean() < 0.5:
        res['flags'].append('no_imagery'); return res
    corners = (np.array([[box[0], box[1]], [box[0], box[3]], [box[2], box[1]], [box[2], box[3]]])-[cx, cy])/k

    def box_frame(phi):
        u, v = frame(phi); dd = corners@u; ll = corners@v
        return (dd.min(), dd.max()), (ll.min(), ll.max())
    prior = None
    hn = job.get('hist')
    if hn is not None and np.sum(hn) > 0:
        hs = smooth_circ(hn, 3.); prior = hs/hs.max()
    # 1. coarse scan of all plausible directions on a widened (max-filtered) dark map, 1 degree steps
    pxc = max(px, 0.3); coarse = reg.coarse(1.2)
    def weight(phi):
        w = 1+PRIOR_W*(prior[int(round(phi)) % 180] if prior is not None else 0.)
        if cons is not None: w *= 1+CONS_W*cons[int(round(phi)) % 360]
        return w
    scored = []; curve = np.zeros(360, np.float32)
    for phi in sorted(plaus):
        bd, bl = box_frame(phi)
        dmax = min(hcap/math.tan(math.radians(plaus[phi])), L_ABS_MAX)
        r = scan(reg, coarse, (cx, cy), phi, bd, bl, bd[1]+dmax, pxc, TAU)
        if r:
            curve[int(phi) % 360] = r['score']
            scored.append((r['score']*weight(phi), phi))
    res['curve'] = curve
    if not scored:
        res['flags'].append('shadow_unreadable'); return res
    scored.sort(reverse=True); cands = []
    for s, phi in scored:
        if all(circ_diff(phi, c) >= 5 for c in cands): cands.append(phi)
        if len(cands) >= N_CANDS: break
    # 2. refine each candidate on the full-resolution dark map
    best = None; alts = []
    for phi0 in cands:
        cb = None
        for phi in np.arange(phi0-1.5, phi0+1.51, 0.25):
            phi = float(phi % 360)
            sr = sun.for_shadow(phi)
            if sr is None or sr[0] < MIN_SUN_EL: continue
            bd, bl = box_frame(phi)
            dmax = min(hcap/math.tan(math.radians(sr[0])), L_ABS_MAX)
            r = scan(reg, reg.T, (cx, cy), phi, bd, bl, bd[1]+dmax, px, TAU)
            if r and (cb is None or r['score']*weight(phi) > cb['wscore']): cb = dict(r, phi=phi, wscore=r['score']*weight(phi), el=sr[0])
        if cb is None: continue
        alts.append([round(cb['phi'], 2), round((cb['d1']-cb['d0'])*math.tan(math.radians(cb['el'])), 1), round(cb['wscore'], 3)])
        if best is None or cb['wscore'] > best['wscore']: best = cb
    res['candidates'] = sorted(alts, key=lambda a: -a[2])
    # margin: how much better the chosen direction scores than the best clearly different one (0 = ambiguous)
    others = [a[2] for a in res['candidates'][1:] if circ_diff(a[0], res['candidates'][0][0]) > 8] if res['candidates'] else []
    res['margin'] = 1-max(others)/res['candidates'][0][2] if others and res['candidates'][0][2] > 0 else 1.
    if best is None or best['ev'] < MIN_EVIDENCE or best['d1']-best['d0'] < 1.0:
        res['flags'].append('shadow_unreadable')
        if best: res['shadow_attempt'] = dict(L=round(best['d1']-best['d0'], 2), evidence=round(best['ev'], 2))
        return res
    phi = best['phi']; u, v = frame(phi)
    base = (cx+k*(best['d0']*u[0]+best['l']*v[0]), cy+k*(best['d0']*u[1]+best['l']*v[1]))
    tip = (cx+k*(best['d1']*u[0]+best['l']*v[0]), cy+k*(best['d1']*u[1]+best['l']*v[1]))
    L = best['d1']-best['d0']
    el, tsun, slope = sun.for_shadow(phi)
    # capture window (2026-12-01): a survey's photos can span weeks (SFO 2023: Jul 8 - Aug 7, sun 54 -> 43.5 deg for the
    # same shadow direction) while tiles carry only the first date. Use the window's middle day; if the first and last
    # days give heights more than DATE_TOL apart, the reading is 'capture_date_uncertain' (not clear: class prior).
    s_window = 0.; win_el = None
    w = WINDOWS.get(sv.tiles[0].survey_id) if sv.tiles else None
    if w and w[2] > WINDOW_DAYS:
        f0 = datetime.strptime(w[0], '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()
        ends = [SunDay(datetime.fromtimestamp(f0+dd*86400, timezone.utc).strftime('%Y-%m-%d'), lat, lon).for_shadow(phi) for dd in (0, w[2]/2, w[2])]
        ok = [e for e in ends if e and e[0] >= MIN_SUN_EL]
        if ends[1] and ends[1][0] >= MIN_SUN_EL: el, tsun, slope = ends[1]
        if len(ok) >= 2:
            tans = [math.tan(math.radians(e[0])) for e in ok]; s_window = (max(e[0] for e in ok)-min(e[0] for e in ok))/2
            if max(tans)/min(tans)-1 > DATE_TOL: win_el = True
        else:
            win_el = True
    # tip sensitivity: same direction and base, threshold x0.7 and x1.4
    tips = []
    for f in (0.7, 1.4):
        bd, bl = box_frame(phi)
        r = scan(reg, reg.T, (cx, cy), phi, (best['d0'], best['d0']), (best['l'], best['l']), best['d0']+min(hcap/math.tan(math.radians(el)), L_ABS_MAX), px, TAU*f)
        if r: tips.append(r['d1']-r['d0'])
    spread = (max(tips+[L])-min(tips+[L]))/2
    # sun elevation uncertainty: direction +-1 deg (+-3 if the neighbourhood disagrees), date +-1 day
    s_date = 0.
    d0_ts = datetime.strptime(sv.date, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()
    for dd in (-1, 1):
        a = SunDay(datetime.fromtimestamp(d0_ts+dd*86400, timezone.utc).strftime('%Y-%m-%d'), lat, lon).for_shadow(phi)
        if a: s_date = max(s_date, abs(a[0]-el))
    flags = []
    agree = None
    if prior is not None:
        pk = int(np.argmax(prior)); agree = circ_diff(phi % 180, pk, 180.)
        res['neighbourhood_axis_deg'] = pk
    s_dir = abs(slope)*(1.0 if not win else 1.5)
    s_el = math.hypot(s_dir, max(s_date, s_window))
    if win_el: flags.append('capture_date_uncertain')
    tan = math.tan(math.radians(el))
    slope_term = 0.
    if job.get('dem'):
        st = terrain_slope(job['dem'], sv.crs, base, phi, k, L)
        if st is not None: slope_term = st; res['terrain_slope'] = round(st, 4)
    H = L*(tan+slope_term)
    sL = math.sqrt(0.3**2+(2*px)**2+(0.03*L)**2+spread**2)
    sH = math.sqrt((tan*sL)**2+(L*(1+tan**2)*math.radians(s_el))**2)
    # calibration against FAA DOF (README): measurement errors are dominated by wrong tips / directions, not by the
    # geometry above, so the sd gets a floor proportional to the height (larger when the direction is ambiguous)
    rel = CAL_REL if res.get('margin', 1.) >= AMBIG_MARGIN else CAL_REL_AMBIG
    sH = math.hypot(sH, rel*H)
    if best['truncated']: flags.append('truncated')
    if canopy_fraction(reg, base, phi, L) > 0.35: flags.append('shadow_on_canopy')
    if structure_steps(reg, base, phi, L): flags.append('shadow_on_structure')
    for ob in job.get('others', []):
        rel = (np.array(ob)-np.array(base))/k; dd, ll = rel@u, rel@v
        if 1.0 < dd < L+3 and abs(ll) < 3: flags.append('overlapping'); break
    if win and job.get('first_phi') is not None and circ_diff(phi, job['first_phi']) > 5: flags.append('direction_from_neighbourhood')
    if prior is None: flags.append('no_neighbourhood_direction')
    blon, blat = to_ll(*base)
    res.update(method='shadow', height=H, sd=sH, L=L, el=el, az=(phi+180) % 360, shadow_az=phi, base_xy=base,
               base_lonlat=(blon, blat), tip_xy=tip, flags=flags, evidence=best['ev'], fill=best['fill'], tip_spread=spread,
               sun_time=datetime.fromtimestamp(tsun, timezone.utc).strftime('%H:%M UTC'), px=px,
               neighbourhood_disagreement_deg=agree, seconds=round(time.time()-t0, 2))
    return res



def terrain_slope(dem_path, crs, base, phi, k, L):
    """Rise per metre of ground along the shadow from a user-supplied DEM (optional)."""
    try:
        with rasterio.open(dem_path) as dem:
            tr = Transformer.from_crs(crs, dem.crs, always_xy=True).transform
            u, _ = frame(phi)
            pts = [tr(base[0]+k*s*u[0], base[1]+k*s*u[1]) for s in (0., L)]
            z = [v[0] for v in dem.sample(pts)]
            if any(not np.isfinite(x) or x < -1000 for x in z): return None
            return (z[1]-z[0])/L if L > 1 else 0.
    except Exception:
        return None


# ---------------------------------------------------------------- detections: tile lookup, merging
def load_detections(path, tiles):
    """Find each detection's tile: the tile named in 'tile' that contains the box centre; otherwise the tile of
    any survey containing it with the centre furthest from the tile edge (tile names repeat across folders)."""
    g = json.loads(Path(path).read_text())
    by_crs = defaultdict(list)
    for i, t in enumerate(tiles): by_crs[t.crs].append(i)
    arrs = {c: (np.array(ix), np.array([tiles[i].bounds for i in ix])) for c, ix in by_crs.items()}
    tfs = {c: Transformer.from_crs(4326, c, always_xy=True).transform for c in by_crs}
    dets = []
    for n, f in enumerate(g['features']):
        p = f['properties']; ring = f['geometry']['coordinates'][0]
        lon = p.get('centre_lon'); lat = p.get('centre_lat')
        if lon is None or lat is None:
            lon = float(np.mean([c[0] for c in ring[:-1]])); lat = float(np.mean([c[1] for c in ring[:-1]]))
        best = None
        for c, (ix, B) in arrs.items():
            x, y = tfs[c](lon, lat)
            inside = (B[:, 0] <= x) & (B[:, 2] >= x) & (B[:, 1] <= y) & (B[:, 3] >= y)
            for j in np.where(inside)[0]:
                i = int(ix[j]); m = min(x-B[j, 0], B[j, 2]-x, y-B[j, 1], B[j, 3]-y)
                named = tiles[i].name == p.get('tile')
                key = (named, m)
                if best is None or key > best[0]: best = (key, i)
        dets.append(dict(i=n, feature=f, props=p, tile=best[1] if best else None, lonlat=(lon, lat)))
    return g, dets


def merge_detections(dets, tiles, surveys):
    """Merge detections of one object seen in several tiles of the same survey. One-to-one: at most one detection per
    tile per object; masts/tanks merge if their boxes overlap (IoU >= 0.3), their centres are within 3 m, or both are
    cut by the shared tile edge (touching boxes, gap <= 1 m); substations merge if their boxes overlap or touch."""
    tfs = {}
    for d in dets:
        if d['tile'] is None: d['box'] = None; continue
        t = tiles[d['tile']]
        if t.crs not in tfs: tfs[t.crs] = Transformer.from_crs(4326, t.crs, always_xy=True).transform
        xs, ys = tfs[t.crs](*np.array(d['feature']['geometry']['coordinates'][0]).T)
        d['box'] = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))); d['survey'] = t.survey
    objs = []
    by = defaultdict(list)
    for d in dets:
        if d['box'] is not None: by[d['survey']].append(d)
        else: objs.append([d])
    for skey, ds in by.items():
        sv = surveys[skey]
        if not ds: continue
        k = ground_scale(sv.crs, ds[0]['box'][0], ds[0]['box'][1])
        pairs = []
        for a in range(len(ds)):
            for b in range(a+1, len(ds)):
                A, Bd = ds[a], ds[b]
                if A['tile'] == Bd['tile']: continue
                ga, gb = group_of(A['props'].get('cls')), group_of(Bd['props'].get('cls'))
                if ga != gb: continue
                ba, bb = A['box'], Bd['box']
                gapx = max(0., max(ba[0], bb[0])-min(ba[2], bb[2]))/k; gapy = max(0., max(ba[1], bb[1])-min(ba[3], bb[3]))/k
                if gapx > 3 or gapy > 3: continue
                ix = max(0., min(ba[2], bb[2])-max(ba[0], bb[0])); iy = max(0., min(ba[3], bb[3])-max(ba[1], bb[1]))
                inter = ix*iy; union = (ba[2]-ba[0])*(ba[3]-ba[1])+(bb[2]-bb[0])*(bb[3]-bb[1])-inter
                iou = inter/union if union > 0 else 0.
                cdist = math.hypot((ba[0]+ba[2]-bb[0]-bb[2])/2, (ba[1]+ba[3]-bb[1]-bb[3])/2)/k
                cut = edge_cut(ba, bb, tiles[A['tile']].bounds, tiles[Bd['tile']].bounds, k)
                if ga == 'substation':
                    ok = gapx <= 1 and gapy <= 1; strength = 1+iou
                else:
                    ok = iou >= 0.3 or cdist <= 3 or cut; strength = max(iou, 1-cdist/10, 0.5 if cut else 0)
                if ok: pairs.append((strength, a, b, 'cut' if cut and iou < 0.3 else 'overlap'))
        parent = list(range(len(ds))); members = {i: {i} for i in range(len(ds))}; reason = defaultdict(set)

        def find(i):
            while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for strength, a, b, why in sorted(pairs, reverse=True):
            ra, rb = find(a), find(b)
            if ra == rb: continue
            ta = {ds[i]['tile'] for i in members[ra]}; tb = {ds[i]['tile'] for i in members[rb]}
            if ta & tb: continue                       # never two detections of one tile in one object
            if group_of(ds[a]['props'].get('cls')) != 'substation':
                U = members[ra] | members[rb]
                bx = union_box([ds[i]['box'] for i in U])
                if max(bx[2]-bx[0], bx[3]-bx[1])/k > 70: continue
            parent[rb] = ra; members[ra] |= members.pop(rb); reason[ra] |= reason.pop(rb, set()) | {why}
        for r, m in members.items():
            grp = [ds[i] for i in sorted(m)]
            for g in grp: g['merge_reason'] = sorted(reason.get(r, set()))
            objs.append(grp)
    return objs


def union_box(bs):
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def edge_cut(ba, bb, ta, tb, k, tol=1.0):
    """Both boxes touch the shared edge of their two tiles (within tol m) and face each other across it."""
    t = tol*k
    for axis in (0, 1):
        lo, hi = axis, axis+2
        for A, B, TA, TB in ((ba, bb, ta, tb), (bb, ba, tb, ta)):
            # A's tile ends where B's tile starts along this axis
            if abs(TA[hi]-TB[lo]) < 3*k and abs(A[hi]-TA[hi]) <= t and abs(B[lo]-TB[lo]) <= t:
                o = 1-axis   # other axis: extents must overlap
                if min(A[o+2], B[o+2])-max(A[o], B[o]) > -t: return True
    return False


def edge_incomplete(box, tile, sv, k):
    """Box touches an edge of its tile and no tile of the same survey continues the imagery beyond that edge."""
    tb = tile.bounds; t = 0.75*k
    probes = []
    if box[0]-tb[0] <= t: probes += [(tb[0]-1.0*k, y) for y in np.linspace(box[1], box[3], 3)]
    if tb[2]-box[2] <= t: probes += [(tb[2]+1.0*k, y) for y in np.linspace(box[1], box[3], 3)]
    if box[1]-tb[1] <= t: probes += [(x, tb[1]-1.0*k) for x in np.linspace(box[0], box[2], 3)]
    if tb[3]-box[3] <= t: probes += [(x, tb[3]+1.0*k) for x in np.linspace(box[0], box[2], 3)]
    return any(not sv.covered(x, y) for x, y in probes)


# ---------------------------------------------------------------- main
def at_least_30(res):
    """'yes' / 'no' / 'uncertain' for 'obstacle is at least 30 m'. Missing a tall obstacle is the costly error, so
    'no' needs the upper end of the band below 30 m, a clear shadow direction and no flag that could hide a longer
    shadow; a truncated shadow is a lower bound and can only give 'yes'."""
    H, sd = res.get('height'), res.get('sd')
    if res['method'] != 'shadow' or H is None: return 'uncertain'
    fl = set(res['flags'])
    if 'truncated' in fl:
        return 'yes' if H-BAND*sd >= 30 else 'uncertain'
    if H-BAND*sd >= 30: return 'yes'
    if ALLOW_NO and H+BAND*sd < 30 and res.get('margin', 0.) >= NO_MARGIN and not (fl & NO_BLOCKERS): return 'no'
    return 'uncertain'


def consensus_jobs(jobs, results, surveys):
    """Pass 2 jobs: each object with >= CONS_MIN other objects of the same survey within CONSENSUS_KM gets the mean of
    their normalised direction-score curves as a soft prior (objects photographed minutes apart share the sun)."""
    curves = {}
    for j in jobs:
        c = results.get(j['obj_id'], {}).get('curve')
        if c is not None and c.max() > 0:
            n = ndi.gaussian_filter1d(c/c.max(), 2., mode='wrap'); n = np.clip(n-np.median(n[n > 0]) if (n > 0).any() else n, 0, None)
            if n.max() > 0: curves[j['obj_id']] = n/n.max()
    by = defaultdict(list)
    for j in jobs:
        if j['obj_id'] in curves: by[j['survey']].append(j)
    redo = []
    for j in jobs:
        c = ((j['box'][0]+j['box'][2])/2, (j['box'][1]+j['box'][3])/2)
        k = ground_scale(surveys[j['survey']].crs, *c)
        near = [curves[o['obj_id']] for o in by.get(j['survey'], []) if o['obj_id'] != j['obj_id'] and
                math.hypot((o['box'][0]+o['box'][2])/2-c[0], (o['box'][1]+o['box'][3])/2-c[1])/k <= CONSENSUS_KM*1000]
        if len(near) < CONS_MIN: continue
        m = ndi.gaussian_filter1d(np.mean(near, 0), 2., mode='wrap')
        if m.max() <= 0: continue
        r = results.get(j['obj_id'], {})
        redo.append(dict(j, consensus=m/m.max(), consensus_n=len(near), first_phi=r.get('shadow_az')))
    return redo


_G = {}


def _init(surveys, hists, dem):
    import warnings
    warnings.filterwarnings('ignore')
    _G['surveys'] = surveys; _G['hists'] = hists; _G['dem'] = dem
    import atexit
    atexit.register(_close_all)


def _close_all():
    for sv in _G.get('surveys', {}).values(): sv.close()


def _run(job):
    sv = _G['surveys'][job['survey']]
    job = dict(job, survey_obj=sv, dem=_G['dem'])
    hs = [_G['hists'].get(sv.tiles[i].path) for i in job['nbr_tiles']]
    hs = [h/max(h.sum(), 1e-9) for h in hs if h is not None]
    job['hist'] = np.sum(hs, 0) if hs else None
    try:
        r = estimate_one(job)
    except Exception as e:   # never lose an object: fall back to the class prior
        r = dict(flags=['error:'+type(e).__name__], method='class_prior', base_xy=None)
    r['nbr_hist'] = job['hist']
    return job['obj_id'], r


def run(detections, imagery, out_path, report_path=None, workers=None, review_dir=None, dem=None, log=print):
    t0 = time.time()
    tiles = index_tiles(imagery)
    if not tiles: sys.exit('no georeferenced .tif tiles found under '+str(imagery))
    by = defaultdict(list)
    for t in tiles: by[t.survey].append(t)
    surveys = {k: Survey(k, v) for k, v in by.items()}
    log(f'{len(tiles)} tiles in {len(surveys)} survey(s) [{time.time()-t0:.0f}s]')
    gj, dets = load_detections(detections, tiles)
    objs = merge_detections(dets, tiles, surveys)
    n_merged = sum(1 for o in objs if len(o) > 1)
    log(f'{len(dets)} detections -> {len(objs)} objects ({n_merged} merged across tiles; {sum(d["tile"] is None for d in dets)} without imagery)')
    # survey-local tile index for jobs
    tindex = {}
    for k_, sv in surveys.items():
        for i, t in enumerate(sv.tiles): tindex[t.path] = (k_, i)
    jobs, need = [], set()
    for oid, grp in enumerate(objs):
        if grp[0]['tile'] is None: continue
        sv = surveys[grp[0]['survey']]; box = union_box([g['box'] for g in grp])
        best = max(grp, key=lambda g: g['props'].get('score', 0) or 0)
        own = [tindex[tiles[g['tile']].path][1] for g in grp]
        tb = sv.B[own[0]]; size = max(tb[2]-tb[0], tb[3]-tb[1])
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        nbr = sv.tiles_in((cx-1.6*size, cy-1.6*size, cx+1.6*size, cy+1.6*size))
        nbr = [i for i in nbr if math.hypot((sv.B[i, 0]+sv.B[i, 2])/2-cx, (sv.B[i, 1]+sv.B[i, 3])/2-cy) <= 1.6*size][:12]
        need |= {sv.tiles[i].path for i in nbr}
        jobs.append(dict(obj_id=oid, survey=sv.key, box=box, cls=best['props'].get('cls'), nbr_tiles=nbr, own_tiles=own))
    # others' boxes (for 'overlapping') per survey
    centres = defaultdict(list)
    for j in jobs: centres[j['survey']].append((j['obj_id'], ((j['box'][0]+j['box'][2])/2, (j['box'][1]+j['box'][3])/2)))
    for j in jobs:
        c = ((j['box'][0]+j['box'][2])/2, (j['box'][1]+j['box'][3])/2)
        j['others'] = [p for o, p in centres[j['survey']] if o != j['obj_id'] and math.hypot(p[0]-c[0], p[1]-c[1]) < 600]
    workers = workers or max(1, min(12, (os.cpu_count() or 4)-4))
    crs_of = {t.path: t.crs for t in tiles}
    hists = {}
    with ProcessPoolExecutor(workers) as ex:
        for p, h in ex.map(tile_axis_hist, [(p, crs_of[p]) for p in sorted(need)], chunksize=4):
            hists[p] = h
    log(f'shadow-direction histograms for {len(hists)} tiles [{time.time()-t0:.0f}s]')
    results = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(surveys, hists, dem)) as ex:
        for n, (oid, r) in enumerate(ex.map(_run, jobs, chunksize=1)):
            results[oid] = r
            if (n+1) % 50 == 0: log(f'  {n+1}/{len(jobs)} objects [{time.time()-t0:.0f}s]')
        # pass 2: neighbourhood consensus (soft prior from nearby objects' direction-score curves)
        redo = consensus_jobs(jobs, results, surveys)
        if redo:
            log(f'  re-measuring {len(redo)} objects within their neighbourhood shadow direction')
            for oid, r in ex.map(_run, redo, chunksize=1):
                old = results[oid]
                r['first_pass'] = dict(method=old['method'], height=old.get('height'), shadow_az=old.get('shadow_az'))
                results[oid] = r
    feats = []
    for oid, grp in enumerate(objs):
        best = max(grp, key=lambda g: g['props'].get('score', 0) or 0)
        props = dict(best['props'])
        r = results.get(oid, dict(flags=['no_imagery'], method='class_prior', base_xy=None))
        geom = best['feature']['geometry']
        if len(grp) > 1:
            sv = surveys[grp[0]['survey']]; bx = union_box([g['box'] for g in grp])
            to_ll = Transformer.from_crs(sv.crs, 4326, always_xy=True).transform
            ring = [to_ll(bx[0], bx[3]), to_ll(bx[2], bx[3]), to_ll(bx[2], bx[1]), to_ll(bx[0], bx[1])]; ring.append(ring[0])
            geom = dict(type='Polygon', coordinates=[[[round(x, 7), round(y, 7)] for x, y in ring]])
            k = ground_scale(sv.crs, (bx[0]+bx[2])/2, (bx[1]+bx[3])/2)
            props['width_m'] = round((bx[2]-bx[0])/k, 1); props['height_m'] = round((bx[3]-bx[1])/k, 1)   # box size
            props['score'] = max(g['props'].get('score', 0) or 0 for g in grp)
            props['centre_lon'], props['centre_lat'] = [round(v, 7) for v in to_ll((bx[0]+bx[2])/2, (bx[1]+bx[3])/2)]
        flags = list(r.get('flags', []))
        if grp[0]['tile'] is not None:
            sv = surveys[grp[0]['survey']]; bx = union_box([g['box'] for g in grp])
            k = ground_scale(sv.crs, bx[0], bx[1])
            if any(edge_incomplete(g['box'], tiles[g['tile']], sv, k) for g in grp): flags.append('edge_incomplete')
        else:
            flags.append('no_imagery')
        method = r['method']
        call = at_least_30(dict(r, flags=flags)) if method == 'shadow' else 'uncertain'
        if method == 'shadow' and r['height'] < MIN_PLAUSIBLE_M: flags.append('shadow_implausibly_short')   # failed tip (heights-v3)
        clear = (method == 'shadow' and 'truncated' not in flags and 'capture_date_uncertain' not in flags
                 and 'shadow_implausibly_short' not in flags and (r.get('margin') or 0.) >= CLEAR_MARGIN)
        if method == 'shadow' and (clear or call == 'yes'):
            H, sd = r['height'], r['sd']
        else:
            H, sd = class_prior(props.get('cls'))
            if method == 'shadow':      # read, but not clear enough to beat the class prior
                method = 'class_prior'; flags.append('shadow_not_clear')
                props['shadow_height_m'], props['shadow_height_sd_m'] = round(r['height'], 1), round(r['sd'], 1)
            elif 'no_imagery' not in flags and not any(f.startswith('shadow') or f in ('sun_too_low', 'no_capture_date') for f in flags):
                flags.append('shadow_unreadable')
        props.update(obstacle_height_m=round(H, 1), obstacle_height_sd_m=round(sd, 1), height_method=method,
                     height_flags=sorted(set(flags)), at_least_30m=call,
                     sun_elevation_deg=round(r['el'], 2) if r.get('el') is not None else None,
                     sun_azimuth_deg=round(r['az'], 1) if r.get('az') is not None else None,
                     shadow_length_m=round(r['L'], 2) if r.get('L') is not None else None,
                     source_tiles=sorted({tiles[g['tile']].name if g['tile'] is not None else str(g['props'].get('tile')) for g in grp}),
                     source_tile_paths=sorted({tiles[g['tile']].path for g in grp if g['tile'] is not None}),
                     survey_id=surveys[grp[0]['survey']].tiles[0].survey_id if grp[0]['tile'] is not None else None,
                     capture_date=surveys[grp[0]['survey']].date if grp[0]['tile'] is not None else None,
                     merged_detections=len(grp), height_version=VERSION)
        if len(grp) > 1:
            props['merged_from'] = [dict(tile=g['props'].get('tile'), cls=g['props'].get('cls'), score=g['props'].get('score'),
                                         detector_score=g['props'].get('detector_score'), checker_probability=g['props'].get('checker_probability'))
                                    for g in grp]
            props['merge_reason'] = grp[0].get('merge_reason', [])
        if r.get('base_lonlat'):
            props['base_lon'], props['base_lat'] = round(r['base_lonlat'][0], 7), round(r['base_lonlat'][1], 7)
        else:
            props['base_lon'], props['base_lat'] = props.get('centre_lon'), props.get('centre_lat')
        if r.get('tip_xy') and grp[0]['tile'] is not None:
            to_ll = Transformer.from_crs(surveys[grp[0]['survey']].crs, 4326, always_xy=True).transform
            props['shadow_tip_lon'], props['shadow_tip_lat'] = [round(v, 7) for v in to_ll(*r['tip_xy'])]
        if r.get('sun_time'): props['sun_time_estimate'] = r['sun_time']
        if r.get('candidates'): props['shadow_candidates'] = r['candidates']   # [shadow azimuth, height m, score], best first
        if r['method'] == 'shadow':
            props['shadow_quality'] = dict(evidence=round(r['evidence'], 2), fill=round(r['fill'], 3),
                                           margin=round(r['margin'], 3) if r.get('margin') is not None else None)
        feats.append(dict(type='Feature', geometry=geom, properties=props))
        if review_dir and grp[0]['tile'] is not None:
            props['_review'] = dict(survey=grp[0]['survey'], box=union_box([g['box'] for g in grp]), res=r)
    # same-tile near-duplicates (detect.py keeps boxes of one object with IoU < 0.5, often with different classes):
    # not merged (that would change alert counts), but linked: same survey, compatible class, and one box's centre
    # inside the other box or centres within 3 m
    boxes = {}
    for n, grp in enumerate(objs):
        if grp[0]['tile'] is not None: boxes[n] = (grp[0]['survey'], union_box([g['box'] for g in grp]), group_of(feats[n]['properties'].get('cls')))
    links = defaultdict(list); keys = sorted(boxes)
    for a_i, a in enumerate(keys):
        sa, ba, ga = boxes[a]; ca = ((ba[0]+ba[2])/2, (ba[1]+ba[3])/2); k = ground_scale(surveys[sa].crs, *ca)
        for b in keys[a_i+1:]:
            sb, bb, gb = boxes[b]
            if sb != sa or gb != ga or ga == 'substation': continue
            cb = ((bb[0]+bb[2])/2, (bb[1]+bb[3])/2)
            if abs(ca[0]-cb[0]) > 40*k or abs(ca[1]-cb[1]) > 40*k: continue
            inside = (bb[0] <= ca[0] <= bb[2] and bb[1] <= ca[1] <= bb[3]) or (ba[0] <= cb[0] <= ba[2] and ba[1] <= cb[1] <= ba[3])
            if inside or math.hypot(ca[0]-cb[0], ca[1]-cb[1])/k <= 3: links[a].append(b); links[b].append(a)
    for n, f in enumerate(feats):
        f['properties']['feature_index'] = n
        if links.get(n): f['properties']['possible_same_object_as'] = sorted(links[n])
    n_linked = sum(1 for n in links if links[n])
    out = {k: v for k, v in gj.items() if k != 'features'}
    out['height_estimation'] = dict(version=VERSION, imagery=str(imagery), detections=str(detections), objects=len(feats),
                                    merged_objects=n_merged, input_detections=len(dets))
    review = [f['properties'].pop('_review', None) for f in feats]
    out['features'] = feats
    Path(out_path).write_text(json.dumps(out))
    summ = summary(feats, n_merged, len(dets), time.time()-t0); summ['linked_possible_duplicates'] = n_linked
    log(json.dumps(summ))
    if report_path: Path(report_path).write_text(json.dumps(summ, indent=1))
    if review_dir:
        render_reviews(feats, review, surveys, review_dir)
    return out, summ


def summary(feats, n_merged, n_dets, secs):
    from collections import Counter
    P = [f['properties'] for f in feats]
    return dict(input_detections=n_dets, objects=len(P), merged_objects=n_merged,
                method=dict(Counter(p['height_method'] for p in P)), at_least_30m=dict(Counter(p['at_least_30m'] for p in P)),
                flags=dict(Counter(fl for p in P for fl in p['height_flags'])),
                shadow_heights_by_class={c: dict(n=len(v), median_m=round(float(np.median(v)), 1)) for c in sorted({p.get('cls') for p in P})
                                         for v in [[p['obstacle_height_m'] for p in P if p.get('cls') == c and p['height_method'] == 'shadow']] if v},
                seconds=round(secs, 1))


def render_reviews(feats, review, surveys, outdir, limit=400):
    from PIL import Image, ImageDraw
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for n, (f, rv) in enumerate(zip(feats, review)):
        if rv is None or n >= limit: continue
        sv = surveys[rv['survey']]; r = rv['res']; box = rv['box']
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2; k = ground_scale(sv.crs, cx, cy)
        pts = [(cx, cy)] + ([r['tip_xy']] if r.get('tip_xy') else [])
        L = max(25., max(math.hypot(p[0]-cx, p[1]-cy)/k for p in pts)+12)
        b = (cx-k*L, cy-k*L, cx+k*L, cy+k*L); res = max(0.05, 2*L/900)*k
        rgb, _ = sv.read(b, res)
        im = Image.fromarray(np.clip(np.moveaxis(rgb, 0, -1), 0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
        px = lambda x, y: ((x-b[0])/res, (b[3]-y)/res)
        dr.rectangle([*px(box[0], box[3]), *px(box[2], box[1])], outline=(255, 255, 0), width=2)
        for tl in sv.tiles_in(b):
            tb = sv.B[tl]; dr.rectangle([*px(tb[0], tb[3]), *px(tb[2], tb[1])], outline=(0, 160, 255), width=1)
        if r.get('base_xy') and r.get('tip_xy'):
            dr.line([px(*r['base_xy']), px(*r['tip_xy'])], fill=(255, 0, 0), width=2)
            x, y = px(*r['base_xy']); dr.ellipse([x-6, y-6, x+6, y+6], outline=(0, 255, 0), width=2)
        p = f['properties']
        dr.rectangle([0, 0, im.width, 30], fill=(0, 0, 0))
        dr.text((4, 2), f"{p.get('cls')} score {p.get('score')}: {p['obstacle_height_m']} +- {p['obstacle_height_sd_m']} m ({p['height_method']}) >=30: {p['at_least_30m']}", fill=(255, 255, 255))
        dr.text((4, 16), f"sun el {p['sun_elevation_deg']} az {p['sun_azimuth_deg']} L {p.get('shadow_length_m')} flags {','.join(p['height_flags'])} tiles {len(p['source_tiles'])}", fill=(255, 255, 0))
        im.save(outdir/f"{n:04d}_{str(p.get('cls')).replace(' ', '_')}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections', type=Path); ap.add_argument('imagery', type=Path); ap.add_argument('output', type=Path)
    ap.add_argument('--report', type=Path); ap.add_argument('--workers', type=int)
    ap.add_argument('--review', type=Path, help='write one PNG per object (box yellow, tiles blue, base green, shadow red)')
    ap.add_argument('--dem', type=Path, help='optional terrain model GeoTIFF for slope correction (not downloaded)')
    a = ap.parse_args()
    run(a.detections, a.imagery, a.output, a.report, a.workers, a.review, str(a.dem) if a.dem else None,
        log=lambda *x: print(*x, flush=True))


if __name__ == '__main__':
    main()
