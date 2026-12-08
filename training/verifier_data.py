"""Second-stage check, step 1: turn a detector's alerts into full-resolution pictures with a status.

The detector looks at a whole scene shrunk to about 15 cm per pixel. For every alert it raises above --floor
this cuts two square pictures centred on the alert from the full-resolution image: a close view (18 m across,
about 6 cm per pixel) and a wide view (54 m across), both stored at 288 px. The scale is fixed in metres, so
size stays a usable cue. Status of an alert, by the same rule as the scoring (detection_metrics.match_locations):
  obstacle  it points at a labelled obstacle
  zone      inside a labelled substation   (never a false alarm; not used for training)
  ignore    on an ignore region            (never a false alarm; not used for training)
  substation  inside a substation the detector itself reports (score 0.2 or more), or within 20 m outside a
            labelled substation: station steel without a label of its own            (not used for training)
  near      within 12 m of a labelled obstacle without pointing at it: its body, head, a neighbouring pole
            or its shadow, which the label box on the base does not cover            (not used for training)
  other     none of these                  (training: "not an obstacle")
With --label-views every labelled obstacle also gets pictures centred on its own box.

Usage: python verifier_data.py --manifest SCENES.json --predictions predictions.json --output NEW_DIR
           [--floor 0.03] [--label-views] [--one-per-place] [--ids IDS.json] [--reviewed] [--statuses obstacle,other]
--reviewed adds the reviewed real structures (fa-review/real_regions.json) to the ignore regions and the
reviewed extra parts of labelled obstacles (same_parts.json); validation scenes only.
Writes NEW_DIR/items.json (one row per picture pair) and NEW_DIR/pixels.npy (N x 2 x 288 x 288 x 3 bytes; open with
numpy.load(..., mmap_mode='r')).
"""
import argparse, json, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from detection_metrics import metres_per_pixel, SUBSTATION, EDGE_PX
from detection_utils import xyxy, points_at, on_ignore_region, box_iou

SIDE = 288; CLOSE_M = 18.; WIDE_M = 54.; MAX_BOX_M = 60.
NEAR_M = 12.; STATION_EDGE_M = 20.; DETECTED_STATION = .2
REVIEW = Path(__file__).resolve().parent/'experiments/missing-boxes/fa-review'


def scene_items(im, anns, preds, names, floor, label_views, one_per_place=False):
    mpp = metres_per_pixel(im)
    if mpp is None: return []
    G = [dict(id=a['id'], box=xyxy(a['bbox']), cls=names[a['category_id']], also=a.get('also') or []) for a in anns if names[a['category_id']] not in SUBSTATION]
    Z = [xyxy(a['bbox']) for a in anns if names[a['category_id']] in SUBSTATION]
    order = list(names.values()); rows = []
    stations = [b for c, b, s in preds if order[c] in SUBSTATION and s >= DETECTED_STATION]
    gap = lambda b, q: math.hypot(max(q[0]-b[2], b[0]-q[2], 0), max(q[1]-b[3], b[1]-q[3], 0))*mpp
    base = dict(image_id=im['id'], mpp=mpp, group=im.get('geographic_group'))
    for c, box, s in sorted(preds, key=lambda d: -d[2]):
        if s < floor: break
        if order[c] in SUBSTATION or max(box[2]-box[0], box[3]-box[1])*mpp > MAX_BOX_M: continue
        hits = [(o, points_at(box, o['box'], 2/mpp, 40/mpp) or ('tight' if any(points_at(box, e, 2/mpp, 40/mpp) == 'tight' for e in o['also']) else None)) for o in G]
        hits = sorted([(o, h) for o, h in hits if h], key=lambda x: x[1] != 'tight')
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        if hits: status = 'obstacle'
        elif any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in Z): status = 'zone'
        elif on_ignore_region(box, im.get('ignore_regions') or [], mpp): status = 'ignore'
        elif any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in stations) or any(gap(box, z) <= STATION_EDGE_M for z in Z): status = 'substation'
        elif any(gap(box, o['box']) <= NEAR_M for o in G): status = 'near'
        else: status = 'other'
        rows.append(dict(base, source='alert', cls=order[c], box=[round(v, 1) for v in box], score=s, status=status,
                         object_id=hits[0][0]['id'] if hits else None, object_cls=hits[0][0]['cls'] if hits else None))
    if one_per_place:   # overlapping alerts of different classes are one place: keep the highest score
        kept = []
        for r in rows:
            if all(box_iou(r['box'], k['box']) < .5 for k in kept): kept.append(r)
        rows = kept
    if label_views:
        for o in G: rows.append(dict(base, source='label', cls=o['cls'], box=[round(v, 1) for v in o['box']], score=None, status='obstacle', object_id=o['id'], object_cls=o['cls']))
    return rows


def views(image, box, mpp):
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2; out = []
    for metres in (CLOSE_M, WIDE_M):
        h = metres/mpp/2   # PIL fills the part of the window outside the image with black, like scene padding
        out.append(np.asarray(image.crop((round(cx-h), round(cy-h), round(cx+h), round(cy+h))).resize((SIDE, SIDE), Image.Resampling.BICUBIC)))
    return np.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--floor', type=float, default=.03)
    p.add_argument('--label-views', action='store_true'); p.add_argument('--one-per-place', action='store_true', help='keep only the highest-scoring of overlapping alerts (IoU >= 0.5, any class)'); p.add_argument('--ids', type=Path); p.add_argument('--reviewed', action='store_true')
    p.add_argument('--statuses', default='', help='comma-separated statuses to keep, e.g. obstacle,other for training; default all')
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    data = json.loads(args.manifest.read_text()); names = {c['id']: c['name'] for c in data['categories']}
    preds = {r['image_id']: r['predictions'] for r in json.loads(args.predictions.read_text())}
    keep = set(json.loads(args.ids.read_text())) if args.ids else None
    images = [i for i in data['images'] if i['id'] in preds and (keep is None or i['id'] in keep)]
    if args.reviewed:
        extra = json.loads((REVIEW/'real_regions.json').read_text()); also = json.loads((REVIEW/'same_parts.json').read_text())
        images = [dict(i, ignore_regions=list(i.get('ignore_regions') or []) + extra.get(str(i['id']), [])) for i in images]
        data['annotations'] = [dict(a, also=also[str(a['id'])]) if str(a['id']) in also else a for a in data['annotations']]
    by = {}
    for a in data['annotations']: by.setdefault(a['image_id'], []).append(a)
    per_scene = [scene_items(im, by.get(im['id'], []), preds[im['id']], names, args.floor, args.label_views, args.one_per_place) for im in images]
    if args.statuses: per_scene = [[r for r in rows if r['status'] in args.statuses.split(',')] for rows in per_scene]
    items = [r for rows in per_scene for r in rows]; starts = np.cumsum([0]+[len(r) for r in per_scene])
    args.output.mkdir(parents=True)
    pixels = np.lib.format.open_memmap(args.output/'pixels.npy', mode='w+', dtype=np.uint8, shape=(len(items), 2, SIDE, SIDE, 3))
    def fill(k):
        if not per_scene[k]: return
        with Image.open(images[k]['file_name']) as src: image = src.convert('RGB')
        for n, r in enumerate(per_scene[k]): pixels[starts[k]+n] = views(image, r['box'], r['mpp'])
    with ThreadPoolExecutor(6) as ex: list(ex.map(fill, range(len(images))))
    pixels.flush(); (args.output/'items.json').write_text(json.dumps(items))
    from collections import Counter
    print(json.dumps({'scenes': len(images), 'pictures': len(items), 'by status': dict(Counter(f"{r['source']}/{r['status']}" for r in items))}, indent=1))


if __name__ == '__main__': main()
