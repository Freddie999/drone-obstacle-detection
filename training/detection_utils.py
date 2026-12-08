"""Geometry shared by crop preparation, augmentation and tiled inference."""
import copy
import math
import random
from PIL import Image, ImageEnhance


def xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def box_iou(a, b):
    inter = overlap(a, b)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.


def windows(width, height, size=1024, overlap_fraction=.25, valid_region=None):
    """Deterministic edge-complete grid, using only valid (unpadded) source pixels."""
    if not size > 0 or not 0 <= overlap_fraction < 1:
        raise ValueError('Invalid tile size/overlap')
    left, top, right, bottom = valid_region or [0, 0, width, height]
    def starts(lo, hi):
        last = max(lo, hi-size)
        values = list(range(lo, last+1, max(1, round(size*(1-overlap_fraction)))))
        if values[-1] != last: values.append(last)
        return values
    return [[x, y, min(right, x+size), min(bottom, y+size)]
            for y in starts(top, bottom) for x in starts(left, right)]


def load_image(record, mask_ignored=False):
    """mask_ignored (training only): black out the record's ignore regions, like image padding, so objects
    that are neither confirmed obstacles nor background give no training signal."""
    with Image.open(record['file_name']) as src:
        image = src.convert('RGB')
    if record.get('crop_xyxy'):
        image = image.crop(record['crop_xyxy'])
    if mask_ignored and record.get('ignore_regions'):
        from PIL import ImageDraw
        draw = ImageDraw.Draw(image)
        for x0, y0, x1, y1 in record['ignore_regions']: draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    return image


def points_at(box, target, margin=0., max_loose=None):
    """How a detection box relates to a target box (a labelled obstacle or an ignore region).
    'tight': the detection's centre is inside the target grown by 25% (at least `margin` pixels), or IoU >= 0.3.
    'loose': the detection only contains the target's centre. A detection longer than `max_loose` pixels
             (40 m on a whole scene) does not count; when the scale is unknown the limit is 4x the target's size.
    None: unrelated."""
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    mx = max(.25*(target[2]-target[0]), margin); my = max(.25*(target[3]-target[1]), margin)
    if (target[0]-mx <= cx <= target[2]+mx and target[1]-my <= cy <= target[3]+my) or box_iou(box, target) >= .3: return 'tight'
    limit = max_loose if max_loose is not None else 4*max(target[2]-target[0], target[3]-target[1])
    if max(box[2]-box[0], box[3]-box[1]) > limit: return None
    tx, ty = (target[0]+target[2])/2, (target[1]+target[3])/2
    return 'loose' if box[0] <= tx <= box[2] and box[1] <= ty <= box[3] else None


def on_ignore_region(box, regions, metres_per_px=None, coverage=.5):
    """Is this detection on an ignore region: mostly covered by one, or pointing at one by the same rule that
    decides whether a detection finds a labelled obstacle (points_at)?"""
    margin = 2/metres_per_px if metres_per_px else 0.; loose = 40/metres_per_px if metres_per_px else None
    area = max(1e-6, (box[2]-box[0])*(box[3]-box[1]))
    return any(overlap(box, r)/area >= coverage or points_at(box, r, margin, loose) for r in regions)


def drop_ignored(detections, record, coverage=.5, metres_per_px=None):
    """Remove detections that sit on an ignore region (see on_ignore_region), so a box drawn a little
    differently from the region is still treated as the same object."""
    regions = record.get('ignore_regions') or []
    if not regions: return detections
    return [d for d in detections if not on_ignore_region(d[1], regions, metres_per_px, coverage)]


def zoom(image, anns, scale, offset=(.5, .5)):
    """Zoom by `scale` keeping the image size: >1 zooms in, <1 zooms out (black border, like padding).
    The view window is placed so every box stays whole; if no such window exists, nothing changes.
    Boxes marked `ignore` (ignore regions carried as boxes) move with the image and are clipped to it,
    but do not constrain the window."""
    W, H = image.size; cw, ch = W / scale, H / scale
    boxes = [xyxy(a['bbox']) for a in anns]
    whole = [b for a, b in zip(anns, boxes) if not a.get('ignore')]
    window = []
    for size, view, lo_edge, hi_edge, u in ((W, cw, 0, 2, offset[0]), (H, ch, 1, 3, offset[1])):
        lo = max(min(0, size - view), max([b[hi_edge] for b in whole], default=0) - view)
        hi = min(max(0, size - view), min([b[lo_edge] for b in whole], default=size))
        if lo > hi + 1e-6: return image, anns, 1.
        window.append(lo + (hi - lo) * u)
    ox, oy = window
    image = image.transform((W, H), Image.Transform.EXTENT, (ox, oy, ox + cw, oy + ch), Image.Resampling.BILINEAR)
    for a, (x0, y0, x1, y1) in zip(anns, boxes):
        x0, x1 = [min(W, max(0, (v - ox) * scale)) for v in (x0, x1)]
        y0, y1 = [min(H, max(0, (v - oy) * scale)) for v in (y0, y1)]
        a['bbox'] = [x0, y0, x1 - x0, y1 - y0]
    return image, anns, scale


def shift_crop(image, anns, fraction, valid=None, rng=None, sentinel=None, min_visible=.8):
    """A square window `fraction` of the scene's side, cut at a random place and kept at the same scale.

    Scenes were downloaded centred on an obstacle, so a detector trained on whole scenes learns to expect one
    in the middle of every picture (found 2026-11-25). In a random window the obstacle lands anywhere.
    A box at least `min_visible` inside the window is kept, clipped; the visible part of a box cut more than
    that becomes an ignore box (category `sentinel`, 'ignore': True), or is dropped when sentinel is None.
    Returns the window image, its annotations and the window side in source pixels."""
    rng = rng or random
    W, H = image.size; left, top, right, bottom = [round(v) for v in (valid or (0, 0, W, H))]
    side = max(32, round(fraction*min(right-left, bottom-top)))
    x = rng.randint(left, max(left, right-side)); y = rng.randint(top, max(top, bottom-side)); q = (x, y, x+side, y+side); out = []
    for a in anns:
        b = xyxy(a['bbox']); seen = overlap(b, q)
        if not seen: continue
        z = [max(b[0], q[0])-x, max(b[1], q[1])-y, min(b[2], q[2])-x, min(b[3], q[3])-y]; w, h = z[2]-z[0], z[3]-z[1]
        if a.get('ignore'):
            if min(w, h) >= 1: out.append(dict(a, bbox=[z[0], z[1], w, h], area=w*h))
        elif seen/max(1e-6, a['bbox'][2]*a['bbox'][3]) < min_visible or min(w, h) < 2:
            if sentinel is not None and min(w, h) >= 1: out.append({'bbox': [z[0], z[1], w, h], 'category_id': sentinel, 'area': w*h, 'iscrowd': 0, 'ignore': True})
        else: out.append(dict(a, bbox=[z[0], z[1], w, h], area=w*h))
    return image.crop(q), out, side


def augment_image(image, annotations, mode='flip', rng=None, operations=None, scale_jitter=0.):
    """All boxes transformed with image; only exact 90-degree rotations, no cut corners.
    scale_jitter j: random zoom, log-uniform in [1/(1+j), 1+j], applied to aerial/flip modes."""
    rng = rng or random
    anns = copy.deepcopy(annotations)
    if mode not in ('none', 'flip', 'aerial'): raise ValueError(mode)
    if operations is None and scale_jitter and mode != 'none':
        # Drawn first and only when enabled, so runs without zoom keep their random sequence.
        zoom_ops = {'scale': math.exp(rng.uniform(-math.log1p(scale_jitter), math.log1p(scale_jitter))),
                    'scale_offset': (rng.random(), rng.random())}
    else: zoom_ops = {}
    operations = operations if operations is not None else {
        **zoom_ops,
        'hflip': mode != 'none' and rng.random() < .5,
        'vflip': mode == 'aerial' and rng.random() < .5,
        'turns': rng.randrange(4) if mode == 'aerial' else 0,
        'brightness': rng.uniform(.85, 1.15) if mode == 'aerial' else 1.,
        'contrast': rng.uniform(.85, 1.15) if mode == 'aerial' else 1.,
    }
    if operations.get('scale', 1.) != 1.:
        image, anns, _ = zoom(image, anns, operations['scale'], operations.get('scale_offset', (.5, .5)))
    if operations.get('hflip'):
        for a in anns:
            x,y,w,h=a['bbox']; a['bbox']=[image.width-x-w,y,w,h]
        image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if operations.get('vflip'):
        for a in anns:
            x,y,w,h=a['bbox']; a['bbox']=[x,image.height-y-h,w,h]
        image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for _ in range(operations.get('turns', 0) % 4):
        for a in anns:
            x,y,w,h=a['bbox']; a['bbox']=[y,image.width-x-w,h,w]
        image=image.transpose(Image.Transpose.ROTATE_90)
    image=ImageEnhance.Brightness(image).enhance(operations.get('brightness',1.))
    image=ImageEnhance.Contrast(image).enhance(operations.get('contrast',1.))
    for a in anns: a['area']=a['bbox'][2]*a['bbox'][3]
    return image,anns


def nms(detections, threshold=.5):
    """Class-aware, score-ordered NMS in original parent-image coordinates."""
    import numpy as np
    kept=[]
    for label in sorted({d[0] for d in detections}):
        group=sorted([d for d in detections if d[0]==label],key=lambda d:-d[2]);b=np.asarray([d[1] for d in group]);order=np.arange(len(group));areas=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
        while len(order):
            i=order[0];kept.append(group[i]);rest=order[1:]
            wh=np.maximum(0,np.minimum(b[i,2:],b[rest,2:])-np.maximum(b[i,:2],b[rest,:2]));inter=wh[:,0]*wh[:,1]
            order=rest[inter/np.maximum(areas[i]+areas[rest]-inter,1e-12)<=threshold]
    return sorted(kept,key=lambda d:-d[2])


def inner_edge_cut(box, crop, region, margin):
    """True if a tile detection touches a tile edge that lies inside the scene: the object is
    probably cut by the tile, and the neighbouring tile or the full-scene pass sees it whole."""
    x, y, x2, y2 = crop
    return ((x > region[0] and box[0] <= x + margin) or (y > region[1] and box[1] <= y + margin) or
            (x2 < region[2] and box[2] >= x2 - margin) or (y2 < region[3] and box[3] >= y2 - margin))


def predict_image(model, processor, record, tile_size=0, tile_overlap=.25, nms_iou=.5, floor=.001, edge_margin=None):
    import torch
    image=load_image(record); device=next(model.parameters()).device
    crops=windows(image.width,image.height,tile_size,tile_overlap,record.get('valid_region')) if tile_size else [[0,0,image.width,image.height]]
    if tile_size:
        # Also inspect the full valid scene: tank groups and substations can exceed a tile.
        context=list(record.get('valid_region',[0,0,image.width,image.height]))
        if context not in crops:crops.append(context)
    region=list(record.get('valid_region',[0,0,image.width,image.height]))
    output=[]
    with torch.no_grad():
        for x,y,x2,y2 in crops:
            crop=image.crop((x,y,x2,y2)); inputs=processor(images=crop,return_tensors='pt').to(device)
            pred=processor.post_process_object_detection(model(**inputs),threshold=floor,
                    target_sizes=torch.tensor([[crop.height,crop.width]],device=device))[0]
            for label,b,s in zip(pred['labels'].cpu().tolist(),pred['boxes'].cpu().tolist(),pred['scores'].cpu().tolist()):
                b=[max(0,min(crop.width,b[0]))+x,max(0,min(crop.height,b[1]))+y,
                   max(0,min(crop.width,b[2]))+x,max(0,min(crop.height,b[3]))+y]
                if edge_margin is not None and inner_edge_cut(b,(x,y,x2,y2),region,edge_margin):continue
                if b[2]>b[0] and b[3]>b[1]:output.append((label,b,s))
    return nms(output,nms_iou)
