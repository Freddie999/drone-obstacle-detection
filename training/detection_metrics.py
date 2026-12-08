"""COCO box AP and score-ordered diagnostic error attribution (validation only)."""
import contextlib, copy, io
from collections import Counter
import numpy as np
import math
from detection_utils import xyxy, box_iou, drop_ignored, points_at, on_ignore_region

FALSE_ALARM_TARGETS = (0.5, 1, 2, 5, 10, 20)   # per km2; the agreed "usable" target is 2 (at most 5)


def scene_km2(im):
    """Ground area of a whole scene from its lon/lat bounds; None when unknown (e.g. a crop)."""
    b = im.get('bounds_lonlat')
    if not b: return None
    lat = math.radians((b[1]+b[3])/2)
    return abs(b[2]-b[0])*111.320*math.cos(lat) * abs(b[3]-b[1])*110.574


SUBSTATION = ('electrical substation', 'electrical_substation')
COVERED = 'covered by a substation the model finds'
AGREED = dict(near_m=12., station_score=.2)   # the two rules the user agreed on 2026-11-25 (see match_locations)
EDGE_PX = 2   # a label box this close to the edge of the scene is cut by it


def metres_per_pixel(im):
    """Ground size of one pixel of a whole scene; None when unknown (e.g. a crop)."""
    area = scene_km2(im)
    if area is None: return None
    v = im.get('valid_region') or [0, 0, im['width'], im['height']]
    return math.sqrt(area*1e6/max(1, (v[2]-v[0])*(v[3]-v[1])))


def match_locations(data, by, floor=.02, substation_zones=False, max_box_m=60., near_m=None, station_score=None):
    """Class-agnostic, location-level matching behind the usable-model target.

    A detection finds an obstacle when it points at it (detection_utils.points_at): its centre is inside the
    obstacle's box grown by 25% (at least 2 m), or IoU >= 0.3, or - for boxes up to 40 m - it contains the
    obstacle's centre. One detection finds every unfound obstacle it points at tightly (two labels on one
    structure are one place to alert on). Further hits on a found obstacle are duplicates, not false alarms.
    Obstacles whose label is cut by the scene edge are optional: not required, and a hit on them is no false
    alarm. Substation boxes and substation predictions are facility context and are left out; a labelled
    substation is already an obstacle zone, so a detection inside one is never a false alarm. With
    substation_zones the obstacles inside a labelled substation (mostly lightning rods) are optional too.
    An annotation may carry `also`: boxes on other parts of the same structure, confirmed by eye (typically the
    head of a leaning mast whose label sits on its base); a detection pointing tightly at one finds the obstacle.
    A detection that finds no obstacle and sits on one of the scene's ignore regions is dropped; labels come
    first, so an ignore region next to an obstacle cannot hide it. Pass the predictions as they are.
    Detections longer than max_box_m metres (other than substations) are dropped first: a scene-sized box
    carries no usable location (None keeps them).

    The reading agreed with the user on 2026-11-25 (AGREED below) adds two rules:
    near_m: a detection that finds no obstacle but lies within near_m metres of a labelled one (its shed, its
        shadow, the ground beside it) is neither a hit nor a false alarm.
    station_score: a substation the model itself reports with at least this score is an obstacle zone like a
        labelled one: detections inside it are not false alarms, and the obstacles inside it are covered by
        the station alert (optional = 'covered by a substation the model finds', counted as found in
        location_metrics' recall_with_covered).

    Returns km2, the obstacles (score = score of the detection that found it, 0 if none; optional = reason or
    None) and the false alarms, highest score first."""
    names = {c['id']: c['name'] for c in data['categories']}; order = [c['id'] for c in data['categories']]
    gt = {}; zones = {}
    for a in data['annotations']:
        if names[a['category_id']] in SUBSTATION: zones.setdefault(a['image_id'], []).append(xyxy(a['bbox'])); continue
        gt.setdefault(a['image_id'], []).append(dict(id=a.get('id'), image_id=a['image_id'], box=xyxy(a['bbox']),
                                                     cls=names[a['category_id']], score=0., optional=None, also=a.get('also') or []))
    objects = []; false_alarms = []; km2 = 0.; unknown_area = 0
    inside = lambda x, y, boxes: any(z[0] <= x <= z[2] and z[1] <= y <= z[3] for z in boxes)
    for im in data['images']:
        mpp = metres_per_pixel(im)
        if mpp is None: unknown_area += 1; continue
        km2 += scene_km2(im); G = gt.get(im['id'], []); Z = zones.get(im['id'], [])
        v = im.get('valid_region') or [0, 0, im['width'], im['height']]
        D = [list(b) for c, b, s in by.get(im['id'], []) if station_score and names[order[c]] in SUBSTATION and s >= station_score]
        gap = lambda a, b: math.hypot(max(b[0]-a[2], a[0]-b[2], 0), max(b[1]-a[3], a[1]-b[3], 0))*mpp
        for o in G:
            q = o['box']
            if q[0] <= v[0]+EDGE_PX or q[1] <= v[1]+EDGE_PX or q[2] >= v[2]-EDGE_PX or q[3] >= v[3]-EDGE_PX: o['optional'] = 'cut by the scene edge'
            elif inside((q[0]+q[2])/2, (q[1]+q[3])/2, D): o['optional'] = COVERED
            elif substation_zones and inside((q[0]+q[2])/2, (q[1]+q[3])/2, Z): o['optional'] = 'inside a labelled substation'
        objects += G
        for c, box, s in sorted(by.get(im['id'], []), key=lambda d: -d[2]):
            if s < floor: break
            if names[order[c]] in SUBSTATION: continue
            if max_box_m and max(box[2]-box[0], box[3]-box[1])*mpp > max_box_m: continue
            hits = [(o, points_at(box, o['box'], 2/mpp, 40/mpp) or ('tight' if any(points_at(box, e, 2/mpp, 40/mpp) == 'tight' for e in o['also']) else None)) for o in G]
            hits = [(o, h) for o, h in hits if h]
            if not hits:
                if inside((box[0]+box[2])/2, (box[1]+box[3])/2, Z+D): continue   # inside an obstacle zone
                if on_ignore_region(box, im.get('ignore_regions') or [], mpp): continue
                if near_m and any(gap(box, o['box']) <= near_m for o in G): continue   # beside a real obstacle
                false_alarms.append(dict(image_id=im['id'], box=list(box), score=s, label=names[order[c]], metres_per_px=mpp)); continue
            new = [o for o, h in hits if h == 'tight' and not o['score']] or [o for o, h in hits if not o['score']][:1]
            for o in new: o['score'] = s; o['found_as'] = names[order[c]]
    false_alarms.sort(key=lambda f: -f['score'])
    return dict(km2=km2, objects=objects, false_alarms=false_alarms, scenes_without_area=unknown_area)


def location_metrics(data, by, floor=.02, substation_zones=False, max_box_m=60., near_m=None, station_score=None):
    """The usable-model target: the share of obstacles found at N false alarms per km2 (see match_locations
    for what counts as found and as a false alarm)."""
    m = match_locations(data, by, floor, substation_zones, max_box_m, near_m, station_score); km2 = m['km2']
    required = [o for o in m['objects'] if not o['optional']]
    total = Counter(o['cls'] for o in required); total['all'] = len(required)
    out = {'area_km2': km2, 'obstacles': total['all'], 'scenes_without_area': m['scenes_without_area'], 'recall_at_false_alarms_per_km2': {},
           'score_threshold_at': {}, 'per_class_recall_at': {}, 'floor': floor, 'matching_rule': 2, 'substation_zones': substation_zones, 'max_box_m': max_box_m,
           'optional_obstacles': dict(Counter(o['optional'] for o in m['objects'] if o['optional']))}
    if not km2 or not total['all']: return out
    # Highest score first; on a tie the false alarm comes first (the cautious reading).
    events = sorted([(o['score'], o['cls']) for o in required if o['score']] + [(f['score'], None) for f in m['false_alarms']],
                    key=lambda e: (-e[0], e[1] is not None))
    hits = Counter(); fa = 0; best = {}
    for s, cls in events:
        if cls is None: fa += 1
        else: hits[cls] += 1; hits['all'] += 1
        for t in FALSE_ALARM_TARGETS:
            if fa/km2 <= t: best[t] = (dict(hits), s)
    covered = sum(o['optional'] == COVERED for o in m['objects']); out['covered_obstacles'] = covered; out['recall_with_covered'] = {}
    for t in FALSE_ALARM_TARGETS:
        h, s = best.get(t, ({}, 1.))
        out['recall_at_false_alarms_per_km2'][str(t)] = h.get('all', 0)/total['all']; out['score_threshold_at'][str(t)] = s
        out['recall_with_covered'][str(t)] = (h.get('all', 0)+covered)/(total['all']+covered)   # covered obstacles count as found
        out['per_class_recall_at'][str(t)] = {k: h.get(k, 0)/n for k, n in total.items() if k != 'all'}
    out['max_recall'] = hits['all']/total['all']; out['false_alarms_per_km2_at_floor'] = fa/km2
    r2, r5 = out['recall_at_false_alarms_per_km2']['2'], out['recall_at_false_alarms_per_km2']['5']
    out['usable_score'] = (r2+r5)/2   # selection metric: mean recall at 2 and 5 false alarms per km2
    out['target'] = 'Usable: recall >= 0.90 at <= 2 false alarms per km2 (5 at most). Scenes are obstacle-centred, so false alarms per km2 read higher than on ordinary ground.'
    return out


def coco_metrics(data, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    dataset=copy.deepcopy({k:data[k] for k in ('images','annotations','categories')});dataset['info']={}
    for a in dataset['annotations']:
        a.setdefault('area',a['bbox'][2]*a['bbox'][3]);a.setdefault('iscrowd',0)
    if not predictions:
        # COCO.loadRes does not accept an empty result list.
        predictions=[{'image_id':data['images'][0]['id'],'category_id':data['categories'][0]['id'],
                      'bbox':[0.,0.,.00001,.00001],'score':0.}]
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset=dataset;gt.createIndex();dt=gt.loadRes(predictions)
        ev=COCOeval(gt,dt,'bbox');ev.params.imgIds=[i['id'] for i in data['images']];ev.evaluate();ev.accumulate();ev.summarize()
    def value(a):
        a=np.asarray(a);valid=a[a>=0];return float(valid.mean()) if valid.size else None
    per={}
    for k,c in enumerate(sorted(data['categories'],key=lambda c:c['id'])):
        per[c['name']]={'ap':value(ev.eval['precision'][:,:,k,0,-1]),'ap50':value(ev.eval['precision'][0,:,k,0,-1]),
                       'recall100':value(ev.eval['recall'][:,k,0,-1]),'support':sum(a['category_id']==c['id'] for a in data['annotations'])}
    return {'map':None if ev.stats[0]<0 else float(ev.stats[0]),'map50':None if ev.stats[1]<0 else float(ev.stats[1]),
            'map75':None if ev.stats[2]<0 else float(ev.stats[2]),'mar100':None if ev.stats[8]<0 else float(ev.stats[8]),
            'per_class':per,'max_detections_per_image':100,'iou_range':[.5,.95],'prediction_floor':.001}


def errors(detections,truth,threshold=.3):
    """Correct matches first, then wrong class, weak overlap, duplicates, background.

    Diagnostic categories depend on IoU thresholds; they are not causal explanations.
    """
    ds=sorted([d for d in detections if d[2]>=threshold],key=lambda d:-d[2]);used=set();left=[];counts=Counter();events=[]
    for label,b,score in ds:
        choices=[(box_iou(b,t),j) for j,(c,t) in enumerate(truth) if c==label and j not in used]
        v,j=max(choices,default=(0,-1))
        if v>=.5:used.add(j);counts['correct']+=1
        else:left.append((label,b,score))
    explained=set()
    for label,b,score in left:
        options=[(box_iou(b,t),j,c) for j,(c,t) in enumerate(truth) if j not in used and j not in explained]
        v,j,c=max(options,default=(0,-1,-1))
        if v>=.5 and c!=label:kind='wrong_class';explained.add(j)
        elif v>=.1:kind='poor_localization';explained.add(j)
        elif any(c==label and box_iou(b,t)>=.5 for c,t in truth):kind='duplicate'
        else:kind='background_or_unlabeled'
        counts[kind]+=1;events.append({'kind':kind,'predicted_class':label,'truth_class':c if j>=0 else None,'iou':v,'score':score,'box':b})
    counts['missed_without_nearby_prediction']=len(truth)-len(used)-len(explained)
    counts['false_negatives']=len(truth)-len(used);counts['false_positives']=len(left)
    return dict(counts),events


def report_metrics(data, prediction_rows, category_ids, thresholds=(.1,.2,.3,.4,.5,.7)):
    # Prediction labels use model indices; JSON category IDs need not be contiguous.
    records={i['id']:i for i in data['images']}
    # Detections on ignore regions (unconfirmed or deliberately unlabelled objects) are neither right nor wrong.
    raw={r['image_id']:r['predictions'] for r in prediction_rows}
    by={r['image_id']:drop_ignored(r['predictions'],records[r['image_id']],metres_per_px=metres_per_pixel(records[r['image_id']])) for r in prediction_rows};gt={i['id']:[] for i in data['images']};idx={v:k for k,v in enumerate(category_ids)}
    for a in data['annotations']:gt[a['image_id']].append((idx[a['category_id']],xyxy(a['bbox'])))
    results=[]
    for iid,ds in by.items():
        for c,b,s in ds:results.append({'image_id':iid,'category_id':category_ids[c],'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'score':s})
    ap=coco_metrics(data,results);summary={};diagnostics=[]
    for t in thresholds:
        counts=Counter()
        for iid,truth in gt.items():
            cnt,ev=errors(by.get(iid,[]),truth,t);counts.update(cnt)
            if t==.3:diagnostics.extend(dict(e,image_id=iid) for e in ev)
        tp=counts['correct'];fp=counts['false_positives'];fn=counts['false_negatives'];p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None
        summary[str(t)]={'precision':p,'recall':r,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'tp':tp,'fp':fp,'fn':fn,'errors':dict(counts)}
    # Facility context must not inflate obstacle performance.
    obstacle_ids={c['id'] for c in data['categories'] if c['name']!='electrical_substation'}
    obstacle_data=dict(data,categories=[c for c in data['categories'] if c['id'] in obstacle_ids],annotations=[a for a in data['annotations'] if a['category_id'] in obstacle_ids])
    obstacle_ap=coco_metrics(obstacle_data,[r for r in results if r['category_id'] in obstacle_ids]) if obstacle_ids else None
    agnostic=Counter()
    for iid,truth in gt.items():
        c,_=errors([(0,b,s) for _,b,s in by.get(iid,[])],[(0,b) for _,b in truth],.3);agnostic.update(c)
    atp=agnostic['correct'];afp=agnostic['false_positives'];afn=agnostic['false_negatives']
    return {'coco':ap,'obstacle_only_coco':obstacle_ap,'location':location_metrics(data,raw),'location_substation_zones':location_metrics(data,raw,substation_zones=True),'thresholds':summary,'error_examples':diagnostics,
            'class_agnostic_at_0_3':{'precision':atp/(atp+afp) if atp+afp else None,'recall':atp/(atp+afn) if atp+afn else None,'counts':dict(agnostic)},
            'images':len(data['images']),'annotations':len(data['annotations']),'note':'IoU error categories are diagnostics; background_or_unlabeled can include missing ground truth. AP computed with low-score predictions, not the selected operating threshold.'}
