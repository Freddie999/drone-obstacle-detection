"""Versioned audit merge and crop manifests. No original images or datasets modified."""
import argparse, copy, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from shapely.geometry import box
from shapely.strtree import STRtree
from detection_utils import xyxy, overlap, windows

P=Path(__file__).resolve().parent
SOURCE=P.parent/'expanded-dataset/balanced/reviewed/20261117T235521Z'
AUDIT=P/'runs/expanded-20classes-v3/review/cvat'
ELECTRIC={'high voltage tower','extra high voltage tower','ultra high voltage tower'}

def read(p): return json.loads(p.read_text())
def save(p,x): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def make_crops(data,size=1024):
    by=defaultdict(list)
    for a in data['annotations']:by[a['image_id']].append(a)
    out=dict(info=copy.deepcopy(data['info']),categories=data['categories'],images=[],annotations=[])
    rejected=[];rng=random.Random(42)
    for im in data['images']:
        anns=by[im['id']];v=im['valid_region'];choices=windows(im['width'],im['height'],size,.25,v)
        # Add annotation-centred context windows when fixed windows cut a target.
        for a in anns:
            x,y,w,h=a['bbox'];side=max(size,128*math.ceil((max(w,h)+256)/128))
            left=max(v[0],min(round(x+w/2-side/2),v[2]-side));top=max(v[1],min(round(y+h/2-side/2),v[3]-side))
            choices.append([left,top,min(v[2],left+side),min(v[3],top+side)])
        # A whole valid-region fallback preserves very large groups and crowded instances.
        choices.append(v)
        candidates=[];neg=[]
        for q in dict.fromkeys(tuple(q) for q in choices):
            clipped=[];bad=False
            for a in anns:
                b=xyxy(a['bbox']);area=overlap(b,q)
                if not area: continue
                if area/(a['bbox'][2]*a['bbox'][3])<.8:
                    bad=True;break
                z=[max(b[0],q[0])-q[0],max(b[1],q[1])-q[1],min(b[2],q[2])-max(b[0],q[0]),min(b[3],q[3])-max(b[1],q[1])]
                if min(z[2:])<2:bad=True;break
                clipped.append(dict(a,bbox=z,area=z[2]*z[3],parent_annotation_id=a['id'],truncated=area<a['area']-.01))
            if bad:continue
            (candidates if clipped else neg).append((q,clipped))
        # A starting 1:2 background:positive window cap, from reviewed source scenes.
        rng.shuffle(neg);candidates+=neg[:max(1,math.ceil(len(candidates)/2))]
        if not candidates:rejected.append(im['id']);continue
        for q,aa in candidates:
            iid=len(out['images'])+1;record=dict(im,id=iid,parent_image_id=im['id'],parent_width=im['width'],parent_height=im['height'],crop_xyxy=list(q),width=q[2]-q[0],height=q[3]-q[1],valid_region=[0,0,q[2]-q[0],q[3]-q[1]])
            if im.get('pixel_transform'):
                a,b,c,d,e,f=im['pixel_transform'];record['pixel_transform']=[a,b,c+a*q[0]+b*q[1],d,e,f+d*q[0]+e*q[1]]
            if 'bounds_lonlat' in record:
                # Preserve the parent footprint without mislabelling it as the crop extent.
                record['parent_bounds_lonlat']=record.pop('bounds_lonlat')
            out['images'].append(record)
            for a in aa:out['annotations'].append(dict(a,id=len(out['annotations'])+1,image_id=iid))
    return out,rejected


def main():
    global SOURCE
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--tile-size',type=int,default=1024);ap.add_argument('--extra-holds',type=Path);ap.add_argument('--source',type=Path,default=SOURCE,help='Reviewed dataset version containing training-20-classes/');args=ap.parse_args();O=args.output.resolve()
    SOURCE=args.source.resolve()
    if O.exists():raise FileExistsError(O)
    O.mkdir(parents=True)
    src={s:read(SOURCE/'training-20-classes'/f'{s}.json') for s in ('train','validation')}
    names={c['id']:c['name'] for c in src['train']['categories']};cid={v:k for k,v in names.items()}
    manifest={x['id']:x for x in read(SOURCE/'manifest.json')['images']}
    initial=read(AUDIT/'initial_annotations.json');current=read(AUDIT/'resolution/after.json');labs={int(k):v for k,v in read(AUDIT/'resolution/labels.json').items()};frames={e['frame']:e for e in read(AUDIT/'manifest.json')}
    # Boxes later replaced or removed by repair_labels.py no longer match their audit reference: the repair supersedes it.
    repaired=[(c['image_id'],xyxy(c['old_bbox'])) for c in read(SOURCE/'repair_audit.json')['changes']] if (SOURCE/'repair_audit.json').is_file() else []
    current={s['id']:s for s in current['shapes']};annmap={a['id']:a for a in src['validation']['annotations']};matches={};journal=[];held=defaultdict(list)
    if args.extra_holds:
        for item in read(args.extra_holds):
            if item['image_id'] not in manifest:raise ValueError('Unknown extra-hold image')
            held[item['image_id']].append('Visual spot-check: '+item['reason'])
    for shape in initial['shapes']:
        name=labs[shape['label_id']]['name']
        if not name.startswith('REF | '):continue
        image_id=frames[shape['frame']]['image_id'];name=name[6:];b=shape['points']
        possible=[a for a in annmap.values() if a['image_id']==image_id and names[a['category_id']]==name and max(abs(x-y) for x,y in zip(xyxy(a['bbox']),b))<.02]
        if not possible and any(i==image_id and max(abs(x-y) for x,y in zip(q,b))<.02 for i,q in repaired):continue
        if len(possible)!=1:raise ValueError(f'Audit join ambiguous: {shape["id"]}: {len(possible)}')
        a=possible[0]
        if a['id'] in matches:raise ValueError('Duplicate audit mapping')
        matches[a['id']]=shape['id'];now=current.get(shape['id'])
        if now is None:
            journal.append(dict(action='delete',annotation_id=a['id'],image_id=image_id,cvat_shape=shape['id']));continue
        attrs={q['name']:q['id'] for q in labs[now['label_id']]['attributes']};vals={q['spec_id']:q['value'] for q in now['attributes']};status=vals[attrs['review_result']]
        x,y,x2,y2=now['points'];replacement=dict(a,bbox=[x,y,x2-x,y2-y],area=(x2-x)*(y2-y),audit_task=35,audit_shape=now['id'],audit_status=status,audit_note=vals[attrs['notes']])
        replacement['category_id']=cid[labs[now['label_id']]['name'][6:]]
        journal.append(dict(action='update',annotation_id=a['id'],image_id=image_id,cvat_shape=shape['id'],replacement=replacement))
        if status!='correct':held[image_id].append(f'Audit shape {shape["id"]}: {status}; '+vals[attrs['notes']])
    actions={x['annotation_id']:x for x in journal}
    src['validation']['annotations']=[actions[a['id']]['replacement'] if a['id'] in actions else a for a in src['validation']['annotations'] if actions.get(a['id'],{}).get('action')!='delete']
    # Propagate uncertainty to overlapping source imagery, avoiding unlabeled alternate views.
    allimages=[i for d in src.values() for i in d['images']];footprints={i['id']:box(*manifest[i['id']]['bounds_lonlat']) for i in allimages}
    seed=list(held);htree=STRtree([footprints[i] for i in seed]) if seed else None
    for im in allimages:
        if htree is not None and im['id'] not in held:
            hits=[seed[int(j)] for j in htree.query(footprints[im['id']],predicate='intersects')]
            if hits:held[im['id']].append('Overlaps imagery containing unresolved audit references: '+str(hits))
    # Tank boxes that overlap or are close may violate the new grouped-instance convention.
    # Quarantine for visual review instead of guessing group membership.
    audited_images={e['image_id'] for e in journal}
    for split,data in src.items():
        by=defaultdict(list)
        for a in data['annotations']:by[a['image_id']].append(a)
        for im in data['images']:
            iid=im['id'];m=manifest[iid];v=[m['padding_left'],m['padding_top'],m['padding_left']+m['original_width'],m['padding_top']+m['original_height']];im['valid_region']=v;im['geographic_group']=m['group'];im['bounds_lonlat']=m['bounds_lonlat'];im['center_candidate_ids']=m['center_candidate_ids']
            a,b,c,d,e,f=m['transform'];im['pixel_transform']=[a,b,c-a*m['padding_left']-b*m['padding_top'],d,e,f-d*m['padding_left']-e*m['padding_top']];im['crs']=m['crs']
            with Image.open(im['file_name']) as image:
                if image.size!=(im['width'],im['height']):raise ValueError('Dimensions mismatch')
            for a in by[iid]:
                b=xyxy(a['bbox'])
                if min(a['bbox'][2:])<=0 or not all(math.isfinite(z) for z in b):raise ValueError('Invalid annotation')
                if b[0]<v[0]-.05 or b[1]<v[1]-.05 or b[2]>v[2]+.05 or b[3]>v[3]+.05:held[iid].append('Annotation extends into padded pixels; omit parent rather than fabricate valid coverage.')
            tanks=[a for a in by[iid] if names[a['category_id']]=='storage tank']
            if iid not in audited_images:
                for n,a in enumerate(tanks):
                    b=xyxy(a['bbox']);expanded=[b[0]-64,b[1]-64,b[2]+64,b[3]+64]
                    if any(overlap(expanded,xyxy(c['bbox']))>0 for c in tanks[n+1:]):held[iid].append('Neighboring tank boxes need visual grouped-instance reconciliation.');break
        save(O/'master'/f'{split}.json',data)
    # Final held parents propagate to near-identical/overlapping views as well.
    seeds=list(held);tree=STRtree([footprints[i] for i in seeds])
    for im in allimages:
        if im['id'] not in held:
            hits=[seeds[int(j)] for j in tree.query(footprints[im['id']],predicate='intersects')]
            if hits:held[im['id']].append('Overlaps a held source image: '+str(hits))
    # No image identity, site or geographic group may occur across splits.
    group_splits=defaultdict(set);site_splits=defaultdict(set);hash_splits=defaultdict(set);hash_images=defaultdict(list)
    for split,data in src.items():
        for im in data['images']:
            group_splits[im['geographic_group']].add(split)
            for site in im['center_candidate_ids']:site_splits[site].add(split)
            sha=digest(Path(im['file_name']));hash_splits[sha].add(split);hash_images[sha].append(im['id'])
    if any(len(v)>1 for d in [group_splits,site_splits,hash_splits] for v in d.values()):raise ValueError('Cross-split identity/group leakage')
    duplicate_decisions=[]
    signatures=defaultdict(list)
    for data in src.values():
        for a in data['annotations']:signatures[a['image_id']].append((a['category_id'],tuple(round(v,3) for v in a['bbox'])))
    for ids in hash_images.values():
        if len(ids)<2:continue
        same=all(sorted(signatures[i])==sorted(signatures[ids[0]]) for i in ids[1:])
        omitted=ids[1:] if same else ids
        for i in omitted:held[i].append('Identical image duplicate' if same else 'Identical image with conflicting annotations')
        duplicate_decisions.append({'images':ids,'omitted':omitted,'labels_agree':same})
    valids=src['validation']['images'];vtree=STRtree([footprints[i['id']] for i in valids]);leaks=[]
    for im in src['train']['images']:
        if len(vtree.query(footprints[im['id']],predicate='intersects')):leaks.append(im['id'])
    if leaks:raise ValueError(f'Cross-split footprint overlap: {leaks}')
    katy=box(-95.95,29.675,-95.725,29.875)
    if any(g.intersects(katy) for g in footprints.values()):raise ValueError('Katy contamination')
    clean={}
    for split,data in src.items():
        images=[i for i in data['images'] if i['id'] not in held];ids={i['id'] for i in images}
        clean[split]=dict(data,images=images,annotations=[a for a in data['annotations'] if a['image_id'] in ids])
    crops,rejected=make_crops(clean['train'],args.tile_size)
    covered={a['parent_annotation_id'] for a in crops['annotations']}
    missing={a['id'] for a in clean['train']['annotations'] if a['id'] not in covered and a['image_id'] not in rejected}
    if missing:raise ValueError(f'Annotations never covered by a safe crop: {missing}')
    if rejected:
        for i in rejected:held[i].append('No crop avoids severe target truncation.')
        clean['train']['images']=[i for i in clean['train']['images'] if i['id'] not in rejected];clean['train']['annotations']=[a for a in clean['train']['annotations'] if a['image_id'] not in rejected]
    # Four experiments share the same parent training/validation scenes.
    for split,data in clean.items():save(O/'whole-20'/f'{split}.json',data)
    save(O/'crops-20/train.json',crops);save(O/'crops-20/validation.json',clean['validation'])
    broadcats=[];broadmap={};nextid=1
    for cat in clean['train']['categories']:
        name='electricity transmission tower' if cat['name'] in ELECTRIC else cat['name']
        old=next((c for c in broadcats if c['name']==name),None)
        if not old:old={'id':nextid,'name':name};broadcats.append(old);nextid+=1
        broadmap[cat['id']]=old['id']
    for split,data in [('train',crops),('validation',clean['validation'])]:
        broad=copy.deepcopy(data);broad['categories']=broadcats
        for a in broad['annotations']:a['source_category_id']=a['category_id'];a['category_id']=broadmap[a['category_id']]
        save(O/'crops-broad'/f'{split}.json',broad)
    save(O/'class_mapping.json',{'original':clean['train']['categories'],'broad':broadcats,'original_to_broad':broadmap,'rule':'Only combine HV/EHV/UHV. Preserve exact source categories. Broader detection does not infer voltage.'})
    save(O/'audit_merge.json',journal);save(O/'holds.json',[{'image_id':i,'reasons':why,'file_name':next(x['file_name'] for x in allimages if x['id']==i)} for i,why in held.items()])
    counts={s:dict(Counter(names[a['category_id']] for a in d['annotations'])) for s,d in clean.items()}
    report={'source':str(SOURCE),'source_hashes':{s:digest(SOURCE/'training-20-classes'/f'{s}.json') for s in src},'audit_snapshot_sha256':digest(AUDIT/'resolution/after.json'),'audit_join_count':len(matches),'deleted_annotations':sum(e['action']=='delete' for e in journal),'held_parents':len(held),'splits':{s:{'parents':len(d['images']),'boxes':len(d['annotations'])} for s,d in clean.items()},'train_crop_options':len(crops['images']),'class_counts':counts,'classes_without_validation':[n for n in names.values() if not counts['validation'].get(n)],'classes_without_training':[n for n in names.values() if not counts['train'].get(n)],'cross_split_overlaps':0,'cross_split_identity_leaks':0,'katy_intersections':0,'limitations':['Only 40 validation images received this assistant visual audit. Remaining annotations inherit the user-reviewed master; no claim of a fresh visual review of all training images.','Tank proximity flags are conservative holds, not automatic geometry merges.','Validation exclusions change the denominator and may remove difficult cases. Re-evaluate the old checkpoint on these SAME scenes before comparisons.','Train crop selection uses labels; validation inference tiles entire eligible parent scenes without ground-truth guidance.','Remaining unknown or unlabeled objects cannot be ruled out by these checks.']}
    report['duplicate_image_decisions']=duplicate_decisions
    report['extra_holds_source']=str(args.extra_holds.resolve()) if args.extra_holds else None
    save(O/'validation_report.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
