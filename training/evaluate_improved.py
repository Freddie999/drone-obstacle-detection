"""Evaluate complete eligible validation scenes, including background, never Katy/test."""
import argparse, hashlib, json, math, os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
from pathlib import Path
from detection_metrics import report_metrics
from detection_utils import predict_image,nms
from training_runtime import load_dataset, gpu_device


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--tiles',type=int,default=0);p.add_argument('--overlap',type=float,default=.25);p.add_argument('--predictions-cache',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--device',choices=['auto','cuda','mps'],default='auto');p.add_argument('--drop-tile-edges',type=float,default=None,help='Tiled inference: drop tile detections within this many px of an inner tile edge (e.g. 4)');p.add_argument('--tile-fraction',type=float,default=0.,help='Tiled inference with tiles this fraction of each scene\'s side (0.5 = the zoomed view of prepare_twoscale.py); replaces --tiles');p.add_argument('--class-groups',type=Path,help='Score a checkpoint trained on finer classes under grouped classes (class_groups.json)');args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    path=args.data_dir/'validation.json';data=load_dataset(path);config=json.loads((args.checkpoint/'config.json').read_text());modelnames={int(k):v for k,v in config['id2label'].items()};categories=data['categories'];names={c['name']:i for i,c in enumerate(categories)}
    remap={}
    group_of={m:g for g,ms in json.loads(args.class_groups.read_text())['groups'].items() for m in ms} if args.class_groups else {}
    for k,n in modelnames.items():
        n=group_of.get(n,n)
        if n not in names and n in {'high voltage tower','extra high voltage tower','ultra high voltage tower'}:n='electricity transmission tower'
        if n not in names:
            # A checkpoint class with no group (e.g. the dropped "other" members) is not an obstacle alert.
            if args.class_groups:remap[k]=None;continue
            raise ValueError('Incompatible category mappings: '+n)
        remap[k]=names[n]
    if args.limit:
        import random
        data['images']=sorted(random.Random(42).sample(data['images'],min(args.limit,len(data['images']))),key=lambda i:i['id'])
        ids={i['id'] for i in data['images']};data['annotations']=[a for a in data['annotations'] if a['image_id'] in ids]
    rows=[];cache_floor=.01
    if args.predictions_cache:
        if args.tiles or args.tile_fraction:raise ValueError('Cached whole-image predictions cannot represent tiled inference')
        metadata_path=args.predictions_cache.parent/'results.json'
        if metadata_path.is_file():
            cached_metadata=json.loads(metadata_path.read_text())
            if cached_metadata.get('tiles',0):raise ValueError('This cache contains tiled predictions')
            cache_floor=cached_metadata.get('prediction_floor',.01)
        cache={r['image_id']:r for r in json.loads(args.predictions_cache.read_text())}
        for im in data['images']:
            if im['id'] not in cache:raise ValueError('Missing cached image')
            rows.append({'image_id':im['id'],'predictions':nms([(remap[c],b,s) for c,b,s in cache[im['id']]['predictions'] if remap[c] is not None])})
    else:
        import torch
        from transformers import DeformableDetrForObjectDetection,DeformableDetrImageProcessor
        device=gpu_device(args.device)
        processor=DeformableDetrImageProcessor.from_pretrained(str(args.checkpoint.resolve()))
        model=DeformableDetrForObjectDetection.from_pretrained(str(args.checkpoint.resolve()),disable_custom_kernels=True).to(device).eval()
        for n,im in enumerate(data['images']):
            tile=args.tiles
            if args.tile_fraction:
                v=im.get('valid_region') or [0,0,im['width'],im['height']];tile=math.ceil(max(v[2]-v[0],v[3]-v[1])*args.tile_fraction)   # the longer side, so a near-square scene does not get an extra row of tiles
            ds=predict_image(model,processor,im,tile,args.overlap,edge_margin=args.drop_tile_edges)
            row={'image_id':im['id'],'predictions':nms([(remap[c],b,s) for c,b,s in ds if remap[c] is not None])};rows.append(row)
            with (args.output/'predictions.partial.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if n%10==0:print(f'Validation {n+1}/{len(data["images"])}',flush=True)
    (args.output/'predictions.json').write_text(json.dumps(rows))
    result=report_metrics(data,rows,[c['id'] for c in categories]);result.update(checkpoint=str(args.checkpoint.resolve()),validation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),validation_ids=[i['id'] for i in data['images']],tiles=args.tiles,tile_fraction=args.tile_fraction,overlap=args.overlap,class_groups=str(args.class_groups) if args.class_groups else None,drop_tile_edges=args.drop_tile_edges,subset=bool(args.limit),test_used=False,cached_predictions=bool(args.predictions_cache),prediction_floor=cache_floor if args.predictions_cache else .001)
    result['coco']['prediction_floor']=result['prediction_floor']
    result['nms_iou']=.5
    result['full_scene_context_in_tiled_inference']=bool(args.tiles or args.tile_fraction)
    if result['obstacle_only_coco']:result['obstacle_only_coco']['prediction_floor']=result['prediction_floor']
    operating=max((float(t) for t,v in result['thresholds'].items()),key=lambda t:result['thresholds'][str(t)]['f1'] or 0)
    result['best_validation_f1_threshold']=operating
    result['operating_point_note']='F1 is a comparison aid, not a flight-safety operating requirement. Choose acceptable false-positive workload and missed-target tolerance separately.'
    from prediction_examples import save_examples
    result['visual_examples']=save_examples(data,rows,args.output/'prediction_examples.jpg')
    (args.output/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'map':result['coco']['map'],'map50':result['coco']['map50'],'thresholds':result['thresholds'],'images':result['images'],'test_used':False},indent=2))

if __name__=='__main__':main()
