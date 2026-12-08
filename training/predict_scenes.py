"""Whole-scene predictions for a scene list, without scoring (for scene sets that have no labels).
Usage: python predict_scenes.py CHECKPOINT SCENES.json OUT.json"""
import json, os, sys
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
from detection_utils import predict_image
from training_runtime import load_dataset, gpu_device
from transformers import DeformableDetrForObjectDetection, DeformableDetrImageProcessor

ck, scenes, out = sys.argv[1:4]; device = gpu_device('auto')
processor = DeformableDetrImageProcessor.from_pretrained(ck)
model = DeformableDetrForObjectDetection.from_pretrained(ck, disable_custom_kernels=True).to(device).eval()
rows = []
for n, im in enumerate(load_dataset(scenes)['images']):
    rows.append({'image_id': im['id'], 'predictions': predict_image(model, processor, im)})
    if n % 50 == 0: print(n, flush=True)
json.dump(rows, open(out, 'w')); print('scenes', len(rows))
