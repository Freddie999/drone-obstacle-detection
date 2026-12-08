"""Illustrative validation examples: reference boxes cyan, predictions red at score 0.3."""
import random
from PIL import Image, ImageDraw
from detection_utils import load_image


def save_examples(data, rows, output, threshold=.3):
    from detection_metrics import errors
    from detection_utils import xyxy
    index = {c['id']: n for n, c in enumerate(data['categories'])}
    names = {n: c['name'] for n, c in enumerate(data['categories'])}
    truth = {i['id']: [] for i in data['images']}
    for a in data['annotations']:
        truth[a['image_id']].append((index[a['category_id']], xyxy(a['bbox'])))
    predictions = {r['image_id']: r['predictions'] for r in rows}
    counts = {iid: errors(predictions.get(iid, []), gt, threshold)[0] for iid, gt in truth.items()}
    missed = sorted(truth, key=lambda i: -counts[i]['false_negatives'])[:4]
    false = sorted(truth, key=lambda i: -counts[i]['false_positives'])[:4]
    shuffled = list(truth); random.Random(42).shuffle(shuffled)
    selected = list(dict.fromkeys(missed + false + shuffled))[:12]
    records = {i['id']: i for i in data['images']}
    canvas = Image.new('RGB', (1800, 650 * ((len(selected)+2)//3)), 'white')
    for n, iid in enumerate(selected):
        im = load_image(records[iid]); im.thumbnail((600, 600))
        sx = im.width/records[iid]['width']; sy = im.height/records[iid]['height']
        draw = ImageDraw.Draw(im)
        for _, b in truth[iid]:
            draw.rectangle([b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy], outline='cyan', width=2)
        for label, b, score in predictions.get(iid, []):
            if score < threshold: continue
            x, y, x2, y2 = b
            draw.rectangle([x*sx, y*sy, x2*sx, y2*sy], outline='red', width=2)
            draw.text((x*sx, max(0, y*sy-12)), f'{label}: {score:.2f}', fill='red')
        x = (n % 3)*600; y = (n//3)*650
        canvas.paste(im, (x, y+40))
        ImageDraw.Draw(canvas).text((x+5, y+10),
            f'Image {iid}: TP {counts[iid].get("correct",0)} / FP {counts[iid]["false_positives"]} / FN {counts[iid]["false_negatives"]}', fill='black')
    canvas.save(output, quality=95)
    return {'image_ids': selected, 'selection': 'Four highest missed counts, four highest false-positive counts, then seeded random scenes; duplicates removed.',
            'threshold': threshold, 'truth_color': 'cyan', 'prediction_color': 'red', 'model_label_indices': names,
            'note': 'Illustrative diagnostic sample, not a random estimate of performance.'}
