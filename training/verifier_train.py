"""Second-stage check, step 2: a small classifier that looks at an alert's full-resolution pictures
(verifier_data.py) and says how likely it is to be a labelled obstacle.

Model: one ImageNet ResNet-50 reads the close view and the wide view in turn; the two feature vectors, the
detector's class and the alert's box size in metres go to a small head with one output.
Training rows: status obstacle (1) or other (0); zone and ignore rows are left out, as in the detector's loss.
Whole geographic groups holding about a tenth of the pictures are held out to watch the fit and to learn how to combine the
detector's score with the classifier's (a two-number logistic regression, saved as combine.json).
Augmentation: left-right flip (shadows keep their direction, as for the detector), a shift of up to 1 m,
mild brightness and contrast changes, and a random scene edge on obstacle pictures (see batch).

  train:    python verifier_train.py --train ITEMS_DIR [ITEMS_DIR ...] --output RUN_DIR [--epochs 4]
  predict:  python verifier_train.py --predict ITEMS_DIR --output RUN_DIR      (writes ITEMS_DIR/probabilities.json)
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch, torchvision
from torch import nn

CLASSES = ['power transmission tower', 'communication tower', 'light mast', 'lightning rod tower', 'stack or steeple', 'storage tank']
SIDE = 288; INPUT = 256; CLOSE_M = 18.; WIDE_M = 54.; SCENE_M = 150.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)*255; STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)*255


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.head = nn.Sequential(nn.Linear(2*2048+len(CLASSES)+2, 512), nn.ReLU(), nn.Dropout(.2), nn.Linear(512, 1))
    def forward(self, close, wide, extra):
        f = self.backbone(torch.cat([close, wide])).flatten(1); n = len(close)
        return self.head(torch.cat([f[:n], f[n:], extra], 1)).squeeze(1)


def extras(rows):
    out = np.zeros((len(rows), len(CLASSES)+2), np.float32)
    for k, r in enumerate(rows):
        out[k, CLASSES.index(r['cls'])] = 1
        out[k, -2] = math.log(max(.5, (r['box'][2]-r['box'][0])*r['mpp'])/8); out[k, -1] = math.log(max(.5, (r['box'][3]-r['box'][1])*r['mpp'])/8)
    return out


def batch(pixels, rows, index, device, train):
    """Cut the 256 px model input from the stored 288 px views: centred, or shifted by the same distance on the
    ground in both views when training."""
    close = np.empty((len(index), INPUT, INPUT, 3), np.uint8); wide = np.empty_like(close); margin = (SIDE-INPUT)//2
    for k, i in enumerate(index):
        dx, dy = (random.uniform(-1, 1), random.uniform(-1, 1)) if train else (0., 0.)
        for out, metres, view in ((close, CLOSE_M, 0), (wide, WIDE_M, 1)):
            x = margin+round(dx/(metres/SIDE)); y = margin+round(dy/(metres/SIDE))
            out[k] = pixels[i, view, y:y+INPUT, x:x+INPUT]
        if train and rows[i]['status'] == 'obstacle':
            # Scenes are centred on obstacles, so only other alerts show the black scene edge (62% against 5-17%).
            # Give obstacles the edge of a scene they sit in at a random place, so the edge says nothing.
            u, v = random.uniform(0, SCENE_M), random.uniform(0, SCENE_M)
            for out, metres in ((close, CLOSE_M), (wide, WIDE_M)):
                px = metres/SIDE; left, right = round(INPUT/2-u/px), round(INPUT/2+(SCENE_M-u)/px); top, bottom = round(INPUT/2-v/px), round(INPUT/2+(SCENE_M-v)/px)
                if left > 0: out[k][:, :left] = 0
                if right < INPUT: out[k][:, right:] = 0
                if top > 0: out[k][:top] = 0
                if bottom < INPUT: out[k][bottom:] = 0
    t = [torch.from_numpy(a).to(device).permute(0, 3, 1, 2).float() for a in (close, wide)]
    if train:
        flip = torch.rand(len(index), device=device) < .5
        gain = (1+.1*(2*torch.rand(len(index), 1, 1, 1, device=device)-1)); contrast = (1+.1*(2*torch.rand(len(index), 1, 1, 1, device=device)-1))
        for n in range(2):
            t[n] = torch.where(flip.view(-1, 1, 1, 1), t[n].flip(3), t[n])
            mean = t[n].mean((1, 2, 3), keepdim=True); t[n] = ((t[n]-mean)*contrast+mean)*gain
    t = [(a.clamp(0, 255)-MEAN.to(device))/STD.to(device) for a in t]
    return t[0], t[1], torch.from_numpy(extras([rows[i] for i in index])).to(device)


def predict(model, pixels, rows, index, device, size=64):
    """Mean of the plain and the left-right mirrored picture."""
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(index), size):
            c, w, e = batch(pixels, rows, index[s:s+size], device, False)
            out.append(((model(c, w, e).sigmoid()+model(c.flip(3), w.flip(3), e).sigmoid())/2).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def epoch_sample(rows, train, rng):
    """One epoch's pictures: every label view; for each obstacle its best alert and one other alert on it;
    every 'other' alert scoring 0.08 or more and a random half of the lower ones."""
    out = []; on = {}
    for i in train:
        r = rows[i]
        if r['source'] == 'label': out.append(i)
        elif r['status'] == 'obstacle': on.setdefault((r['image_id'], r['object_id']), []).append(i)
        elif r['score'] >= .08 or rng.random() < .5: out.append(i)
    for v in on.values():
        v = sorted(v, key=lambda i: -rows[i]['score']); out += v[:1] + ([rng.choice(v[1:])] if len(v) > 1 else [])
    rng.shuffle(out); return out


class Stacked:
    """Several picture stores read as one list, without copying them (2026-12-05: a store holds 0.5 MB per picture,
    so merged copies ran to tens of GB). Indexed like the numpy store: pixels[i, view, y0:y1, x0:x1]."""
    def __init__(self, stores):
        self.stores = stores; self.starts = np.cumsum([0] + [len(s) for s in stores])
    def __len__(self): return int(self.starts[-1])
    def __getitem__(self, key):
        i, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if not 0 <= i < len(self): raise IndexError(i)
        k = int(np.searchsorted(self.starts, i, side='right'))-1
        return self.stores[k][(int(i-self.starts[k]),)+rest]


def load_training(dirs):
    """items.json + pixels.npy of one or more ITEMS_DIRs, in the order given. One directory reads exactly as before."""
    rows, stores = [], []
    for d in dirs:
        r = json.loads((d/'items.json').read_text()); px = np.load(d/'pixels.npy', mmap_mode='r')
        if len(r) != len(px): raise ValueError(f'{d}: {len(r)} rows but {len(px)} pictures')
        rows += r; stores.append(px)
    return rows, (stores[0] if len(stores) == 1 else Stacked(stores))


def ranking(p, y):
    from sklearn.metrics import roc_auc_score, average_precision_score
    return {'auc': round(float(roc_auc_score(y, p)), 4), 'average_precision': round(float(average_precision_score(y, p)), 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', type=Path, nargs='+', help='one or more ITEMS_DIRs, read as one training set (no copy)'); p.add_argument('--predict', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=4); p.add_argument('--batch-size', type=int, default=32); p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--held-groups', type=Path, help='JSON list of the groups to hold out instead of the seeded draw (2026-12-07: r4ck holds out exactly r3ck\'s groups)'); p.add_argument('--seed', type=int, default=42); p.add_argument('--benchmark', type=int, default=0, help='time this many training steps and stop')
    args = p.parse_args(); device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda')
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = Verifier().to(device).to(memory_format=torch.channels_last)
    if args.predict:
        model.load_state_dict(torch.load(args.output/'model.pt', map_location=device, weights_only=True))
        rows = json.loads((args.predict/'items.json').read_text()); pixels = np.load(args.predict/'pixels.npy', mmap_mode='r')
        probs = predict(model, pixels, rows, list(range(len(rows))), device)
        (args.predict/'probabilities.json').write_text(json.dumps([round(float(v), 5) for v in probs])); print('pictures scored', len(probs)); return
    rows, pixels = load_training(args.train)
    # Hold out whole geographic groups (cities) holding about a tenth of the pictures; groups differ a lot in size.
    size = {}
    for r in rows: size[r['group']] = size.get(r['group'], 0)+1
    if args.held_groups: held = set(json.loads(args.held_groups.read_text()))
    else:
        groups = sorted(size); random.Random(args.seed).shuffle(groups); held = set(); taken = 0
        for g in groups:
            if taken < .08*len(rows) and size[g] <= .15*len(rows): held.add(g); taken += size[g]
    usable = [i for i, r in enumerate(rows) if r['status'] in ('obstacle', 'other')]
    train = [i for i in usable if rows[i]['group'] not in held]; hold = [i for i in usable if rows[i]['group'] in held and rows[i]['source'] == 'alert']
    y = np.array([rows[i]['status'] == 'obstacle' for i in range(len(rows))], np.float32)
    print(json.dumps({'training pictures': len(train), 'training obstacles': int(y[train].sum()), 'held-out alerts': len(hold), 'held-out obstacles': int(y[hold].sum())}), flush=True)
    if not args.benchmark:
        if args.output.exists() and any(args.output.iterdir()): raise FileExistsError(args.output)
        args.output.mkdir(parents=True, exist_ok=True)
    head = [q for n, q in model.named_parameters() if n.startswith('head')]; body = [q for n, q in model.named_parameters() if not n.startswith('head')]
    opt = torch.optim.AdamW([{'params': body, 'lr': args.lr}, {'params': head, 'lr': args.lr*10}], weight_decay=1e-4)
    rng = random.Random(args.seed); steps = args.epochs*math.ceil(len(epoch_sample(rows, train, random.Random(0)))/args.batch_size); step = 0; base = [g['lr'] for g in opt.param_groups]; history = []
    for epoch in range(args.epochs):
        model.train(); order = epoch_sample(rows, train, rng); total = 0.; seen = 0; started = time.time()
        for s in range(0, len(order), args.batch_size):
            index = sorted(order[s:s+args.batch_size])
            scale = min(1., (step+1)/200)*.5*(1+math.cos(math.pi*step/steps))
            for g, b in zip(opt.param_groups, base): g['lr'] = b*scale
            c, w, e = batch(pixels, rows, index, device, True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(c, w, e), torch.from_numpy(y[index]).to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            total += loss.item()*len(index); seen += len(index)
            if (s//args.batch_size) % 50 == 0: print(f'epoch={epoch+1} step={s//args.batch_size+1}/{math.ceil(len(order)/args.batch_size)} loss={total/seen:.4f} {seen/(time.time()-started):.0f} pictures/s', flush=True)
            if args.benchmark and step >= args.benchmark: print('benchmark', round(seen/(time.time()-started), 1), 'pictures/s'); return
        probs = predict(model, pixels, rows, hold, device)
        record = dict(epoch=epoch+1, train_loss=total/seen, seconds=time.time()-started, held_out=ranking(probs, y[hold])); history.append(record); print(json.dumps(record), flush=True)
        torch.save(model.state_dict(), args.output/'model.pt')
    # How to combine the detector's score with the classifier's, learnt on the held-out alerts.
    from sklearn.linear_model import LogisticRegression
    logit = lambda v: np.log(np.clip(v, 1e-4, 1-1e-4)/(1-np.clip(v, 1e-4, 1-1e-4)))
    X = np.stack([logit(np.array([rows[i]['score'] for i in hold])), logit(probs)], 1); fit = LogisticRegression(C=10.).fit(X, y[hold])
    combine = {'detector_weight': float(fit.coef_[0][0]), 'classifier_weight': float(fit.coef_[0][1]), 'intercept': float(fit.intercept_[0]),
               'held_out': {'detector alone': ranking(X[:, 0], y[hold]), 'classifier alone': ranking(X[:, 1], y[hold]), 'combined': ranking(fit.decision_function(X), y[hold])}}
    (args.output/'combine.json').write_text(json.dumps(combine, indent=1)); (args.output/'history.json').write_text(json.dumps(history, indent=1))
    (args.output/'held_out_groups.json').write_text(json.dumps(sorted(held))); print(json.dumps(combine, indent=1))


if __name__ == '__main__': main()
