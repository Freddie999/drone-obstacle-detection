"""Score checker pictures in large sequential chunks (2026-11-28). Same model and the same verifier_train.predict()
as `verifier_train.py --predict`; only the reading differs: each chunk of CHUNK pictures is read from pixels.npy in
one sequential read instead of 512 small row reads per picture, which stalls on a 98 GB file when memory is short.
Resumable (partial results in ITEMS_DIR/probabilities.partial.npy). Writes ITEMS_DIR/probabilities.json like --predict.
Usage (from training/): PYTHONPATH=$PWD python experiments/final-2026-11-27/checker_chunked.py ITEMS_DIR RUN_DIR [--first N]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import verifier_train as V
items, run = Path(sys.argv[1]), Path(sys.argv[2]); first = int(sys.argv[sys.argv.index('--first')+1]) if '--first' in sys.argv else None
CHUNK = 1024
device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda')
model = V.Verifier().to(device).to(memory_format=torch.channels_last)
model.load_state_dict(torch.load(run/'model.pt', map_location=device, weights_only=True))
rows = json.loads((items/'items.json').read_text()); pixels = np.load(items/'pixels.npy', mmap_mode='r'); n = first or len(rows)
part = items/('probabilities.partial.npy' if first is None else 'probabilities.first.npy')
done = np.load(part) if part.exists() and first is None else np.zeros(0, np.float32); t0 = time.time()
for s in range(len(done), n, CHUNK):
    e = min(s+CHUNK, n); chunk = np.array(pixels[s:e])
    p = V.predict(model, chunk, rows[s:e], list(range(e-s)), device)
    done = np.concatenate([done, p.astype(np.float32)]); np.save(part, done)
    print(f'{e}/{n} pictures, {(e-s)/(time.time()-t0):.0f}/s', flush=True); t0 = time.time()
if first is None:
    (items/'probabilities.json').write_text(json.dumps([round(float(v), 5) for v in done])); print('pictures scored', len(done))
