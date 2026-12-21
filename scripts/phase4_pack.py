"""Pack the lossless caches consecutively for faster random reads on Windows."""
from pathlib import Path
import json,numpy as np
from concurrent.futures import ThreadPoolExecutor
r=Path('runs/phase4')
d=json.loads((r/'manifest.json').read_text())
for model in ['nano','mobile']:
    base=Path('datasets/derived/phase4')/model
    keys=[x['key'] for rows in d.values() for x in rows]
    offsets={}
    with (base/'packed.bin').open('wb') as f,ThreadPoolExecutor(6) as pool:
        for key,a in zip(keys,pool.map(lambda k:np.load(base/(k+'.npy')),keys,buffersize=24)):
            offsets[key]=(f.tell(),a.shape)
            f.write(a.tobytes())
    (base/'offsets.json').write_text(json.dumps(offsets))
    print(model,len(offsets),flush=True)
