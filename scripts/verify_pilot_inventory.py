import json,csv,hashlib,collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from restore_datasets import image_hash_matches
def verify(x):
 p=Path(x['path'])
 return x['dataset'],image_hash_matches((x['path'],p,x['hash'],(int(x['width']),int(x['height'])))) is None
def mask(x):
 for name in json.loads(x['mask_paths']):
    m=cv2.imread(name,0)
    if m is None or m.shape!=(int(x['height']),int(x['width'])):return False
 return True
with ThreadPoolExecutor(6) as pool:
 with open('audit/local/final_dataset_manifest.csv',encoding='utf-8-sig') as f:
    a=collections.Counter(pool.map(verify,csv.DictReader(f)))
 print(a,flush=True)
 b={}
 for k in ('train','val'):
    with open('manifests/unet/'+k+'.csv',encoding='utf-8-sig') as f:
        records=list(csv.DictReader(f))
        b[k]=[len(records),sum(pool.map(mask,records))]
 print(b)
 Path('runs/box_pilot_01/inventory.json').write_text(json.dumps(dict(hashes={str(k):v for k,v in a.items()},mask_checks=b)))
