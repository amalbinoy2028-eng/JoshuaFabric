"""Build lossless disk cache and group-checked training and development manifests."""
import csv,json,random,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from restore_datasets import image_hash_matches
cv2.setNumThreads(1)
r=Path('runs/phase4')
r.mkdir(exist_ok=True)
base=Path('runs/box_pilot_01/manifest.json').read_bytes()
assert hashlib.sha256(base).hexdigest()=='9f38b71b16e71d99b4ab41775600811a27142d966e2d4ddf757695995f6d7040'
d=json.loads(base)
rng=random.Random(431)
def clean(k):
    with open('manifests/unet/'+k+'.csv',encoding='utf-8-sig') as f:
        return [x for x in csv.DictReader(f) if x['label']=='0' and x['split']!='test' and not json.loads(x['mask_paths'])]
def info(x):
    p=Path(x['path'])
    assert image_hash_matches((str(p),p,x['hash'],(int(x['width']),int(x['height'])))) is None
    im=cv2.imread(str(p),0)
    freq=cv2.dct(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8]
    ph=int.from_bytes(np.packbits(freq>np.median(freq)),'big')
    return dict(path=str(p),size=[im.shape[1],im.shape[0]],sha=hashlib.sha256(p.read_bytes()).hexdigest(),ph=ph,group='clean/'+x['group_id'],source=x['dataset']+'/'+x['fabric'],boxes=[])
with ThreadPoolExecutor(5) as ex:
    candidates=clean('train')
    d['clean']=list(ex.map(info,clean('val')))
    assert len(d['clean'])==730
    held=d['clean']+d['val']+d['extra']
    heldhash={x['sha'] for x in held}
    heldgroups={x['group'] for x in held}
    seen={x['sha'] for x in d['train']}
    assert not seen.intersection(heldhash) and not heldgroups.intersection(x['group'] for x in d['train'])
    neg=[]
    for src in ['WFDD','RAW_FABRID']:
        pool=[x for x in candidates if x['dataset']==src and x['fabric']!='pink_flower']
        selected=[]
        for y in ex.map(info,rng.sample(pool,640)):
            if len(selected)==384:break
            if y['group'] in heldgroups or y['sha'] in seen|heldhash or any((y['ph']^x['ph']).bit_count()<=5 for x in held):continue
            selected.append(y)
            seen.add(y['sha'])
        print(src,len(selected),flush=True)
        neg.extend(selected)
    assert len(neg)>=512
tiles=[]
for x in d['train']:
    w,h=x['size']
    small=[b for b in x['boxes'] if min((b[2]-b[0])*w,(b[3]-b[1])*h)<=32 or x['source']=='Garment_condition_holes']
    if not small:continue
    a,b,c,e=rng.choice(small)
    side=min(w,h,max(192,min(384,round(20*min((c-a)*w,(e-b)*h)))))
    left=max(0,min(w-side,round((a+c)*w/2-side*rng.uniform(.2,.8))))
    top=max(0,min(h-side,round((b+e)*h/2-side*rng.uniform(.2,.8))))
    boxes=[]
    for box in x['boxes']:
        z=np.clip((np.array(box)*[w,h,w,h]-[left,top,left,top])/side,0,1)
        if min(z[2]-z[0],z[3]-z[1])>1e-6:boxes.append(z.tolist())
    assert boxes
    tiles.append(dict(x,boxes=boxes,crop=[left,top,side]))
d['train']+=tiles+neg
print('tiles',len(tiles),'total train',len(d['train']),flush=True)
def cache(x):
    p=Path(x['path'])
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==x['sha']
    if x.get('label_sha'):
        lab=p.parent.parent/'labels'/(p.stem+'.txt')
        assert hashlib.sha256(lab.read_bytes()).hexdigest()==x['label_sha']
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert list(im.shape[1::-1])==x['size']
    if 'crop' in x:
        a,b,s=x['crop']
        im=im[b:b+s,a:a+s]
    h,w=im.shape[:2]
    for model in ['mobile','nano']:
        scale=min(320/min(w,h),640/max(w,h))
        size=(384,384) if model=='nano' else (round(w*scale),round(h*scale))
        path=Path('datasets/derived/phase4')/model/(x['key']+'.npy')
        np.save(path,cv2.cvtColor(cv2.resize(im,size),cv2.COLOR_BGR2RGB))
for model in ['mobile','nano']:
    (Path('datasets/derived/phase4')/model).mkdir(exist_ok=True,parents=True)
for model in ['mobile','nano']:
    (Path('datasets/derived/phase4')/model/'offsets.json').unlink(missing_ok=True)
for k,rows in d.items():
    for i,x in enumerate(rows):x['key']=k+str(i)
    with ThreadPoolExecutor(5) as ex:list(ex.map(cache,rows))
    print(k,len(rows),flush=True)
(r/'manifest.json').write_text(json.dumps(d))
