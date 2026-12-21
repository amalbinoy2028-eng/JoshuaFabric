"""Create normalized, class-agnostic box manifests from original development labels."""
from pathlib import Path
import csv, hashlib, json, collections, concurrent.futures
import cv2, numpy as np
cv2.setNumThreads(1)
root=Path('runs/box_pilot_01')
cache=Path('datasets/derived/box_pilot_01')
root.mkdir(exist_ok=True)
cache.mkdir(parents=True,exist_ok=True)
def rows(path):
    with open(path,encoding='utf-8-sig') as f: return list(csv.DictReader(f))
groups={x['filename']:x['group_id'] for x in rows('datasets/BDFD9_v3/dataset_metadata.csv')}
def read(p):
    path=Path(p)
    src=next(x for x in ['BDFD9_v3','FabriD-V5','TILDA-OBB-v1','Garment_condition_holes'] if x in path.parts)
    label=path.parent.parent/'labels'/(path.stem+'.txt')
    data=path.read_bytes()
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=im.shape[:2]
    g=path.stem.split('.rf.')[0]
    if src=='BDFD9_v3':g=groups[path.name]
    if src=='Garment_condition_holes':g='_'.join(g.split('_')[:3])
    boxes=[]
    clipped=0
    for line in ([] if k=='test' else label.read_text(encoding='utf-8-sig').splitlines()):
        if not line.strip():continue
        c,*a=map(float,line.split())
        assert c in range({'BDFD9_v3':9,'FabriD-V5':4,'TILDA-OBB-v1':5,'Garment_condition_holes':1}[src])
        assert np.isfinite(a).all()
        if not all(0<=v<=1 for v in a):
            assert len(a)>=6,label
            clipped+=1
        if len(a)==4:
            x,y,u,v=a
            b=[x-u/2,y-v/2,x+u/2,y+v/2]
        else:
            assert len(a)>=6 and len(a)%2==0
            b=[min(a[::2]),min(a[1::2]),max(a[::2]),max(a[1::2])]
        b=np.clip(b,0,1).tolist()
        if b[2]<=b[0] or b[3]<=b[1]:
            assert k=='train',label
            boxes=[]
            break
        boxes.append(b)
    assert boxes or k in ('test','train'),label
    sha=hashlib.sha256(data).hexdigest()
    thumb=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
    freq=cv2.dct(thumb.astype('float32'))[:8,:8]
    ph=int.from_bytes(np.packbits(freq>np.median(freq)),'big')
    return dict(clipped=clipped,path=p,sha=sha,ph=ph,group=src+'/'+g,source=src,boxes=boxes,size=[w,h],label_sha=None if k=='test' else hashlib.sha256(label.read_bytes()).hexdigest())
splits={}
for k,filename in [('val','classifier_c2_unknown/val_manifest.csv'),('extra','experiments/garment_holes_valid_manifest.csv'),('test','classifier_c2_unknown/test_manifest.csv'),('train','experiments/classifier_c2_d1_garment_holes/train_manifest.csv')]:
    paths=list(dict.fromkeys(x['path'] for x in rows('manifests/'+filename)))
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        splits[k]=list(ex.map(read,paths))
    print(k,len(paths),sum(len(x['boxes']) for x in splits[k]),flush=True)
seen=set()
hold=[x for k in ('test','val','extra') for x in splits[k]]
heldgroups={x['group'] for x in hold}
heldsha={x['sha'] for x in hold}
hashes=[x['ph'] for x in hold]
bad={}
for x in splits['train']:
    if not x['boxes']:
        bad[x['group']]='invalid training geometry'
    elif x['group'] in heldgroups or x['sha'] in heldsha or any((x['ph']^h).bit_count()<=5 for h in hashes):
        bad[x['group']]='held-out parent, exact or perceptual match'
(root/'quarantine.json').write_text(json.dumps(bad,indent=2))
keep=[]
for x in splits['train']:
    if x['group'] not in bad and x['sha'] not in seen:
        seen.add(x['sha'])
        keep.append(x)
assert not heldgroups.intersection(x['group'] for x in keep)
assert not seen.intersection(heldsha)
splits['train']=keep
del splits['test']
for k,v in splits.items():
    print(k,collections.Counter(x['source'] for x in v),flush=True)
assert len(splits['val'])==760 and sum(len(x['boxes']) for x in splits['val'])==976
(root/'manifest.json').write_text(json.dumps(splits))
print('quarantined groups',len(bad))
