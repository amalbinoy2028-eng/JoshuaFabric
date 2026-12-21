"""Train two localized feature probes on development training data only."""
import csv,json,hashlib,sys,random,os
from pathlib import Path
os.environ['XFORMERS_DISABLED']='1'
sys.path.insert(0,'downloads/upstream/dinov2')
import cv2, torch,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from dinov2.hub.backbones import dinov2_vits14
from localization_geometry import maximum_cardinality_iou_assignment as match,box_iou
from restore_datasets import image_hash_matches
from collections import Counter
cv2.setNumThreads(1)
torch.set_num_threads(3)
r=Path('runs/phase4')
def read(f):return json.loads(f.read_text())
d=read(r/'manifest.json')
train=[x for x in d['train'] if 'crop' not in x]
hold=d['val']+d['extra']+d['clean']
hs={x['sha'] for x in hold}
hg={x['group'] for x in hold}
seen={x['sha'] for x in train}
assert not hs&seen and not hg.intersection(x['group'] for x in train)
with open('manifests/unet/train.csv',encoding='utf-8-sig') as stream:
    for x in csv.DictReader(stream):
        if x['dataset']!='WFDD' or x['fabric']!='pink_flower' or x['label']!='0':continue
        path=Path(x['path'])
        group='clean/'+x['group_id']
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        assert image_hash_matches((str(path),path,x['hash'],(int(x['width']),int(x['height'])))) is None
        im=cv2.imread(str(path),0)
        z=cv2.dct(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8]
        ph=int.from_bytes(np.packbits(z>np.median(z)),'big')
        if sha in hs|seen or group in hg or any((a['ph']^ph).bit_count()<=5 for a in hold):continue
        train.append(dict(path=str(path),sha=sha,group=group,source='pink_flower',boxes=[]))
        seen.add(sha)
print('training data',Counter(x['source'] for x in train),flush=True)
(r/'print_train.json').write_text(json.dumps([x['sha'] for x in train]))
weight=Path('downloads/dinov2_vits14_pretrain.pth')
assert hashlib.sha256(weight.read_bytes()).hexdigest()=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
net=dinov2_vits14(pretrained=False)
net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
net.eval().cuda()
mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
def get_image(x):
    if 'key' in x:
        a=np.load(Path('datasets/derived/phase4/nano')/(x['key']+'.npy'))
    else:a=cv2.cvtColor(cv2.imread(x['path']),cv2.COLOR_BGR2RGB)
    return cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA)
def encode(rows):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool,torch.inference_mode():
        for i in range(0,len(rows),16):
            part=rows[i:i+16]
            ims=torch.from_numpy(np.stack(list(pool.map(get_image,part)))).cuda().permute(0,3,1,2).float()/255
            feat=net.forward_features((ims-mean)/std)['x_norm_patchtokens'].reshape(len(part),16,16,384).cpu().numpy()
            yield from zip(part,feat)
            if i%800==0:print('embedded',i+len(part),flush=True)
def features(f,boxes):
    a=[]
    for l,t,u,v,*_ in boxes:
        a.append(f[min(15,int(t*16)):max(1,int(np.ceil(v*16))),min(15,int(l*16)):max(1,int(np.ceil(u*16)))].mean((0,1)))
    x=np.asarray(a,np.float32).reshape(-1,384)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
def classes(x):
    if x['source']=='Garment_condition_holes':return [0]*len(x['boxes'])
    p=Path(x['path'])
    lines=(p.parent.parent/'labels'/(p.stem+'.txt')).read_text(encoding='utf-8-sig').splitlines()
    m={'TILDA-OBB-v1':{2:0,3:1,4:2},'BDFD9_v3':{4:1},'FabriD-V5':{1:0,2:2,3:1}}[x['source']]
    y=[m.get(int(float(a.split()[0])),3) for a in lines if a.strip()]
    assert len(y)==len(x['boxes'])
    return y
rng=random.Random(431)
def normal_boxes():
    out=[]
    for w in [.07,.12,.18,.30,.45]:
        a,b=rng.uniform(0,1-w),rng.uniform(0,1-w)
        out.append([a,b,a+w,b+w])
    return out
X=[];Y=[]
for x,f in encode(train):
    boxes=x['boxes'] or normal_boxes()
    X.extend(features(f,boxes))
    Y.extend(classes(x) if x['boxes'] else [-1]*len(boxes))
X=np.stack(X)
y=np.array(Y)
def fit(X,y):
    clf=LogisticRegression(C=10,class_weight='balanced',max_iter=500,random_state=431).fit(X,y)
    return clf.coef_[0],clf.intercept_[0]
ok=(y!=3)
w,b=fit(X,y>=0)
v,c=fit(X[ok],y[ok]==1)
np.savez(r/'print_models.npz',w=w,b=b,v=v,c=c)
with np.load(r/'print_models.npz') as z:w,b,v,c=[z[k] for k in ['w','b','v','c']]
print('labels',Counter(Y),flush=True)
def score(x,preds):
    g=x['boxes']
    mat=[[box_iou(z[:4],a) for a in g] for z in preds]
    return {j for i,j,v in match(mat,.5)}
models=['mobile','nano']
out={}
labels=[];stains=[];gate=[]
from collections import defaultdict
stats=defaultdict(Counter)
for split,file in [('val','reloaded'),('clean','clean')]:
    pred={n:read(r/n/(file+'.json')) for n in models}
    for i,(x,f) in enumerate(encode(d[split])):
        if x['boxes']:
            a=features(f,x['boxes'])
            labels.extend(classes(x))
            stains.extend(a@v+c>=0)
            gate.extend(a@w+b>=0)
        for n in models:
            assert x['sha']==pred[n][i]['sha']
            p=pred[n][i]['pred']
            a=features(f,p)
            allow=a@w+b>=0
            pred[n][i]['keep']=allow.tolist()
            pred[n][i]['stain']=(a@v+c>=0).tolist()
            for cutoff in [.05,.5]:
                raw=[a for a in p if a[4]>=cutoff]
                filtered=[a for a,t in zip(p,allow) if a[4]>=cutoff and t]
                m1=score(x,raw)
                m2=score(x,filtered)
                for src in ['all',x['source']]:
                    stats[n+'/'+split+'/'+str(cutoff)+'/'+src].update(images=1,flagged=int(bool(raw)),retained=int(bool(filtered)),before=len(m1),after=len(m2),lost=len(m1-m2),boxes=len(raw),remaining=len(filtered))
    for n in models:(r/n/('print_'+split+'.json')).write_text(json.dumps(pred[n]))
known=np.array(labels)!=3
gold=np.array(labels)[known]==1
guess=np.array(stains)[known]
stats['stain']=dict(tp=int((gold&guess).sum()),truth=int(gold.sum()),positive=int(guess.sum()),known=int(known.sum()),metrics=list(map(float,precision_recall_fscore_support(gold,guess,average='binary')[:3])),truth_regions_kept=int(sum(gate)),all_regions=len(gate))
(r/'print_metrics.json').write_text(json.dumps(stats,indent=2))
for k,v in stats.items():
    if k=='stain' or k.endswith(('/all','/pink_flower')):print(k,v)
