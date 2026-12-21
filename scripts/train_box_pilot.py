"""Paired fabric detector pilots. Run from repository root with the project venv."""
import sys, time, json, random, hashlib, shutil
from pathlib import Path
sys.path[:0]=['downloads/visiondeps','downloads/upstream/rf-detr/src']
import torch, torchvision, cv2, numpy as np
from torchvision.ops import box_convert,nms
from localization_geometry import maximum_cardinality_iou_assignment as assign, box_iou
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(3)
cv2.setNumThreads(1)
seed=431
torch.manual_seed(seed)
name=sys.argv[1]
assert name in ('mobile','nano')
root=Path('runs/box_pilot_01')
out=root/name
out.mkdir(exist_ok=True)
def log(*args):
    print(*args,flush=True)
    with (out/'log.txt').open('a') as f: print(*args,file=f)
m=(root/'manifest.json').read_bytes()
digest=hashlib.sha256(m).hexdigest()
data=json.loads(m)
train=[]
for src in ['BDFD9_v3','FabriD-V5','TILDA-OBB-v1']:
    pool=[x for x in data['train'] if x['source']==src]
    random.Random(seed).shuffle(pool)
    train.extend(list({x['group']:x for x in pool}.values())[:256])
assert len(train)==768
(out/'parents.json').write_text(json.dumps([x['sha'] for x in train]))
nano=name=='nano'
w=Path('downloads')/('rf-detr-nano.pth' if nano else 'fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth')
assert hashlib.sha256(w.read_bytes()).hexdigest()==json.loads((Path('runs/jf_live_inspection_20261218/public')/(name+'.json')).read_text())['summary']['weight_sha256']
if nano:
    from rfdetr import RFDETRNano
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    rf=RFDETRNano(pretrain_weights=str(w.resolve()),device='cuda')
    model=rf.model.model
    model.reinitialize_detection_head(2)
    cfg=rf.model_config.model_copy(update={'num_classes':1})
    criterion,_=build_criterion_from_config(cfg,TrainConfig(dataset_dir='datasets'))
    criterion.cuda()
else:
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model=torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None)
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,2)
model.backbone.requires_grad_(False)
model.cuda()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
def decode(x):
    raw=Path(x['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==x['sha']
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=im.shape[:2]
    size=(384,384) if nano else (round(w*min(320/min(h,w),640/max(h,w))),round(h*min(320/min(h,w),640/max(h,w))))
    return torch.from_numpy(cv2.cvtColor(cv2.resize(im,size),cv2.COLOR_BGR2RGB)).permute(2,0,1)
with ThreadPoolExecutor(5) as ex:
    images=dict(zip([x['sha'] for x in train+data['val']+data['extra']],ex.map(decode,train+data['val']+data['extra'])))
def batch(rows,rng=None):
    ims,targets=[],[]
    for x in rows:
        im=images[x['sha']].cuda().float()/255
        b=torch.tensor(x['boxes'],device='cuda')
        if rng and rng.random()<.5:
            im=im.flip(2)
            b[:,[0,2]]=1-b[:,[2,0]]
        if nano:
            im=(im-mean)/std
            b=box_convert(b,'xyxy','cxcywh')
        else:
            h,w=im.shape[-2:]
            b=b*b.new_tensor([w,h,w,h])
        ims.append(im)
        targets.append(dict(boxes=b,labels=torch.full((len(b),),0 if nano else 1,dtype=torch.long,device='cuda')))
    return (torch.stack(ims) if nano else ims),targets
@torch.no_grad()
def evaluate(rows,tag):
    model.eval()
    results=[]
    counts=defaultdict(lambda:[0]*6)
    times=[]
    for i in range(0,len(rows),4):
        part=rows[i:i+4]
        torch.cuda.synchronize()
        t=time.perf_counter()
        ims,_=batch(part)
        pred=model(ims)
        boxes=[]
        if nano:
            for b,s in zip(pred['pred_boxes'],pred['pred_logits']):
                b=box_convert(b,'cxcywh','xyxy').clamp(0,1)
                s=s[:,0].sigmoid()
                keep=nms(b,s,.5)[:20]
                keep=keep[s[keep]>=.05]
                boxes.append(torch.cat([b[keep],s[keep,None]],1).cpu().tolist())
        else:
            for d,im in zip(pred,ims):
                h,w=im.shape[-2:]
                b=d['boxes'][:20]
                boxes.append(torch.cat([b/b.new_tensor([w,h,w,h]),d['scores'][:20,None]],1).cpu().tolist())
        times.append((time.perf_counter()-t)*1000/len(part))
        for x,p in zip(part,boxes):
            truth=x['boxes']
            matrix=[[box_iou(b[:4],g) for g in truth] for b in p]
            w,h=x['size']
            tiny=[g for g in truth if (g[2]-g[0])*(g[3]-g[1])*w*h<=256]
            hits=[len(truth),len(assign(matrix,.25)),len(assign(matrix,.50)),len(tiny),len(assign([[box_iou(b[:4],g) for g in tiny] for b in p],.25)),len(p)]
            for key in ['all',x['source']]:
                counts[key]=[a+b for a,b in zip(counts[key],hits)]
            results.append(dict(sha=x['sha'],pred=p,hits=hits))
    (out/(tag+'.json')).write_text(json.dumps(results))
    log(tag,dict(counts),'mean_batch_ms_per_image',round(np.mean(times),2))
    return counts['all']
last=out/'last.pt'
best=out/'best.pt'
start=1
score=(-1,-1)
history=[]
if last.exists():
    ck=torch.load(last,map_location='cpu',weights_only=True)
    assert ck['digest']==digest
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    torch.set_rng_state(ck['rng'])
    torch.cuda.set_rng_state(ck['gpu'])
    start=ck['epoch']+1
    score=ck['score']
    history=ck['history']
log('ready',name,'next epoch',start,'manifest',digest)
for epoch in range(start,4):
    t=time.perf_counter()
    model.train()
    model.backbone.eval()
    rng=random.Random(seed+epoch)
    order=rng.sample(train,len(train))
    losses=[]
    for i in range(0,len(order),2):
        ims,targets=batch(order[i:i+2],rng)
        opt.zero_grad(set_to_none=True)
        if nano:
            parts=criterion(model(ims),targets)
            loss=sum(v*criterion.weight_dict[k] for k,v in parts.items() if k in criterion.weight_dict)
        else:
            loss=sum(model(ims,targets).values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if i%128==0: log(epoch,i+2,'loss',round(float(np.mean(losses)),4),'seconds',round(time.perf_counter()-t,1))
    metrics=evaluate(data['val'],f'epoch{epoch}')
    current=(metrics[2],metrics[1])
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)),metrics=metrics,seconds=time.perf_counter()-t,MB=torch.cuda.max_memory_allocated()/1e6))
    log(history[-1])
    torch.save(dict(epoch=epoch,model=model.state_dict(),opt=opt.state_dict(),history=history,score=max(current,score),digest=digest,rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),name=name),out/'temp.pt')
    (out/'temp.pt').replace(last)
    if current>score:
        shutil.copyfile(last,best)
        score=current
    (out/'history.json').write_text(json.dumps(history,indent=2))
ck=torch.load(best,map_location='cpu',weights_only=True)
model.load_state_dict(ck['model'])
log('best reload',ck['epoch'])
assert evaluate(data['val'],'reloaded')==ck['history'][-1]['metrics']
evaluate(data['extra'],'garment')
log('finished',name)
