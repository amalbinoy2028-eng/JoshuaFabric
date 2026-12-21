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
root=Path('runs/phase4')
out=root/name
out.mkdir(exist_ok=True)
def log(*args):
    print(*args,flush=True)
    with (out/'log.txt').open('a') as f: print(*args,file=f)
m=(root/'manifest.json').read_bytes()
digest=hashlib.sha256(m).hexdigest()
data=json.loads(m)
train=data['train']
assert len(train)>4000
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
prior=Path('runs/box_pilot_01')
control=prior/name/'best.pt'
assert hashlib.sha256(control.read_bytes()).hexdigest()==json.loads((prior/'summary.json').read_text())[name]['sha256']
init=torch.load(control,map_location='cpu',weights_only=True)
assert init['name']==name and init['epoch']==3
model.load_state_dict(init['model'])
del init
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5,weight_decay=1e-4)
mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
cache=Path('datasets/derived/phase4')/name
packed=None
if (cache/'offsets.json').exists():
    offsets=json.loads((cache/'offsets.json').read_text())
    packed=np.memmap(cache/'packed.bin',dtype='uint8',mode='c')
def cached_array(key):
    if packed is None:return np.load(cache/(key+'.npy'))
    offset,shape=offsets[key]
    return np.ndarray(shape,dtype=np.uint8,buffer=packed,offset=offset)
def batch(rows,rng=None):
    ims,targets=[],[]
    for x in rows:
        im=torch.from_numpy(cached_array(x['key'])).permute(2,0,1).cuda().float()/255
        b=torch.tensor(x['boxes'],device='cuda',dtype=torch.float32).reshape(-1,4)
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
    log(tag,counts['all'],'mean_batch_ms_per_image',round(np.mean(times),2))
    return counts['all']
last=out/'last.pt'
best=out/'best.pt'
start=4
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
if start==4:
    evaluate(data['val'][:2],'smoke')
    evaluate(data['clean'],'baseline_clean')
B=8
for epoch in range(start,8):
    if history and epoch-max(history,key=lambda h:(h['metrics'][2],h['metrics'][1]))['epoch']>2:break
    t=time.perf_counter()
    model.train()
    model.backbone.eval()
    rng=random.Random(seed+epoch)
    order=rng.sample(train,len(train))
    losses=[]
    for i in range(0,len(order),B):
        ims,targets=batch(order[i:i+B],rng)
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
        if i%512==0: log(epoch,i+B,'loss',round(float(np.mean(losses)),4),'seconds',round(time.perf_counter()-t,1))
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
evaluate(data['clean'],'clean')
log('finished',name)
