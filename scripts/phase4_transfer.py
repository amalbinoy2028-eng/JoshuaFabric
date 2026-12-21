"""AITEX development strip diagnostic for the two new detectors and their controls."""
import sys, json, csv, time
from pathlib import Path
sys.path[:0]=['downloads/visiondeps','downloads/upstream/rf-detr/src']
import cv2, numpy as np, torch, torchvision
from torchvision.ops import nms,box_convert
from localization_geometry import box_iou
torch.set_num_threads(3)
cv2.setNumThreads(1)
root=Path('runs/phase4')
name=sys.argv[1]
nano=name=='nano'
if nano:
    from rfdetr import RFDETRNano
    model=RFDETRNano(pretrain_weights=str(Path('downloads/rf-detr-nano.pth').resolve()),device='cuda').model.model
    model.reinitialize_detection_head(2)
else:
    model=torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None,num_classes=2)
model.cuda().eval()
size=384 if nano else 320
@torch.no_grad()
def proposals(im):
    h,w=im.shape[:2]
    starts=sorted(set(list(range(0,w-h,192))+[w-h]))
    p=[]
    for j in range(0,len(starts),8):
        offsets=starts[j:j+8]
        images=torch.from_numpy(np.stack([cv2.resize(im[:,a:a+h],(size,size)) for a in offsets])).cuda().permute(0,3,1,2).float()/255
        if nano:
            d=model((images-images.new_tensor([.485,.456,.406])[:,None,None])/images.new_tensor([.229,.224,.225])[:,None,None])
            pairs=zip(box_convert(d['pred_boxes'],'cxcywh','xyxy').clamp(0,1),d['pred_logits'][:,:,0].sigmoid())
        else:
            pairs=((x['boxes']/size,x['scores']) for x in model(list(images)))
        for a,(b,s) in zip(offsets,pairs):
            k=s>=.05
            p.append(torch.cat([b[k]*h+b.new_tensor([a,0,a,0]),s[k,None]],1))
    allboxes=torch.cat(p)
    return allboxes[nms(allboxes[:,:4],allboxes[:,4],.50)[:20]].cpu().tolist()
with open('manifests/unet/val.csv',encoding='utf-8-sig') as f:
    rows=[x for x in csv.DictReader(f) if x['dataset']=='AITEX']
assert len(rows)==50
for stage,folder in [('pilot',Path('runs/box_pilot_01')),('phase4',root)]:
    ck=torch.load(folder/name/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model'])
    del ck
    output=[]
    for row in rows:
        im=cv2.cvtColor(cv2.imread(row['path']),cv2.COLOR_BGR2RGB)
        p=proposals(im)
        gt=None
        if row['label']=='1':
            mask=np.maximum.reduce([cv2.imread(m,0) for m in json.loads(row['mask_paths'])])
            x,y,w,h=cv2.boundingRect(mask)
            assert w*h>0
            gt=[x,y,x+w,y+h]
        output.append(dict(file=row['filename'],gt=gt,pred=p))
    (root/name/('aitex_'+stage+'.json')).write_text(json.dumps(output))
    for t in [.05,.50]:
        a=[x for x in output if x['gt']]
        c=[x for x in output if not x['gt']]
        flag=lambda x:any(b[4]>=t for b in x['pred'])
        hit=lambda x:any(b[4]>=t and box_iou(b[:4],x['gt'])>=.5 for b in x['pred'])
        tp=sum(map(flag,a))
        fp=sum(map(flag,c))
        print(name,stage,t,'flagged positive',tp,'localized',sum(map(hit,a)),'flagged clean',fp,'accuracy',(tp+len(c)-fp)/len(output),flush=True)
