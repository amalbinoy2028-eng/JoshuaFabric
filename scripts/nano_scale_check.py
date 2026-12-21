import os
"""Single controlled scale check on the garment development split."""
import json,sys,time
from pathlib import Path
sys.path[:0]=['downloads/visiondeps','downloads/upstream/sahi']
from sahi.slicing import get_slice_bboxes
import cv2,torch,torchvision
from torchvision.ops import nms
from localization_geometry import box_iou,maximum_cardinality_iou_assignment as match
root=Path(os.environ.get('FABRIC_RUN','runs/box_pilot_01'))
torch.set_num_threads(3)
cv2.setNumThreads(1)
sys.path.insert(0,'downloads/upstream/rf-detr/src')
from rfdetr import RFDETRNano
model=RFDETRNano(pretrain_weights=str(Path('downloads/rf-detr-nano.pth').resolve()),device='cuda').model.model
model.reinitialize_detection_head(2)
def detect(ims):
    ims=torch.stack(ims)
    out=model((ims-ims.new_tensor([.485,.456,.406])[:,None,None])/ims.new_tensor([.229,.224,.225])[:,None,None])
    for boxes,logits in zip(out['pred_boxes'],out['pred_logits']):
        scores=logits[:,0].sigmoid()
        keep=scores>=.05
        yield dict(boxes=torchvision.ops.box_convert(boxes[keep],'cxcywh','xyxy').clamp(0,1)*384,scores=scores[keep])

state=torch.load(root/'nano/best.pt',map_location='cpu',weights_only=True)
model.load_state_dict(state['model'])
model.cuda().eval()
rows=[]
start=time.perf_counter()
with torch.inference_mode():
 for x in json.loads((root/'manifest.json').read_text())['extra']:
    im=cv2.cvtColor(cv2.imread(x['path']),cv2.COLOR_BGR2RGB)
    h,w=im.shape[:2]
    tiles=get_slice_bboxes(h,w,384,384,overlap_height_ratio=.2,overlap_width_ratio=.2)
    output=[]
    for i in range(0,len(tiles),4):
        part=tiles[i:i+4]
        ims=[torch.from_numpy(cv2.resize(im[y:b,a:r],(384,384))).permute(2,0,1).cuda().float()/255 for a,y,r,b in part]
        for d,(a,y,r,b) in zip(detect(ims),part):
            boxes=d['boxes']
            boxes=(boxes*boxes.new_tensor([r-a,b-y,r-a,b-y])/384+boxes.new_tensor([a,y,a,y]))/boxes.new_tensor([w,h,w,h])
            output.append(torch.cat([boxes,d['scores'][:,None]],1))
    allboxes=torch.cat(output)
    p=allboxes[nms(allboxes[:,:4],allboxes[:,4],.5)[:20]].cpu().tolist()
    gt=x['boxes']
    small=[b for b in gt if (b[2]-b[0])*(b[3]-b[1])*w*h<=256]
    def hits(truth,k):
        return len(match([[box_iou(b[:4],g) for g in truth] for b in p],k))
    rows.append(dict(sha=x['sha'],pred=p,tiles=len(tiles),h25=hits(gt,.25),h50=hits(gt,.5),tiny25=hits(small,.25)))
print({k:sum(r[k] for r in rows) for k in ['tiles','h25','h50','tiny25']},time.perf_counter()-start)
(root/'nano/tiled.json').write_text(json.dumps(rows))
