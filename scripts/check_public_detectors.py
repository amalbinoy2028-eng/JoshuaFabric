"""Development diagnostic only. COCO categories have no fabric label mapping."""
import hashlib, json, sys, time
from pathlib import Path
sys.path[:0] = ['downloads/visiondeps','downloads/upstream/rf-detr/src']
import numpy as np
import torch, torchvision
from PIL import Image
from evaluate_patchcore_unet_proposals import match_count
from evaluate_localization_geometry import annotations_for, read_manifest

out = Path('runs/jf_live_inspection_20261218/public')
out.mkdir(exist_ok=True)
manifest = Path('manifests/classifier_c2_unknown/val_manifest.csv')
paths = list(read_manifest(manifest)[0])
assert len(paths)==760
name = sys.argv[1]
assert name in ('nano','mobile')
weight = Path('downloads') / ('rf-detr-nano.pth' if name=='nano' else 'fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth')
sha = hashlib.sha256(weight.read_bytes()).hexdigest()
if name=='nano':
    assert hashlib.md5(weight.read_bytes()).hexdigest()=='fb6504cce7fbdc783f7a46991f07639f'
    from rfdetr import RFDETRNano
    model = RFDETRNano(pretrain_weights=str(weight.resolve()),device='cuda')
    def infer(im):
        d=model.predict(im,threshold=0.05)
        return d.xyxy,d.confidence
else:
    assert sha.startswith('907ea3f9')
    model=torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None)
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    model.eval().cuda()
    def infer(im):
        d=model([torchvision.transforms.functional.to_tensor(im).cuda()])[0]
        return d['boxes'].cpu().numpy(),d['scores'].cpu().numpy()

rows=[]
with torch.inference_mode():
    for i,path in enumerate(paths):
        im=Image.open(path).convert('RGB')
        truth=annotations_for(path,im.size)
        if i==0:
            for _ in range(3): infer(im)
        torch.cuda.synchronize()
        start=time.perf_counter()
        boxes,scores=infer(im)
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        pred=[dict(box=boxes[j].tolist(),score=float(scores[j])) for j in np.argsort(-scores)[:20]]
        rows.append(dict(index=i,ms=ms,truths=len(truth),pred=pred,
                         hits25=match_count(pred,truth,.25),hits50=match_count(pred,truth,.5)))
        if i==0: print(name,rows[0],flush=True)
summary=dict(model=name,weight_sha256=sha,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
             images=len(rows),p50_p95_ms=np.percentile([r['ms'] for r in rows],[50,95]).tolist(),
             peak_allocated_MB=torch.cuda.max_memory_allocated()/1e6,
             **{k:sum(r[k] for r in rows) for k in ['truths','hits25','hits50']})
print(summary)
(out/(name+'.json')).write_text(json.dumps(dict(summary=summary,rows=rows)))
