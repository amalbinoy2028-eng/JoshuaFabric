"""Short EfficientAD-S CUDA pilot from verified clean training images only."""

from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
import tarfile
import time
import zipfile

import cv2
import numpy as np
from PIL import Image,ImageOps
import torch

from live_inspection import roi_pixels
from localization_geometry import box_iou,maximum_cardinality_iou_assignment
from phase8_roi_benchmark import OLD,ROOT,ROI
from score_phase6_grouped import read

TEACHER=Path("downloads/phase8_efficientad_teachers.zip")
AUX_OPTIONS=(Path("downloads/phase8_imagenette_alt.tgz"),Path("downloads/phase8_imagenette_verified.tgz"))
STEPS=192


def tensor(im,roi=False):
    im=ImageOps.exif_transpose(im).convert("RGB")
    if roi:
        im=im.crop(roi_pixels(*im.size,ROI))
    cells=np.array(im.resize((256,256),Image.Resampling.BILINEAR))
    return torch.from_numpy(cells).permute(2,0,1).unsqueeze(0).cuda().float()/255


def image(path):
    with Image.open(path) as im:
        return tensor(im,True)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def auxiliary_archive():
    for path in AUX_OPTIONS:
        if not path.is_file() or path.stat().st_size!=99003388:
            continue
        with path.open("rb") as stream:
            hashes=[]
            while data:=stream.read(8*1024*1024):
                hashes.append(hashlib.md5(data).digest())
        etag=f"{hashlib.md5(b''.join(hashes)).hexdigest()}-{len(hashes)}"
        if etag=="3427d2e98d0c9c71b46a11ee849c3676-12":
            return path
    raise ValueError("No complete ImageNette 160 archive matching the official S3 ETag")


def main():
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel

    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(431)
    rng=random.Random(431)
    out=ROOT/"efficientad"
    out.mkdir(parents=True,exist_ok=True)
    if digest(TEACHER)!="c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a":
        raise ValueError("Teacher ZIP does not match the Anomalib SHA-256")
    aux_archive=auxiliary_archive()
    manifest=read(OLD/"stain_pattern_manifest.json")
    sealed={r["sha"] for r in read(Path("runs/phase4/manifest.json"))["clean"]}
    clean=[r for r in manifest["train"] if not r["boxes"]]
    seen={r["sha"] for r in manifest["dev_clean_hardneg"]}|sealed
    if seen & {r["sha"] for r in clean}:
        raise ValueError("Clean training set overlaps excluded development or sealed data")
    patterned=[r for r in clean if r["source"]=="WFDD/grid_cloth"]
    raw=[r for r in clean if r["source"].startswith("RAW_FABRID/")]
    chosen=rng.sample(patterned,112)+rng.sample(raw,112)
    rng.shuffle(chosen)
    train,normal=chosen[:STEPS],chosen[STEPS:]
    model=EfficientAdModel(model_size="small").cuda()
    with zipfile.ZipFile(TEACHER) as archive:
        weights=next(n for n in archive.namelist() if n.endswith("pretrained_teacher_small.pth"))
        model.teacher.load_state_dict(torch.load(BytesIO(archive.read(weights)),weights_only=True))
    model.teacher.eval().requires_grad_(False)
    with torch.no_grad():
        sums=squares=None
        count=0
        for row in train:
            f=model.teacher(image(row["path"]))
            s=f.sum(dim=(0,2,3),keepdim=True)
            q=f.square().sum(dim=(0,2,3),keepdim=True)
            sums=s if sums is None else sums+s
            squares=q if squares is None else squares+q
            count+=f.shape[-1]*f.shape[-2]
        mean=sums/count
        model.mean_std["mean"].copy_(mean)
        model.mean_std["std"].copy_((squares/count-mean.square()).clamp_min(1e-8).sqrt())
    with tarfile.open(aux_archive,"r:gz") as archive:
        pool=[m for m in archive if m.isfile() and "/train/" in m.name and m.name.lower().endswith((".jpeg",".jpg"))]
        picks=sorted(rng.sample(pool,STEPS),key=lambda m:m.offset)
    # Reopen once and read in tar order without extracting any path.
    with tarfile.open(aux_archive,"r:gz") as archive:
        auxiliary=[]
        for member in picks:
            with archive.extractfile(member) as stream, Image.open(BytesIO(stream.read())) as im:
                auxiliary.append(np.asarray(im.convert("RGB").resize((256,256),Image.Resampling.BILINEAR)))
    rng.shuffle(auxiliary)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-5)
    model.train()
    model.teacher.eval()
    for i,(row,aux) in enumerate(zip(train,auxiliary,strict=True)):
        optimizer.zero_grad(set_to_none=True)
        aux_tensor=torch.from_numpy(aux.copy()).cuda().permute(2,0,1).unsqueeze(0).float()/255
        loss=sum(model(image(row["path"]),aux_tensor))
        if not torch.isfinite(loss):
            raise ValueError("Non-finite EfficientAD training loss")
        loss.backward()
        optimizer.step()
        if (i+1)%48==0:
            print(i+1,float(loss.detach()),flush=True)
    model.eval()
    with torch.inference_mode():
        maps=[[],[]]
        for row in normal:
            x=image(row["path"])
            s,d=model.compute_student_teacher_distance(x)
            for bucket,m in zip(maps,model.compute_maps(x,s,d,normalize=False),strict=True):
                bucket.append(m.flatten())
        for tag,m in zip(("st","ae"),maps,strict=True):
            values=torch.cat(m)
            for level,quantile in (("qa",.9),("qb",.995)):
                model.quantiles[f"{level}_{tag}"].copy_(torch.quantile(values,quantile))
    torch.save(model.state_dict(),out/"efficientad_s_pilot.pt")

    def anomaly(x):
        model.eval()
        with torch.inference_mode():
            return model(x).anomaly_map.squeeze().cpu().numpy()

    clean_scores=[float(anomaly(image(r["path"])).max()) for r in manifest["dev_clean_hardneg"]]
    threshold=float(np.nextafter(np.float32(sorted(clean_scores,reverse=True)[7]),np.float32(np.inf)))
    hits=flags=total=0
    ms=[]
    for row in manifest["dev_spot"]:
        w,h=row["size"]
        left,top,right,bottom=roi_pixels(w,h,ROI)
        x=image(row["path"])
        started=time.perf_counter()
        heat=anomaly(x)
        ms.append((time.perf_counter()-started)*1000)
        peak=float(heat.max())
        total+=len(row["boxes"])
        if peak<threshold:
            continue
        flags+=1
        _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(heat>=max(threshold,peak*.65)))
        sh,sw=heat.shape
        boxes=[[(left+a*(right-left)/sw)/w,(top+b*(bottom-top)/sh)/h,
                (left+(a+c)*(right-left)/sw)/w,(top+(b+d)*(bottom-top)/sh)/h]
               for a,b,c,d,area in stats[1:] if area>=4]
        hits+=len(maximum_cardinality_iou_assignment(
            [[box_iou(p,t) for t in row["boxes"]] for p in boxes],.50))
    report={"updates":STEPS,"teacher_sha256":digest(TEACHER),"aux_sha256":digest(aux_archive),
            "train_by_source":dict(Counter(r["source"] for r in train)),
            "clean_flagged":sum(s>=threshold for s in clean_scores),"clean_images":len(clean_scores),
            "spot_images_flagged":flags,"spot_iou50":hits,"spot_boxes":total,"threshold":threshold,
            "mean_gpu_map_ms":float(np.mean(ms)), "map_normalization_clean_train_images":len(normal)}
    (out/"scores.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)
    for path in sorted(Path("video").glob("*.mp4")):
        if path.name not in {"fabric stain.mp4","pant dirt.mp4","shirt ink.mp4"}:
            continue
        cap=cv2.VideoCapture(str(path))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES,count//2)
        ok,frame=cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot decode {path}")
        h,w=frame.shape[:2]
        a,b,c,d=roi_pixels(w,h,ROI)
        rgb=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        heat=anomaly(tensor(rgb,True))
        peak=float(heat.max())
        np.save(out/f"{path.stem}_roi_heat.npy",heat)
        from phase7_video_evidence import overlay_map,panel
        canvas=frame.copy()
        canvas[b:d,a:c]=overlay_map(frame[b:d,a:c],cv2.resize(heat,(c-a,d-b)))
        cv2.rectangle(canvas,(a,b),(c-1,d-1),(240,210,30),2)
        annotated=np.hstack((panel(frame,"Test clip"),panel(canvas,f"EfficientAD ROI, score {peak:.2f}")))
        cv2.imwrite(str(out/f"{path.stem}_heatmap.jpg"),annotated)


if __name__=="__main__":
    main()
