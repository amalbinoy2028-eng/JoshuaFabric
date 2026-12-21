"""Calibrate fixed-region GPU detectors without opening the supplied clips."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from live_inspection import Phase4MobileInspector, roi_propose, roi_pixels
from phase7_tiles import BASE, C2, OLD, load_nano
from score_phase6_grouped import read, score

ROOT = Path("runs/phase8")
ROI = (.10,.10,.90,.90)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--exact-mobile",action="store_true")
    args=cli.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    manifest = read(OLD/"stain_pattern_manifest.json")
    results = read(ROOT/"development.json")["modes"] if args.exact_mobile else {}
    for name in (("mobile",) if args.exact_mobile else ("nano","mobile")):
        model = load_nano(BASE) if name == "nano" else Phase4MobileInspector(
            "cuda",Path("runs/phase4/mobile/best.pt"),C2,0,True)
        if name == "mobile" and args.exact_mobile:
            model.model.roi_heads.score_thresh=.001
        elif name == "mobile":
            # The frozen TorchVision model has an internal .05 floor.
            model.score_threshold = .05
        for mode,roi,amp in (("full",None,False),("roi",ROI,False),("roi_fp16",ROI,True)):
            key = f"{name}_{mode}"
            try:
                with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
                    roi_propose(model,Image.new("RGB",(478,850)),roi)
            except RuntimeError as error:
                if not amp:
                    raise
                results[key] = {"unsupported":str(error)}
                continue
            splits, timing = {}, {}
            for split in ("dev_clean_hardneg","dev_spot"):
                splits[split],durations = [],[]
                for row in manifest[split]:
                    with Image.open(row["path"]) as opened:
                        image=ImageOps.exif_transpose(opened).convert("RGB")
                    w,h=image.size
                    start=time.perf_counter()
                    with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
                        boxes,_=roi_propose(model,image,roi)
                    durations.append((time.perf_counter()-start)*1000)
                    preds=[[a/w,b/h,c/w,d/h,s] for (a,b,c,d),s in zip(boxes,model.last_detection_scores,strict=True)]
                    splits[split].append((row,preds))
                timing[split] = sum(durations)/len(durations)
            clean, spots = splits["dev_clean_hardneg"], splits["dev_spot"]
            threshold=None
            if args.exact_mobile:
                peaks=sorted((max((p[4] for p in boxes),default=-1)
                              for _,boxes in clean),reverse=True)
                threshold=max(.001,float(np.nextafter(np.float32(peaks[7]),np.float32(np.inf))))
            metrics=score(clean,spots,7,threshold)
            inside=[]
            for row,preds in spots:
                w,h=row["size"]
                a,b,c,d=roi_pixels(w,h,ROI)
                inside.append(({**row,"boxes":[t for t in row["boxes"]
                    if t[0]*w>=a and t[1]*h>=b and t[2]*w<=c and t[3]*h<=d]},preds))
            results[key]={**metrics,"roi":roi,"fp16":amp,"mean_proposal_ms":timing,
                          "same_inside_roi_targets":score(clean,inside,7,metrics["threshold"])}
            print(key,json.dumps(results[key]),flush=True)
        del model
    summary={"roi_normalized":ROI,"clean_budget":7,"scope":"Development only; all spot targets count, including targets outside ROI.",
             "modes":results}
    if args.exact_mobile:
        summary["mobile_internal_score_floor"]=.001
    (ROOT/("development_exact.json" if args.exact_mobile else "development.json")).write_text(
        json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
