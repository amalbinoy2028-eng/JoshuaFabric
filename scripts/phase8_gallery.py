"""Render fixed-ROI test boxes, crop labels and PatchCore heat overlays."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from live_inspection import Phase4MobileInspector, roi_pixels, roi_propose
from patchcore import load_model, transform_for
from phase7_tiles import BASE,C2,load_nano
from phase7_video_evidence import box_panel,overlay_map,panel
from phase8_roi_benchmark import ROOT,ROI
from score_phase6_grouped import read


@torch.inference_mode()
def main():
    out=ROOT/"visualizations"
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    dev=read(ROOT/"development_exact.json")["modes"]
    clips=read(Path("runs/phase7/videos/input_media.json"))
    models=(("nano",load_nano(BASE)),
            ("mobile",Phase4MobileInspector("cuda",Path("runs/phase4/mobile/best.pt"),C2,0,True)))
    models[1][1].model.roi_heads.score_thresh=.001
    patch,config=load_model(Path("artifacts/final/patchcore_v4.pt"),"cuda")
    transform=transform_for(config)
    rows=[]
    for name,meta in clips.items():
        capture=cv2.VideoCapture(str(Path("video")/name))
        cards=[]
        for frame_id in (meta["frames"]//5,meta["frames"]//2,4*meta["frames"]//5):
            capture.set(cv2.CAP_PROP_POS_FRAMES,frame_id)
            ok,frame=capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {name} at {frame_id}")
            h,w=frame.shape[:2]
            a,b,c,d=roi_pixels(w,h,ROI)
            im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            raw=frame.copy()
            cv2.rectangle(raw,(a,b),(c-1,d-1),(240,210,30),2)
            cards_at_frame=[panel(raw,f"Frame {frame_id} | ROI")]
            data={"clip":name,"frame":frame_id,"roi":[a,b,c,d]}
            for tag,model in models:
                config=dev[f"{tag}_roi"]
                half=dev[f"{tag}_roi_fp16"]
                amp=("threshold" in half and half["iou50"]>=config["iou50"]-2
                     and half["clean_alerts"]==config["clean_alerts"]
                     and half["mean_proposal_ms"]["dev_spot"]<.9*config["mean_proposal_ms"]["dev_spot"])
                if amp:
                    config=half
                with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
                    found,_=roi_propose(model,im,ROI)
                boxes=[[x/w,y/h,u/w,v/h,s] for (x,y,u,v),s in zip(found,model.last_detection_scores,strict=True)]
                view,records=box_panel(raw,im,model,boxes,config["threshold"],out,
                                       f"{Path(name).stem}_{frame_id}_{tag}")
                cards_at_frame.append(panel(view,f"{tag} ROI + C2"))
                data[tag]=records
            result=patch(transform(im.crop((a,b,c,d))).unsqueeze(0).cuda())
            heat=result.anomaly_map[0,0].cpu().numpy()
            np.save(out/f"{Path(name).stem}_{frame_id}_patchcore.npy",heat)
            view=raw.copy()
            view[b:d,a:c]=overlay_map(frame[b:d,a:c],cv2.resize(heat,(c-a,d-b)))
            cards_at_frame.append(panel(view,"PatchCore ROI heat"))
            cards.append(np.hstack(cards_at_frame))
            rows.append(data)
        capture.release()
        cv2.imwrite(str(out/f"{Path(name).stem}_roi_comparison.jpg"),np.vstack(cards))
    (out/"sampled_boxes.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
