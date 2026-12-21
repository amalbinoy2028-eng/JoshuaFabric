"""Save box, C2 crop and heatmap evidence on the three supplied test clips."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from patchcore import load_model, transform_for
from localization_geometry import box_iou
from phase7_tiles import BASE, C2, OLD, ROOT, load_nano, predict
from score_phase6_grouped import read
from live_inspection import Phase4MobileInspector


def overlay_map(image, values):
    top = float(np.quantile(values, .995))
    scaled = np.uint8(np.clip(values / max(top, 1e-6), 0, 1) * 255)
    return cv2.addWeighted(image, .48, cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), .52, 0)


def panel(image, title):
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (round(w * 325 / h), 325), interpolation=cv2.INTER_AREA)
    bg = np.zeros((350, 242, 3), np.uint8)
    bg[25:, :scaled.shape[1]] = scaled
    cv2.putText(bg, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
    return bg


def box_panel(frame, image, inspector, predictions, cutoff, folder, name):
    overlay = frame.copy()
    h, w = frame.shape[:2]
    rows = []
    for item in predictions:
        if item[4] < cutoff:
            continue
        xyxy = tuple(int(round(a*b)) for a,b in zip(item[:4], [w,h,w,h]))
        x0,y0,x1,y1 = xyxy
        if x0 >= x1 or y0 >= y1:
            continue
        crop = inspector.classifier_crop(image, xyxy)
        _, confidence, label = inspector.classify_crop(crop)
        short = {"stain/discolouration": "stain", "Unknown / Needs Review": "review"}.get(label, label)
        color = (0,200,255) if short == "review" else (70,240,70)
        cv2.rectangle(overlay,(x0,y0),(x1,y1),color,2)
        cv2.putText(overlay,f"{short} {item[4]:.2f}/{confidence:.2f}", (x0,max(14,y0-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
        crop_path = folder / f"{name}_crop{len(rows)+1}.jpg"
        crop.save(crop_path)
        rows.append({"xyxy":xyxy,"detector_score":item[4],"c2_category":label,
                     "c2_score":confidence,"crop":str(crop_path)})
    return overlay, rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--tiled-threshold", type=float, required=True)
    args = parser.parse_args()
    out = ROOT / "heatmaps"
    out.mkdir(parents=True, exist_ok=True)
    model = load_nano(args.checkpoint)
    tile_model = model if args.checkpoint.resolve() == BASE.resolve() else load_nano(BASE)
    mobile_settings = read(OLD / "matched_roll_alerts.json")["Frozen Mobile"]["0.05"]
    mobile = Phase4MobileInspector("cuda", Path("runs/phase4/mobile/best.pt"), C2,
                                   mobile_settings["threshold"], True)
    patchcore, config = load_model(Path("artifacts/final/patchcore_v4.pt"), "cuda")
    transform = transform_for(config)
    sources = read(ROOT / "videos/input_media.json")
    manual = read(ROOT / "videos/shirt_ink_manual_boxes.json")
    evidence = []
    for name, meta in sources.items():
        cap = cv2.VideoCapture(str(Path("video") / name))
        gallery = []
        for index in (meta["frames"]//5, meta["frames"]//2, 4*meta["frames"]//5):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Unable to decode {name} at frame {index}")
            h,w = frame.shape[:2]
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            raw = predict(tile_model,image,True)
            full_preds = raw["full"] if tile_model is model else predict(model,image,False)["full"]
            stem = f"{Path(name).stem.replace(' ','_')}_{index}"
            full, full_boxes = box_panel(frame,image,model,full_preds,args.threshold,out,stem+"_full")
            tiles, tile_boxes = box_panel(frame,image,model,raw["fusion"],args.tiled_threshold,out,stem+"_tiles")
            boxes, _ = mobile.propose(image)
            mobile_preds = [[a/w,b/h,c/w,d/h,p] for (a,b,c,d),p in zip(boxes,mobile.last_detection_scores)]
            mobile_view, mobile_boxes = box_panel(frame,image,mobile,mobile_preds,mobile_settings["threshold"],
                                                  out,stem+"_mobile")
            result = patchcore(transform(image).unsqueeze(0).to("cuda"))
            anomaly = cv2.resize(result.anomaly_map[0,0].cpu().numpy(),(w,h))
            # Local chroma difference can highlight faint color shifts. It is
            # only visual evidence and is sensitive to prints and lighting.
            chroma = cv2.cvtColor(frame,cv2.COLOR_BGR2LAB).astype(np.float32)[...,1:]
            smooth = cv2.GaussianBlur(chroma,(0,0),max(3,min(w,h)*.035))
            color_residual = np.linalg.norm(chroma-smooth,axis=2)
            np.savez_compressed(out/f"{stem}_maps.npz",patchcore=anomaly,local_lab=color_residual)
            reference = manual["frames"].get(str(index)) if name == manual["clip"] else None
            extra = {}
            if reference:
                x0,y0,x1,y1 = reference
                raw_view = frame.copy()
                cv2.rectangle(raw_view,(x0,y0),(x1,y1),(255,195,20),2)
                extra["approximate_truth_box"] = reference
                extra["max_iou"] = {
                    mode:max((box_iou(row["xyxy"],reference) for row in rows),default=0.0)
                    for mode,rows in (("full",full_boxes),("fusion",tile_boxes),("mobile",mobile_boxes))}
                extra["stain_named_iou50"] = {
                    mode:any(box_iou(row["xyxy"],reference) >= .50
                             and row["c2_category"] == "stain/discolouration" for row in rows)
                    for mode,rows in (("full",full_boxes),("fusion",tile_boxes),("mobile",mobile_boxes))}
                extra["heat_peak_in_truth_percentile"] = {
                    mode:float(np.mean(values <= np.max(values[y0:y1,x0:x1])))
                    for mode,values in (("patchcore",anomaly),("lab",color_residual))}
            else:
                raw_view = frame
            gallery.append(np.hstack([panel(raw_view,f"{index/meta['fps']:.2f}s reference"),panel(full,"Nano full + C2"),
                          panel(tiles,"Nano fusion + C2"),panel(mobile_view,"Mobile + C2"),
                          panel(overlay_map(frame,anomaly),"PatchCore relative heat"),
                          panel(overlay_map(frame,color_residual),"Lab chroma residual")]))
            evidence.append({"clip":name,"frame":index,"time_s":index/meta["fps"],"full":full_boxes,
                             "fusion":tile_boxes,"mobile":mobile_boxes,
                             "patchcore_image_score":float(result.pred_score[0]), **extra})
        cap.release()
        cv2.imwrite(str(out/f"{Path(name).stem.replace(' ','_')}_comparison.jpg"),np.vstack(gallery))
    (out/"box_and_label_evidence.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
