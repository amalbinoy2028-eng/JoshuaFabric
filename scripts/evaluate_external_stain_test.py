"""Evaluate frozen Phase 4 detectors on the verified locked stain test set.

This script never changes thresholds. It uses the already frozen 0.50 detector
threshold and reports image-level stain recall / clean-image alert burden as
primary evidence. Box matching is reported as recall only because the source
page describes a classification dataset and box exhaustiveness has not been
independently established.
"""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_convert, nms

sys.path[:0] = ["downloads/visiondeps", "downloads/upstream/rf-detr/src"]
from localization_geometry import box_iou, maximum_cardinality_iou_assignment  # noqa: E402


MANIFEST = Path("manifests/external_test/fabric_stain_test_manifest.csv")
OUT = Path("runs/phase5_stain/external_stain_model_test")
THRESHOLD = 0.50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_models():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this evaluation is configured for the RTX GPU")
    from rfdetr import RFDETRNano

    nano_ckpt_path = Path("runs/phase4/nano/best.pt")
    mobile_ckpt_path = Path("runs/phase4/mobile/best.pt")
    nano_ckpt = torch.load(nano_ckpt_path, map_location="cpu", weights_only=True)
    mobile_ckpt = torch.load(mobile_ckpt_path, map_location="cpu", weights_only=True)
    nano = RFDETRNano(pretrain_weights=str(Path("downloads/rf-detr-nano.pth").resolve()),
                      device="cuda").model.model
    nano.reinitialize_detection_head(2)
    nano.load_state_dict(nano_ckpt["model"])
    nano = nano.to("cuda").eval()
    mobile = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None)
    mobile.roi_heads.box_predictor = FastRCNNPredictor(
        mobile.roi_heads.box_predictor.cls_score.in_features, 2)
    mobile.load_state_dict(mobile_ckpt["model"])
    mobile.cuda().eval()
    mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]

    def predict_nano(image):
        resized = image.resize((384, 384), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).to("cuda").float().div_(255)
        start = time.perf_counter()
        with torch.inference_mode():
            output = nano(((tensor - mean) / std).unsqueeze(0))
        torch.cuda.synchronize()
        boxes = box_convert(output["pred_boxes"][0], "cxcywh", "xyxy").clamp(0, 1)
        scores = output["pred_logits"][0, :, 0].sigmoid()
        keep = nms(boxes, scores, .50)[:20]
        width, height = image.size
        result = [[float(box[0] * width), float(box[1] * height),
                   float(box[2] * width), float(box[3] * height), float(score)]
                  for box, score in zip(boxes[keep], scores[keep], strict=True)
                  if float(score) >= THRESHOLD]
        return result, (time.perf_counter() - start) * 1000

    def predict_mobile(image):
        array = np.asarray(image, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).to("cuda").float().div_(255)
        start = time.perf_counter()
        with torch.inference_mode():
            output = mobile([tensor])[0]
        torch.cuda.synchronize()
        result = [[float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)]
                  for box, score, label in zip(output["boxes"], output["scores"], output["labels"], strict=True)
                  if int(label) == 1 and float(score) >= THRESHOLD][:20]
        return result, (time.perf_counter() - start) * 1000

    return {"nano": predict_nano, "mobile": predict_mobile}, {
        "nano": sha256(nano_ckpt_path), "mobile": sha256(mobile_ckpt_path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    predictor, checkpoint_hashes = load_models()
    totals = {name: {"stain_images": 0, "stain_images_flagged": 0,
                     "clean_images": 0, "clean_images_flagged": 0,
                     "truth_boxes": 0, "hits_iou25": 0, "hits_iou50": 0,
                     "predictions_on_stain_images": 0, "predictions_on_clean_images": 0,
                     "inference_ms": []} for name in predictor}
    rows = []
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["image_path"])
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            truth = json.loads(row["boxes_xyxy_px"])
            is_stain = row["truth"] == "stain"
            item = {"path": str(path.resolve()), "sha256": row["sha256"],
                    "truth": row["truth"], "truth_boxes": len(truth), "models": {}}
            for name, predict in predictor.items():
                predictions, elapsed_ms = predict(image)
                matrix = [[box_iou(pred[:4], gt) for gt in truth] for pred in predictions]
                hit25 = len(maximum_cardinality_iou_assignment(matrix, .25)) if truth else 0
                hit50 = len(maximum_cardinality_iou_assignment(matrix, .50)) if truth else 0
                values = totals[name]
                values["inference_ms"].append(elapsed_ms)
                if is_stain:
                    values["stain_images"] += 1
                    values["stain_images_flagged"] += bool(predictions)
                    values["truth_boxes"] += len(truth)
                    values["hits_iou25"] += hit25
                    values["hits_iou50"] += hit50
                    values["predictions_on_stain_images"] += len(predictions)
                else:
                    values["clean_images"] += 1
                    values["clean_images_flagged"] += bool(predictions)
                    values["predictions_on_clean_images"] += len(predictions)
                item["models"][name] = {
                    "prediction_count": len(predictions),
                    "stain_image_flag": bool(predictions),
                    "matched_box_hits_iou25_one_to_one": hit25,
                    "matched_box_hits_iou50_one_to_one": hit50,
                    "inference_ms": elapsed_ms,
                    "predictions_xyxy_score": predictions,
                }
            rows.append(item)
    for name, values in totals.items():
        values["stain_image_recall"] = values["stain_images_flagged"] / values["stain_images"]
        values["clean_image_alert_rate"] = values["clean_images_flagged"] / values["clean_images"]
        values["box_matched_recall_iou25"] = values["hits_iou25"] / values["truth_boxes"]
        values["box_matched_recall_iou50"] = values["hits_iou50"] / values["truth_boxes"]
        values["inference_ms_mean"] = sum(values["inference_ms"]) / len(values["inference_ms"])
        values["inference_ms_p95"] = float(np.percentile(values["inference_ms"], 95))
        del values["inference_ms"]
    report = {
        "dataset_manifest": str(MANIFEST.resolve()),
        "dataset_manifest_sha256": sha256(MANIFEST),
        "policy": "All source images are locked external test only; thresholds were frozen at 0.50 before evaluation.",
        "threshold": THRESHOLD,
        "checkpoint_sha256": checkpoint_hashes,
        "primary_metrics": "Stain-image recall and clean-image alert rate; one-to-one box-matched recall is secondary.",
        "limitations": [
            "Public source has 398 stain and 68 defect-free images but no official train/validation/test split.",
            "The source page describes a classification benchmark; box exhaustiveness and annotation quality were not independently established.",
            "Still images do not measure physical-event recall, false alerts per minute, tracking duplicates, or phone latency.",
        ],
        "models": totals,
        "images": rows,
    }
    report_path = OUT / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=2))
    print(f"per_image_predictions={OUT / 'predictions.json'}")
    (OUT / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
