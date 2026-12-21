"""Run frozen Phase 4 Nano and Mobile detectors on user-provided stain stills.

These two illustrative photos are locked as qualitative test-only evidence.
Their approximate hand boxes are not suitable for model selection or AP.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_convert, nms

sys.path[:0] = ["downloads/visiondeps", "downloads/upstream/rf-detr/src"]
from localization_geometry import box_iou, maximum_cardinality_iou_assignment  # noqa: E402


EXAMPLES = [
    {"path": Path("datasets/external_test/user_stain_examples_1.png"),
     "boxes": [[66, 0, 154, 49], [326, 0, 402, 42], [54, 168, 153, 274],
               [324, 158, 406, 243], [183, 350, 293, 410]],
     "substances": ["unknown stain", "unknown stain", "unknown stain", "unknown stain", "unknown stain"]},
    {"path": Path("datasets/external_test/user_stain_examples_2.png"),
     "boxes": [[102, 0, 187, 88], [267, 0, 358, 86], [468, 0, 546, 82],
               [94, 184, 191, 270], [269, 178, 353, 264], [467, 176, 554, 267],
               [53, 377, 144, 466], [231, 359, 327, 457], [429, 365, 540, 484]],
     "substances": ["ketchup", "red wine", "mustard", "lipstick", "turmeric",
                    "chocolate", "blue ink", "coffee", "olive oil"]},
]
THRESHOLD = 0.50  # Frozen Phase 4 operating-point threshold; not tuned on these images.
OUT = Path("runs/phase5_stain/user_image_smoke")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nano-checkpoint", type=Path, default=Path("runs/phase4/nano/best.pt"))
    parser.add_argument("--nano-threshold", type=float, default=THRESHOLD)
    parser.add_argument("--mobile-threshold", type=float, default=THRESHOLD)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not all(0 <= t <= 1 for t in (args.nano_threshold, args.mobile_threshold)):
        parser.error("thresholds must be between zero and one")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this comparison is expected to use CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    nano_ckpt = torch.load(args.nano_checkpoint, map_location="cpu", weights_only=True)
    mobile_ckpt = torch.load("runs/phase4/mobile/best.pt", map_location="cpu", weights_only=True)

    from rfdetr import RFDETRNano
    nano = RFDETRNano(pretrain_weights=str(Path("downloads/rf-detr-nano.pth").resolve()), device="cuda").model.model
    nano.reinitialize_detection_head(2)
    nano.load_state_dict(nano_ckpt["model"])
    nano = nano.to("cuda").eval()
    mobile = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None)
    mobile.roi_heads.box_predictor = FastRCNNPredictor(mobile.roi_heads.box_predictor.cls_score.in_features, 2)
    mobile.load_state_dict(mobile_ckpt["model"])
    mobile.cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    def infer_nano(image):
        resized = image.resize((384, 384), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.uint8)
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).to("cuda").float().div_(255)
        tensor = ((tensor - mean) / std)[None]
        start = time.perf_counter()
        with torch.inference_mode():
            output = nano(tensor)
        torch.cuda.synchronize()
        boxes = box_convert(output["pred_boxes"][0], "cxcywh", "xyxy").clamp(0, 1)
        scores = output["pred_logits"][0, :, 0].sigmoid()
        keep = nms(boxes, scores, 0.50)[:20]
        width, height = image.size
        values = [[float(box[0] * width), float(box[1] * height),
                   float(box[2] * width), float(box[3] * height), float(score)]
                  for box, score in zip(boxes[keep], scores[keep], strict=True)
                  if float(score) >= args.nano_threshold]
        return values, (time.perf_counter() - start) * 1000

    def infer_mobile(image):
        array = np.asarray(image, dtype=np.uint8)
        tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).to("cuda").float().div_(255)
        start = time.perf_counter()
        with torch.inference_mode():
            output = mobile([tensor])[0]
        torch.cuda.synchronize()
        values = [[float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)]
                  for box, score, label in zip(output["boxes"], output["scores"], output["labels"], strict=True)
                  if int(label) == 1 and float(score) >= args.mobile_threshold][:20]
        return values, (time.perf_counter() - start) * 1000

    reports = []
    for item in EXAMPLES:
        path = item["path"]
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        truth = item["boxes"]
        if any(x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0
               for x0, y0, x1, y1 in truth):
            raise ValueError(f"Manual box outside source image: {path}")
        if len(truth) != len(item["substances"]):
            raise ValueError(f"Substance annotations do not match boxes: {path}")
        model_values = {}
        for name, infer, threshold in (("nano", infer_nano, args.nano_threshold),
                                       ("mobile", infer_mobile, args.mobile_threshold)):
            predictions, infer_ms = infer(image)
            matrix = [[box_iou(pred[:4], gt) for gt in truth] for pred in predictions]
            hit25 = len(maximum_cardinality_iou_assignment(matrix, 0.25))
            hit50 = len(maximum_cardinality_iou_assignment(matrix, 0.50))
            canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            for index, (x0, y0, x1, y1) in enumerate(truth, 1):
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 180, 0), 2)
                cv2.putText(canvas, f"truth stain {index}", (x0, max(15, y0 + 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 180, 0), 1, cv2.LINE_AA)
            for index, (x0, y0, x1, y1, score) in enumerate(predictions, 1):
                a, b, c, d = map(int, (x0, y0, x1, y1))
                cv2.rectangle(canvas, (a, b), (c, d), (40, 230, 40), 2)
                cv2.putText(canvas, f"{name} {score:.2f}", (a, max(15, b - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 230, 40), 1, cv2.LINE_AA)
            out_image = args.output / f"{path.stem}_{name}_threshold{round(100 * threshold):03d}.jpg"
            cv2.imwrite(str(out_image), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
            model_values[name] = {"threshold": threshold, "prediction_count": len(predictions),
                                  "hits_iou25_one_to_one": hit25,
                                  "hits_iou50_one_to_one": hit50,
                                  "manual_stains": len(truth),
                                  "matched_recall_iou25": hit25 / len(truth),
                                  "matched_recall_iou50": hit50 / len(truth),
                                  "inference_ms_per_image_only": infer_ms,
                                  "predictions_xyxy_score": predictions,
                                  "overlay": str(out_image.resolve())}
        reports.append({"image": str(path.resolve()), "sha256": sha256(path),
                        "size": [width, height], "manual_stains": len(truth),
                        "substance_names_from_user_image": item["substances"],
                        "annotation_status": "approximate manual boxes from the user-provided still; qualitative only",
                        "models": model_values})
    report = {"policy": "User images are locked test-only; never train or tune from these results.",
              "threshold_note": "Detector thresholds are fixed before scoring these stills.",
              "limits": ["Two static examples are not an exhaustive or independent benchmark.",
                         "Manual boxes are approximate around colored stains.",
                         "No stain-substance classifier score is reported here."],
              "nano_checkpoint_sha256": sha256(args.nano_checkpoint),
              "mobile_checkpoint_sha256": sha256(Path("runs/phase4/mobile/best.pt")),
              "examples": reports}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
