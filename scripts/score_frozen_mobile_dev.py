"""Score the frozen Mobile epoch-7 detector on the paired Nano development splits."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from localization_geometry import box_iou, maximum_cardinality_iou_assignment


MANIFEST = Path("runs/phase5_controlled_nano/control_manifest.json")
CHECKPOINT = Path("runs/phase4/mobile/best.pt")
OUT = Path("runs/phase5_controlled_nano/mobile_phase4_epoch7")
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    global MANIFEST, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    MANIFEST, OUT = args.manifest, args.output
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a CPU comparison")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()

    @torch.inference_mode()
    def predict(rows, label):
        records, timings = [], []
        for start in range(0, len(rows), 2):
            part = rows[start:start + 2]
            images, sizes = [], []
            for row in part:
                with Image.open(row["path"]) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
                sizes.append(image.size)
                array = np.asarray(image, dtype=np.uint8)
                images.append(torch.from_numpy(array.copy()).permute(2, 0, 1).to("cuda").float().div_(255))
            torch.cuda.synchronize()
            began = time.perf_counter()
            outputs = model(images)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - began) * 1000 / len(part))
            for row, output, (width, height) in zip(part, outputs, sizes, strict=True):
                values = []
                for box, score, label_id in zip(output["boxes"], output["scores"], output["labels"], strict=True):
                    if int(label_id) != 1:
                        continue
                    values.append([float(box[0] / width), float(box[1] / height),
                                   float(box[2] / width), float(box[3] / height), float(score)])
                    if len(values) == 20:
                        break
                records.append({"sha": row["sha"], "pred": values})
        path = OUT / f"{label}_predictions.json"
        path.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
        return records, float(np.mean(timings)) if timings else 0.0

    def evaluate(rows, records, clean=False):
        report = {"images": len(rows), "targets": 0 if clean else sum(len(row["boxes"]) for row in rows),
                  "thresholds": {}}
        for threshold in THRESHOLDS:
            flagged = predictions = hits25 = hits50 = tiny_n = tiny_hits = 0
            source = {}
            for row, prediction in zip(rows, records, strict=True):
                if row["sha"] != prediction["sha"]:
                    raise ValueError("Prediction/manifest order mismatch")
                boxes = [x[:4] for x in prediction["pred"] if x[4] >= threshold]
                flagged += int(bool(boxes))
                predictions += len(boxes)
                if clean:
                    continue
                matrix = [[box_iou(box, truth) for truth in row["boxes"]] for box in boxes]
                h25 = len(maximum_cardinality_iou_assignment(matrix, 0.25))
                h50 = len(maximum_cardinality_iou_assignment(matrix, 0.50))
                width, height = row["size"]
                tiny = [box for box in row["boxes"] if (box[2] - box[0]) * width * (box[3] - box[1]) * height <= 256]
                tiny_matrix = [[box_iou(box, truth) for truth in tiny] for box in boxes]
                htiny = len(maximum_cardinality_iou_assignment(tiny_matrix, 0.25))
                hits25 += h25
                hits50 += h50
                tiny_n += len(tiny)
                tiny_hits += htiny
                values = source.setdefault(row.get("source", "all"), [0, 0, 0])
                values[0] += len(row["boxes"])
                values[1] += h25
                values[2] += h50
            metric = {"flagged_images": flagged, "alert_rate": flagged / max(1, len(rows)),
                      "predictions": predictions}
            if not clean:
                metric.update({"hits_iou25": hits25, "hits_iou50": hits50,
                               "box_recall_iou25": hits25 / max(1, report["targets"]),
                               "box_recall_iou50": hits50 / max(1, report["targets"]),
                               "tiny_hits_iou25": tiny_hits, "tiny_boxes": tiny_n,
                               "tiny_recall_iou25": tiny_hits / max(1, tiny_n),
                               "per_source": {key: {"boxes": vals[0], "hits_iou25": vals[1], "hits_iou50": vals[2]}
                                              for key, vals in source.items()}})
            report["thresholds"][str(threshold)] = metric
        return report

    results, speeds = {}, {}
    for name, rows, clean in (("dev_positive", manifest["dev_positive"], False),
                              ("dev_spot", manifest["dev_spot"], False),
                              ("dev_clean_hardneg", manifest["dev_clean_hardneg"], True)):
        predictions, speed = predict(rows, name)
        results[name] = evaluate(rows, predictions, clean)
        speeds[name] = speed
    output = {"model": "Faster R-CNN Mobile Phase 4 epoch 7",
              "device": torch.cuda.get_device_name(0), "thresholds": THRESHOLDS,
              "checkpoint": str(CHECKPOINT.resolve()), "checkpoint_sha256": sha256(CHECKPOINT),
              "manifest_sha256": sha256(MANIFEST), "mean_inference_ms_per_image": speeds,
              "metrics": results,
              "limits": ["Only recall and clean-image alert burden are reported; AP and precision require exhaustive labels.",
                         "Timing is model inference on this PC, not camera-to-overlay delay."]}
    (OUT / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"model": output["model"], "device": output["device"],
                      "positive": {t: results["dev_positive"]["thresholds"][t] for t in ("0.05", "0.5")},
                      "spot": {t: results["dev_spot"]["thresholds"][t] for t in ("0.05", "0.5")},
                      "clean": {t: results["dev_clean_hardneg"]["thresholds"][t] for t in ("0.05", "0.5")},
                      "ms": speeds, "checkpoint_sha256": output["checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
