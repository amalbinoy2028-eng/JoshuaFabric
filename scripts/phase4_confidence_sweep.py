"""Sweep Nano confidence against labeled boxes and known-clean development images."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from localization_geometry import maximum_cardinality_iou_assignment, box_iou


ROOT = Path("runs/phase4")
OUTPUT = Path("results/phase4_confidence_calibration/nano")
CALIBRATION_CLEAN = {"WFDD/grid_cloth", "WFDD/yellow_cloth", "WFDD/grey_cloth"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure_positive(truth_rows, pred_rows, threshold):
    boxes = tiny = hits25 = hits50 = tiny_hits = images25 = images50 = images_total = 0
    predictions = 0
    per_source = {}
    for truth, result in zip(truth_rows, pred_rows, strict=True):
        if truth["sha"] != result["sha"]:
            raise ValueError("Prediction/manifest order mismatch")
        gt = truth["boxes"]
        keep = [item[:4] for item in result["pred"] if item[4] >= threshold]
        predictions += len(keep)
        matrix = [[box_iou(pred, target) for target in gt] for pred in keep]
        matched25 = maximum_cardinality_iou_assignment(matrix, .25)
        matched50 = maximum_cardinality_iou_assignment(matrix, .50)
        width, height = truth["size"]
        small = [box for box in gt if (box[2] - box[0]) * width * (box[3] - box[1]) * height <= 256]
        small_matrix = [[box_iou(pred, target) for target in small] for pred in keep]
        matched_small = maximum_cardinality_iou_assignment(small_matrix, .25)
        boxes += len(gt)
        tiny += len(small)
        hits25 += len(matched25)
        hits50 += len(matched50)
        tiny_hits += len(matched_small)
        images_total += 1
        images25 += bool(matched25)
        images50 += bool(matched50)
        bucket = per_source.setdefault(truth["source"], {"images": 0, "boxes": 0, "hits25": 0, "hits50": 0})
        bucket["images"] += 1
        bucket["boxes"] += len(gt)
        bucket["hits25"] += len(matched25)
        bucket["hits50"] += len(matched50)
    return {"images": images_total, "boxes": boxes, "predictions": predictions,
            "box_recall_iou25": hits25 / max(1, boxes), "box_recall_iou50": hits50 / max(1, boxes),
            "tiny_boxes": tiny, "tiny_recall_iou25": tiny_hits / max(1, tiny),
            "image_recall_iou25": images25 / max(1, images_total),
            "image_recall_iou50": images50 / max(1, images_total),
            "per_source": per_source}


def clean_metrics(manifest_rows, pred_rows, threshold):
    result = {"all": {"images": 0, "images_flagged": 0, "predictions": 0},
              "calibration": {"images": 0, "images_flagged": 0, "predictions": 0},
              "challenge": {"images": 0, "images_flagged": 0, "predictions": 0}}
    for truth, pred in zip(manifest_rows, pred_rows, strict=True):
        if truth["sha"] != pred["sha"]:
            raise ValueError("Clean prediction/manifest order mismatch")
        source = truth["source"]
        group = "calibration" if source in CALIBRATION_CLEAN else "challenge"
        count = sum(item[4] >= threshold for item in pred["pred"])
        for name in ("all", group):
            result[name]["images"] += 1
            result[name]["images_flagged"] += count > 0
            result[name]["predictions"] += count
    for group in result.values():
        group["image_alert_rate"] = group["images_flagged"] / max(1, group["images"])
    return result


def main():
    validation = read(ROOT / "manifest.json")["val"]
    clean_rows = read(ROOT / "manifest.json")["clean"]
    positive_predictions = read(ROOT / "nano/epoch7.json")
    clean_predictions = read(ROOT / "nano/clean.json")
    thresholds = sorted(set([.05, .10, .15, .20, .25, .2908806204795838, .30, .35, .40, .45, .50,
                             .55, .60, .65, .70, .75, .80, .85, .90, .95, .99]))
    rows = []
    for threshold in thresholds:
        positive = measure_positive(validation, positive_predictions, threshold)
        clean = clean_metrics(clean_rows, clean_predictions, threshold)
        rows.append({"threshold": threshold, "positive": positive, "clean": clean})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "confidence_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["threshold", "box_recall_iou25", "box_recall_iou50", "tiny_recall_iou25",
                  "image_recall_iou25", "detections_on_positive_images", "clean_calibration_alerts",
                  "clean_calibration_images", "clean_calibration_alert_rate", "clean_challenge_alerts",
                  "clean_challenge_images", "clean_challenge_alert_rate", "all_clean_alerts", "all_clean_images",
                  "all_clean_alert_rate", "clean_predictions"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            p, c = row["positive"], row["clean"]
            writer.writerow({"threshold": row["threshold"], "box_recall_iou25": p["box_recall_iou25"],
                "box_recall_iou50": p["box_recall_iou50"], "tiny_recall_iou25": p["tiny_recall_iou25"],
                "image_recall_iou25": p["image_recall_iou25"],
                "detections_on_positive_images": p["predictions"],
                "clean_calibration_alerts": c["calibration"]["images_flagged"],
                "clean_calibration_images": c["calibration"]["images"],
                "clean_calibration_alert_rate": c["calibration"]["image_alert_rate"],
                "clean_challenge_alerts": c["challenge"]["images_flagged"],
                "clean_challenge_images": c["challenge"]["images"],
                "clean_challenge_alert_rate": c["challenge"]["image_alert_rate"],
                "all_clean_alerts": c["all"]["images_flagged"], "all_clean_images": c["all"]["images"],
                "all_clean_alert_rate": c["all"]["image_alert_rate"], "clean_predictions": c["all"]["predictions"]})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    x = [row["threshold"] for row in rows]
    axes[0].plot(x, [row["positive"]["box_recall_iou25"] for row in rows], marker="o", label="Box recall @ IoU .25")
    axes[0].plot(x, [row["positive"]["box_recall_iou50"] for row in rows], marker="o", label="Box recall @ IoU .50")
    axes[0].plot(x, [row["positive"]["tiny_recall_iou25"] for row in rows], marker="o", label="Tiny recall @ IoU .25")
    axes[0].axhline(.95, color="black", linestyle="--", linewidth=1, label="95% recall target")
    axes[0].set(xlabel="Detection confidence cutoff", ylabel="Recall", ylim=(0, 1.02), title="Labeled defect validation (760 images)")
    axes[0].legend(fontsize=8)
    for key, label in [("calibration", "Clean calibration (643)"), ("challenge", "Clean challenge (87)"), ("all", "All clean (730)")]:
        axes[1].plot(x, [row["clean"][key]["image_alert_rate"] for row in rows], marker="o", label=label)
    axes[1].set(xlabel="Detection confidence cutoff", ylabel="Clean images with ≥1 alert", ylim=(0, 1.02), title="Known-clean image alert rate")
    axes[1].legend(fontsize=8)
    fig.savefig(OUTPUT / "confidence_sweep.png", dpi=160)
    plt.close(fig)

    report = {"model": "RF-DETR Nano Phase 4 epoch 7", "validation_images": len(validation),
              "validation_boxes": sum(len(row["boxes"]) for row in validation),
              "clean_calibration_images": sum(row["source"] in CALIBRATION_CLEAN for row in clean_rows),
              "clean_challenge_images": sum(row["source"] not in CALIBRATION_CLEAN for row in clean_rows),
              "current_0_05": next(row for row in rows if row["threshold"] == .05),
              "source_derived_cutoff_0_29088": next(row for row in rows if abs(row["threshold"] - .2908806204795838) < 1e-10),
              "threshold_sweep": rows,
              "limits": ["These are still-image development splits, not clean-video alerts per minute.",
                         "Unmatched proposals on defect-positive images are not counted as false positives because annotations may be incomplete.",
                         "The 87-image challenge subset is small and has already been seen in prior development.",
                         "No score cutoff reaches 95% box recall on this checkpoint; maximum recall at .05 is below target."]}
    (OUTPUT / "confidence_sweep.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"current_0_05": report["current_0_05"],
                      "calibrated_0_29088": report["source_derived_cutoff_0_29088"],
                      "csv": str(OUTPUT / "confidence_sweep.csv"),
                      "plot": str(OUTPUT / "confidence_sweep.png")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
