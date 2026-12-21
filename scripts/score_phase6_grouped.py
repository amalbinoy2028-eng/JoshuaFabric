"""Compare detectors at a matched clean-image alert count on held-out rolls."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from localization_geometry import box_iou, maximum_cardinality_iou_assignment

ROOT = Path("runs/phase6_rolls")


def read(path):
    return json.loads(path.read_bytes())


def aligned(rows, predictions):
    for row, predicted in zip(rows, predictions, strict=True):
        if predicted["sha"] != row["sha"]:
            raise ValueError("Prediction/manifest order mismatch")
        yield row, predicted["pred"]


def clean_threshold(clean, budget):
    # Choose the least strict threshold that stays within the common budget.
    # Stepping just above the first excluded score handles exact score ties.
    maxima = sorted((max((p[4] for p in boxes), default=-1)
                     for _, boxes in clean), reverse=True)
    return max(0.05, float(np.nextafter(np.float32(maxima[budget]), np.float32(np.inf))))


def score(clean, spots, budget, threshold=None):
    if threshold is None:
        threshold = clean_threshold(clean, budget)
    roll_counts = defaultdict(lambda: {"flagged": 0, "images": 0})
    for row, boxes in clean:
        count = roll_counts[row["roll_id"]]
        count["images"] += 1
        count["flagged"] += any(box[4] >= threshold for box in boxes)
    hits = dict.fromkeys(("iou25", "iou50", "tiny_iou25"), 0)
    targets = tiny_targets = 0
    for row, predictions in spots:
        boxes = [p[:4] for p in predictions if p[4] >= threshold]
        truths = row["boxes"]
        w, h = row["size"]
        tiny = [t for t in truths if (t[2] - t[0]) * w * (t[3] - t[1]) * h <= 256]
        matrix = [[box_iou(p, t) for t in truths] for p in boxes]
        hits["iou25"] += len(maximum_cardinality_iou_assignment(matrix, .25))
        hits["iou50"] += len(maximum_cardinality_iou_assignment(matrix, .50))
        hits["tiny_iou25"] += len(maximum_cardinality_iou_assignment(
            [[box_iou(p, t) for t in tiny] for p in boxes], .25))
        targets += len(truths)
        tiny_targets += len(tiny)
    return dict(threshold=threshold, budget=budget, clean_images=len(clean),
                clean_alerts=sum(x["flagged"] for x in roll_counts.values()),
                per_roll=dict(roll_counts), spot_targets=targets, tiny_targets=tiny_targets, **hits)


def paired_spot_delta(a, a_threshold, b, b_threshold):
    totals, differences = [], []
    for (row, first), (_, second) in zip(a, b, strict=True):
        targets = row["boxes"]
        counts = []
        for predictions, cutoff in ((first, a_threshold), (second, b_threshold)):
            counts.append(len(maximum_cardinality_iou_assignment(
                [[box_iou(p[:4], t) for t in targets] for p in predictions if p[4] >= cutoff], .50)))
        totals.append(len(targets))
        differences.append(counts[0] - counts[1])
    rng = np.random.default_rng(431)
    samples = rng.integers(0, len(totals), size=(5000, len(totals)))
    delta = np.asarray(differences)[samples].sum(axis=1) / np.asarray(totals)[samples].sum(axis=1)
    return {"paired_box_recall_delta": sum(differences) / sum(totals),
            "image_bootstrap_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
            "limits": "Conditional on fixed development thresholds. Resamples original images, not physical rolls."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root
    manifest = read(root / "control_manifest.json")
    stages = {}
    for arm in ("stain_pattern", "control", "combined"):
        for clean in sorted((root / arm / "predictions").glob("*_dev_clean_hardneg.json")):
            epoch = clean.name.split("_")[0]
            if epoch != "epoch0" and not (root / arm / f"{epoch}.pt").is_file():
                continue
            name = "Frozen Nano" if epoch == "epoch0" else f"{arm} {epoch}"
            stages[name] = (clean, clean.with_name(f"{epoch}_dev_spot.json"))
    if (root / "mobile/metrics.json").is_file():
        stages["Frozen Mobile"] = (root / "mobile/dev_clean_hardneg_predictions.json",
                                   root / "mobile/dev_spot_predictions.json")
    reports, spots_by_stage = {}, {}
    for name, (clean, spot) in stages.items():
        broad = (clean.with_name("dev_positive_predictions.json") if name == "Frozen Mobile" else
                 clean.with_name(clean.name.replace("dev_clean_hardneg", "dev_positive")))
        broad = list(aligned(manifest["dev_positive"], read(broad)))
        clean = list(aligned(manifest["dev_clean_hardneg"], read(clean)))
        spot = list(aligned(manifest["dev_spot"], read(spot)))
        spots_by_stage[name] = spot
        reports[name] = {str(rate): score(clean, spot, math.floor(rate * len(clean)))
                         for rate in (.01, .05, .10, .20)}
        operating = reports[name]["0.05"]
        broader = score(clean, broad, operating["budget"], operating["threshold"])
        reports[name]["broad_development_at_5pct"] = {
            "targets": broader["spot_targets"], "iou25": broader["iou25"], "iou50": broader["iou50"],
            "tiny_targets": broader["tiny_targets"], "tiny_iou25": broader["tiny_iou25"]}
        by_roll = defaultdict(list)
        for row, boxes in clean:
            by_roll[row["roll_id"]].append((row, boxes))
        transfer = []
        for calibration_roll, calibration_rows in by_roll.items():
            cutoff = clean_threshold(calibration_rows, math.floor(.05 * len(calibration_rows)))
            assessment = [item for roll, rows in by_roll.items() if roll != calibration_roll for item in rows]
            transfer.append({"calibration_roll": calibration_roll, **score(
                assessment, spot, math.floor(.05 * len(assessment)), cutoff)})
        reports[name]["roll_threshold_transfer"] = transfer
    for name, report in reports.items():
        report["paired_delta_vs_frozen_nano_at_5pct"] = paired_spot_delta(
            spots_by_stage[name], report["0.05"]["threshold"], spots_by_stage["Frozen Nano"],
            reports["Frozen Nano"]["0.05"]["threshold"])
    out = root / "matched_roll_alerts.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for name, result in reports.items():
        print(name, json.dumps(result["0.05"]))
    if reports:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(8.5, 5))
        for name, result in reports.items():
            points = [result[str(rate)] for rate in (.01, .05, .10, .20)]
            axis.plot([100 * p["clean_alerts"] / p["clean_images"] for p in points],
                      [100 * p["iou50"] / p["spot_targets"] for p in points],
                      marker="o", label=name)
        axis.set(title="Spot localization on development data",
                 xlabel="Clean images flagged across two held-out rolls (%)",
                 ylabel="FabricSpot box recall at IoU 0.50 (%)")
        axis.grid(alpha=.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(root / "matched_roll_alerts.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
