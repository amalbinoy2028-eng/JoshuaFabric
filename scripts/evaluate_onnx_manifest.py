"""Evaluate frozen FP32 and optimized ONNX classifiers on a supplied crop manifest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from optimize_classifier_onnx import create_sessions, infer_manifest, metrics, read_manifest
from train_supervised import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-onnx", type=Path, required=True)
    parser.add_argument("--optimized-onnx", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    fp32, optimized = create_sessions(args.fp32_onnx, args.optimized_onnx, args.cpu_threads)
    fp32_logits = infer_manifest(fp32, rows)
    optimized_logits = infer_manifest(optimized, rows)
    fp32_prob = torch.from_numpy(fp32_logits).softmax(1).numpy()
    optimized_prob = torch.from_numpy(optimized_logits).softmax(1).numpy()
    fp32_conf, fp32_pred = fp32_prob.max(1), fp32_prob.argmax(1)
    opt_conf, opt_pred = optimized_prob.max(1), optimized_prob.argmax(1)

    by_domain = {}
    for domain in sorted({row["dataset"] for row in rows}):
        indexes = [i for i, row in enumerate(rows) if row["dataset"] == domain]
        by_domain[domain] = {
            "fp32": metrics([rows[i] for i in indexes], fp32_logits[indexes], args.threshold),
            "optimized": metrics([rows[i] for i in indexes], optimized_logits[indexes], args.threshold),
        }

    report = {
        "protocol": "Frozen checkpoint and validation threshold; no optimization, calibration, or tuning on this manifest.",
        "manifest": str(args.manifest),
        "examples": len(rows),
        "threshold": args.threshold,
        "threshold_source": "development validation only",
        "providers": {"fp32": fp32.get_providers(), "optimized": optimized.get_providers()},
        "fp32_artifact_bytes": args.fp32_onnx.stat().st_size,
        "optimized_artifact_bytes": args.optimized_onnx.stat().st_size,
        "class_agreement": float(np.mean(fp32_pred == opt_pred)),
        "overall": {"fp32": metrics(rows, fp32_logits, args.threshold),
                    "optimized": metrics(rows, optimized_logits, args.threshold)},
        "by_source_class": by_domain,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions_path = args.output.with_name(args.output.stem + "_predictions.csv")
    output_rows = []
    for i, row in enumerate(rows):
        true_label = int(row["label"])
        output_rows.append({
            "dataset": row["dataset"], "path": row["path"], "crop": json.dumps(row["crop"]),
            "true_label": true_label, "true_class": CLASSES[true_label] if true_label >= 0 else "Unknown/out of taxonomy",
            "fp32_predicted_class": CLASSES[int(fp32_pred[i])], "fp32_confidence": float(fp32_conf[i]),
            "fp32_decision": CLASSES[int(fp32_pred[i])] if fp32_conf[i] >= args.threshold else "Needs Review",
            "fp32_correct": None if true_label < 0 else bool(int(fp32_pred[i]) == true_label),
            "optimized_predicted_class": CLASSES[int(opt_pred[i])],
            "optimized_confidence": float(opt_conf[i]),
            "optimized_decision": CLASSES[int(opt_pred[i])] if opt_conf[i] >= args.threshold else "Needs Review",
            "optimized_correct": None if true_label < 0 else bool(int(opt_pred[i]) == true_label),
        })
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]) if output_rows else ["dataset"])
        writer.writeheader()
        writer.writerows(output_rows)
    print(json.dumps({"report": report, "predictions_csv": str(predictions_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
