"""Run the frozen FP32/INT8 C2 ONNX artifacts on the regression test split."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from optimize_classifier_onnx import create_sessions, infer_manifest, read_manifest
from train_classifier_c2_unknown import CLASSES, decision_metrics


def metrics(rows, logits, threshold):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(1)
    confidence = probabilities.max(1)
    return {
        "examples": int(len(labels)),
        "threshold": float(threshold),
        "decision": decision_metrics(labels, predictions, confidence, threshold),
        "macro_f1": float(classification_report(labels, predictions, labels=list(range(4)),
                                                target_names=CLASSES, output_dict=True,
                                                zero_division=0)["macro avg"]["f1-score"]),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(4))).tolist(),
        "class_report": classification_report(labels, predictions, labels=list(range(4)),
                                                target_names=CLASSES, output_dict=True, zero_division=0),
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-onnx", type=Path, required=True)
    parser.add_argument("--int8-onnx", type=Path, required=True)
    parser.add_argument("--optimization-report", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    frozen = json.loads(args.optimization_report.read_text(encoding="utf-8"))
    if frozen["class_order"] != CLASSES:
        raise ValueError("Optimization report class order does not match C2")
    original_threshold = float(frozen["validation"]["original_checkpoint_threshold"])
    int8_threshold = float(frozen["validation"]["int8_threshold_recalibrated_on_validation"]["threshold"])
    rows = read_manifest(args.test_manifest)
    if not rows:
        raise ValueError("Test manifest is empty")
    fp32_session, int8_session = create_sessions(args.fp32_onnx, args.int8_onnx, args.cpu_threads)
    fp32_logits = infer_manifest(fp32_session, rows)
    int8_logits = infer_manifest(int8_session, rows)
    fp32_probability = np.exp(fp32_logits - fp32_logits.max(axis=1, keepdims=True))
    fp32_probability /= fp32_probability.sum(axis=1, keepdims=True)
    int8_probability = np.exp(int8_logits - int8_logits.max(axis=1, keepdims=True))
    int8_probability /= int8_probability.sum(axis=1, keepdims=True)
    fp32_pred = fp32_probability.argmax(1)
    int8_pred = int8_probability.argmax(1)
    fp32_accept = (fp32_pred < 3) & (fp32_probability.max(1) >= original_threshold)
    int8_accept = (int8_pred < 3) & (int8_probability.max(1) >= original_threshold)
    fp32 = metrics(rows, fp32_logits, original_threshold)
    int8_original = metrics(rows, int8_logits, original_threshold)
    int8_recalibrated = metrics(rows, int8_logits, int8_threshold)
    report = {
        "split": "historical C2 test regression reference",
        "manifest": str(args.test_manifest), "examples": len(rows),
        "threshold_sources": {
            "original": "frozen C2 checkpoint threshold selected on development validation",
            "int8_recalibrated": "development validation only, recorded in optimization report",
            "test_used_to_select_thresholds": False,
        },
        "historical_exposure": "This BDFD9 source/test was inspected during earlier C1 development; it is not an untouched new-source test.",
        "runtime": {"provider": fp32_session.get_providers(), "cpu_threads": args.cpu_threads,
                    "batch_size": 64, "no_recalibration_on_test": True},
        "fp32_original_threshold": {key: value for key, value in fp32.items() if key != "predictions"},
        "int8_original_threshold": {key: value for key, value in int8_original.items() if key != "predictions"},
        "int8_validation_recalibrated_threshold": {
            key: value for key, value in int8_recalibrated.items() if key != "predictions"},
        "fp32_vs_int8_class_agreement": float(np.mean(
            fp32["predictions"] == int8_original["predictions"])),
        "prediction_disagreements": int(np.sum(fp32["predictions"] != int8_original["predictions"])),
        "accepted_decision_agreement_at_original_threshold": float(np.mean(fp32_accept == int8_accept)),
        "accepted_decision_disagreements_at_original_threshold": int(np.sum(fp32_accept != int8_accept)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"fp32_original_threshold", "int8_original_threshold",
                                     "int8_validation_recalibrated_threshold"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
