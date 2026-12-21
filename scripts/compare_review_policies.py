"""Compare three-class confidence rejection with explicit C2 Unknown/Review."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_classifier_c2_unknown import read_rows
from train_supervised import Fabric, make_model, normalized


def predict(checkpoint_path, rows, num_classes, device, batch_size):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture", "mobilenet_v3_large")
    model = make_model(False, False, architecture, num_classes=num_classes)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().to(device)
    dataset = Fabric(rows, False, False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    labels, predictions, confidences = [], [], []
    with torch.inference_mode():
        for image, target, _ in loader:
            image = normalized(image, device)
            probabilities = model(image).float().softmax(1)
            confidence, prediction = probabilities.max(1)
            labels.extend(target.cpu().tolist())
            predictions.extend(prediction.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    return checkpoint, np.asarray(labels), np.asarray(predictions), np.asarray(confidences)


def metrics(labels, predictions, confidence, cutoff, explicit_unknown):
    known = labels < 3
    unknown = labels == 3
    accepted = confidence >= cutoff
    if explicit_unknown:
        accepted &= predictions < 3
    known_accepted = known & accepted
    correct_accepted = known_accepted & (predictions == labels)
    unknown_false_accepts = unknown & accepted
    return {
        "threshold": float(cutoff),
        "all_crop_top1_accuracy": float((predictions == labels).mean()),
        "known_total": int(known.sum()),
        "known_top1_accuracy": float((predictions[known] == labels[known]).mean()),
        "known_accepted": int(known_accepted.sum()),
        "known_coverage": float(known_accepted.sum() / max(1, known.sum())),
        "known_correctly_accepted": int(correct_accepted.sum()),
        "known_correctly_accepted_over_all": float(correct_accepted.sum() / max(1, known.sum())),
        "accepted_known_accuracy": (float((predictions[known_accepted] == labels[known_accepted]).mean())
                                    if known_accepted.any() else None),
        "known_review_rate": float((known & ~accepted).sum() / max(1, known.sum())),
        "unknown_total": int(unknown.sum()),
        "unknown_false_known_accepts": int(unknown_false_accepts.sum()),
        "unknown_false_accept_rate": float(unknown_false_accepts.sum() / max(1, unknown.sum())),
        "unknown_review_recall": float(1 - unknown_false_accepts.sum() / max(1, unknown.sum())),
    }


def choose_threshold(labels, predictions, confidence, explicit_unknown):
    candidates = sorted(set([0.0, 0.5, 0.65, 0.8, 0.9, 0.95, *confidence.tolist()]))
    eligible = []
    for cutoff in candidates:
        item = metrics(labels, predictions, confidence, cutoff, explicit_unknown)
        if (item["accepted_known_accuracy"] is not None
                and item["accepted_known_accuracy"] >= 0.90
                and item["unknown_review_recall"] >= 0.90
                and item["known_accepted"] > 0):
            eligible.append((item["known_accepted"], -cutoff, item))
    return max(eligible, key=lambda row: (row[0], row[1]))[2] if eligible else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--c1-checkpoint", type=Path, required=True)
    parser.add_argument("--c2-checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    raw_rows = read_rows(args.manifest)
    if any(row[3] not in range(4) for row in raw_rows):
        raise ValueError("The shared C2 validation manifest must use labels 0..3")
    result = {"split": "common development validation", "manifest": str(args.manifest),
              "examples": len(raw_rows), "comparison_rule":
              "Each model gets the lowest validation threshold meeting >=90% accepted-known accuracy and >=90% unknown review recall; test data is never used.",
              "models": {}}
    models = [("C1 confidence rejection", args.c1_checkpoint, 3, False)]
    # Candidate checkpoints are all named best.pt; use the experiment directory
    # so each data mix remains a distinct row in the comparison report.
    models.extend((path.parent.name, path, 4, True) for path in args.c2_checkpoints)
    predictions_by_model = {}
    for name, checkpoint_path, outputs, explicit_unknown in models:
        checkpoint, labels, predictions, confidence = predict(
            checkpoint_path, raw_rows, outputs, args.device, args.batch)
        threshold = float(checkpoint.get("threshold", 0.9))
        original = metrics(labels, predictions, confidence, threshold, explicit_unknown)
        selected = choose_threshold(labels, predictions, confidence, explicit_unknown)
        result["models"][name] = {
            "checkpoint": str(checkpoint_path), "epoch": int(checkpoint.get("epoch", -1)),
            "architecture": checkpoint.get("architecture", "mobilenet_v3_large"),
            "outputs": outputs, "explicit_unknown_output": explicit_unknown,
            "saved_threshold": original,
            "validation_selected_threshold_at_matched_quality_gates": selected,
        }
        predictions_by_model[name] = (labels, predictions, confidence, explicit_unknown)

    # Also compare at the C2 D0 known-crop coverage to show the tradeoff at equal coverage.
    c2_names = [name for name, _, outputs, _ in models if outputs == 4]
    if c2_names:
        reference = result["models"][c2_names[0]]["validation_selected_threshold_at_matched_quality_gates"]
        if reference is not None:
            target_coverage = reference["known_coverage"]
            result["matched_known_coverage"] = {"target": target_coverage, "models": {}}
            for name, (labels, predictions, confidence, explicit_unknown) in predictions_by_model.items():
                candidates = [metrics(labels, predictions, confidence, cutoff, explicit_unknown)
                              for cutoff in sorted(set([0.0, 0.5, 0.65, 0.8, 0.9, 0.95, *confidence.tolist()]))]
                candidate = min(candidates, key=lambda item: abs(item["known_coverage"] - target_coverage))
                result["matched_known_coverage"]["models"][name] = candidate

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
