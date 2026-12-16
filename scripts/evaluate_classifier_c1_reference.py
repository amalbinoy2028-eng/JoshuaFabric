"""Score the frozen three-class C1 model on C2's exact test crops.

This comparator does not tune a cutoff. It reports the C2 validation-selected
cutoff and C1's original 0.90 cutoff side by side for the existing three-class
model, making the review-head comparison explicit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader

from train_supervised import Fabric, make_model, normalized
from train_classifier_c2_unknown import read_rows


CLASSES = ["hole/tear", "stain/discolouration", "thread damage"]


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    labels, predictions, confidences, domains = [], [], [], []
    for image, target, indices in loader:
        image = normalized(image, "cuda")
        with torch.autocast("cuda"):
            probabilities = model(image).float().softmax(1)
        confidence, prediction = probabilities.max(1)
        labels.extend(target.tolist())
        predictions.extend(prediction.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
        domains.extend(loader.dataset.rows[int(index)][4] for index in indices)
    return np.asarray(labels), np.asarray(predictions), np.asarray(confidences), np.asarray(domains)


def summarize(labels, predictions, confidences, domains, thresholds):
    result = {"examples": int(len(labels)), "domains": {}}
    for domain in sorted(set(domains.tolist())):
        selected = domains == domain
        local_labels = labels[selected]
        local_predictions = predictions[selected]
        known = local_labels < 3
        unknown = local_labels == 3
        known_labels = local_labels[known]
        known_predictions = local_predictions[known]
        local_confidences = confidences[selected]
        details = {
            "examples": int(selected.sum()),
            "known_examples": int(known.sum()),
            "unknown_examples": int(unknown.sum()),
            "known_top1_accuracy": (float((known_labels == known_predictions).mean())
                                    if known.any() else None),
            "known_macro_f1": (float(f1_score(known_labels, known_predictions,
                                               labels=list(range(3)), average="macro", zero_division=0))
                               if known.any() else None),
            "known_class_report": (classification_report(
                known_labels, known_predictions, labels=list(range(3)), target_names=CLASSES,
                output_dict=True, zero_division=0) if known.any() else {}),
            "known_confusion_matrix": (confusion_matrix(
                known_labels, known_predictions, labels=list(range(3))).tolist() if known.any() else []),
            "thresholds": {},
        }
        for threshold in thresholds:
            accepted = local_confidences >= threshold
            accepted_known = known & accepted
            false_known = unknown & accepted
            details["thresholds"][str(threshold)] = {
                "known_accepted": int(accepted_known.sum()),
                "known_reviewed": int((known & ~accepted).sum()),
                "known_review_rate": float((known & ~accepted).sum() / max(1, known.sum())),
                "accepted_known_accuracy": (float((local_predictions[accepted_known]
                                                      == local_labels[accepted_known]).mean())
                                            if accepted_known.any() else None),
                "unknown_false_known": int(false_known.sum()),
                "unknown_review_recall": (float(1 - false_known.sum() / unknown.sum())
                                           if unknown.any() else None),
            }
        result["domains"][domain] = details

    all_known = labels < 3
    all_unknown = labels == 3
    result["known_top1_accuracy"] = float((predictions[all_known] == labels[all_known]).mean())
    result["known_macro_f1"] = float(f1_score(
        labels[all_known], predictions[all_known], labels=list(range(3)), average="macro", zero_division=0))
    result["thresholds"] = {}
    for threshold in thresholds:
        accepted = confidences >= threshold
        accepted_known = all_known & accepted
        false_known = all_unknown & accepted
        result["thresholds"][str(threshold)] = {
            "known_total": int(all_known.sum()),
            "known_accepted": int(accepted_known.sum()),
            "known_reviewed": int((all_known & ~accepted).sum()),
            "known_review_rate": float((all_known & ~accepted).sum() / max(1, all_known.sum())),
            "accepted_known_accuracy": (float((predictions[accepted_known]
                                                 == labels[accepted_known]).mean())
                                        if accepted_known.any() else None),
            "unknown_total": int(all_unknown.sum()),
            "unknown_false_known": int(false_known.sum()),
            "unknown_review_recall": (float(1 - false_known.sum() / all_unknown.sum())
                                       if all_unknown.any() else None),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("artifacts/final/mobilenet_v3_large_c1_tilda.pt"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/classifier_c2_unknown/test_manifest.csv"))
    parser.add_argument("--review-threshold", type=float, required=True,
                        help="Threshold selected on C2 validation; used here unchanged for comparison")
    parser.add_argument("--output", type=Path,
                        default=Path("results/classifier_mnv3_large_c2_unknown/c1_baseline_test_reference.json"))
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The C1 reference evaluation requires the configured CUDA environment")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = make_model(False, False, "mobilenet_v3_large").cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    rows = read_rows(args.manifest)
    missing = [row[0] for row in rows if not Path(row[0]).is_file()]
    if missing:
        raise FileNotFoundError(f"Test manifest has {len(missing)} missing files; first: {missing[0]}")
    loader = DataLoader(Fabric(rows, False, False), batch_size=args.batch, shuffle=False,
                        pin_memory=True, num_workers=0)
    labels, predictions, confidences, domains = predict(model, loader)
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_original_threshold": float(checkpoint["threshold"]),
        "manifest": str(args.manifest),
        "thresholds": [float(args.review_threshold), 0.9],
        "classes": CLASSES,
        "protocol": {
            "thresholds_recalibrated_on_test": False,
            "test_used_for_training_or_selection": False,
            "caveat": "The test manifest includes BDFD9 crops previously scored for the C1 baseline during development; this is a comparator, not a fresh blind source test.",
        },
        "evaluation": summarize(labels, predictions, confidences, domains,
                                tuple(sorted(set((args.review_threshold, 0.9))))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "examples": report["evaluation"]["examples"],
        "known_macro_f1": report["evaluation"]["known_macro_f1"],
        "decisions": report["evaluation"]["thresholds"],
        "domains": {domain: {
            "examples": item["examples"], "known_macro_f1": item["known_macro_f1"],
            "decisions": item["thresholds"],
        } for domain, item in report["evaluation"]["domains"].items()},
        "output": str(args.output),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
