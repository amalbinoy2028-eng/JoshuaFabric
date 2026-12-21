"""Score a frozen classifier on a source-specific development manifest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from train_classifier_c2_unknown import collect
from train_supervised import Fabric, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = list(checkpoint.get("classes", ["hole/tear", "stain/discolouration",
                                                "thread damage", "unknown/review"]))
    review_index = next((index for index, name in enumerate(classes)
                         if name.lower() in {"unknown/review", "unknown", "unknown / needs review"}), None)
    if review_index is None:
        raise ValueError("External garment validation requires an explicit Unknown/Review class")
    model = make_model(False, False, checkpoint.get("architecture", "mobilenet_v3_large"),
                       num_classes=len(classes))
    model.load_state_dict(checkpoint["model"])
    model.eval().to(args.device)
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8-sig", newline="")))
    if not rows:
        raise ValueError(f"Empty manifest: {args.manifest}")
    dataset = Fabric([(row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
                       int(row["label"]), row["dataset"]) for row in rows], segment=False)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=0)
    labels, predictions, confidences, domains = collect(model, loader, device=args.device)
    cutoff = float(checkpoint["threshold"])
    accepted = (predictions != review_index) & (confidences >= cutoff)
    correct = predictions == labels
    result = {
        "split": "official source-specific development validation",
        "manifest": str(args.manifest), "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)), "threshold": cutoff,
        "examples": int(len(labels)), "class_order": classes,
        "known_top1_correct": int(correct.sum()),
        "known_top1_accuracy": float(correct.mean()),
        "accepted": int(accepted.sum()), "accepted_coverage": float(accepted.mean()),
        "correctly_accepted": int((accepted & correct).sum()),
        "correctly_accepted_over_all": float((accepted & correct).sum() / max(1, len(labels))),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "reviewed": int((~accepted).sum()), "review_rate": float((~accepted).mean()),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(len(classes)))).tolist(),
        "class_report": classification_report(labels, predictions, labels=list(range(len(classes))),
                                                target_names=classes, output_dict=True, zero_division=0),
        "domains": {},
        "limits": ["Boxes define padded classifier crops; this measures crop classification, not detection.",
                   "The source has no official test split; this is development validation.",
                   "The source supplies Hole only; it does not validate stains or thread damage."],
    }
    for domain in sorted(set(domains.tolist())):
        keep = domains == domain
        local_accept = accepted[keep]
        local_correct = correct[keep]
        result["domains"][domain] = {
            "examples": int(keep.sum()), "top1_correct": int(local_correct.sum()),
            "top1_accuracy": float(local_correct.mean()), "accepted": int(local_accept.sum()),
            "accepted_coverage": float(local_accept.mean()),
            "correctly_accepted": int((local_accept & local_correct).sum()),
            "correctly_accepted_over_all": float((local_accept & local_correct).sum() / keep.sum()),
            "accepted_accuracy": float(local_correct[local_accept].mean()) if local_accept.any() else None,
            "reviewed": int((~local_accept).sum()),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"class_report", "confusion_matrix"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
