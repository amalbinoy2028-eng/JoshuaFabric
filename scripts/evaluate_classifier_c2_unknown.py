"""Evaluate a frozen C2 checkpoint once on the official test manifests."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_supervised import Fabric, make_model
from train_classifier_c2_unknown import CLASSES, evaluate, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/classifier_mnv3_large_c2_unknown/best.pt"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/classifier_c2_unknown/test_manifest.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/classifier_mnv3_large_c2_unknown/test_report.json"))
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen test evaluation requires the configured CUDA environment")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("classes") != CLASSES:
        raise ValueError("Checkpoint class order does not match the C2 evaluator")
    rows = read_rows(args.manifest)
    missing = [row[0] for row in rows if not Path(row[0]).is_file()]
    if missing:
        raise FileNotFoundError(f"Test manifest has {len(missing)} missing files; first: {missing[0]}")
    architecture = checkpoint.get("architecture", "mobilenet_v3_large")
    model = make_model(False, False, architecture, num_classes=4).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    loader = DataLoader(Fabric(rows, False, False), batch_size=args.batch, shuffle=False,
                        pin_memory=True, num_workers=0)
    threshold = float(checkpoint["threshold"])
    metrics = evaluate(model, loader, thresholds=tuple(sorted(set((threshold, 0.9)))) )
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "threshold_from_frozen_validation": threshold,
        "manifest": str(args.manifest),
        "classes": CLASSES,
        "examples": len(rows),
        "protocol": {
            "test_used_for_training_or_selection": False,
            "test_used_for_threshold_calibration": False,
            "caveat": "BDFD9 test crops were previously scored for the C1 baseline during project development; this C2 result is a held-out split result, not a fresh blind source test.",
        },
        "evaluation": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "examples": report["examples"],
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "frozen_threshold": threshold,
        "overall_frozen_threshold_metrics": metrics["decision_thresholds"][str(threshold)],
        "domains": {domain: {
            "examples": item["examples"],
            "macro_f1": item["macro_f1_present_classes"],
            "decision": item["decision_thresholds"][str(threshold)],
        } for domain, item in metrics["domains"].items()},
        "output": str(args.output),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
