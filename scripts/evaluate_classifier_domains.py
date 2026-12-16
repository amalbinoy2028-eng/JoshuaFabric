"""Score known and explicitly unmapped crop domains without changing thresholds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from train_supervised import CLASSES, Fabric, make_model, normalized


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def evaluate(checkpoint_path, manifest_path, batch_size):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = state.get("architecture", "mobilenet_v3_small")
    model = make_model(False, False, architecture).cuda().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"], strict=True)
    threshold = float(state["threshold"])
    grouped = defaultdict(list)
    for row in read_rows(manifest_path):
        grouped[row["dataset"]].append((row["path"], json.loads(row["crop"]),
                                        json.loads(row["masks"]), int(row["label"]), row["dataset"]))
    report = {"checkpoint": str(checkpoint_path), "checkpoint_bytes": checkpoint_path.stat().st_size,
              "architecture": architecture, "confidence_threshold": threshold,
              "threshold_source": "saved checkpoint development validation; not recalibrated",
              "manifest": str(manifest_path), "domains": {}}
    prediction_rows = []
    for domain, rows in sorted(grouped.items()):
        loader = DataLoader(Fabric(rows, False, False), batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
        labels, preds, confidences = [], [], []
        started = time.perf_counter()
        for image, target, indexes in loader:
            x = normalized(image, "cuda")
            with torch.autocast("cuda"):
                probabilities = model(x).float().softmax(1)
            conf, prediction = probabilities.max(1)
            labels.extend(target.tolist())
            preds.extend(prediction.cpu().tolist())
            confidences.extend(conf.cpu().tolist())
            for i, index in enumerate(indexes.tolist()):
                row = rows[index]
                prediction_rows.append({"domain": domain, "path": row[0], "crop": row[1],
                    "true_label": int(row[3]), "predicted_label": int(prediction[i]),
                    "predicted_class": CLASSES[int(prediction[i])], "confidence": float(conf[i]),
                    "decision": "Needs Review" if float(conf[i]) < threshold else CLASSES[int(prediction[i])],
                    "correct": None if int(row[3]) < 0 else bool(int(row[3]) == int(prediction[i]))})
        elapsed = time.perf_counter() - started
        confidence = np.asarray(confidences)
        predictions = np.asarray(preds, dtype=int)
        targets = np.asarray(labels, dtype=int)
        accepted = confidence >= threshold
        if len(targets) and np.all(targets < 0):
            domain_report = {"examples": len(targets), "unknown_source_crops": True,
                "accepted_as_known": int(accepted.sum()), "false_confident_accepts": int(accepted.sum()),
                "reviewed_as_unknown": int((~accepted).sum()),
                "correct_unknown_rejection_rate": float((~accepted).mean()),
                "source_classes": [domain], "seconds": elapsed}
        else:
            known = targets >= 0
            accepted_known = accepted & known
            present = sorted(set(targets[known].tolist()))
            domain_report = {"examples": int(known.sum()), "correct_top1": int((predictions[known] == targets[known]).sum()),
                "top1_accuracy": float((predictions[known] == targets[known]).mean()) if known.any() else 0.0,
                "macro_f1_present_classes": float(f1_score(targets[known], predictions[known], labels=present,
                                                             average="macro", zero_division=0)) if known.any() else 0.0,
                "class_report": classification_report(targets[known], predictions[known], labels=[0, 1, 2],
                                                       target_names=CLASSES, output_dict=True, zero_division=0)
                               if known.any() else {},
                "confusion_matrix": confusion_matrix(targets[known], predictions[known], labels=[0, 1, 2]).tolist()
                                   if known.any() else [],
                "confidence_threshold": threshold, "accepted": int(accepted_known.sum()),
                "review_count": int((known & ~accepted).sum()),
                "review_rate": float((known & ~accepted).mean()) if known.any() else 0.0,
                "accepted_accuracy": float((predictions[accepted_known] == targets[accepted_known]).mean())
                                    if accepted_known.any() else None,
                "seconds": elapsed, "ms_per_crop": elapsed * 1000 / max(1, int(known.sum()))}
        report["domains"][domain] = domain_report
    del model
    torch.cuda.empty_cache()
    return report, prediction_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, rows = evaluate(args.checkpoint, args.manifest, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions = args.output.with_name(args.output.stem + "_predictions.csv")
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["domain", "path"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {args.output} and {predictions}", flush=True)


if __name__ == "__main__":
    main()
