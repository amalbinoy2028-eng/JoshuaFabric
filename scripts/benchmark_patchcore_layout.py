"""Measure CPU input layout on the same stratified validation images."""

import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from patchcore import VALIDATION, load_model, manifest_rows, score_rows, sha256


def benchmark(checkpoint, repeats, images_per_dataset):
    torch.set_num_threads(4)
    device = torch.device("cpu")
    validation = manifest_rows("val", None)
    selected = []
    for name in VALIDATION:
        rows = [row for row in validation if row["dataset"] == name]
        selected.extend(rows[index] for index in np.linspace(0, len(rows) - 1, images_per_dataset, dtype=int))
    model, config = load_model(checkpoint, device)
    results = {False: [], True: []}
    reference = None
    difference = 0.0
    for iteration in range(repeats):
        for layout in (bool(iteration % 2), not bool(iteration % 2)):
            config["channels_last"] = layout
            model.to(memory_format=torch.channels_last if layout else torch.contiguous_format)
            rows = [row.copy() for row in selected]
            results[layout].append(score_rows(model, config, rows, device, 1))
            scores = np.array([row["score"] for row in rows])
            if reference is None:
                reference = scores
            difference = max(difference, float(np.max(np.abs(reference - scores))))
    return {
        "checkpoint_sha256": sha256(checkpoint), "images_per_pass": len(selected),
        "split": "validation", "cpu_threads": 4, "batch_size": 1,
        "image_hashes": [row["hash"] for row in selected], "max_absolute_score_difference": difference,
        "layouts": {
            name: {"median_model_ms": statistics.median(run["model_ms_per_image"] for run in results[layout]),
                   "median_end_to_end_ms": statistics.median(run["end_to_end_ms_per_image"] for run in results[layout]),
                   "runs": results[layout]}
            for layout, name in ((False, "contiguous"), (True, "channels_last"))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--images-per-dataset", type=int, default=16)
    args = parser.parse_args()
    report = benchmark(args.checkpoint, args.repeats, args.images_per_dataset)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({name: value["median_end_to_end_ms"] for name, value in report["layouts"].items()}, flush=True)


if __name__ == "__main__":
    main()
