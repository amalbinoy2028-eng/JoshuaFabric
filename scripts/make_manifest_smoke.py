"""Create deterministic, stratified smoke manifests without altering full splits."""

import argparse
import csv
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=16,
                        help="Rows per dataset and binary label; all available rows are used when fewer")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with (args.source / f"{split}_manifest.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        selected = []
        for dataset in sorted({row["dataset"] for row in rows}):
            for label in ("1", "0"):
                candidates = [row for row in rows if row["dataset"] == dataset and row["label"] == label]
                random.Random(f"FabricVision-smoke:{split}:{dataset}:{label}").shuffle(candidates)
                selected.extend(candidates[:args.per_cell])
        with (args.output / f"{split}_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "crop", "masks", "label", "dataset"])
            writer.writeheader()
            writer.writerows(selected)
        print(split, len(selected), flush=True)


if __name__ == "__main__":
    main()
