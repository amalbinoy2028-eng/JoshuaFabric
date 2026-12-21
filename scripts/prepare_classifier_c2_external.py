"""Merge verified external crop rows with C2 train/validation rows, never test rows."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


FIELDS = ["path", "crop", "masks", "label", "dataset"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = [{key: row[key] for key in FIELDS} for row in rows]
    if not result:
        raise ValueError(f"Empty source manifest: {path}")
    for row in result:
        if int(row["label"]) not in range(4):
            raise ValueError(f"Bad C2 label {row['label']} in {path}")
        if not Path(row["path"]).is_file():
            raise FileNotFoundError(row["path"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("manifests/classifier_c2_unknown"))
    parser.add_argument("--external", type=Path, default=Path("manifests/fabric_anomaly_v1"))
    parser.add_argument("--output", type=Path, default=Path("manifests/classifier_c2_external_v1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = {
        "train": read_rows(args.base / "train_manifest.csv") + read_rows(args.external / "train_manifest.csv"),
        "val": read_rows(args.base / "val_manifest.csv") + read_rows(args.external / "val_manifest.csv"),
        # This is a single new-source final holdout. The trainer deliberately reads only train/val.
        "test": read_rows(args.external / "test_manifest.csv"),
    }
    path_sets = {split: {row["path"] for row in part} for split, part in rows.items()}
    if path_sets["train"] & path_sets["val"]:
        raise ValueError("Image paths overlap between merged train and validation splits")
    if path_sets["train"] & path_sets["test"] or path_sets["val"] & path_sets["test"]:
        raise ValueError("New-source test image overlaps training or validation")

    report = {"protocol": "C2 existing training and validation plus external source; test excluded from fitting and selection",
              "base_manifest_dir": str(args.base), "external_manifest_dir": str(args.external),
              "output_dir": str(args.output), "splits": {}}
    for split, part in rows.items():
        destination = args.output / f"{split}_manifest.csv"
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(part)
        report["splits"][split] = {
            "rows": len(part), "unique_images": len(path_sets[split]),
            "class_counts": dict(Counter(int(row["label"]) for row in part)),
            "dataset_counts": dict(Counter(row["dataset"] for row in part)),
            "manifest": str(destination),
        }
    (args.output / "protocol.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
