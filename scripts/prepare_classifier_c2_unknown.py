"""Prepare a four-outcome classifier manifest from audited official splits.

Class IDs are 0 hole/tear, 1 stain/discolouration, 2 thread damage, and
3 unknown/review. Only BDFD9 Oil Spot maps to stain; all other BDFD9 labels
and TILDA Cut/Foreign Object crops map to review, preserving source metadata.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_bdfd9 import KNOWN_CLASS_MAP, SOURCE_CLASSES, crop_box


FIELDS = ["path", "crop", "masks", "label", "dataset", "source_class", "source_split"]
CLASS_NAMES = ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"]


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_classifier_rows(path, label_map=None, dataset=None, source_split=None):
    rows = []
    for row in read_manifest(path):
        old_label = int(row["label"])
        label = old_label if label_map is None else label_map[old_label]
        rows.append({
            "path": row["path"], "crop": row["crop"], "masks": row.get("masks", "[]"),
            "label": label, "dataset": dataset or row["dataset"],
            "source_class": row.get("source_class", CLASS_NAMES[label]),
            "source_split": source_split or row.get("source_split", "official"),
        })
    return rows


def bdfd9_rows(root, split):
    source_split = {"val": "valid"}.get(split, split)
    image_dir, label_dir = root / source_split / "images", root / source_split / "labels"
    metadata_path = root / "dataset_metadata.csv"
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["filename"]: row for row in csv.DictReader(stream)}

    rows = []
    for image_path in sorted(path for path in image_dir.iterdir() if path.is_file()):
        item = metadata.get(image_path.name)
        if item is None or item.get("split") != source_split:
            raise ValueError(f"BDFD9 metadata split mismatch: {source_split}/{image_path.name}")
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing BDFD9 label file: {label_path}")
        with image_path.open("rb") as stream:
            from PIL import Image
            with Image.open(stream) as image:
                width, height = image.size
                image.verify()

        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Unexpected BDFD9 label format: {label_path}:{line_number}")
            class_id, box = crop_box(fields, width, height)
            label = KNOWN_CLASS_MAP.get(class_id, 3)
            rows.append({
                "path": str(image_path.resolve()), "crop": json.dumps(box), "masks": "[]",
                "label": label, "dataset": f"BDFD9_{source_split.upper()}",
                "source_class": SOURCE_CLASSES[class_id], "source_split": source_split,
            })
    return rows


def split_counts(rows):
    by_dataset = defaultdict(Counter)
    for row in rows:
        by_dataset[row["dataset"]][CLASS_NAMES[int(row["label"])]] += 1
    return {dataset: dict(counts) for dataset, counts in sorted(by_dataset.items())}


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-dir", type=Path,
                        default=Path("manifests/classifier_benchmarks/c1_fabrid_plus_tilda"))
    parser.add_argument("--tilda-dir", type=Path, default=Path("manifests/classifier_tilda_obb"))
    parser.add_argument("--bdfd9-root", type=Path, default=Path("datasets/BDFD9_v3"))
    parser.add_argument("--audit", type=Path, default=Path("audit/bdfd9_audit.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("manifests/classifier_c2_unknown"))
    args = parser.parse_args()

    if args.audit.is_file():
        audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
        if audit.get("cross_split_exact_duplicate_groups") != 0 or audit.get("cross_split_group_id_leaks"):
            raise ValueError("BDFD9 audit reports cross-split duplicates or group leakage")

    records = {}
    for split in ("train", "val", "test"):
        known = read_classifier_rows(args.known_dir / f"{split}_manifest.csv")
        tilda = read_classifier_rows(
            args.tilda_dir / f"unknown_{split}_manifest.csv",
            label_map={-1: 3}, dataset=f"TILDA_UNKNOWN_{split.upper()}", source_split=split,
        )
        records[split] = known + tilda + bdfd9_rows(args.bdfd9_root, split)
        labels = {int(row["label"]) for row in records[split]}
        if split != "test" and labels != {0, 1, 2, 3}:
            raise ValueError(f"Expected all four classifier classes in {split}, got {labels}")
        paths = {row["path"] for row in records[split]}
        if not paths or any(not Path(path).is_file() for path in paths):
            raise FileNotFoundError(f"Missing image files in {split} manifest")

    split_paths = {split: {row["path"] for row in rows} for split, rows in records.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_paths[left] & split_paths[right]
        if overlap:
            raise ValueError(f"Exact image-path leakage between {left} and {right}: {len(overlap)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "MobileNetV3-Large C2 with explicit unknown/review outcome",
        "class_ids": {str(index): name for index, name in enumerate(CLASS_NAMES)},
        "mapping": {
            "BDFD9 Oil Spot": "stain/discolouration",
            "other BDFD9 source labels": "unknown/review; source Hole/DropStitch ambiguity retained",
            "TILDA Cut and Foreign Object": "unknown/review",
            "known crops": "same group-disjoint C1 FabriD V5 + TILDA known manifests",
        },
        "split_policy": "Preserved official source train/validation/test splits before crop sampling. Test rows are for final reporting only.",
        "counts": {},
        "unique_images": {split: len(split_paths[split]) for split in records},
        "cross_split_exact_path_overlap": 0,
    }
    for split, rows in records.items():
        write_manifest(args.output_dir / f"{split}_manifest.csv", rows)
        report["counts"][split] = {"crops": len(rows), "classes_by_source": split_counts(rows)}
    (args.output_dir / "preparation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
