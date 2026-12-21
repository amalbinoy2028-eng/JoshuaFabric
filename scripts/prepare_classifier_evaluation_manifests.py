"""Build group-preserving classifier comparison and external evaluation manifests."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image


FIELDS = ["path", "crop", "masks", "label", "dataset"]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: row[key] for key in FIELDS} for row in csv.DictReader(stream)]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def garment_rows(root):
    rows = []
    counts = {}
    for split in ("train", "valid"):
        image_dir, label_dir = root / split / "images", root / split / "labels"
        paths = sorted(path for path in image_dir.glob("*") if path.is_file())
        accepted = 0
        for image_path in paths:
            with Image.open(image_path) as image:
                width, height = image.size
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if not values:
                    continue
                try:
                    if int(values[0]) != 0:
                        continue
                    if len(values) == 5:
                        cx, cy, bw, bh = map(float, values[1:])
                        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                            continue
                        x0, x1 = (cx - bw / 2) * width, (cx + bw / 2) * width
                        y0, y1 = (cy - bh / 2) * height, (cy + bh / 2) * height
                    elif len(values) >= 7 and (len(values) - 1) % 2 == 0:
                        points = list(map(float, values[1:]))
                        if len(points) < 6 or any(not 0 <= value <= 1 for value in points):
                            continue
                        x0, x1 = min(points[::2]) * width, max(points[::2]) * width
                        y0, y1 = min(points[1::2]) * height, max(points[1::2]) * height
                    else:
                        continue
                    pad_x, pad_y = max(4, (x1 - x0) * .2), max(4, (y1 - y0) * .2)
                    box = [max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
                           min(width, int(x1 + pad_x)), min(height, int(y1 + pad_y))]
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    rows.append({"path": str(image_path.resolve()), "crop": json.dumps(box), "masks": "[]",
                                 "label": 0, "dataset": f"GARMENT_HOLES_{split.upper()}"})
                    accepted += 1
                except (ValueError, IndexError):
                    continue
        counts[split] = {"images": len(paths), "valid_hole_crops": accepted}
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fabrid-dir", type=Path, default=Path("manifests/classifier_clean_fabrid"))
    parser.add_argument("--tilda-dir", type=Path, default=Path("manifests/classifier_tilda_obb"))
    parser.add_argument("--garment-root", type=Path, default=Path("datasets/Garment_condition_holes"))
    parser.add_argument("--output-root", type=Path, default=Path("manifests/classifier_benchmarks"))
    args = parser.parse_args()

    fabrid = {split: read_rows(args.fabrid_dir / f"{split}_manifest.csv") for split in ("train", "val", "test")}
    tilda = {split: read_rows(args.tilda_dir / f"{split}_manifest.csv") for split in ("train", "val", "test")}
    for name, train_rows in (("c0_fabrid_only", fabrid["train"]),
                             ("c1_fabrid_plus_tilda", fabrid["train"] + tilda["train"])):
        out = args.output_root / name
        write_rows(out / "train_manifest.csv", train_rows)
        write_rows(out / "val_manifest.csv", fabrid["val"] + tilda["val"])
        write_rows(out / "test_manifest.csv", fabrid["test"] + tilda["test"])
    unknown = args.tilda_dir / "unknown_test_manifest.csv"
    unknown_rows = read_rows(unknown) if unknown.exists() else []
    if unknown.exists():
        write_rows(args.output_root / "unknown_tilda_test_manifest.csv", unknown_rows)
    unknown_train = args.tilda_dir / "unknown_train_manifest.csv"
    unknown_train_rows = read_rows(unknown_train) if unknown_train.exists() else []
    write_rows(args.output_root / "calibration_manifest.csv",
               read_rows(args.output_root / "c1_fabrid_plus_tilda" / "train_manifest.csv") + unknown_train_rows)
    garment_rows_all, garment_counts = garment_rows(args.garment_root)
    garment_train_rows = [row for row in garment_rows_all if row["dataset"] == "GARMENT_HOLES_TRAIN"]
    external_rows = [row for row in garment_rows_all if row["dataset"] == "GARMENT_HOLES_VALID"]
    write_rows(args.output_root / "garment_train_candidate_manifest.csv", garment_train_rows)
    write_rows(args.output_root / "garment_external_manifest.csv", external_rows)
    write_rows(args.output_root / "all_external_manifest.csv", fabrid["test"] + tilda["test"] + unknown_rows + external_rows)

    summary = {
        "protocol": "C0 and C1 use identical validation and test crops; C1 adds only TILDA official training crops. Garment official train is available as a separate D1/D2 candidate; only its valid split remains an external development set, and no test split exists.",
        "sets": {}, "unknown_tilda_test_crops": len(unknown_rows),
        "calibration_rows": len(read_rows(args.output_root / "calibration_manifest.csv")),
        "garment_source": garment_counts,
        "garment_train_candidate_crops": len(garment_train_rows),
        "garment_source_validation_crops": len(external_rows),
    }
    for name in ("c0_fabrid_only", "c1_fabrid_plus_tilda"):
        summary["sets"][name] = {}
        for split in ("train", "val", "test"):
            path = args.output_root / name / f"{split}_manifest.csv"
            rows = read_rows(path)
            by_domain = {}
            for row in rows:
                d = by_domain.setdefault(row["dataset"], {"crops": 0, "classes": [0, 0, 0]})
                d["crops"] += 1
                d["classes"][int(row["label"])] += 1
            summary["sets"][name][split] = by_domain
    output = args.output_root / "preparation_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
