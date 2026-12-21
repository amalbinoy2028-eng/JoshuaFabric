"""Create frozen C2 D0/D1/D2 manifests with a local garment-hole source.

D0 reproduces C2 data. D1 adds only the pinned Garment_condition_holes train
split. D2 has the same data as D1 and uses source × class-balanced sampling.
The common C2 validation/test manifests are copied unchanged. Garment valid is
kept in a separate source-specific validation manifest and never enters fit.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image


FIELDS = ["path", "crop", "masks", "label", "dataset", "source_class",
          "source_split", "source_group_id"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)


def box_crop(image_path, label_path, split):
    rows = []
    with Image.open(image_path) as image:
        width, height = image.size
        image.verify()
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if int(fields[0]) != 0:
            raise ValueError(f"Unexpected garment class id: {label_path}:{line_number}")
        if len(fields) == 5:
            cx, cy, bw, bh = map(float, fields[1:])
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                continue  # Invalid box rows remain excluded per the pinned audit.
            x0, x1 = (cx - bw / 2) * width, (cx + bw / 2) * width
            y0, y1 = (cy - bh / 2) * height, (cy + bh / 2) * height
        elif len(fields) >= 7 and (len(fields) - 1) % 2 == 0:
            points = list(map(float, fields[1:]))
            if len(points) < 6 or any(not 0 <= value <= 1 for value in points):
                continue
            xs, ys = points[::2], points[1::2]
            x0, x1 = min(xs) * width, max(xs) * width
            y0, y1 = min(ys) * height, max(ys) * height
        else:
            raise ValueError(f"Unexpected garment box/polygon row: {label_path}:{line_number}")
        pad_x, pad_y = max(4, (x1 - x0) * 0.2), max(4, (y1 - y0) * 0.2)
        box = [max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
               min(width, int(x1 + pad_x)), min(height, int(y1 + pad_y))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        group = image_path.stem.split(".rf.")[0]
        rows.append({"path": str(image_path.resolve()), "crop": json.dumps(box),
                     "masks": "[]", "label": 0, "dataset": f"GARMENT_HOLES_{split.upper()}",
                     "source_class": "Hole", "source_split": f"official_{split}",
                     "source_group_id": f"GARMENT_HOLES:{group}"})
    return rows


def garment_manifest(root):
    result, counts = {}, {}
    group_splits, exact_splits, path_hashes = {}, {}, {}
    for split in ("train", "valid"):
        image_dir, label_dir = root / split / "images", root / split / "labels"
        rows, images = [], sorted(image_dir.glob("*"))
        for image_path in images:
            if not image_path.is_file():
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(label_path)
            group = image_path.stem.split(".rf.")[0]
            group_splits.setdefault(group, set()).add(split)
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            exact_splits.setdefault(digest, set()).add(split)
            path_hashes[str(image_path.resolve())] = digest
            rows.extend(box_crop(image_path, label_path, split))
        result[split] = rows
        counts[split] = {"images": len(images), "crops": len(rows),
                         "class_counts": dict(Counter(row["label"] for row in rows)),
                         "source_groups": len({row["source_group_id"] for row in rows})}
    if any(len(splits) > 1 for splits in group_splits.values()):
        raise ValueError("Garment filename groups cross train/valid splits")
    if any(len(splits) > 1 for splits in exact_splits.values()):
        raise ValueError("Garment exact-image hashes cross train/valid splits")
    return result, counts, path_hashes


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("manifests/classifier_c2_unknown"))
    parser.add_argument("--garment-root", type=Path, default=Path("datasets/Garment_condition_holes"))
    parser.add_argument("--output-root", type=Path, default=Path("manifests/experiments"))
    parser.add_argument("--audit", type=Path, default=Path("audit/garment_holes_audit.json"))
    parser.add_argument("--duplicate-audit", type=Path,
                        default=Path("audit/experiments/garment_holes_dhash_overlap.json"))
    args = parser.parse_args()
    if args.audit.is_file():
        audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
        if audit.get("dataset_revision") != "3b81cb807188690222ef2a6af9cbfd2271292a32":
            raise ValueError("Garment snapshot revision differs from the audited pin")
        if audit.get("cross_split_exact_duplicates") or audit.get("cross_split_filename_group_overlap"):
            raise ValueError("Pinned garment audit reports split leakage")
    else:
        raise FileNotFoundError(args.audit)
    if not args.duplicate_audit.is_file():
        raise FileNotFoundError(args.duplicate_audit)
    duplicate_audit = json.loads(args.duplicate_audit.read_text(encoding="utf-8-sig"))
    if duplicate_audit.get("cross_source_match_count") or duplicate_audit.get("garment_train_vs_valid_match_count"):
        raise ValueError("Perceptual duplicate audit found overlap; exclude those images before building mixes")

    base = {split: read_rows(args.base_dir / f"{split}_manifest.csv")
            for split in ("train", "val", "test")}
    garment, garment_counts, hashes = garment_manifest(args.garment_root)
    existing_paths = {row["path"] for split in base.values() for row in split}
    # Exact cross-source duplicates are checked against unique existing source images.
    existing_image_hashes = set()
    for path in existing_paths:
        if Path(path).is_file():
            existing_image_hashes.add(sha256(Path(path)))
    overlap = set(hashes.values()) & existing_image_hashes
    if overlap:
        raise ValueError(f"Exact image duplicates found across sources: {len(overlap)}")

    names = ("classifier_c2_d0", "classifier_c2_d1_garment_holes",
             "classifier_c2_d2_garment_source_balanced")
    for name in names:
        output = args.output_root / name
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Refusing to replace existing experiment manifest dir: {output}")
        output.mkdir(parents=True, exist_ok=True)
        train_rows = list(base["train"])
        if name != names[0]:
            train_rows.extend(garment["train"])
        for row in train_rows:
            row.setdefault("source_group_id", "")
        write_rows(output / "train_manifest.csv", train_rows)
        write_rows(output / "val_manifest.csv", base["val"])
        write_rows(output / "test_manifest.csv", base["test"])
        (output / "sha256.json").write_text(json.dumps({
            f"{split}_manifest.csv": sha256(output / f"{split}_manifest.csv")
            for split in ("train", "val", "test")}, indent=2), encoding="utf-8")
    external = args.output_root / "garment_holes_valid_manifest.csv"
    write_rows(external, garment["valid"])
    report = {
        "source": "wargoninnovation/Garment_condition_holes",
        "revision": "3b81cb807188690222ef2a6af9cbfd2271292a32",
        "license": "CC BY 4.0 per pinned HF dataset card/audit",
        "official_train_valid_counts": garment_counts,
        "cross_split_filename_groups": 0, "cross_split_exact_hashes": 0,
        "exact_cross_source_image_hashes": 0,
        "near_duplicate_audit": {
            "method": duplicate_audit["method"],
            "existing_c2_images": duplicate_audit["existing_c2_images"],
            "cross_source_exact_or_near_matches": duplicate_audit["cross_source_match_count"],
            "garment_train_valid_exact_or_near_matches": duplicate_audit["garment_train_vs_valid_match_count"],
            "session_id_limit": duplicate_audit["source_session_id_limit"],
        },
        "split_policy": "Official train boxes only are added to D1/D2. Official valid is held out as source-specific validation. No test split exists.",
        "common_c2_val_and_test": "copied unchanged from the frozen C2 manifest",
        "candidate_manifests": {},
        "garment_validation_manifest": str(external),
    }
    for name in names:
        output = args.output_root / name
        report["candidate_manifests"][name] = {
            split: {"rows": len(read_rows(output / f"{split}_manifest.csv")),
                   "sources": dict(Counter(row["dataset"] for row in read_rows(output / f"{split}_manifest.csv")))}
            for split in ("train", "val", "test")
        }
    report_path = args.output_root / "classifier_c2_experiment_mixes.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
