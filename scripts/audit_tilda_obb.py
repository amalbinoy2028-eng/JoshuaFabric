"""Safely extract and audit the pinned TILDA-OBB Roboflow archive."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image
import yaml


CLASS_MAP = {
    "cut": None,              # source definition not precise enough to equate with a tear
    "hole": 0,
    "stain": 1,
    "thread defect": 2,
    "foreign object": None,  # unknown; never forced into a product class
}
PRODUCT_CLASSES = ["hole/tear", "stain/discolouration", "pulled/broken thread"]


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def safe_extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(f"ZIP CRC check failed at {bad}")
        for member in bundle.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member: {member.filename}")
            mode = member.external_attr >> 16
            if mode & 0o170000 == 0o120000:
                raise ValueError(f"Archive contains symlink: {member.filename}")
            target = (destination / Path(*relative.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Archive path escapes target: {member.filename}")
        bundle.extractall(destination)


def read_class_names(yaml_path):
    info = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = info.get("names")
    if isinstance(names, dict):
        return [names[key] for key in sorted(names, key=lambda value: int(value))]
    if not isinstance(names, list):
        raise ValueError(f"No class-name list in {yaml_path}")
    return [str(name) for name in names]


def audit_variant(root, variant, class_names, group_rows):
    result = {"splits": {}, "images": 0, "instances": 0, "class_counts": Counter(),
              "missing_label_files": [], "empty_label_files": 0, "invalid_label_rows": 0,
              "rows_with_clipped_coordinates": 0, "coordinates_clipped": 0,
              "corrupt_images": [], "exact_duplicate_groups": 0, "cross_split_exact_duplicates": 0,
              "cross_split_group_leakage": [], "cross_split_identical_dhash_candidates": []}
    hash_splits = defaultdict(set)
    image_hash_counts = Counter()
    dhashes = defaultdict(set)
    all_rows = []

    for split in ("train", "valid", "test"):
        image_dir = root / variant / split / "images"
        label_dir = root / variant / split / "labels"
        files = sorted(image_dir.glob("*")) if image_dir.is_dir() else []
        split_result = {"images": len(files), "label_files": 0, "instances": 0,
                        "class_counts": Counter(), "empty_labels": 0,
                        "missing_label_files": 0, "corrupt_images": 0}
        for image_path in files:
            label_path = label_dir / f"{image_path.stem}.txt"
            group = image_path.name.split(".rf.", 1)[0]
            try:
                data = image_path.read_bytes()
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
                    grayscale = image.convert("L").resize((9, 8))
                    pixels = grayscale.tobytes()
                    bits = 0
                    for y in range(8):
                        for x in range(8):
                            bits = (bits << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
                digest = sha256_bytes(data)
                image_hash_counts[digest] += 1
                hash_splits[digest].add(split)
                dhashes[bits].add(split)
            except Exception as exc:
                result["corrupt_images"].append({"path": image_path.relative_to(root).as_posix(),
                                                  "error": str(exc)})
                split_result["corrupt_images"] += 1
                continue
            group_rows.append({"variant": variant, "split": split, "group": group,
                               "path": image_path.relative_to(root).as_posix(), "sha256": digest})
            if not label_path.exists():
                result["missing_label_files"].append(image_path.relative_to(root).as_posix())
                split_result["missing_label_files"] += 1
                continue
            split_result["label_files"] += 1
            labels = label_path.read_text(encoding="utf-8").splitlines()
            labels = [line.split() for line in labels if line.strip()]
            if not labels:
                split_result["empty_labels"] += 1
                result["empty_label_files"] += 1
            for fields in labels:
                try:
                    if len(fields) != 9:
                        raise ValueError(f"expected 9 values, got {len(fields)}")
                    class_id = int(fields[0])
                    coords = [float(value) for value in fields[1:]]
                    if class_id < 0 or class_id >= len(class_names):
                        raise ValueError(f"class id out of range: {class_id}")
                    if not all(-.5 <= value <= 1.5 for value in coords):
                        raise ValueError("normalized OBB coordinate more than 0.5 outside image")
                    outside = sum(value < 0 or value > 1 for value in coords)
                    if outside:
                        result["rows_with_clipped_coordinates"] += 1
                        result["coordinates_clipped"] += outside
                    name = class_names[class_id].strip()
                    split_result["class_counts"][name] = split_result["class_counts"].get(name, 0) + 1
                    result["class_counts"][name] += 1
                    split_result["instances"] += 1
                except Exception:
                    result["invalid_label_rows"] += 1
            all_rows.append((split, image_path, label_path, width, height))

        result["splits"][split] = {
            **{key: value for key, value in split_result.items() if key != "class_counts"},
            "class_counts": dict(split_result["class_counts"]),
        }
        result["images"] += split_result["images"]
        result["instances"] += split_result["instances"]

    seen_groups = defaultdict(set)
    for record in group_rows:
        if record["variant"] == variant:
            seen_groups[record["group"]].add(record["split"])
    result["cross_split_group_leakage"] = sorted(group for group, splits in seen_groups.items() if len(splits) > 1)
    result["exact_duplicate_groups"] = sum(count > 1 for count in image_hash_counts.values())
    result["cross_split_exact_duplicates"] = sum(len(splits) > 1 for splits in hash_splits.values())
    # Exact dHash equality across splits is a conservative near-duplicate flag.
    result["cross_split_identical_dhash_candidates"] = [f"{value:016x}" for value, splits in dhashes.items() if len(splits) > 1]
    return result, all_rows


def build_manifests(root, class_names, rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {split: Counter() for split in ("train", "valid", "test")}
    manifest_rows = {split: [] for split in ("train", "val", "test")}
    unknown_rows = {split: [] for split in ("train", "val", "test")}
    for split, image_path, label_path, width, height in rows:
        product_split = "val" if split == "valid" else split
        group = image_path.name.split(".rf.", 1)[0]
        for row_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            source_id = int(fields[0])
            source_name = class_names[source_id].strip()
            target = CLASS_MAP.get(source_name.lower())
            coordinates = [min(1.0, max(0.0, float(value))) for value in fields[1:]]
            if len(coordinates) != 8:
                continue
            xs = coordinates[0::2]
            ys = coordinates[1::2]
            x0, x1 = max(0, min(xs) * width), min(width, max(xs) * width)
            y0, y1 = max(0, min(ys) * height), min(height, max(ys) * height)
            # Add 20% context around the rotated annotation, clipping to the source image.
            pad_x = max(2, (x1 - x0) * .2)
            pad_y = max(2, (y1 - y0) * .2)
            box = [int(max(0, x0 - pad_x)), int(max(0, y0 - pad_y)),
                   int(min(width, x1 + pad_x)), int(min(height, y1 + pad_y))]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            record = {"path": str(image_path.resolve()), "crop": json.dumps(box), "masks": "[]",
                      "label": target if target is not None else -1,
                      "dataset": "TILDA_OBB_V1" if target is not None else f"TILDA_UNKNOWN/{source_name}",
                      "source_class_id": source_id, "source_class": source_name,
                      "image_group": group, "annotation_row": row_number}
            if target is None:
                unknown_rows[product_split].append(record)
            else:
                counts[split][source_name] += 1
                manifest_rows[product_split].append(record)

    header = ["path", "crop", "masks", "label", "dataset", "source_class_id",
              "source_class", "image_group", "annotation_row"]
    for split, split_rows in manifest_rows.items():
        with (output_dir / f"{split}_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(split_rows)
        with (output_dir / f"unknown_{split}_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(unknown_rows[split])
    return {
        "mapped": {split: {"mapped_instances": sum(counter.values()), "source_classes": dict(counter)}
                   for split, counter in counts.items()},
        "unknown": {split: dict(Counter(row["source_class"] for row in rows))
                    for split, rows in unknown_rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("downloads/TILDA-OBB-v1.zip"))
    parser.add_argument("--destination", type=Path, default=Path("datasets/TILDA-OBB-v1"))
    parser.add_argument("--report", type=Path, default=Path("audit/tilda_obb_audit.json"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/classifier_tilda_obb"))
    args = parser.parse_args()
    if not args.destination.exists():
        safe_extract(args.archive, args.destination)
    root = args.destination / "TILDA-OBB" / "TILDA-OBB"
    class_names = read_class_names(root / "TILDA-OBB-ALL" / "data.yaml")
    group_rows = []
    variants = sorted(path.name for path in root.glob("TILDA-OBB-*"))
    report = {"archive": str(args.archive), "archive_bytes": args.archive.stat().st_size,
              "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              "variants": {}, "class_names": class_names, "class_mapping": CLASS_MAP,
              "product_classes": PRODUCT_CLASSES}
    variant_rows = {}
    for variant in variants:
        result, rows = audit_variant(root, variant, class_names, group_rows)
        report["variants"][variant] = result
        variant_rows[variant] = rows
    exact_hash_variants = defaultdict(set)
    for row in group_rows:
        exact_hash_variants[row["sha256"]].add(row["variant"])
    report["exact_duplicate_image_hash_groups_across_variants"] = sum(
        len(variants) > 1 for variants in exact_hash_variants.values())
    report["variant_note"] = "Use TILDA-OBB-ALL as the single benchmark view; audit the C1-C4 variants as alternate subsets and do not add them again."
    report["tilda_all_mapped_crop_counts"] = build_manifests(root, class_names,
        variant_rows.get("TILDA-OBB-ALL", []), args.manifest_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"archive_sha256": report["archive_sha256"], "class_names": class_names,
        "variants": {name: {"images": value["images"], "instances": value["instances"],
          "classes": value["class_counts"], "group_leakage": len(value["cross_split_group_leakage"]),
          "exact_duplicate_leaks": value["cross_split_exact_duplicates"],
          "invalid_label_rows": value["invalid_label_rows"],
          "rows_with_clipped_coordinates": value["rows_with_clipped_coordinates"],
          "corrupt_images": len(value["corrupt_images"])}
          for name, value in report["variants"].items()},
        "cross_variant_exact_duplicate_groups": report["exact_duplicate_image_hash_groups_across_variants"],
        "mapped_crops": report["tilda_all_mapped_crop_counts"]["mapped"],
        "unknown_crops": report["tilda_all_mapped_crop_counts"]["unknown"],
        "report": str(args.report), "manifests": str(args.manifest_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
