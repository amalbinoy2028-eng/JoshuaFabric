"""Verify BDFD9 v3 and build the official-test crops used for the C1 baseline.

Only ``Oil Spot`` maps to stain. Other classes, including the source's
Hole/DropStitch disagreement, remain out-of-taxonomy or ambiguous. The later C2
experiment has a separate manifest builder for official train/validation data;
this script still writes only test manifests and must not be used for fitting.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


SOURCE_CLASSES = [
    "DropStitch", "Hole", "Horizontal LineMark", "Knot", "Oil Spot",
    "Setup", "Slub", "Vertical LineMark", "Yarn Dust",
]
KNOWN_CLASS_MAP = {4: 1}  # Oil Spot -> stain/discolouration
MANIFEST_FIELDS = ["path", "crop", "masks", "label", "dataset"]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_image(image_dir, stem):
    matches = [path for path in image_dir.glob(stem + ".*") if path.is_file()]
    return matches[0] if len(matches) == 1 else None


def crop_box(fields, width, height):
    class_id = int(fields[0])
    cx, cy, box_w, box_h = map(float, fields[1:5])
    if class_id not in range(len(SOURCE_CLASSES)):
        raise ValueError(f"source class id out of range: {class_id}")
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < box_w <= 1 and 0 < box_h <= 1):
        raise ValueError("normalized box outside [0, 1]")
    x0, x1 = (cx - box_w / 2) * width, (cx + box_w / 2) * width
    y0, y1 = (cy - box_h / 2) * height, (cy + box_h / 2) * height
    pad_x, pad_y = max(8, (x1 - x0) * .2), max(8, (y1 - y0) * .2)
    box = [max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
           min(width, int(x1 + pad_x)), min(height, int(y1 + pad_y))]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("empty crop")
    return class_id, box


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/BDFD9_v3"))
    parser.add_argument("--report", type=Path, default=Path("audit/bdfd9_audit.json"))
    parser.add_argument("--test-manifest-dir", type=Path,
                        default=Path("manifests/classifier_bdfd9"))
    args = parser.parse_args()

    root = args.root
    metadata_path = root / "dataset_metadata.csv"
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["filename"]: row for row in csv.DictReader(stream)}

    result = {
        "dataset": "BDFD9",
        "version": 3,
        "license": "CC BY 4.0 (as stated by source release)",
        "download_bytes": 770627152,
        "download_sha256": "e8f97873113b46cae7ec92c7b7aeda37456596d4af8b5a4cf6c06c45bf39ee46",
        "inner_zip_bytes": 770948880,
        "inner_zip_sha256": "fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539",
        "classes": SOURCE_CLASSES,
        "product_mapping": {SOURCE_CLASSES[class_id]: label for class_id, label in KNOWN_CLASS_MAP.items()},
        "out_of_taxonomy_or_ambiguous": [name for class_id, name in enumerate(SOURCE_CLASSES)
                                         if class_id not in KNOWN_CLASS_MAP],
        "metadata_rows": len(metadata),
        "splits": {},
        "cross_split_exact_duplicate_groups": 0,
        "cross_split_group_id_leaks": [],
        "metadata_image_mismatches": [],
        "corrupt_images": [],
        "missing_label_files": [],
        "orphan_label_files": [],
        "invalid_box_rows": [],
        "metadata_dimension_mismatches": [],
    }

    digest_splits = defaultdict(set)
    digest_counts = Counter()
    group_splits = defaultdict(set)
    all_images = set()
    manifests = {"known": [], "unknown": []}
    for split in ("train", "valid", "test"):
        image_dir, label_dir = root / split / "images", root / split / "labels"
        image_paths = sorted(p for p in image_dir.glob("*") if p.is_file())
        split_report = {
            "images": len(image_paths), "instances": 0,
            "class_counts_instances": Counter(), "class_counts_images": Counter(),
            "image_formats": Counter(), "dimensions": Counter(),
            "label_files": 0, "empty_label_files": 0, "corrupt_images": 0,
        }
        images_by_class = defaultdict(set)
        for image_path in image_paths:
            all_images.add((split, image_path.stem))
            row = metadata.get(image_path.name)
            if row is None or row.get("split") != split:
                result["metadata_image_mismatches"].append(
                    {"split": split, "image": image_path.name,
                     "metadata_split": row.get("split") if row else None})
            elif row.get("group_id"):
                group_splits[row["group_id"]].add(split)
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
                    fmt = image.format
                split_report["dimensions"][f"{width}x{height}"] += 1
                split_report["image_formats"][fmt or image_path.suffix.lower()] += 1
                if row and (int(row["width"]) != width or int(row["height"]) != height):
                    result["metadata_dimension_mismatches"].append(image_path.name)
                digest = sha256_file(image_path)
                digest_splits[digest].add(split)
                digest_counts[digest] += 1
            except Exception as error:
                result["corrupt_images"].append({"split": split, "image": image_path.name,
                                                  "error": str(error)})
                split_report["corrupt_images"] += 1
                continue

            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                result["missing_label_files"].append(f"{split}/{image_path.stem}.txt")
                continue
            split_report["label_files"] += 1
            lines = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines()
                     if line.strip()]
            if row and len(lines) != int(row["n_instances"]):
                result.setdefault("metadata_instance_mismatches", []).append({
                    "split": split, "image": image_path.name,
                    "metadata_instances": int(row["n_instances"]), "box_label_rows": len(lines)})
            if not lines:
                split_report["empty_label_files"] += 1
            for line_number, fields in enumerate(lines, 1):
                try:
                    if len(fields) != 5:
                        raise ValueError("expected class,cx,cy,width,height")
                    class_id, box = crop_box(fields, width, height)
                except Exception as error:
                    result["invalid_box_rows"].append(
                        {"split": split, "image": image_path.name,
                         "line": line_number, "error": str(error)})
                    continue
                split_report["instances"] += 1
                split_report["class_counts_instances"][SOURCE_CLASSES[class_id]] += 1
                images_by_class[SOURCE_CLASSES[class_id]].add(image_path.name)
                if split == "test":
                    label = KNOWN_CLASS_MAP.get(class_id, -1)
                    entry = {"path": str(image_path.resolve()), "crop": json.dumps(box), "masks": "[]",
                             "label": label,
                             "dataset": ("BDFD9_TEST_" + SOURCE_CLASSES[class_id].replace(" ", "_"))}
                    manifests["known" if label >= 0 else "unknown"].append(entry)

        label_stems = {p.stem for p in label_dir.glob("*.txt") if p.is_file()}
        image_stems = {p.stem for p in image_paths}
        for stem in sorted(label_stems - image_stems):
            result["orphan_label_files"].append(f"{split}/{stem}.txt")
        seg_dir = root / split / "labels_seg"
        polygon_files = sorted(p for p in seg_dir.glob("*.txt") if p.is_file()) if seg_dir.is_dir() else []
        polygon_rows = 0
        invalid_polygon_rows = []
        for polygon_path in polygon_files:
            if polygon_path.stem not in image_stems:
                result.setdefault("orphan_segmentation_label_files", []).append(
                    f"{split}/{polygon_path.name}")
            row = metadata.get(locate_image(image_dir, polygon_path.stem).name) if locate_image(image_dir, polygon_path.stem) else None
            fields_list = [line.split() for line in polygon_path.read_text(encoding="utf-8").splitlines()
                           if line.strip()]
            if row and len(fields_list) != int(row["n_instances"]):
                result.setdefault("metadata_segmentation_export_mismatches", []).append({
                    "split": split, "image": polygon_path.stem,
                    "metadata_instances": int(row["n_instances"]),
                    "segmentation_export_rows": len(fields_list)})
            for line_number, fields in enumerate(fields_list, 1):
                try:
                    if len(fields) < 7 or (len(fields) - 1) % 2:
                        raise ValueError("expected class and at least three x,y polygon points")
                    class_id = int(fields[0])
                    coordinates = list(map(float, fields[1:]))
                    if class_id not in range(len(SOURCE_CLASSES)):
                        raise ValueError("source class id out of range")
                    if any(value < 0 or value > 1 for value in coordinates):
                        raise ValueError("polygon coordinate outside [0, 1]")
                    polygon_rows += 1
                except Exception as error:
                    invalid_polygon_rows.append({"file": polygon_path.name,
                                                 "line": line_number, "error": str(error)})
        result.setdefault("polygon_exports", {})[split] = {
            "label_files": len(polygon_files), "rows": polygon_rows,
            "invalid_rows": invalid_polygon_rows,
        }
        split_report["class_counts_images"] = Counter(
            {name: len(names) for name, names in images_by_class.items()})
        result["splits"][split] = {
            **{key: value for key, value in split_report.items()
               if key not in ("class_counts_instances", "class_counts_images", "image_formats", "dimensions")},
            "class_counts_instances": dict(split_report["class_counts_instances"]),
            "class_counts_images": dict(split_report["class_counts_images"]),
            "image_formats": dict(split_report["image_formats"]),
            "dimensions": dict(split_report["dimensions"]),
        }

    result["metadata_annotation_totals"] = {
        "images": len(metadata),
        "instances": sum(int(row["n_instances"]) for row in metadata.values()),
        "box_annotations": sum(int(row["n_boxes"]) for row in metadata.values()),
        "original_polygon_annotations": sum(int(row["n_polygons"]) for row in metadata.values()),
        "background_images": sum(int(row["is_background"]) for row in metadata.values()),
        "multi_class_images": sum(int(row["n_classes"]) > 1 for row in metadata.values()),
    }

    result["exact_duplicate_groups"] = sum(count > 1 for count in digest_counts.values())
    result["cross_split_exact_duplicate_groups"] = sum(len(splits) > 1 for splits in digest_splits.values())
    result["cross_split_group_id_leaks"] = sorted(
        group for group, splits in group_splits.items() if len(splits) > 1)
    result["unmatched_metadata_rows"] = sorted(set(metadata) -
        {path.name for split in ("train", "valid", "test")
         for path in (root / split / "images").glob("*") if path.is_file()})
    result["test_crop_manifests"] = {
        "known_three_class": len(manifests["known"]),
        "out_of_taxonomy_or_ambiguous": len(manifests["unknown"]),
        "known_by_source_class": dict(Counter(row["dataset"] for row in manifests["known"])),
        "unknown_by_source_class": dict(Counter(row["dataset"] for row in manifests["unknown"])),
    }
    write_manifest(args.test_manifest_dir / "test_known.csv", manifests["known"])
    write_manifest(args.test_manifest_dir / "test_unknown.csv", manifests["unknown"])
    write_manifest(args.test_manifest_dir / "test_all.csv", manifests["known"] + manifests["unknown"])

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "download_sha256": result["download_sha256"],
        "splits": result["splits"],
        "cross_split_exact_duplicate_groups": result["cross_split_exact_duplicate_groups"],
        "cross_split_group_id_leaks": result["cross_split_group_id_leaks"],
        "corrupt_images": len(result["corrupt_images"]),
        "missing_label_files": len(result["missing_label_files"]),
        "invalid_box_rows": len(result["invalid_box_rows"]),
        "test_crop_manifests": result["test_crop_manifests"],
        "report": str(args.report),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
