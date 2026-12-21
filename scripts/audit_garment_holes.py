"""Audit the pinned garment-hole detection snapshot without changing source files."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import yaml


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Garment_condition_holes"))
    parser.add_argument("--report", type=Path, default=Path("audit/garment_holes_audit.json"))
    args = parser.parse_args()
    data = yaml.safe_load((args.root / "data.yaml").read_text(encoding="utf-8"))
    class_names = data.get("names", ["hole"])
    if isinstance(class_names, dict):
        class_names = [class_names[key] for key in sorted(class_names, key=lambda value: int(value))]
    report = {"root": str(args.root), "dataset_revision": "3b81cb807188690222ef2a6af9cbfd2271292a32",
              "class_names": class_names, "splits": {}, "exact_duplicate_groups": 0,
              "cross_split_exact_duplicates": 0, "invalid_boxes": 0,
              "invalid_polygons": 0, "invalid_annotations": 0,
              "corrupt_images": [], "missing_label_files": []}
    digest_splits = defaultdict(set)
    digest_count = Counter()
    all_groups = defaultdict(set)
    for split in ("train", "valid", "test"):
        image_dir, label_dir = args.root / split / "images", args.root / split / "labels"
        images = sorted(path for path in image_dir.glob("*") if path.is_file()) if image_dir.is_dir() else []
        metrics = {"images": len(images), "label_files": 0, "images_with_boxes": 0,
                   "empty_label_files": 0, "instances": 0, "valid_boxes": 0,
                   "polygon_instances": 0, "class_counts": Counter(),
                   "dimensions": Counter(), "corrupt_images": 0, "missing_labels": 0,
                   "invalid_boxes": 0, "invalid_polygons": 0}
        for path in images:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    metrics["dimensions"][f"{image.width}x{image.height}"] += 1
            except Exception as exc:
                report["corrupt_images"].append({"path": str(path.relative_to(args.root)), "error": str(exc)})
                metrics["corrupt_images"] += 1
                continue
            digest = hash_file(path)
            digest_splits[digest].add(split)
            digest_count[digest] += 1
            all_groups[path.stem.split(".rf.")[0]].add(split)
            label = label_dir / f"{path.stem}.txt"
            if not label.exists():
                report["missing_label_files"].append(str(path.relative_to(args.root)))
                metrics["missing_labels"] += 1
                continue
            metrics["label_files"] += 1
            annotations = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            if annotations:
                metrics["images_with_boxes"] += 1
            else:
                metrics["empty_label_files"] += 1
            for fields in annotations:
                class_id = None
                try:
                    class_id = int(fields[0])
                    if class_id < 0 or class_id >= len(class_names):
                        raise ValueError(f"class id out of range {class_id}")
                    if len(fields) == 5:
                        cx, cy, width, height = map(float, fields[1:])
                        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                            raise ValueError("normalized box outside [0,1]")
                        metrics["valid_boxes"] += 1
                    elif len(fields) >= 7 and (len(fields) - 1) % 2 == 0:
                        points = list(map(float, fields[1:]))
                        if len(points) < 6 or any(not 0 <= value <= 1 for value in points):
                            raise ValueError("polygon coordinates outside [0,1] or fewer than three points")
                        metrics["polygon_instances"] += 1
                    else:
                        raise ValueError("expected YOLO box or polygon row")
                    metrics["class_counts"][str(class_names[class_id])] += 1
                    metrics["instances"] += 1
                except Exception as exc:
                    report["invalid_annotations"] += 1
                    if len(fields) == 5:
                        report["invalid_boxes"] += 1
                        metrics["invalid_boxes"] += 1
                    elif len(fields) >= 7:
                        report["invalid_polygons"] += 1
                        metrics["invalid_polygons"] += 1
        report["splits"][split] = {
            **{key: value for key, value in metrics.items() if key not in ("class_counts", "dimensions")},
            "class_counts": dict(metrics["class_counts"]), "dimensions": dict(metrics["dimensions"])}
    report["exact_duplicate_groups"] = sum(count > 1 for count in digest_count.values())
    report["cross_split_exact_duplicates"] = sum(len(splits) > 1 for splits in digest_splits.values())
    report["filename_parent_group_count"] = len(all_groups)
    report["cross_split_filename_group_overlap"] = sum(len(splits) > 1 for splits in all_groups.values())
    report["download_manifest"] = json.loads((args.root / "fabricvision_download_manifest.json").read_text(encoding="utf-8"))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"revision": report["dataset_revision"], "splits": report["splits"],
                      "cross_split_exact_duplicates": report["cross_split_exact_duplicates"],
                      "filename_parent_groups": report["filename_parent_group_count"],
                      "cross_split_filename_group_overlap": report["cross_split_filename_group_overlap"],
                      "invalid_boxes": report["invalid_boxes"],
                      "invalid_polygons": report["invalid_polygons"],
                      "corrupt_images": len(report["corrupt_images"]),
                      "missing_labels": len(report["missing_label_files"]),
                      "report": str(args.report)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
