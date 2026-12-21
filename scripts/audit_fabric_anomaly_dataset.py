"""Audit and group-split the downloaded Fabric Anomaly Recognition Dataset v1."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps


SOURCE_CLASSES = {"Hole": 0, "Broken End": 1}
C2_LABELS = {0: 0, 1: 2}  # hole/tear, thread damage; C2 stain is 1 and review is 3.
CLASS_NAMES = {0: "Hole", 1: "BrokenEnd", 2: "Oil"}


def fingerprint(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    exact = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii") + image.tobytes()).hexdigest()
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
    return image.size, exact, dhash


class UnionFind:
    def __init__(self, items):
        self.parent = list(range(items))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def crop_for_box(box, size, padding=1.8, minimum=64):
    width, height = size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    side = max(minimum, int(np.ceil(max(bw, bh) * padding)))
    side = min(side, width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = max(0, min(width - side, int(round(cx - side / 2))))
    top = max(0, min(height - side, int(round(cy - side / 2))))
    return [left, top, left + side, top + side]


def parse_source(image_root):
    label_root = image_root / "labels" / "labels"
    images = []
    label_files = {path.stem: path for path in label_root.glob("*.txt") if path.name != "classes.txt"}
    image_paths = sorted(path for folder in ("Hole", "Broken End", "oil")
                         for path in (image_root / folder).glob("*.jpg"))
    for path in image_paths:
        size, exact, dhash = fingerprint(path)
        folder = path.parent.name
        label_path = label_files.get(path.stem)
        boxes, mismatches, invalid = [], [], []
        if label_path is not None:
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    invalid.append({"line": line_number, "value": line, "reason": "not five-column YOLO"})
                    continue
                try:
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                except ValueError:
                    invalid.append({"line": line_number, "value": line, "reason": "non-numeric annotation"})
                    continue
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    invalid.append({"line": line_number, "value": line, "reason": "invalid normalized values"})
                    continue
                normalized = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                if normalized[0] < -1e-5 or normalized[1] < -1e-5 or normalized[2] > 1.00001 or normalized[3] > 1.00001:
                    invalid.append({"line": line_number, "value": line, "reason": "box extends beyond image"})
                    continue
                expected_id = SOURCE_CLASSES.get(folder)
                if class_id not in SOURCE_CLASSES.values() or class_id != expected_id:
                    mismatches.append({"line": line_number, "class_id": class_id,
                                       "class_name": CLASS_NAMES.get(class_id, "unknown"),
                                       "directory": folder, "box": normalized})
                    continue
                boxes.append({"class_id": class_id, "box": normalized})
        else:
            label_path = None
        images.append({"path": str(path.resolve()), "stem": path.stem, "folder_class": folder,
                       "size": list(size), "exact": exact, "dhash": dhash,
                       "label_path": str(label_path.resolve()) if label_path else None,
                       "boxes": boxes, "mismatches": mismatches, "invalid": invalid})
    return images, label_files


def group_duplicates(images, near_threshold=4):
    union = UnionFind(len(images))
    exact_first = {}
    hashes = np.asarray([row["dhash"] for row in images], dtype=np.uint64)
    duplicate_edges = []
    near_candidates = Counter()
    for i, row in enumerate(images):
        prior = exact_first.get(row["exact"])
        if prior is not None:
            union.union(i, prior)
            duplicate_edges.append({"left": i, "right": prior, "kind": "exact_rgb", "distance": 0})
        else:
            exact_first[row["exact"]] = i
        distances = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        close = distances[distances <= near_threshold]
        near_candidates.update(int(distance) for distance in close.tolist())
    components = defaultdict(list)
    for index in range(len(images)):
        components[union.find(index)].append(index)
    group_ids = {}
    for members in components.values():
        group_key = hashlib.sha256("|".join(sorted(images[i]["exact"] for i in members)).encode("ascii")).hexdigest()[:16]
        for index in members:
            group_ids[index] = group_key
    return group_ids, components, duplicate_edges, near_candidates


def assign_splits(images, group_ids, seed=431):
    groups = defaultdict(list)
    for i, row in enumerate(images):
        if row["boxes"]:
            groups[group_ids[i]].append(i)
    # Bucket by annotated class presence so each split contains both categories.
    buckets = defaultdict(list)
    for key, members in groups.items():
        presence = tuple(sorted({box["class_id"] for i in members for box in images[i]["boxes"]}))
        buckets[presence].append((key, members))
    rng = random.Random(seed)
    assignment = {}
    for _, bucket in sorted(buckets.items()):
        rng.shuffle(bucket)
        total = sum(len(members) for _, members in bucket)
        targets = {"train": total * 0.70, "val": total * 0.15}
        counts = Counter()
        for key, members in bucket:
            choices = ["train", "val", "test"]
            split = max(choices, key=lambda name: (targets.get(name, total * .15) - counts[name], name == "train"))
            assignment[key] = split
            counts[split] += len(members)
    return assignment


def existing_project_paths():
    paths = set()
    generated_manifest_root = Path("manifests/fabric_anomaly_v1").resolve()
    for manifest in Path("manifests").rglob("*.csv"):
        if manifest.resolve().is_relative_to(generated_manifest_root):
            continue
        try:
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if "path" not in (reader.fieldnames or []):
                    continue
                paths.update(row["path"] for row in reader if row.get("path"))
        except (OSError, UnicodeError, csv.Error):
            continue
    for manifest in (Path("runs/phase4/manifest.json"), Path("runs/box_pilot_01/manifest.json")):
        if not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for rows in data.values():
                if isinstance(rows, list):
                    paths.update(row["path"] for row in rows if isinstance(row, dict) and row.get("path"))
        except (OSError, json.JSONDecodeError):
            continue
    return {str(Path(path).resolve()) for path in paths if Path(path).is_file()}


def exact_cross_source_matches(images):
    prior_paths = existing_project_paths()
    prior_hashes = defaultdict(list)
    prior_decode_errors = []
    for index, path in enumerate(sorted(prior_paths), 1):
        try:
            digest = hashlib.sha256()
            with Path(path).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            exact = digest.hexdigest()
            prior_hashes[exact].append(path)
        except Exception as error:
            prior_decode_errors.append({"path": path, "error": str(error)})
        if index % 2000 == 0:
            print(f"fingerprinted {index}/{len(prior_paths)} existing project images", flush=True)
    matches = {}
    for row in images:
        digest = hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
        prior = prior_hashes.get(digest)
        if prior:
            matches[row["path"]] = prior[0]
    return matches, {"hash_type": "SHA-256 of original file bytes (exact file copies only)",
                     "existing_unique_paths": len(prior_paths),
                     "existing_decode_errors": prior_decode_errors,
                     "exact_cross_source_matches": matches}


def save_outputs(images, group_ids, split_by_group, args, cross_matches):
    manifest_dir = args.manifest_dir
    manifest_dir.mkdir(parents=True, exist_ok=True)
    box_rows = {split: [] for split in ("train", "val", "test")}
    crop_rows = {split: [] for split in ("train", "val", "test")}
    for i, row in enumerate(images):
        if row["path"] in cross_matches:
            continue
        split = split_by_group.get(group_ids[i])
        if split is None:
            continue
        for box in row["boxes"]:
            box_rows[split].append({"path": row["path"], "sha256_rgb": row["exact"],
                                    "group": group_ids[i], "dataset": "Fabric_Anomaly_Recognition_V1",
                                    "size": row["size"], "class_id": box["class_id"],
                                    "box_xyxy_norm": box["box"]})
            width, height = row["size"]
            crop_px = [box["box"][0] * width, box["box"][1] * height,
                       box["box"][2] * width, box["box"][3] * height]
            crop = crop_for_box(crop_px, (width, height))
            crop_rows[split].append({"path": row["path"], "crop": json.dumps(crop), "masks": "[]",
                                     "label": C2_LABELS[box["class_id"]],
                                     "dataset": f"Fabric_Anomaly_Recognition_V1/{CLASS_NAMES[box['class_id']]}",
                                     "group": group_ids[i], "source_class_id": box["class_id"]})
    for split in ("train", "val", "test"):
        with (manifest_dir / f"boxes_{split}.json").open("w", encoding="utf-8") as stream:
            json.dump(box_rows[split], stream, indent=2)
        with (manifest_dir / f"{split}_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "crop", "masks", "label", "dataset", "group", "source_class_id"])
            writer.writeheader()
            writer.writerows(crop_rows[split])
    return box_rows, crop_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path,
                        default=Path("datasets/Fabric_Anomaly_Recognition_Dataset_v1/Fabric Anomaly Recognition Dataset/Fabric Fault Detection"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/fabric_anomaly_v1"))
    parser.add_argument("--output", type=Path, default=Path("audit/fabric_anomaly_v1.json"))
    parser.add_argument("--near-candidate-threshold", type=int, default=4,
                        help="Report dHash collisions only; they are not used as split groups for patterned fabric images")
    args = parser.parse_args()

    images, label_files = parse_source(args.image_root)
    missing_image_labels = [row["path"] for row in images if row["label_path"] is None]
    group_ids, components, duplicate_edges, near_candidates = group_duplicates(images, args.near_candidate_threshold)
    cross_matches, cross_check = exact_cross_source_matches(images)
    split_by_group = assign_splits(images, group_ids)
    box_rows, crop_rows = save_outputs(images, group_ids, split_by_group, args, cross_matches)

    folder_counts = Counter(row["folder_class"] for row in images)
    annotated_by_folder = Counter(row["folder_class"] for row in images if row["boxes"])
    box_counts = Counter(box["class_id"] for row in images for box in row["boxes"])
    split_summary = {}
    for split in ("train", "val", "test"):
        image_ids = {row["path"] for row in box_rows[split]}
        group_keys = {row["group"] for row in box_rows[split]}
        split_summary[split] = {"annotated_images": len(image_ids), "groups": len(group_keys),
                                "boxes": len(box_rows[split]), "crops": len(crop_rows[split]),
                                "boxes_by_source_class": dict(Counter(CLASS_NAMES[row["class_id"]]
                                                                       for row in box_rows[split]))}
    report = {
        "dataset": "Fabric Anomaly Recognition Dataset",
        "version": 1,
        "origin": "https://data.mendeley.com/datasets/h2ytgy2pmb/1",
        "license": "CC BY 4.0",
        "archive_sha256": "23bbf62946064bd7b062de7005a3dfc9cc5e15caf3d589b060f17d4113757477",
        "fingerprint": "EXIF-corrected RGB SHA256 and 64-bit grayscale dHash",
        "raw_images": len(images), "raw_image_counts_by_directory": dict(folder_counts),
        "images_with_any_label_file": len(images) - len(missing_image_labels),
        "images_with_valid_mapped_boxes": sum(bool(row["boxes"]) for row in images),
        "valid_boxes_by_class_id": {CLASS_NAMES[k]: v for k, v in box_counts.items()},
        "valid_box_total": sum(box_counts.values()),
        "mapped_product_classes": {"Hole": "hole/tear", "BrokenEnd": "thread damage"},
        "excluded_classes_or_rows": {
            "oil_directory": "842 source images have no paired localization labels in this archive export; excluded from detector/crop training.",
            "class_id_2_or_directory_mismatch": [item for row in images for item in row["mismatches"]],
            "images_without_label_file": missing_image_labels,
            "invalid_box_rows": [dict(path=row["path"], invalid=row["invalid"]) for row in images if row["invalid"]],
        },
        "exact_duplicate_groups": len(components),
        "exact_duplicate_edges_within_source": duplicate_edges,
        "cross_source_exact_overlap_audit": cross_check,
        "cross_source_exact_overlap_exclusion": "Any new-source image with byte-identical SHA-256 to any existing project manifest image is excluded from all splits; re-encoded duplicates may evade this exact-file check.",
        "near_hash_candidate_pairs_by_dhash_distance": dict(sorted(near_candidates.items())),
        "near_hash_decision": "dHash <=4 produces excessive same-pattern collisions on these textile photos; it is reported but not used to merge images or assign splits.",
        "group_split_seed": 431,
        "split_policy": "70/15/15 by image groups, class-presence stratified; exact decoded-image duplicates never cross splits. Source has no verified fabric/roll/session IDs, so broader source-group leakage cannot be ruled out.",
        "splits": split_summary,
        "manifests": {"path": str(args.manifest_dir), "test_loaded_by_trainer": False},
        "all_images_decoded": True,
    }
    # Keep large file lists out of the summary while retaining their exact counts.
    report["excluded_classes_or_rows"]["images_without_label_file_count"] = len(missing_image_labels)
    report["excluded_classes_or_rows"]["images_without_label_file"] = missing_image_labels[:20]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"exact_duplicate_edges_within_source"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
