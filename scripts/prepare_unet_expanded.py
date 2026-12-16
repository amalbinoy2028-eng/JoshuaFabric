"""Add deduplicated FabriD polygon masks to a separate U-Net benchmark."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from evaluate_fabrid_patchcore import fingerprint, reference_fingerprints


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/unet_final"
OUT = ROOT / "manifests/unet_expanded"
MASK_ROOT = ROOT / "datasets/derived/FabriD-V5-segmentation-masks"
SPLITS = {"test": "test", "valid": "val", "train": "train"}  # reserve evaluation groups first
CLASS_NAMES = ["needle mark", "hole", "missing yarn", "stain"]
NEAR_DISTANCE = 4
TILE, STRIDE = 256, 192


def tiles(width, height):
    side = min(TILE, width, height)
    if side < TILE:
        return [(0, 0, width, height)]
    xs = sorted(set(range(0, max(1, width - side + 1), STRIDE)) | {width - side})
    ys = sorted(set(range(0, max(1, height - side + 1), STRIDE)) | {height - side})
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def add_masks(image_path, split, lines):
    with Image.open(image_path) as source:
        width, height = source.size
    masks = {}
    classes = set()
    polygon_rows = 0
    for row_number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 7 or len(parts) % 2 != 1:
            return None, sorted(classes), polygon_rows, f"non-polygon annotation row {row_number}"
        class_id = int(parts[0])
        if not 0 <= class_id < len(CLASS_NAMES):
            return None, sorted(classes), polygon_rows, f"class id {class_id} outside official mapping"
        coords = np.asarray([float(value) for value in parts[1:]], dtype=np.float64)
        if not np.isfinite(coords).all() or (coords < 0).any() or (coords > 1).any():
            return None, sorted(classes), polygon_rows, f"invalid normalized polygon at row {row_number}"
        points = [(round(x * (width - 1)), round(y * (height - 1)))
                  for x, y in zip(coords[::2], coords[1::2], strict=True)]
        if len(points) < 3:
            return None, sorted(classes), polygon_rows, f"polygon with fewer than 3 points at row {row_number}"
        mask = masks.setdefault(class_id, Image.new("L", (width, height), 0))
        ImageDraw.Draw(mask).polygon(points, fill=255)
        classes.add(class_id)
        polygon_rows += 1
    saved = []
    target = MASK_ROOT / split
    target.mkdir(parents=True, exist_ok=True)
    for class_id, mask in sorted(masks.items()):
        if mask.getbbox() is None:
            return None, sorted(classes), polygon_rows, f"empty rasterized polygon for {CLASS_NAMES[class_id]}"
        path = target / f"{image_path.stem}.class_{class_id}.png"
        mask.save(path)
        saved.append(str(path))
    return saved, sorted(classes), polygon_rows, None


def load_base():
    result = {}
    for split in ("train", "val", "test"):
        with (BASE / f"{split}_manifest.csv").open(encoding="utf-8", newline="") as stream:
            result[split] = list(csv.DictReader(stream))
    return result


def main():
    source = next(ROOT.joinpath("datasets/FabriD-V5").rglob("*annotation dataset*"))
    known_rows, known_hashes = reference_fingerprints(ROOT / "results/patchcore-refinement/fabrid-v5")
    exact_known = {row["hash"] for row in known_rows}
    base_hashes = np.asarray(known_hashes, dtype=np.uint64)
    accepted, excluded, annotations, signatures = {"train": [], "val": [], "test": []}, [], [], []
    seen_groups = set()
    seen_exact = set()
    reference_source = known_rows

    for source_split, target_split in SPLITS.items():
        image_root = source / source_split / "images"
        label_root = source / source_split / "labels"
        files = sorted(path for path in image_root.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for image_path in files:
            label_path = label_root / f"{image_path.stem}.txt"
            lines = ([line.strip() for line in label_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                     if label_path.is_file() else [])
            group = image_path.stem.split(".rf.", 1)[0]
            reason = None
            near_path, near_distance = "", None
            if not label_path.is_file():
                reason = "missing label file"
            elif group in seen_groups:
                reason = "same source-name group appears in higher-priority official split"
            else:
                try:
                    digest, dhash, (width, height) = fingerprint(image_path, exact=True)
                except Exception as error:
                    digest = dhash = width = height = None
                    reason = f"unreadable source image: {type(error).__name__}"
                if reason is None and digest in exact_known:
                    reason = "exact pixel match to frozen benchmark"
                if reason is None:
                    distance = np.bitwise_count(base_hashes ^ np.uint64(dhash))
                    if distance.size:
                        nearest = int(distance.argmin())
                        near_distance = int(distance[nearest])
                        near_path = known_rows[nearest]["path"]
                        if near_distance <= NEAR_DISTANCE:
                            reason = "possible near-duplicate of frozen benchmark"
                    if reason is None:
                        for old_hash, old_digest, old_split in signatures:
                            delta = (int(dhash) ^ old_hash).bit_count()
                            if digest == old_digest:
                                reason, near_distance = "exact duplicate within FabriD official splits", 0
                                break
                            if delta <= NEAR_DISTANCE:
                                reason, near_distance = f"possible FabriD cross-split near-duplicate ({old_split})", delta
                                break
            seen_groups.add(group)
            masks = classes = polygon_rows = None
            if reason is None:
                masks, classes, polygon_rows, reason = add_masks(image_path, target_split, lines)
            if reason:
                excluded.append({"filename": image_path.name, "official_split": source_split,
                                 "target_split": target_split, "reason": reason,
                                 "nearest_reference": near_path, "dhash_distance": near_distance})
                continue
            signatures.append((int(dhash), digest, source_split))
            source_masks = {class_id: path for class_id, path in zip(classes, masks, strict=True)}
            image_row = {"path": str(image_path), "split": target_split, "official_split": source_split,
                         "width": width, "height": height, "label": int(bool(classes)),
                         "classes": classes, "polygon_rows": polygon_rows, "mask_paths": masks,
                         "class_mask_paths": source_masks, "dhash": f"{dhash:016x}", "hash": digest}
            annotations.append(image_row)
            for box in tiles(width, height):
                positive = False
                for mask_path in masks:
                    with Image.open(mask_path) as mask:
                        if mask.crop(box).getbbox() is not None:
                            positive = True
                            break
                accepted[target_split].append({"path": str(image_path), "crop": json.dumps(box),
                    "masks": json.dumps(masks), "label": int(positive), "dataset": "FABRID_V5"})

    # Keep the training sampler's normal:positive ratio bounded at 3:1.
    positives = [row for row in accepted["train"] if row["label"] == 1]
    normals = [row for row in accepted["train"] if row["label"] == 0]
    accepted["train"] = positives + random.Random(42).sample(normals, min(len(normals), len(positives) * 3))
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_base()
    for split in ("train", "val", "test"):
        combined = base[split] + accepted[split]
        destination = OUT / f"{split}_manifest.csv"
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "crop", "masks", "label", "dataset"])
            writer.writeheader()
            writer.writerows({**row, "crop": row.get("crop", json.dumps([0, 0, 256, 256]))}
                             for row in combined)
    manifest_hashes = {}
    for split in ("train", "val", "test"):
        h = hashlib.sha256()
        with (BASE / f"{split}_manifest.csv").open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        manifest_hashes[split] = h.hexdigest()
    tile_distribution = {split: len(rows) for split, rows in accepted.items()}
    (OUT / "fabrid_annotations.json").write_text(json.dumps({
        "source": "https://data.mendeley.com/datasets/vncdwps24r/5",
        "license": "CC BY 4.0",
        "official_source_splits": {"train": 2216, "valid": 475, "test": 475},
        "class_ids": {str(i): name for i, name in enumerate(CLASS_NAMES)},
        "near_duplicate_rule": f"64-bit grayscale dHash distance <= {NEAR_DISTANCE}; exclude possible matches rather than alter official labels",
        "base_manifest_sha256": manifest_hashes,
        "accepted_images_by_split": dict(Counter(row["official_split"] for row in annotations)),
        "accepted_positive_images_by_split": dict(Counter(row["official_split"] for row in annotations if row["label"])),
        "accepted_polygon_rows_by_split": dict(Counter({split: sum(row["polygon_rows"] for row in annotations if row["official_split"] == split) for split in SPLITS})),
        "accepted_tiles_by_split": tile_distribution,
        "training_rows_including_base": {split: len(base[split]) + len(accepted[split]) for split in base},
        "exclusions": excluded,
        "accepted_image_annotations": annotations,
        "scope": "Binary U-Net masks are polygon unions. Detection-box-only records are excluded; no box is converted to a pixel mask.",
    }, indent=2), encoding="utf-8")
    print(json.dumps({
        "accepted_images": dict(Counter(row["official_split"] for row in annotations)),
        "positive_images": dict(Counter(row["official_split"] for row in annotations if row["label"])),
        "polygon_rows": {split: sum(row["polygon_rows"] for row in annotations if row["official_split"] == split) for split in SPLITS},
        "tiles": {split: len(rows) for split, rows in accepted.items()},
        "combined_tiles": {split: len(base[split]) + len(accepted[split]) for split in base},
        "exclusions": dict(Counter(row["reason"] for row in excluded)),
    }, indent=2))


if __name__ == "__main__":
    main()
