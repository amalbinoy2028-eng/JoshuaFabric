"""Prepare a Nano fine-tune with verified FabricSpot boxes and mined negatives.

Uses only the official FabricSpotDefect original training and validation
splits. The source test split is intentionally not opened by this script.
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps


BASE = Path("runs/phase4/manifest.json")
PHASE4_CACHE = Path("datasets/derived/phase4/nano")
SPOT_TRAIN = Path("manifests/fabricspotdefect/train_manifest.csv")
SPOT_VAL = Path("manifests/fabricspotdefect/val_manifest.csv")
HARD_NEG = Path("results/phase4_hard_negatives/nano/hard_negative_manifest.json")
OUTPUT = Path("runs/phase5_spot_hardneg")
CACHE = Path("datasets/derived/phase5_spot_hardneg/nano")
CALIBRATION_CLEAN = {"WFDD/grid_cloth", "WFDD/yellow_cloth", "WFDD/grey_cloth"}
SEED = 431


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resize_square(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8)


def save_array(key: str, array: np.ndarray) -> str:
    path = CACHE / f"{key}.npy"
    np.save(path, array, allow_pickle=False)
    return str(path.resolve())


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def project_hashes():
    hashes = set()
    for path in (Path("audit/clean_dataset_manifest.csv"), Path("audit/combined_image_audit.csv")):
        if not path.is_file():
            continue
        for row in read_csv(path):
            if row.get("hash"):
                hashes.add(row["hash"].lower())
    return hashes


def source_detail_crop(row: dict, index: int):
    """Make one deterministic square high-detail crop around the smallest box."""
    with Image.open(row["path"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    boxes = row["boxes"]
    if not boxes:
        raise ValueError(f"FabricSpot train row has no boxes: {row['path']}")
    target = min(boxes, key=lambda box: (box[2] - box[0]) * width * (box[3] - box[1]) * height)
    tw = (target[2] - target[0]) * width
    th = (target[3] - target[1]) * height
    side = min(width, height, max(192, int(math.ceil(4 * max(tw, th)))))
    cx = (target[0] + target[2]) * width / 2
    cy = (target[1] + target[3]) * height / 2
    left = max(0, min(width - side, int(round(cx - side / 2))))
    top = max(0, min(height - side, int(round(cy - side / 2))))
    crop_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        x1 = max(x1 * width, left)
        y1 = max(y1 * height, top)
        x2 = min(x2 * width, left + side)
        y2 = min(y2 * height, top + side)
        if x2 <= x1 or y2 <= y1:
            continue
        crop_boxes.append([(x1 - left) / side, (y1 - top) / side,
                           (x2 - left) / side, (y2 - top) / side])
    if not crop_boxes:
        raise ValueError(f"No source boxes survived detail crop: {row['path']}")
    crop = image.crop((left, top, left + side, top + side))
    return {"key": f"spot_crop_{index}", "path": row["path"], "sha": row["sha256"],
            "size": [side, side], "boxes": crop_boxes, "source": "FabricSpotDefect_crop",
            "group": row["source_group"], "crop_xyxy_px": [left, top, left + side, top + side],
            "cache_path": save_array(f"spot_crop_{index}", resize_square(crop))}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    base = json.loads(BASE.read_text(encoding="utf-8"))
    hard = json.loads(HARD_NEG.read_text(encoding="utf-8"))
    spot_train_raw = read_csv(SPOT_TRAIN)
    spot_val_raw = read_csv(SPOT_VAL)
    existing_hashes = project_hashes()
    source_hashes = {row["sha256"].lower() for row in spot_train_raw + spot_val_raw}
    exact_overlap = sorted(source_hashes & existing_hashes)
    if exact_overlap:
        raise ValueError(f"FabricSpot train/validation overlaps {len(exact_overlap)} existing project images")

    train = []
    for row in base["train"]:
        copied = dict(row)
        copied["cache_path"] = str((PHASE4_CACHE / f"{row['key']}.npy").resolve())
        train.append(copied)

    source_train = []
    source_crops = []
    for index, raw in enumerate(spot_train_raw):
        row = {**raw, "size": [int(raw["width"]), int(raw["height"])],
               "boxes": json.loads(raw["boxes"]), "source": "FabricSpotDefect",
               "group": raw["source_group"], "sha": raw["sha256"],
               "key": f"spot_train_{index}"}
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if list(image.size) != row["size"]:
            raise ValueError(f"COCO/image geometry changed after audit: {row['path']}")
        row["cache_path"] = save_array(row["key"], resize_square(image))
        source_train.append(row)
        source_crops.append(source_detail_crop(row, index))
    train.extend(source_train)
    train.extend(source_crops)

    hard_negatives = []
    for index, row in enumerate(hard["candidates"]):
        path = Path(row["crop_image"])
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        key = f"hardneg_{index}"
        hard_negatives.append({"key": key, "path": str(path.resolve()), "sha": digest(path),
                               "size": list(image.size), "boxes": [], "source": "WFDD_hard_negative",
                               "group": f"hardneg/{row['source_sha']}",
                               "confidence": row["confidence"],
                               "cache_path": save_array(key, resize_square(image))})
    train.extend(hard_negatives)

    spot_val = []
    for raw in spot_val_raw:
        row = {**raw, "size": [int(raw["width"]), int(raw["height"])],
               "boxes": json.loads(raw["boxes"]), "source": "FabricSpotDefect",
               "group": raw["source_group"], "sha": raw["sha256"],
               "key": f"spot_val_{len(spot_val)}"}
        if not row["boxes"]:
            raise ValueError(f"Invalid label-free source validation image: {row['path']}")
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if list(image.size) != row["size"]:
            raise ValueError(f"COCO/image geometry changed after audit: {row['path']}")
        row["cache_path"] = save_array(row["key"], resize_square(image))
        spot_val.append(row)

    challenge = [row for row in base["clean"] if row["source"] not in CALIBRATION_CLEAN]
    if len(challenge) != 87:
        raise ValueError(f"Expected 87 held-out clean challenge images, got {len(challenge)}")
    if len(hard_negatives) != int(hard["candidate_count"]):
        raise ValueError("Hard-negative crop count changed")

    manifest = {
        "protocol": "Phase 5 short Nano fine-tune: frozen Phase 4 base + original FabricSpot positives and clean mined crops",
        "seed": SEED,
        "base_manifest_sha256": digest(BASE),
        "base_checkpoint_sha256": digest(Path("runs/phase4/nano/best.pt")),
        "spot_train_manifest_sha256": digest(SPOT_TRAIN),
        "spot_val_manifest_sha256": digest(SPOT_VAL),
        "hard_negative_manifest_sha256": digest(HARD_NEG),
        "existing_project_exact_raw_sha_overlap": 0,
        "test_manifest_read": False,
        "train": train,
        "val": base["val"],
        "spot_val": spot_val,
        "clean_challenge": challenge,
        "counts": {"base_train": len(base["train"]), "spot_train_full": len(source_train),
                   "spot_train_detail_crops": len(source_crops), "hard_negative_crops": len(hard_negatives),
                   "total_train": len(train), "base_validation_images": len(base["val"]),
                   "spot_validation_images": len(spot_val), "reserved_clean_challenge_images": len(challenge)}
    }
    output_path = OUTPUT / "manifest.json"
    output_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"manifest": str(output_path), "counts": manifest["counts"],
                      "test_manifest_read": False,
                      "base_manifest_sha256": manifest["base_manifest_sha256"],
                      "base_checkpoint_sha256": manifest["base_checkpoint_sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
