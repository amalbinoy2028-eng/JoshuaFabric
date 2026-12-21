"""Verify FabricSpotDefect's original COCO splits and write grouped manifests.

The augmented COCO/YOLO exports are deliberately excluded. The official
Orginal train/valid/test images and labels are extracted without using the
augmented copies as independent examples.
"""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
from PIL import Image, ImageOps


ARCHIVE = Path("downloads/FabricSpotDefect_v1.zip")
DEST = Path("datasets/FabricSpotDefect_v1")
AUDIT = Path("audit/fabricspotdefect_audit.json")
MANIFEST_ROOT = Path("manifests/fabricspotdefect")
SPLITS = {"train": "train", "val": "valid", "test": "test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_fingerprint(path: Path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    pixels = image.tobytes()
    exact = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii") + pixels).hexdigest()
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
    return [image.width, image.height], exact, dhash


def normalized_group(filename: str) -> str:
    stem = Path(filename).stem
    stem = stem.split(".rf.", 1)[0]
    stem = re.sub(r"(?:[_-](?:aug|augmented|flip|rot|blur|bright)[-_0-9a-z]*)+$", "", stem, flags=re.I)
    return stem.casefold()


def extract_originals(archive: zipfile.ZipFile):
    members = [name for name in archive.namelist()
               if "/FabricSpotDefect/Orginal/" in name and not name.endswith("/")]
    if not members:
        raise RuntimeError("No original Orginal split files found in archive")
    top = PurePosixPath(members[0]).parts[0]
    for name in members:
        parts = PurePosixPath(name).parts
        if not parts or parts[0] != top:
            raise RuntimeError(f"Unexpected archive root: {name}")
        relative = PurePosixPath(*parts[1:])
        if any(part in {"..", "."} for part in relative.parts):
            raise RuntimeError(f"Unsafe archive path: {name}")
        destination = (DEST / Path(*relative.parts)).resolve()
        if not destination.is_relative_to(DEST.resolve()):
            raise RuntimeError(f"Archive member escapes extraction root: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            with archive.open(name) as source, destination.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
    return len(members)


def load_split(split: str, source_split: str):
    directory = DEST / "FabricSpotDefect" / "Orginal" / source_split
    annotation_path = directory / "_annotations.coco.json"
    coco = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    image_by_id = {int(row["id"]): row for row in coco.get("images", [])}
    if len(image_by_id) != len(coco.get("images", [])):
        raise ValueError(f"Duplicate COCO image id in {source_split}")
    annotations = defaultdict(list)
    category_counts = Counter()
    invalid = []
    invalid_image_ids = set()
    for annotation in coco.get("annotations", []):
        image_id = int(annotation.get("image_id", -1))
        if image_id not in image_by_id:
            invalid.append({"annotation_id": annotation.get("id"), "reason": "unknown image_id"})
            continue
        category_counts[str(annotation.get("category_id"))] += 1
        box = annotation.get("bbox")
        image = image_by_id[image_id]
        width, height = int(image["width"]), int(image["height"])
        if not isinstance(box, list) or len(box) != 4:
            invalid.append({"annotation_id": annotation.get("id"), "image_id": image_id,
                            "reason": "bbox must have four values"})
            invalid_image_ids.add(image_id)
            continue
        x, y, bw, bh = map(float, box)
        if not all(math.isfinite(value) for value in (x, y, bw, bh)) or bw <= 0 or bh <= 0:
            invalid.append({"annotation_id": annotation.get("id"), "image_id": image_id,
                            "reason": "nonfinite or nonpositive bbox"})
            invalid_image_ids.add(image_id)
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
        if x2 <= x1 or y2 <= y1 or x1 != x or y1 != y or x2 != x + bw or y2 != y + bh:
            invalid.append({"annotation_id": annotation.get("id"), "image_id": image_id,
                            "reason": "bbox outside image bounds"})
            invalid_image_ids.add(image_id)
            continue
        annotations[image_id].append([x1 / width, y1 / height, x2 / width, y2 / height])

    rows = []
    image_quarantine = []
    decoded_count = 0
    for image_id, image in image_by_id.items():
        image_path = directory / image["file_name"]
        if not image_path.is_file():
            invalid.append({"image_id": image_id, "file_name": image["file_name"], "reason": "image missing"})
            image_quarantine.append({"image_id": image_id, "file_name": image["file_name"],
                                     "reason": "image missing"})
            continue
        size, exact, dhash = image_fingerprint(image_path)
        decoded_count += 1
        expected = [int(image["width"]), int(image["height"])]
        if size != expected:
            invalid.append({"image_id": image_id, "file_name": image["file_name"],
                            "reason": "COCO/image geometry mismatch", "json_size": expected, "image_size": size})
            image_quarantine.append({"image_id": image_id, "file_name": image["file_name"],
                                     "reason": "COCO/image geometry mismatch", "json_size": expected,
                                     "image_size": size})
            continue
        boxes = annotations.get(image_id, [])
        if image_id in invalid_image_ids or not boxes:
            image_quarantine.append({"image_id": image_id, "file_name": image["file_name"],
                                     "reason": "invalid annotation row or no valid boxes"})
            continue
        rows.append({"path": str(image_path.resolve()), "split": split, "source_split": source_split,
                     "file_name": image["file_name"], "source_group": normalized_group(image["file_name"]),
                     "width": size[0], "height": size[1], "sha256": file_sha(image_path),
                     "pixel_sha256": exact, "dhash": dhash, "boxes": boxes,
                     "box_count": len(boxes), "category_ids": [int(a.get("category_id", -1))
                         for a in coco.get("annotations", []) if int(a.get("image_id", -1)) == image_id]})
    return rows, invalid, {"images_json": len(image_by_id), "images_decoded": decoded_count,
                           "images_eligible": len(rows), "quarantined_images": image_quarantine,
                           "annotations_json": len(coco.get("annotations", [])),
                           "annotations_valid": sum(len(row["boxes"]) for row in rows),
                           "category_counts": dict(category_counts),
                           "categories": coco.get("categories", []),
                           "annotation_file_sha256": file_sha(annotation_path)}


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    download_record = json.loads(ARCHIVE.with_suffix(ARCHIVE.suffix + ".download.json").read_text(encoding="utf-8"))
    archive_sha = file_sha(ARCHIVE)
    if ARCHIVE.stat().st_size != int(download_record["bytes"]) or archive_sha != download_record["sha256_local"]:
        raise RuntimeError("Archive does not match its completed download record")
    with zipfile.ZipFile(ARCHIVE) as archive:
        prior_crc = False
        if AUDIT.is_file():
            try:
                prior = json.loads(AUDIT.read_text(encoding="utf-8"))
                prior_crc = prior.get("archive_sha256") == archive_sha and prior.get("zip_crc") == "passed"
            except (OSError, json.JSONDecodeError):
                prior_crc = False
        if not prior_crc:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise RuntimeError(f"ZIP CRC failure at {bad_member}")
        original_archive_files = extract_originals(archive)
        archive_names = archive.namelist()
        augmented_images = sum(1 for name in archive_names
                              if "/FabricSpotDefect/Augmented/" in name and Path(name).suffix.lower() in IMAGE_SUFFIXES)
        original_images_in_zip = sum(1 for name in archive_names
                                    if "/FabricSpotDefect/Orginal/" in name and Path(name).suffix.lower() in IMAGE_SUFFIXES)

    manifests = {}
    split_details = {}
    invalid = []
    for split, source_split in SPLITS.items():
        rows, bad, detail = load_split(split, source_split)
        manifests[split] = rows
        invalid.extend({"split": split, **item} for item in bad)
        split_details[split] = detail

    exact_groups = defaultdict(list)
    raw_groups = defaultdict(list)
    source_groups = defaultdict(list)
    dhashes = []
    all_rows = [row for rows in manifests.values() for row in rows]
    for row in all_rows:
        exact_groups[row["pixel_sha256"]].append(row)
        raw_groups[row["sha256"]].append(row)
        source_groups[row["source_group"]].append(row)
        dhashes.append(row["dhash"])
    cross_split_exact = []
    for key, rows in exact_groups.items():
        if len({row["split"] for row in rows}) > 1:
            cross_split_exact.append({"pixel_sha256": key, "rows": [
                {"split": row["split"], "path": row["path"]} for row in rows]})
    cross_split_groups = []
    for key, rows in source_groups.items():
        if len({row["split"] for row in rows}) > 1:
            cross_split_groups.append({"source_group": key, "rows": [
                {"split": row["split"], "path": row["path"]} for row in rows]})
    near_pairs = []
    for left in range(len(all_rows)):
        for right in range(left + 1, len(all_rows)):
            distance = (dhashes[left] ^ dhashes[right]).bit_count()
            if distance <= 4 and all_rows[left]["pixel_sha256"] != all_rows[right]["pixel_sha256"]:
                near_pairs.append({"left_split": all_rows[left]["split"], "left": all_rows[left]["file_name"],
                                   "right_split": all_rows[right]["split"], "right": all_rows[right]["file_name"],
                                   "dhash_distance": distance})

    held_groups = {row["source_group"] for split in ("val", "test") for row in manifests[split]}
    held_pixels = {row["pixel_sha256"] for split in ("val", "test") for row in manifests[split]}
    quarantined_train = [row for row in manifests["train"]
                         if row["source_group"] in held_groups or row["pixel_sha256"] in held_pixels]
    train = [row for row in manifests["train"] if row not in quarantined_train]
    audit = {
        "dataset": "FabricSpotDefect Mendeley v1",
        "source": "https://data.mendeley.com/datasets/6574nhzm8x/1",
        "license_record": "CC BY 4.0 per local source audit; verify attribution in downstream distribution",
        "archive_bytes": ARCHIVE.stat().st_size,
        "archive_sha256": archive_sha,
        "zip_crc": "passed",
        "crc_reused_for_matching_archive_sha": prior_crc,
        "original_archive_files_extracted": original_archive_files,
        "original_images_in_zip": original_images_in_zip,
        "augmented_images_in_zip_excluded": augmented_images,
        "split_details": split_details,
        "cross_split_exact_pixel_duplicates": cross_split_exact,
        "cross_split_source_groups": cross_split_groups,
        "near_duplicate_candidates_dhash_le4": near_pairs,
        "quarantined_train_images_due_to_val_or_test_group_or_exact_overlap": [
            {"path": row["path"], "group": row["source_group"]} for row in quarantined_train],
        "invalid_records": invalid,
        "limits": ["Only original images are included; augmented exports are excluded.",
                   "COCO segmentation fields are not used as masks; this experiment uses boxes.",
                   "FabricSpotDefect has no clean negatives.",
                   "The official test manifest is reserved for one final source-specific check after checkpoint selection.",
                   "Near-duplicate dHash candidates are reported for review and are not automatically removed."]
    }
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    for split, rows in manifests.items():
        selected = train if split == "train" else rows
        with (MANIFEST_ROOT / f"{split}_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["path", "split", "source_split", "file_name", "source_group", "width", "height",
                      "sha256", "pixel_sha256", "box_count", "boxes", "category_ids"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in selected:
                writer.writerow({"path": row["path"], "split": row["split"],
                                 "source_split": row["source_split"], "file_name": row["file_name"],
                                 "source_group": row["source_group"], "width": row["width"],
                                 "height": row["height"], "sha256": row["sha256"],
                                 "pixel_sha256": row["pixel_sha256"], "box_count": row["box_count"],
                                 "boxes": json.dumps(row["boxes"]),
                                 "category_ids": json.dumps(row["category_ids"])})
        split_details[split]["manifest_rows"] = len(selected)
        split_details[split]["quarantined_rows"] = len(manifests[split]) - len(selected)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"archive_sha256": archive_sha, "zip_crc": "passed",
                      "splits": split_details, "quarantined_train": len(quarantined_train),
                      "cross_split_exact": len(cross_split_exact), "cross_split_groups": len(cross_split_groups),
                      "near_duplicate_candidates": len(near_pairs), "invalid_records": len(invalid),
                      "audit": str(AUDIT), "manifest_root": str(MANIFEST_ROOT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
