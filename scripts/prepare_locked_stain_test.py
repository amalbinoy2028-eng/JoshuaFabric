"""Verify and stage the public Fabric Stain dataset as a test-only source."""

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


ARCHIVE = Path("downloads/FabricStainDataset_CC0_v1.zip")
EXPECTED_BYTES = 435_572_982
EXPECTED_MD5 = "44612dcaf078b24679b6208981da9053"
DATASET = Path("datasets/external_test/FabricStainDataset_CC0_v1")
MANIFEST = Path("manifests/external_test/fabric_stain_test_manifest.csv")
REPORT = Path("runs/phase5_stain/external_test_fabric_stain_audit.json")
PROJECT_HASH_FILES = [Path("audit/clean_dataset_manifest.csv"),
                      Path("audit/combined_image_audit.csv")]


def file_hash(path: Path, algorithm="sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_hashes() -> set[str]:
    values = set()
    for path in PROJECT_HASH_FILES:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                value = row.get("hash", "").strip().lower()
                if value:
                    values.add(value)
    return values


def parse_boxes(text: str, width: int, height: int, path: str):
    boxes = []
    roundoff_clips = 0
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or int(fields[0]) != 0:
            raise ValueError(f"Unexpected class or YOLO row: {path}:{line_no}")
        cx, cy, bw, bh = map(float, fields[1:])
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Out-of-range YOLO box: {path}:{line_no}")
        normalized = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        if normalized[0] < -1e-5 or normalized[1] < -1e-5 or normalized[2] > 1 + 1e-5 or normalized[3] > 1 + 1e-5:
            raise ValueError(f"Pixel box exceeds image bounds: {path}:{line_no}")
        if any(value < 0 or value > 1 for value in normalized):
            roundoff_clips += 1
        box = [max(0.0, min(1.0, normalized[0])) * width,
               max(0.0, min(1.0, normalized[1])) * height,
               max(0.0, min(1.0, normalized[2])) * width,
               max(0.0, min(1.0, normalized[3])) * height]
        boxes.append([round(value, 3) for value in box])
    return boxes, roundoff_clips


def main() -> None:
    if ARCHIVE.stat().st_size != EXPECTED_BYTES:
        raise ValueError(f"Unexpected archive size: {ARCHIVE.stat().st_size}")
    md5 = file_hash(ARCHIVE, "md5")
    if md5 != EXPECTED_MD5:
        raise ValueError(f"Kaggle archive MD5 mismatch: {md5}")

    DATASET.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"ZIP CRC failure: {bad}")
        for member in archive.infolist():
            if member.is_dir():
                continue
            member_path = Path(member.filename)
            if member_path.parts[0] not in {"images", "annotations"}:
                raise ValueError(f"Unexpected archive member: {member.filename}")
            destination = (DATASET / member_path).resolve()
            if not destination.is_relative_to(DATASET.resolve()):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with archive.open(member) as source, destination.open("wb") as target:
                    target.write(source.read())

    image_paths = sorted((DATASET / "images").rglob("*.jpg"))
    if len(image_paths) != 466:
        raise ValueError(f"Expected 466 images, got {len(image_paths)}")
    expected_by_class = {"stain": 398, "defect_free": 68}
    class_counts = Counter(path.parent.name for path in image_paths)
    if dict(class_counts) != expected_by_class:
        raise ValueError(f"Unexpected class counts: {dict(class_counts)}")

    existing_hashes = project_hashes()
    seen_hashes = Counter()
    overlap = []
    box_counts = Counter()
    sizes = Counter()
    roundoff_clips = 0
    manifest_rows = []
    for image_path in image_paths:
        label = image_path.parent.name
        txt_path = DATASET / "annotations" / label / f"{image_path.stem}.txt"
        if not txt_path.is_file():
            raise FileNotFoundError(txt_path)
        with Image.open(image_path) as opened:
            width, height = opened.size
            opened.load()
        sizes[f"{width}x{height}"] += 1
        sha = file_hash(image_path)
        seen_hashes[sha] += 1
        if sha in existing_hashes:
            overlap.append(str(image_path))
        text = txt_path.read_text(encoding="utf-8-sig")
        boxes, clipped = parse_boxes(text, width, height, str(txt_path))
        roundoff_clips += clipped
        if label == "defect_free" and boxes:
            raise ValueError(f"Clean image unexpectedly has stain boxes: {image_path}")
        if label == "stain" and not boxes:
            raise ValueError(f"Stain image lacks a localization box: {image_path}")
        box_counts[label] += len(boxes)
        manifest_rows.append({
            "source": "Kaggle Fabric Stain Dataset v1; CC0 1.0",
            "split": "locked_external_test_only",
            "image_path": str(image_path.resolve()),
            "annotation_path": str(txt_path.resolve()),
            "truth": label,
            "size": f"{width}x{height}",
            "sha256": sha,
            "boxes_xyxy_px": json.dumps(boxes, separators=(",", ":")),
            "box_count": len(boxes),
        })

    duplicate_groups = [count for count in seen_hashes.values() if count > 1]
    if overlap:
        raise ValueError(f"Exact overlap with existing project images: {len(overlap)}")
    if duplicate_groups:
        raise ValueError(f"Exact duplicate images inside external set: {duplicate_groups}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "dataset": "Fabric Stain Dataset",
        "source_url": "https://www.kaggle.com/datasets/priemshpathirana/fabric-stain-dataset",
        "license": "CC0 1.0",
        "archive": str(ARCHIVE.resolve()),
        "archive_bytes": ARCHIVE.stat().st_size,
        "archive_md5": md5,
        "archive_sha256": file_hash(ARCHIVE),
        "zip_crc": "passed",
        "source_has_official_train_val_test_split": False,
        "policy": "All 466 images are locked as external test only; never train or tune thresholds on this source.",
        "images_by_class": dict(class_counts),
        "boxes_by_class": dict(box_counts),
        "roundoff_clipped_boxes": roundoff_clips,
        "image_sizes": dict(sizes),
        "unique_image_sha256": len(seen_hashes),
        "exact_duplicates_within_source": 0,
        "exact_overlap_with_existing_project": 0,
        "annotation_format": "single class 0, normalized YOLO xywh rows; converted to original-image xyxy pixels",
        "manifest": str(MANIFEST.resolve()),
        "manifest_sha256": file_hash(MANIFEST),
        "localization_precision_ap_policy": "Archive contains one-class YOLO boxes for stains and empty labels for clean images; validate every box and manually inspect overlays before reporting localization metrics. The source page describes a classification benchmark, so image-level metrics remain primary.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
