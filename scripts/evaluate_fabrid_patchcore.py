"""Audit and evaluate a frozen PatchCore on the official FabriD V5 test split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch

from patchcore import load_model, metrics, score_rows, sha256
from restore_datasets import AUDIT, DATASETS, ROOT


def fingerprint(path, exact=False):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        rgb = image.convert("RGB") if exact else None
        digest = None
        if rgb is not None:
            hasher = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
            hasher.update(rgb.tobytes())
            digest = hasher.hexdigest()
        small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
        difference_hash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        return digest, difference_hash, image.size


def reference_fingerprints(output):
    source = AUDIT / "local/final_dataset_manifest.csv"
    with source.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    cache = output / "benchmark-dhash.npz"
    source_sha = sha256(source)
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["manifest_sha256"]) == source_sha:
                return rows, saved["hashes"]
    with ThreadPoolExecutor(max_workers=4) as threads:
        hashes = np.fromiter((item[1] for item in threads.map(fingerprint, (row["path"] for row in rows))),
                             dtype=np.uint64, count=len(rows))
    np.savez(cache, hashes=hashes, manifest_sha256=source_sha)
    return rows, hashes


def audit(output):
    archive = ROOT / "downloads/FabriD-V5.zip"
    target = DATASETS / "FabriD-V5"
    if not target.exists():
        staging = DATASETS / "FabriD-V5.extracting"
        staging.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            source.extractall(staging)
        staging.rename(target)
    images = next(path for path in target.rglob("images") if path.parent.name == "test" and path.with_name("labels").is_dir())
    files = sorted(path for path in images.iterdir() if path.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if len(files) != 475:
        raise ValueError(f"Expected 475 official test images, found {len(files)}")
    known, reference = reference_fingerprints(output)
    exact = {row["hash"] for row in known}
    excluded, rows, external = [], [], []
    for path in files:
        label_file = images.with_name("labels") / f"{path.stem}.txt"
        lines = [row.split() for row in label_file.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
        for line in lines:
            if len(line) < 7 or len(line) % 2 != 1 or int(line[0]) not in range(4):
                raise ValueError(f"Invalid segmentation polygon: {label_file}")
            coordinates = list(map(float, line[1:]))
            if not all(0 <= point <= 1 for point in coordinates):
                raise ValueError(f"Invalid normalized coordinate: {label_file}")
        digest, signature, (width, height) = fingerprint(path, exact=True)
        distance = np.bitwise_count(reference ^ np.uint64(signature))
        nearest = int(np.argmin(distance))
        reason = None
        if digest in exact:
            reason = "exact benchmark match"
        elif int(distance[nearest]) <= 4:
            reason = "possible benchmark match (dHash)"
        elif any((signature ^ old).bit_count() <= 4 for old in external):
            reason = "possible repeat inside external test (dHash)"
        if reason:
            excluded.append({"filename": path.name, "reason": reason, "nearest_known": known[nearest]["path"],
                             "distance": int(distance[nearest])})
        else:
            external.append(signature)
            rows.append({"path": str(path), "filename": path.name, "dataset": "FABRID_V5", "label": int(bool(lines)),
                         "hash": digest, "width": width, "height": height, "roll_id": "", "fabric": "unknown"})
    (output / "external_audit.json").write_text(json.dumps({
        "source": "https://data.mendeley.com/datasets/vncdwps24r/5", "official_test_images": len(files),
        "evaluated_by_label": dict(Counter(row["label"] for row in rows)), "cross_reference_images": len(known),
        "exclusions": excluded, "near_duplicate_rule": "64-bit grayscale dHash distance <= 4",
    }, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = audit(args.output)
    if len({row["label"] for row in rows}) != 2:
        raise ValueError("External audit left fewer than two label classes")
    with (args.output / "external_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.checkpoint is None:
        return
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    digest = sha256(args.checkpoint)
    if validation["checkpoint_sha256"] != digest or validation["split"] != "val" or validation["scope"] != "full":
        raise ValueError("External evaluation requires matching full validation thresholds")
    cutoff = validation["thresholds"]["global"]
    device = torch.device("cuda")
    model, config = load_model(args.checkpoint, device)
    timing = score_rows(model, config, rows, device, 2)
    for row in rows:
        row["prediction"] = int(row["score"] > cutoff)
    report = {"checkpoint_sha256": digest, "cutoff": cutoff, "calibration": "Existing four-dataset validation normals only",
              "performance": timing, "zero_shot": metrics(rows, lambda row: row["prediction"])}
    with (args.output / "external_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "external_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
