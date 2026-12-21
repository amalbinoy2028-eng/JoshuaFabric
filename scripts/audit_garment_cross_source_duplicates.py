"""Audit exact and perceptual duplicates for the local garment-hole source."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def fingerprint(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    exact = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii") + image.tobytes()).hexdigest()
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    difference_hash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
    return exact, difference_hash


def load_existing(manifest_dir):
    paths = set()
    for split in ("train", "val", "test"):
        with (manifest_dir / f"{split}_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            paths.update(row["path"] for row in csv.DictReader(stream))
    existing = []
    for path in sorted(paths):
        exact, dhash = fingerprint(path)
        existing.append({"path": path, "exact": exact, "dhash": dhash})
    return existing


def load_garment(root):
    images = []
    for split in ("train", "valid"):
        directory = root / split / "images"
        for path in sorted(item for item in directory.iterdir() if item.is_file()):
            exact, dhash = fingerprint(path)
            images.append({"path": str(path.resolve()), "split": split,
                           "group": path.stem.split(".rf.")[0],
                           "exact": exact, "dhash": dhash})
    return images


def close_matches(candidates, references):
    ref_hashes = np.asarray([row["dhash"] for row in references], dtype=np.uint64)
    ref_exact = {row["exact"]: row["path"] for row in references}
    result = []
    for row in candidates:
        exact_match = ref_exact.get(row["exact"])
        if exact_match:
            result.append({"path": row["path"], "match": exact_match,
                           "distance": 0, "kind": "exact_rgb"})
            continue
        distances = np.bitwise_count(ref_hashes ^ np.uint64(row["dhash"]))
        if distances.size:
            nearest = int(distances.argmin())
            distance = int(distances[nearest])
            if distance <= 4:
                result.append({"path": row["path"], "match": references[nearest]["path"],
                               "distance": distance, "kind": "near_dhash_le_4"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest-dir", type=Path, default=Path("manifests/classifier_c2_unknown"))
    parser.add_argument("--garment-root", type=Path, default=Path("datasets/Garment_condition_holes"))
    parser.add_argument("--output", type=Path, default=Path("audit/experiments/garment_holes_dhash_overlap.json"))
    args = parser.parse_args()
    existing = load_existing(args.base_manifest_dir)
    garment = load_garment(args.garment_root)
    cross = close_matches(garment, existing)
    train = [row for row in garment if row["split"] == "train"]
    valid = [row for row in garment if row["split"] == "valid"]
    split_duplicates = close_matches(train, valid)
    report = {
        "method": "EXIF-corrected RGB SHA256 and 64-bit grayscale dHash; near-duplicate cutoff <=4",
        "existing_c2_images": len(existing),
        "garment_images": len(garment),
        "garment_train_images": len(train), "garment_valid_images": len(valid),
        "cross_source_exact_or_near_matches": cross,
        "cross_source_match_count": len(cross),
        "garment_train_vs_valid_exact_or_near_matches": split_duplicates,
        "garment_train_vs_valid_match_count": len(split_duplicates),
        "source_session_id_limit": "Roboflow filename groups are available; the source has no verified garment/session identifiers.",
        "training_action": "Only rows not reported as cross-source near/exact duplicates should enter D1/D2.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"cross_source_exact_or_near_matches", "garment_train_vs_valid_exact_or_near_matches"}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
