"""Build a paired Nano replay vs audited hard-negative experiment.

The comparison replaces an equal number of verified Phase 4 training negatives
with reviewed WFDD crops. Held-out hard-negative parents are split by source
image and are never placed in either training manifest.
"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


BASE = Path("runs/phase4/manifest.json")
APPROVED = Path("runs/phase5_spot_hardneg/hard_negative_review/approved_manifest.json")
REVIEW = Path("runs/phase5_spot_hardneg/hard_negative_review/review_decisions.csv")
PREPARED = Path("runs/phase5_spot_hardneg/manifest.json")
OUT = Path("runs/phase5_controlled_nano")
CACHE = Path("datasets/derived/phase5_controlled_hardneg/nano")
BASE_CACHE = Path("datasets/derived/phase4/nano")
SEED = 431


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resize_cache(image_path: Path, cache_path: Path) -> list[int]:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        size = list(image.size)
        array = np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, array, allow_pickle=False)
    return size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    base_bytes = BASE.read_bytes()
    base = json.loads(base_bytes)
    review = json.loads(APPROVED.read_text(encoding="utf-8"))
    prepared = json.loads(PREPARED.read_text(encoding="utf-8"))
    if review["accepted_count"] != 641 or len(review["candidates"]) != 641:
        raise ValueError("The hard-negative review must contain exactly 641 accepted crops")
    if sha256(REVIEW) != review["review_decisions_sha256"]:
        raise ValueError("Hard-negative decisions changed after review")
    if sha256(BASE) != prepared["base_manifest_sha256"]:
        raise ValueError("Phase 4 manifest changed since the exploratory baseline")
    if len(base.get("train", [])) != 5516:
        raise ValueError("Unexpected Phase 4 training manifest")

    # Validate the vetted crops against their original source and partition by
    # original image before any training crop is loaded.
    by_group = defaultdict(list)
    source_hashes, crop_hashes = set(), set()
    for row in review["candidates"]:
        source = Path(row["source_path"])
        crop = Path(row["crop_image"])
        if not source.is_file() or not crop.is_file():
            raise FileNotFoundError(source if not source.is_file() else crop)
        if sha256(source) != row["source_sha"]:
            raise ValueError(f"Hard-negative parent hash mismatch: {source}")
        source_hashes.add(row["source_sha"])
        crop_hashes.add(sha256(crop))
        x0, y0, x1, y1 = row["crop_xyxy_px"]
        with Image.open(crop) as crop_image:
            crop_image.load()
            if crop_image.size != (x1 - x0, y1 - y0):
                raise ValueError(f"Crop geometry differs from approved review: {crop}")
        by_group[row["source"]].append(row)
    if len(source_hashes) != 641 or len(crop_hashes) != 641:
        raise ValueError("Reviewed hard-negative parents/crops are not unique")

    rng = random.Random(SEED)
    hard_train, hard_val = [], []
    split_groups = {}
    for group in sorted(by_group):
        group_rows = sorted(by_group[group], key=lambda row: row["source_sha"])
        rng.shuffle(group_rows)
        held = max(1, int(len(group_rows) * 0.20))
        split_groups[group] = (group_rows, held)
    remainder = 128 - sum(held for _, held in split_groups.values())
    eligible = sorted(split_groups, key=lambda group: (-(len(split_groups[group][0]) * 0.20 % 1), group))
    for group in eligible[:remainder]:
        rows, held = split_groups[group]
        split_groups[group] = (rows, held + 1)
    for group in sorted(split_groups):
        group_rows, held = split_groups[group]
        hard_val.extend(group_rows[:held])
        hard_train.extend(group_rows[held:])
    if len(hard_train) != 513 or len(hard_val) != 128:
        raise ValueError(f"Unexpected stratified hard-negative split: {len(hard_train)}/{len(hard_val)}")

    base_train = []
    for row in base["train"]:
        copied = dict(row)
        copied["cache_path"] = str((BASE_CACHE / f"{row['key']}.npy").resolve())
        base_train.append(copied)
    clean_indices = [i for i, row in enumerate(base_train) if not row["boxes"]]
    if len(clean_indices) < len(hard_train):
        raise ValueError("Not enough clean Phase 4 training rows for equal-size replacement")
    removed = set(rng.sample(clean_indices, len(hard_train)))
    candidate_train = [row for i, row in enumerate(base_train) if i not in removed]

    def hard_row(row, index):
        crop = Path(row["crop_image"])
        key = f"hn_{index:04d}"
        cache_path = CACHE / f"{key}.npy"
        size = resize_cache(crop, cache_path)
        return {"key": key, "path": str(crop.resolve()), "sha": sha256(crop),
                "size": size, "boxes": [], "source": row["source"],
                "group": row["source_sha"], "cache_path": str(cache_path.resolve()),
                "parent_sha": row["source_sha"], "label": "known-clean hard negative"}

    for i, row in enumerate(hard_train):
        candidate_train.append(hard_row(row, i))
    hard_val_rows = [hard_row(row, i + len(hard_train)) for i, row in enumerate(hard_val)]
    rng.shuffle(candidate_train)
    if len(candidate_train) != len(base_train) or len(hard_val_rows) != 128:
        raise ValueError("Paired train size or held-out split changed")

    spot = json.loads(PREPARED.read_text(encoding="utf-8"))
    spot_val = spot["spot_val"]
    if len(spot_val) != 191 or any(not row["boxes"] for row in spot_val):
        raise ValueError("Verified FabricSpot validation annotations are unavailable")
    for row in spot_val:
        cache = Path(row["cache_path"])
        if not cache.is_file():
            raise FileNotFoundError(cache)

    common = {
        "seed": SEED,
        "base_manifest_sha256": sha256(BASE),
        "base_checkpoint": str(Path("runs/phase4/nano/best.pt").resolve()),
        "base_checkpoint_sha256": sha256(Path("runs/phase4/nano/best.pt")),
        "train_rows": len(base_train),
        "updates_per_epoch_batch8": (len(base_train) + 7) // 8,
        "paired_design": "same Nano epoch-7 weights, seed, batch size, optimizer, number of rows and update budget; hardneg replaces 513 old clean rows",
        "thresholds": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80],
        "hard_negative_review_sha256": review["review_decisions_sha256"],
        "hard_negative_accepted": 641,
        "hard_negative_split_by_original_sha256": {"train": 513, "development_clean": 128},
        "hard_negative_source_counts": dict(Counter(row["source"] for row in hard_train)),
        "heldout_source_counts": dict(Counter(row["source"] for row in hard_val)),
        "spot_validation_images": len(spot_val),
        "locked_test_read": False,
        "challenge_clean_read": False,
        "note": "The old exploratory mixed manifest and its incomplete epoch are not used. The 641 reviewed crops are used only in hardneg training/development; 128 are held out by original source image.",
    }
    dev_positive = []
    for row in base["val"]:
        copied = dict(row)
        copied["cache_path"] = str((BASE_CACHE / f"{row['key']}.npy").resolve())
        dev_positive.append(copied)
    for variant, train_rows in (("control", base_train), ("hardneg", candidate_train)):
        manifest = {**common, "variant": variant, "train": train_rows,
                    "dev_positive": dev_positive, "dev_spot": spot_val,
                    "dev_clean_hardneg": hard_val_rows}
        dest = OUT / f"{variant}_manifest.json"
        dest.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({"variant": variant, "manifest": str(dest),
                          "manifest_sha256": sha256(dest), "train": len(train_rows),
                          "dev_positive": len(base["val"]), "dev_spot": len(spot_val),
                          "dev_clean_hardneg": len(hard_val_rows),
                          "hard_train_by_source": common["hard_negative_source_counts"],
                          "hard_val_by_source": common["heldout_source_counts"]}, indent=2))


if __name__ == "__main__":
    main()
