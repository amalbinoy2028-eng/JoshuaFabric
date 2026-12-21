"""Prepare a size-matched spot-positive source swap after the hard-negative smoke."""

import hashlib
import json
import random
from pathlib import Path


BASE = Path("runs/phase4/manifest.json")
PREPARED = Path("runs/phase5_spot_hardneg/manifest.json")
OUT = Path("runs/phase5_controlled_nano/spot_manifest.json")
BASE_CACHE = Path("datasets/derived/phase4/nano")
SEED = 431


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    prepared = json.loads(PREPARED.read_text(encoding="utf-8"))
    if sha256(BASE) != prepared["base_manifest_sha256"]:
        raise ValueError("Phase 4 manifest changed")
    spot_full = [row for row in prepared["train"] if row.get("source") == "FabricSpotDefect"]
    spot_crops = [row for row in prepared["train"] if row.get("source") == "FabricSpotDefect_crop"]
    if len(spot_full) != 417 or len(spot_crops) != 417:
        raise ValueError(f"Expected 417 verified original positives and 417 detail crops, got {len(spot_full)}/{len(spot_crops)}")
    spot_rows = spot_full + spot_crops
    if any(not row["boxes"] or not Path(row["cache_path"]).is_file() for row in spot_rows):
        raise ValueError("Spot training row has missing boxes or cache")
    base_train = []
    for row in base["train"]:
        copied = dict(row)
        copied["cache_path"] = str((BASE_CACHE / f"{row['key']}.npy").resolve())
        base_train.append(copied)
    positive_ids = [index for index, row in enumerate(base_train) if row["boxes"]]
    clean_ids = [index for index, row in enumerate(base_train) if not row["boxes"]]
    if len(positive_ids) != 4748 or len(clean_ids) != 768:
        raise ValueError(f"Unexpected base labels: positives={len(positive_ids)} clean={len(clean_ids)}")
    rng = random.Random(SEED)
    remove = set(rng.sample(positive_ids, len(spot_rows)))
    candidate = [row for index, row in enumerate(base_train) if index not in remove] + spot_rows
    rng.shuffle(candidate)
    if len(candidate) != len(base_train) or sum(bool(row["boxes"]) for row in candidate) != 4748:
        raise ValueError("Spot comparison changed total rows or positive/negative balance")
    heldout_hardneg = json.loads((Path("runs/phase5_controlled_nano/hardneg_manifest.json")).read_text(encoding="utf-8"))
    manifest = {
        "variant": "spot", "seed": SEED, "base_manifest_sha256": sha256(BASE),
        "base_checkpoint": str(Path("runs/phase4/nano/best.pt").resolve()),
        "base_checkpoint_sha256": sha256(Path("runs/phase4/nano/best.pt")),
        "train_rows": len(candidate), "updates_per_epoch_batch8": (len(candidate) + 7) // 8,
        "class_balance": {"positive_rows": 4748, "empty_rows": 768},
        "spot_data": {"original_training_images": len(spot_full), "detail_crops": len(spot_crops),
                       "verified_training_boxes": sum(len(row["boxes"]) for row in spot_full),
                       "spot_validation_images": len(prepared["spot_val"]),
                       "official_test_split_read": False,
                       "candidate_rows_replace_random_base_positive_rows": len(spot_rows)},
        "paired_design": "same Nano epoch-7 initialization, seed, batch, optimizer, 5516 rows and 690 updates; 834 verified spot-source examples replace 834 legacy positive rows; all 768 known-clean rows are retained",
        "thresholds": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80],
        "locked_test_read": False, "challenge_clean_read": False,
        "train": candidate, "dev_positive": heldout_hardneg["dev_positive"],
        "dev_spot": prepared["spot_val"], "dev_clean_hardneg": heldout_hardneg["dev_clean_hardneg"],
    }
    OUT.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"manifest": str(OUT.resolve()), "manifest_sha256": sha256(OUT),
                      "train_rows": len(candidate), "positive_rows": 4748, "clean_rows": 768,
                      "spot_full_images": len(spot_full), "spot_detail_crops": len(spot_crops),
                      "spot_train_boxes": manifest["spot_data"]["verified_training_boxes"],
                      "spot_val_images": len(prepared["spot_val"]), "heldout_clean": len(manifest["dev_clean_hardneg"])}, indent=2))


if __name__ == "__main__":
    main()
