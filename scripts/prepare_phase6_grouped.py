"""Prepare paired training manifests with RAW-FABRID clean rolls held out."""

import csv
import json
import random
from collections import Counter
from pathlib import Path

from prepare_phase5_pair import resize_cache, sha256

ROOT = Path("runs/phase6_rolls")
OLD = Path("runs/phase5_controlled_nano")
RAW = Path("datasets/RAW-FABRID/RAW_FABRID")
HELD_ROLLS = {"Rollo2A", "Rollo4A"}
SEED = 431


def read(path):
    return json.loads(path.read_bytes())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    base = read(OLD / "control_manifest.json")
    spot = read(OLD / "spot_manifest.json")
    phase4 = read(Path("runs/phase4/manifest.json"))
    sealed = {row["sha"] for row in phase4["clean"]}
    parents = {}
    with (RAW / "RAW_FABRID_HighRes_Metadata.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            parents[row["filename"]] = row
    with (RAW / "RAW_FABRID_Patches_Metadata.csv").open(newline="") as stream:
        patches = {row["patch_name"]: row["parent_raw"] for row in csv.DictReader(stream)}

    removed = Counter()
    control = []
    for row in base["train"]:
        if row["source"].startswith("RAW_FABRID/"):
            parent = parents[patches[Path(row["path"]).name]]
            roll = parent["roll_id"]
            if roll in HELD_ROLLS:
                removed[roll] += 1
                continue
            row = {**row, "roll_id": roll, "parent_image": parent["filename"]}
        control.append(row)

    review = read(Path("runs/phase5_spot_hardneg/hard_negative_review/approved_manifest.json"))
    rejected_review_crops = sum(row["source_sha"] in sealed for row in review["candidates"])
    # Keep the established WFDD patterned-clean training images in both arms.
    # No mined crops enter either arm, including crops of sealed parents.
    pattern_count = sum(row["source"] == "WFDD/grid_cloth" and not row["boxes"] for row in control)

    clean = []
    for name, row in sorted(parents.items()):
        roll = row["roll_id"]
        if roll not in HELD_ROLLS or row["has_defect"].lower() != "false" or int(row["num_defects"]):
            continue
        path = RAW / "images" / name
        digest = sha256(path)
        if digest in sealed:
            continue
        cache = Path("datasets/derived/phase6_grouped/nano") / f"{digest}.npy"
        size = resize_cache(path, cache)
        clean.append({"path": str(path.resolve()), "sha": digest, "size": size,
                      "boxes": [], "source": f"RAW_FABRID/{roll}", "group": roll,
                      "roll_id": roll, "cache_path": str(cache.resolve())})
    if {row["roll_id"] for row in clean} != HELD_ROLLS:
        raise ValueError("Expected metadata-verified clean originals from both held-out rolls")
    if removed:
        raise ValueError("The initialization already trained on a selected clean holdout roll")

    stains = [row for row in spot["train"] if row["source"] in {"FabricSpotDefect", "FabricSpotDefect_crop"}]
    if len(stains) != 834 or any(not row["boxes"] for row in stains):
        raise ValueError("Expected verified spot originals and their in-split detail crops")
    if {row["group"] for row in stains} & {row["group"] for row in spot["dev_spot"]}:
        raise ValueError("Spot parent crosses the split")
    rng = random.Random(SEED)
    drop = set(rng.sample([i for i, row in enumerate(control) if row["boxes"]], len(stains)))
    candidate = [row for i, row in enumerate(control) if i not in drop] + stains
    if len(candidate) != len(control) or not pattern_count:
        raise ValueError("Controlled data swap changed the update budget")
    for rows in (control, candidate):
        if {row.get("roll_id") for row in rows} & HELD_ROLLS:
            raise ValueError("A held-out roll crosses the split")
        if {row["sha"] for row in rows} & (sealed | {row["sha"] for row in clean}):
            raise ValueError("A clean holdout image crosses the split")

    common = {k: base[k] for k in ("seed", "base_checkpoint", "base_checkpoint_sha256",
                                    "base_manifest_sha256", "dev_positive")}
    common.update(dev_spot=spot["dev_spot"], dev_clean_hardneg=clean,
                  train_rows=len(control), updates_per_epoch_batch8=(len(control) + 7) // 8,
                  held_clean_rolls=sorted(HELD_ROLLS), removed_base_patch_rows=dict(removed),
                  initialization_exposed_to_held_rolls=bool(removed),
                  patterned_grid_rows=pattern_count, review_crops_with_sealed_parents=rejected_review_crops)
    for variant, rows in (("control", control), ("stain_pattern", candidate)):
        path = ROOT / f"{variant}_manifest.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump({**common, "variant": variant, "train": rows}, stream, separators=(",", ":"))
    print(json.dumps({"train_rows_per_arm": len(control), "held_roll_images": dict(Counter(
        row["roll_id"] for row in clean)), "removed_base_patch_rows": dict(removed),
        "patterned_grid_train_rows": pattern_count, "review_crops_with_sealed_parents": rejected_review_crops,
        "spot_train_rows": len(stains)}, indent=2))


if __name__ == "__main__":
    main()
