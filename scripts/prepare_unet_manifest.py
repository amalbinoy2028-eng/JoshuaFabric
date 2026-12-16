"""Prepare image-level U-Net manifests from verified, source-separated segmentation pairs."""

from collections import Counter, defaultdict
import csv
import json

from PIL import Image

from localization import mask_paths
from restore_datasets import AUDIT, ROOT

TRAIN_ROLLS = {"Rollo1A", "Rollo3A", "Rollo5A", "Rollo6A", "Rollo7A"}


def main():
    with (AUDIT / "local/final_dataset_manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    output = ROOT / "manifests/unet"
    output.mkdir(parents=True, exist_ok=True)
    accepted, exclusions = defaultdict(list), []
    groups = defaultdict(set)
    for row in rows:
        dataset = row["dataset"]
        defective = row["label"] == "1"
        if dataset not in ("AITEX", "RAW_FABRID", "WFDD"):
            continue
        split = row["final_split"]
        if split == "reserve" and defective and dataset == "RAW_FABRID" and row["roll_id"] in TRAIN_ROLLS:
            split = "train"
        if split not in ("train", "val", "test"):
            continue
        if dataset == "RAW_FABRID":
            expected = "train" if row["roll_id"] in TRAIN_ROLLS else {"Rollo2A": "val", "Rollo4A": "test"}[row["roll_id"]]
            if split != expected:
                raise ValueError(f"RAW-FABRID roll crosses splits: {row['path']}")
        masks = mask_paths(row) if defective else []
        problem = "missing mask" if defective and not masks else None
        for mask in masks:
            try:
                with Image.open(mask) as image:
                    if image.size != (int(row["width"]), int(row["height"])):
                        problem = "mask dimensions differ"
                    elif image.convert("L").getbbox() is None:
                        problem = "empty defect mask"
            except OSError:
                problem = "unreadable mask"
        if problem:
            exclusions.append({"path": row["path"], "split": split, "reason": problem})
            continue
        for key in ("hash", "group_id", "parent_raw"):
            if row[key]:
                groups[key, row[key]].add(split)
        accepted[split].append({
            **row, "segmentation_split": split,
            "mask_paths": json.dumps([str(mask) for mask in masks]),
            "mask_source": "dataset mask union" if defective else "verified normal",
        })
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("A source image, duplicate group or exact hash crosses segmentation splits")
    distribution = {}
    for split, members in accepted.items():
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(members[0]))
            writer.writeheader()
            writer.writerows(members)
        counts = Counter((row["dataset"], row["label"]) for row in members)
        distribution[split] = {f"{dataset}/{label}": n for (dataset, label), n in sorted(counts.items())}
    (output / "mask_audit.json").write_text(json.dumps({
        "distribution": distribution, "exclusions": exclusions,
        "source_group_crossings": 0, "labels": {"0": "normal", "1": "defective"},
    }, indent=2), encoding="utf-8")
    print(json.dumps(distribution, indent=2))


if __name__ == "__main__":
    main()
