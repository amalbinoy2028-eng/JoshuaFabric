"""Add audited structural-defect training boxes to the stain challenger."""

from collections import defaultdict, Counter
import json
from pathlib import Path
import random

import numpy as np

from audit_fabric_anomaly_dataset import fingerprint
from prepare_phase5_pair import resize_cache, sha256
from score_phase6_grouped import ROOT, read


def main():
    original = read(ROOT / "stain_pattern_manifest.json")
    approved = Path("manifests/fabric_anomaly_v1/boxes_train.json")
    archive_audit = read(Path("audit/fabric_anomaly_v1.json"))
    if not archive_audit["all_images_decoded"] or archive_audit["license"] != "CC BY 4.0":
        raise ValueError("Expected the audited licensed Fabric Anomaly v1 archive")
    records = defaultdict(list)
    for item in read(approved):
        if item["class_id"] not in (0, 1):
            raise ValueError("Only verified hole and broken-end boxes are eligible")
        records[item["path"]].append(item)
    train = original["train"]
    dev = original["dev_positive"] + original["dev_spot"] + original["dev_clean_hardneg"]
    sealed = read(Path("runs/phase4/manifest.json"))["clean"]
    forbidden = {r["sha"] for r in train + dev + sealed}
    dev_hashes = np.array([fingerprint(r["path"])[2] for r in dev], dtype=np.uint64)
    eligible = []
    excluded = Counter()
    fingerprints = set()
    for name, boxes in sorted(records.items()):
        path = Path(name)
        byte_hash = sha256(path)
        size, rgb_hash, dhash = fingerprint(path)
        if list(size) != boxes[0]["size"] or rgb_hash != boxes[0]["sha256_rgb"]:
            raise ValueError(f"Source image changed since audit: {path}")
        if byte_hash in forbidden or rgb_hash in fingerprints:
            excluded["exact"] += 1
            continue
        if np.any(np.bitwise_count(dev_hashes ^ np.uint64(dhash)) <= 4):
            excluded["near_development"] += 1
            continue
        fingerprints.add(rgb_hash)
        cache = Path("datasets/derived/phase6_grouped/nano") / f"{byte_hash}.npy"
        resize_cache(path, cache)
        eligible.append(dict(path=name, sha=byte_hash, size=size,
                             boxes=[r["box_xyxy_norm"] for r in boxes],
                             source="Fabric_Anomaly_Recognition_V1",
                             group=boxes[0]["group"], cache_path=str(cache.resolve())))
    garment = [i for i, r in enumerate(train) if r["source"] == "Garment_condition_holes" and r["boxes"]]
    if not 0 < len(eligible) < len(garment):
        raise ValueError("Structural source swap must preserve an existing garment training subset")
    removed = set(random.Random(431).sample(garment, len(eligible)))
    mixed = [r for i, r in enumerate(train) if i not in removed] + eligible
    original.update(variant="combined", train=mixed, added_structural_rows=len(eligible),
                    added_structural_boxes=sum(len(row["boxes"]) for row in eligible),
                    structural_exclusions=dict(excluded), structural_manifest_sha256=sha256(approved))
    with (ROOT / "combined_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(original, stream, separators=(",", ":"))
    print(len(eligible), "structural training images added, exclusions", dict(excluded))


if __name__ == "__main__":
    main()
