"""Pair the existing Phase 6 mix with a tighter small-spot crop policy."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from phase7_tiles import BASE, OLD, ROOT
from prepare_phase5_pair import sha256
from score_phase6_grouped import read


def main():
    source = read(OLD / "stain_pattern_manifest.json")
    forensic = read(ROOT / "inference_experiments/diagnosis/diagnosis.json")
    misses = forensic["truths"] - forensic["ious"]["0.5"]
    if misses <= 0:
        raise ValueError("There is no observed spot miss problem to target")
    train = source["train"]
    originals = {row["group"]: row for row in train if row["source"] == "FabricSpotDefect"}
    dev = source["dev_spot"] + source["dev_positive"] + source["dev_clean_hardneg"]
    sealed = read(Path("runs/phase4/manifest.json"))["clean"]
    if {r["sha"] for r in train} & {r["sha"] for r in dev + sealed}:
        raise ValueError("Training SHA overlaps development or sealed clean")
    if set(originals) & {r["group"] for r in source["dev_spot"]}:
        raise ValueError("Spot parent overlaps development")
    cache_dir = ROOT / "training/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    candidate, stats = [], Counter()
    for row in train:
        if row["source"] != "FabricSpotDefect_crop":
            candidate.append(row)
            continue
        parent = originals[row["group"]]
        w, h = parent["size"]
        target = min(parent["boxes"], key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        side = min(w, h, max(128, round(2.5 * max((target[2]-target[0])*w, (target[3]-target[1])*h))))
        left = max(0, min(w-side, round((target[0]+target[2])*w/2-side/2)))
        top = max(0, min(h-side, round((target[1]+target[3])*h/2-side/2)))
        crop = [left, top, left+side, top+side]
        coords = []
        for a, b, c, d in parent["boxes"]:
            x0, y0 = max(a*w, left), max(b*h, top)
            x1, y1 = min(c*w, left+side), min(d*h, top+side)
            if x0 < x1 and y0 < y1:
                coords.append([(x0-left)/side, (y0-top)/side, (x1-left)/side, (y1-top)/side])
        if not coords or side >= row["size"][0]:
            candidate.append(row)
            stats["original_detail_rows_kept"] += 1
            continue
        with Image.open(row["path"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            if image.size != (w, h):
                raise ValueError("Original image shape changed after audit")
            array = np.asarray(image.crop(crop).resize((384,384), Image.Resampling.BILINEAR))
        cache = cache_dir / f"{row['key']}.npy"
        np.save(cache, array, allow_pickle=False)
        candidate.append({**row, "cache_path": str(cache.resolve()), "boxes": coords,
                          "size": [side, side], "crop_xyxy_px": crop})
        stats["tighter_detail_rows"] += 1
    out = ROOT / "training"
    for variant, rows in (("control", train), ("small_spot", candidate)):
        manifest = {**source, "variant": variant, "train": rows, "base_checkpoint_sha256": sha256(BASE),
                    "base_checkpoint": str(BASE), "crop_experiment": dict(stats)}
        (out / f"{variant}_manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(dict(stats), flush=True)


if __name__ == "__main__":
    main()
