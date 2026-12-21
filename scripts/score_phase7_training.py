"""Score one-epoch arms and the frozen reference at the same clean alert burden."""

import json
from pathlib import Path

from phase7_tiles import BASE, OLD, ROOT
from prepare_phase5_pair import sha256
from score_phase6_grouped import aligned, paired_spot_delta, read, score


def main():
    splits = ("dev_spot", "dev_clean_hardneg", "dev_positive")
    manifest = read(OLD / "stain_pattern_manifest.json")
    reference = OLD / "stain_pattern/predictions"
    training = ROOT / "training"
    results = {}
    spots = {}
    for name, directory, prefix in (("reference", reference, "epoch1_"),
                                    ("small_spot", training / "small_spot/predictions", "epoch1_"),
                                    ("control", training / "control/predictions", "epoch1_"),
                                    ("mobile", OLD / "mobile", "")):
        records = {}
        for split in splits:
            filename = f"{split}_predictions.json" if name == "mobile" else f"{prefix}{split}.json"
            records[split] = list(aligned(manifest[split],read(directory / filename)))
        spots[name] = records["dev_spot"]
        clean = records["dev_clean_hardneg"]
        metrics = score(clean, spots[name], 7)
        metrics["broader"] = score(clean,records["dev_positive"],7,metrics["threshold"])
        results[name] = metrics
    for name, metrics in results.items():
        metrics["paired_delta"] = paired_spot_delta(spots[name],metrics["threshold"],spots["reference"],
                                                   results["reference"]["threshold"])
    # Retain the reference unless a full-frame training arm measurably gains
    # spot matches while also preserving the broader recall count.
    best = "reference"
    for arm in ("small_spot","control"):
        current = results[arm]
        if (current["iou50"] > results[best]["iou50"]
                and current["broader"]["iou50"] >= results["reference"]["broader"]["iou50"]
                and current["paired_delta"]["image_bootstrap_ci95"][0] > 0):
            best = arm
    checkpoint = BASE if best == "reference" else training / best / "epoch1.pt"
    output = ROOT / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    summary = {"selected":best,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),
               "scores":results,"rule":"Seven clean-image alerts; CI above zero and no loss of broad matches."}
    (output / "training_comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    for name, metrics in results.items():
        print(name, metrics["iou50"],metrics["broader"]["iou50"],metrics["threshold"],flush=True)
    print("selected",best,flush=True)


if __name__ == "__main__":
    main()
