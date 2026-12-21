"""Open the official still-image spot holdout after Phase 6 model selection."""

import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image, ImageOps

from live_inspection import Phase4MobileInspector, Phase4NanoInspector
from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from prepare_phase5_pair import sha256
from phase5_prepare_spot import read_csv
from score_phase6_grouped import ROOT, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("challenger_epoch")
    parser.add_argument("--challenger-arm", choices=("stain_pattern", "combined", "control"),
                        default="stain_pattern")
    args = parser.parse_args()
    output = ROOT / "locked_spot_test.json"
    plan = ROOT / "locked_spot_test_plan.json"
    if output.exists():
        raise FileExistsError(f"Locked comparison already recorded at {output}")

    settings = read(ROOT / "matched_roll_alerts.json")
    candidate = f"{args.challenger_arm} {args.challenger_epoch}"
    ckpts = {
        "Frozen Nano": Path("runs/phase4/nano/best.pt"),
        "Frozen Mobile": Path("runs/phase4/mobile/best.pt"),
        candidate: ROOT / args.challenger_arm / f"{args.challenger_epoch}.pt",
    }
    classifier = Path("models/experiments/classifier_c2_d0_resume36/best.pt")
    frozen = {name: {"checkpoint": str(p), "sha256": sha256(p),
                     "threshold": settings[name]["0.05"]["threshold"]} for name, p in ckpts.items()}
    config = {"models": frozen, "classifier": str(classifier), "classifier_sha256": sha256(classifier),
              "selection": "Development scores only, at 7/147 clean images alerted. No test-based selection."}
    if plan.exists():
        if read(plan) != config:
            raise ValueError("Existing fixed test configuration differs")
    else:
        with plan.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)

    test_manifest = Path("manifests/fabricspotdefect/test_manifest.csv")
    rows = read_csv(test_manifest)
    used = read(ROOT / f"{args.challenger_arm}_manifest.json")
    used_rows = used["train"] + used["dev_spot"] + used["dev_positive"] + used["dev_clean_hardneg"]
    used_hash = {x["sha"] for x in used_rows}
    used_groups = {x["group"] for x in used_rows if x["source"].startswith("FabricSpotDefect")}
    if any(x["sha256"] in used_hash or x["source_group"] in used_groups for x in rows):
        raise ValueError("FabricSpot test data overlaps the development image or origin groups")
    for row in rows:
        if sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"Test image changed since the source audit: {row['path']}")
    metrics = {}
    for name, path in ckpts.items():
        threshold = frozen[name]["threshold"]
        if name == "Frozen Mobile":
            model = Phase4MobileInspector("cuda", path, classifier, threshold, True)
        else:
            model = Phase4NanoInspector("cuda", path, Path("downloads/rf-detr-nano.pth"),
                                        classifier, threshold, True)
        count = Counter()
        for row in rows:
            with Image.open(row["path"]) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            w, h = image.size
            truth = json.loads(row["boxes"])
            if (w, h) != (int(row["width"]), int(row["height"])) or not truth:
                raise ValueError(f"Unexpected test geometry or label for {row['path']}")
            boxes, _ = model.propose(image)
            norm = [[x0/w, y0/h, x1/w, y1/h] for x0, y0, x1, y1 in boxes]
            matrix = [[box_iou(p, t) for t in truth] for p in norm]
            pairs50 = maximum_cardinality_iou_assignment(matrix, .50)
            count["targets"] += len(truth)
            count["images"] += 1
            count["localized_iou25"] += len(maximum_cardinality_iou_assignment(matrix, .25))
            count["localized_iou50"] += len(pairs50)
            for i, _, _ in pairs50:
                _, _, label = model.classify_crop(model.classifier_crop(image, boxes[i]))
                count["localized_and_named_stain"] += label == "stain/discolouration"
                count["localized_review"] += label == "Unknown / Needs Review"
        metrics[name] = count
        print(name, dict(count), flush=True)
        del model
    report = {"test_manifest_sha256": sha256(test_manifest), "configuration": config,
              "scope": "Official held-out originals, same FabricSpot source as development. Broad spot "
                       "annotations are a stain proxy. No clean set, box exhaustiveness audit, or event ground truth.",
              "models": metrics}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
