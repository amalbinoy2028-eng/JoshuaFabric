"""Score detector plus C2 naming on development spot boxes and clean rolls."""

import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from live_inspection import C2CropClassifier
from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from score_phase6_grouped import ROOT, aligned, read


def main():
    manifest = read(ROOT / "control_manifest.json")
    settings = read(ROOT / "matched_roll_alerts.json")
    stages = {}
    for name in settings:
        if name == "Frozen Mobile":
            paths = ROOT / "mobile"
            stages[name] = (paths / "dev_spot_predictions.json", paths / "dev_clean_hardneg_predictions.json")
        else:
            arm, epoch = ("stain_pattern", "epoch0") if name == "Frozen Nano" else name.split()
            paths = ROOT / arm / "predictions"
            stages[name] = (paths / f"{epoch}_dev_spot.json", paths / f"{epoch}_dev_clean_hardneg.json")
    classifiers = {
        "D0": C2CropClassifier("cuda", Path("models/experiments/classifier_c2_d0_resume36/best.pt")),
        "D1": C2CropClassifier("cuda", Path("models/experiments/classifier_c2_d1_garment_resume24/best.pt")),
    }
    results = {}
    stain = "stain/discolouration"
    for name, (spot_path, clean_path) in stages.items():
        report = {key: Counter() for key in classifiers}
        threshold = settings[name]["0.05"]["threshold"]
        for split, path in (("dev_spot", spot_path), ("dev_clean_hardneg", clean_path)):
            for row, pred in aligned(manifest[split], read(path)):
                boxes = [item[:4] for item in pred if item[4] >= threshold]
                if split == "dev_spot":
                    slots = maximum_cardinality_iou_assignment(
                        [[box_iou(box, target) for target in row["boxes"]] for box in boxes], .50)
                else:
                    slots = []
                categories = {key: [] for key in classifiers}
                if boxes:
                    with Image.open(row["path"]) as opened:
                        image = ImageOps.exif_transpose(opened).convert("RGB")
                    w, h = image.size
                    for box in boxes:
                        x0, y0, x1, y1 = box
                        pixels = (round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))
                        for key, classifier in classifiers.items():
                            _, _, label = classifier.classify_crop(classifier.classifier_crop(image, pixels))
                            categories[key].append(label)
                for key, labels in categories.items():
                    count = report[key]
                    if split == "dev_spot":
                        count["spot_boxes"] += len(row["boxes"])
                        count["localized_iou50"] += len(slots)
                        count["localized_and_named_stain"] += sum(labels[i] == stain for i, _, _ in slots)
                        count["localized_review"] += sum(labels[i] == "Unknown / Needs Review" for i, _, _ in slots)
                    else:
                        count["clean_images"] += 1
                        count["clean_any_candidate"] += bool(labels)
                        count["clean_named_stain"] += stain in labels
                        count["clean_any_named"] += any(label != "Unknown / Needs Review" for label in labels)
        results[name] = {"detector_threshold": threshold, "classifiers": report}
    output = {
        "scope": "Still-image development; FabricSpot's broad spot class is used as a stain proxy. "
                 "Unmatched positive-image proposals do not establish precision. "
                 "Clean rolls were used to select the detector thresholds.",
        "models": results,
    }
    (ROOT / "named_spot_pipeline.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
