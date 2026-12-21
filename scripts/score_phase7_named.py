"""Compare matched spot localization and C2 naming on development photos."""

from collections import Counter
import json

from PIL import Image, ImageOps

from live_inspection import C2CropClassifier
from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from phase7_tiles import C2, OLD, ROOT
from score_phase6_grouped import aligned, read


def main():
    manifest = read(OLD / "stain_pattern_manifest.json")
    old = read(OLD / "matched_roll_alerts.json")
    training = read(ROOT / "evaluation/training_comparison.json")
    tiled = ROOT / "inference_experiments/phase6"
    tile_scores = read(tiled/"scores.json")["modes"]
    modes = read(tiled/"predictions.json")
    methods = {}
    for mode in ("full","tiles","fusion"):
        methods[f"reference_{mode}"] = (modes[mode],tile_scores[mode]["7"]["threshold"])
    for name in ("control","small_spot"):
        jobs = {split:read(ROOT/"training"/name/"predictions"/f"epoch1_{split}.json")
                for split in ("dev_spot","dev_clean_hardneg")}
        methods[name] = (jobs,training["scores"][name]["threshold"])
    methods["mobile"] = ({split:read(OLD/"mobile"/f"{split}_predictions.json")
                          for split in ("dev_spot","dev_clean_hardneg")},
                         old["Frozen Mobile"]["0.05"]["threshold"])
    classifier = C2CropClassifier("cuda",C2)
    outputs = {}
    for method,(predictions,threshold) in methods.items():
        counts = Counter()
        for split in ("dev_spot","dev_clean_hardneg"):
            for row, proposals in aligned(manifest[split],predictions[split]):
                selected = [p[:4] for p in proposals if p[4] >= threshold]
                truth = row["boxes"]
                matches = maximum_cardinality_iou_assignment(
                    [[box_iou(p,t) for t in truth] for p in selected], .50)
                if split == "dev_spot":
                    counts["spot_targets"] += len(truth)
                    counts["localized_iou50"] += len(matches)
                    indices = [i for i,_,_ in matches]
                else:
                    counts["clean_images"] += 1
                    counts["clean_proposal_frames"] += bool(selected)
                    indices = list(range(len(selected)))
                if not indices:
                    continue
                with Image.open(row["path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                w,h=image.size
                labels=[]
                for i in indices:
                    p=tuple(round(a*b) for a,b in zip(selected[i],(w,h,w,h)))
                    _,_,label=classifier.classify_crop(classifier.classifier_crop(image,p))
                    labels.append(label)
                if split == "dev_spot":
                    counts["localized_and_named_stain"] += labels.count("stain/discolouration")
                    counts["localized_and_review"] += labels.count("Unknown / Needs Review")
                else:
                    counts["clean_stain_named_frames"] += "stain/discolouration" in labels
        outputs[method] = dict(counts)
        print(method,dict(counts),flush=True)
    (ROOT/"evaluation/named_development.json").write_text(json.dumps(outputs,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
