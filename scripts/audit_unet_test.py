"""Measure test-mask overlap by dataset and audit small defects and PatchCore misses."""

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train_supervised import Fabric, make_model, normalized


@torch.inference_mode()
def main():
    folder = Path("models/unet_final")
    records = list(csv.DictReader((folder / "test_manifest.csv").open(encoding="utf-8")))
    rows = [(row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
             int(row["label"]), row["dataset"]) for row in records]
    original = {r["path"]: r for r in csv.DictReader(Path("manifests/unet/test.csv").open(encoding="utf-8"))}
    prior = {r["path"] for r in csv.DictReader(
        Path("results/patchcore-refinement/final-test/predictions.csv").open(encoding="utf-8"))
             if r["label"] == "1" and r["calibrated_prediction"] == "0"}
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = make_model(True, False)
    model.load_state_dict(state["model"])
    model.cuda().eval()
    stats, profiles = defaultdict(Counter), defaultdict(Counter)
    covered, union = set(), set()
    for images, targets, indexes in DataLoader(Fabric(rows, True), batch_size=8):
        with torch.autocast("cuda"):
            prediction = model(normalized(images, "cuda")).sigmoid().cpu() > state["threshold"]
        truth = targets.bool()
        for i, index in enumerate(indexes.tolist()):
            row = records[index]
            source = original[row["path"]]
            profile = f'{source["dataset"]}/{source["roll_id"] or source["fabric"]}'
            expected, observed = truth[i], prediction[i]
            tp = int((expected & observed).sum())
            fp = int((~expected & observed).sum())
            fn = int((expected & ~observed).sum())
            area = tp + fn
            for ledger in (stats[row["dataset"]], profiles[profile]):
                ledger.update({"tp": tp, "fp": fp, "fn": fn, "tiles": 1, "small_positive_tiles": int(0 < area <= 256),
                               "small_tiles_hit": int(0 < area <= 256 and tp > 0), "normal_tiles": int(area == 0),
                               "normal_tiles_flagged": int(area == 0 and fp > 0)})
            if area and row["path"] in prior:
                union.add(row["path"])
                if tp:
                    covered.add(row["path"])
    for ledger in (stats, profiles):
        for counts in ledger.values():
            tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
            counts["dice"] = 2*tp / max(1, 2*tp+fp+fn)
            counts["iou"] = tp / max(1, tp+fp+fn)
    report = {"per_dataset": stats, "per_fabric_profile": profiles,
              "small_definition": "At most 256 labelled pixels per 256x256 tile",
              "patchcore_missed_with_valid_mask": len(union),
              "unet_intersected_annotated_pixels_on_patchcore_misses": len(covered),
              "scope": "An intersection shows that U-Net highlighted some defect pixels. It does not establish a correct full region."}
    (folder / "detailed_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
