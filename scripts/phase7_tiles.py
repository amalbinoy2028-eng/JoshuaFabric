"""Compare full-frame and overlapping Nano inference on Phase 6 development data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.ops import box_convert, nms

from live_inspection import Phase4NanoInspector
from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from prepare_phase5_pair import sha256
from score_phase6_grouped import aligned, read, score

ROOT = Path("runs/phase7")
OLD = Path("runs/phase6_rolls")
BASE = OLD / "stain_pattern/epoch1.pt"
C2 = Path("models/experiments/classifier_c2_d0_resume36/best.pt")


def windows(width, height):
    """Cover each axis with two crops and about 25% overlap."""
    tile_w = max(1, round(width / 1.75))
    tile_h = max(1, round(height / 1.75))
    return [(x, y, x + tile_w, y + tile_h)
            for y in sorted({0, height - tile_h}) for x in sorted({0, width - tile_w})]


def load_nano(checkpoint):
    return Phase4NanoInspector("cuda", checkpoint, Path("downloads/rf-detr-nano.pth"), C2, 0, True)


@torch.inference_mode()
def predict(inspector, image, tiled):
    w, h = image.size
    views = [(0, 0, w, h)] + (windows(w, h) if tiled else [])
    resized = np.stack([np.asarray(image.crop(v).resize((384, 384), Image.Resampling.BILINEAR))
                        for v in views])
    tensor = torch.from_numpy(resized).to(inspector.device).permute(0, 3, 1, 2).float() / 255
    output = inspector.model((tensor - inspector.mean) / inspector.std)
    boxes = box_convert(output["pred_boxes"], "cxcywh", "xyxy").clamp(0, 1)
    scores = output["pred_logits"][..., 0].sigmoid()
    bounds = boxes.new_tensor(views)
    offsets = bounds[:, [0, 1, 0, 1]]
    sides = (bounds[:, 2:] - bounds[:, :2]).repeat(1, 2)
    mapped = ((boxes * sides[:, None]) + offsets[:, None]) / boxes.new_tensor([w, h, w, h])
    modes = {"full": (mapped[0], scores[0])}
    if tiled:
        modes.update(tiles=(mapped[1:].reshape(-1, 4), scores[1:].flatten()),
                     fusion=(mapped.reshape(-1, 4), scores.flatten()))
    result = {}
    for key, (coords, conf) in modes.items():
        keep = nms(coords, conf, .50)[:20]
        result[key] = torch.cat((coords[keep], conf[keep, None]), dim=1).cpu().tolist()
    return result


def diagnose(rows, preds, threshold, out):
    counts = Counter()
    output = []
    levels = (.10, .25, .50, .75)
    recall = Counter()
    for row, boxes in aligned(rows, preds):
        truth = row["boxes"]
        matrix = [[box_iou(p[:4], t) for t in truth] for p in boxes]
        keep = [i for i, p in enumerate(boxes) if p[4] >= threshold]
        visible = [matrix[i] for i in keep]
        for iou in levels:
            recall[str(iou)] += len(maximum_cardinality_iou_assignment(visible, iou))
        matched = {j for _, j, _ in maximum_cardinality_iou_assignment(visible, .50)}
        for j, box in enumerate(truth):
            if j in matched:
                category = "matched"
            elif any(p[j] >= .50 for p in visible):
                category = "one prediction shared by multiple truths"
            elif any(p[j] >= .50 for p in matrix):
                category = "below confidence cutoff"
            elif any(p[j] >= .10 for p in matrix):
                category = "overlap below IoU .50"
            else:
                category = "no nearby post-NMS top-20 proposal"
            counts[category] += 1
            if category != "matched":
                output.append({"path": row["path"], "truth": box, "pred": boxes,
                               "category": category})
    (out / "misses.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return {"ious": dict(recall), "categories": dict(counts), "truths": sum(counts.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--name", default="phase6")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--diagnosis-only", action="store_true")
    args = parser.parse_args()
    out = ROOT / "inference_experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(OLD / "stain_pattern_manifest.json")
    splits = ("dev_spot", "dev_clean_hardneg", "dev_positive")
    prior = read(OLD / "candidate_selection.json")
    if sha256(BASE) != prior["sha256"]:
        raise ValueError("Phase 6 reference checkpoint hash changed")
    if args.diagnosis_only:
        rows = manifest["dev_spot"]
        actual = diagnose(rows, read(OLD / "stain_pattern/predictions/epoch1_dev_spot.json"),
                          prior["scores"]["threshold"], out)
        if actual["ious"]["0.5"] != prior["scores"]["iou50"]:
            raise ValueError("Stored Phase 6 recall did not reproduce")
        (out / "diagnosis.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")
        print(actual, flush=True)
        return
    model = load_nano(args.checkpoint)
    tiled = not args.full_only
    modes = ("full", "tiles", "fusion") if tiled else ("full",)
    collected = {mode: {} for mode in modes}
    times = {}
    torch.cuda.reset_peak_memory_stats()
    predict(model, Image.new("RGB", (768, 768)), tiled)
    for split in splits:
        rows = manifest[split]
        started = time.perf_counter()
        for mode in modes:
            collected[mode][split] = []
        for i, row in enumerate(rows):
            with Image.open(row["path"]) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            pred = predict(model, image, tiled)
            for mode in modes:
                collected[mode][split].append({"sha": row["sha"], "pred": pred[mode]})
            if (i + 1) % 100 == 0:
                print(split, i + 1, len(rows), flush=True)
        times[split] = (time.perf_counter() - started) * 1000 / len(rows)
    (out / "predictions.json").write_text(json.dumps(collected, separators=(",", ":")), encoding="utf-8")
    summary = {"checkpoint_sha256": sha256(args.checkpoint), "ms_per_image_by_split": times,
               "peak_cuda_mb": torch.cuda.max_memory_allocated() / 1e6, "modes": {}}
    for mode, data in collected.items():
        aligned_rows = {s: list(aligned(manifest[s], data[s])) for s in splits}
        results = {}
        for budget in (1, 3, 7):
            metrics = score(aligned_rows["dev_clean_hardneg"], aligned_rows["dev_spot"], budget)
            metrics["broad"] = score(aligned_rows["dev_clean_hardneg"], aligned_rows["dev_positive"],
                                     budget, metrics["threshold"])
            results[budget] = metrics
        summary["modes"][mode] = results
    (out / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["modes"], indent=2), flush=True)


if __name__ == "__main__":
    main()
