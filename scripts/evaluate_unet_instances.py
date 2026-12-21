"""Validation-focused U-Net instance metrics on original image coordinates.

Ground truth comes only from real raster masks in the supplied manifest. The
evaluator stitches overlapping tile probabilities before connected components,
then matches proposals one-to-one against connected components in the masks.
No padded classifier crop windows are used as detection ground truth.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import psutil

from localization_geometry import box_iou as shared_box_iou
from localization_geometry import maximum_cardinality_iou_assignment, tile_windows
from train_supervised import MEAN, STD, make_model


TOP_K = (1, 5, 10, 20)
IOU_THRESHOLDS = (0.25, 0.50)
TILE_SIZE = 256
TILE_STEP = 192
MIN_PROPOSAL_AREA = 8


def read_images(manifest):
    grouped = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            item = grouped.setdefault(row["path"], {"source": row["dataset"], "masks": set()})
            if item["source"] != row["dataset"]:
                raise ValueError(f"One image has multiple source labels: {row['path']}")
            item["masks"].update(json.loads(row["masks"]))
    return grouped


def ground_truth(mask_paths, size):
    width, height = size
    union = np.zeros((height, width), dtype=np.uint8)
    instances = []
    for raw_path in sorted(mask_paths):
        with Image.open(raw_path) as source:
            if source.size != size:
                raise ValueError(f"Mask/image size mismatch: {raw_path}: {source.size} != {size}")
            mask = np.asarray(source.convert("L")) > 0
        union |= mask.astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8)
        for label in range(1, count):
            x, y, box_width, box_height, area = map(int, stats[label])
            component = labels == label
            instances.append({"box": (x, y, x + box_width, y + box_height),
                              "area": area, "mask": component})
    return union.astype(bool), instances


def infer_heat(model, image, device, batch_size):
    width, height = image.size
    side = min(TILE_SIZE, width, height)
    windows = tile_windows(width, height, side, max(1, side * 3 // 4))
    heat = np.zeros((height, width), dtype=np.float32)
    tile_tensors = []
    for box in windows:
        tile = image.crop(box).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(tile, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tile_tensors.append((box, (tensor - MEAN) / STD))
    with torch.inference_mode():
        for offset in range(0, len(tile_tensors), batch_size):
            batch = tile_tensors[offset:offset + batch_size]
            inputs = torch.stack([tensor for _, tensor in batch]).to(device)
            output = model(inputs).sigmoid().float().cpu().numpy()[:, 0]
            for (box, _), prediction in zip(batch, output, strict=True):
                x0, y0, x1, y1 = box
                resized = cv2.resize(prediction, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                np.maximum(heat[y0:y1, x0:x1], resized, out=heat[y0:y1, x0:x1])
    return heat


def boxes_from_heat(heat, cutoff):
    binary = (heat > cutoff).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area < MIN_PROPOSAL_AREA:
            continue
        scores = heat[labels == index]
        candidates.append({"box": (x, y, x + width, y + height), "area": area,
                           "mean_score": float(scores.mean()), "peak_score": float(scores.max()),
                           "mask": labels == index})
    candidates.sort(key=lambda item: (-item["mean_score"], -item["peak_score"], -item["area"],
                                      item["box"][1], item["box"][0]))
    return binary.astype(bool), candidates


def box_iou(a, b):
    return shared_box_iou(a, b)


def match_count(predictions, truths, cutoff):
    if not predictions or not truths:
        return 0
    overlaps = np.asarray([[box_iou(pred["box"], truth["box"]) for truth in truths]
                           for pred in predictions], dtype=np.float64)
    return len(maximum_cardinality_iou_assignment(overlaps, cutoff))


def mask_counts(prediction, truth):
    return (int(np.logical_and(prediction, truth).sum()),
            int(np.logical_and(prediction, ~truth).sum()),
            int(np.logical_and(~prediction, truth).sum()))


def save_gallery(image, heat, binary, truths, predictions, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    colors = np.zeros_like(rgb)
    colors[..., 0] = np.clip(heat, 0, 1) * 255
    colors[..., 1] = binary.astype(np.float32) * 125
    blended = (0.55 * rgb + 0.45 * colors).clip(0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended)
    draw = ImageDraw.Draw(overlay)
    for truth in truths:
        draw.rectangle(truth["box"], outline="#00ffff", width=2)
    for index, proposal in enumerate(predictions[:20], 1):
        draw.rectangle(proposal["box"], outline="#ff3b30", width=2)
        draw.text((proposal["box"][0], max(0, proposal["box"][1] - 12)), str(index),
                  fill="white", stroke_width=1, stroke_fill="black")
    overlay.save(directory / f"{stem}_overlay.jpg", quality=92)
    Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255)).save(directory / f"{stem}_raw_heat.png")
    Image.fromarray(binary.astype(np.uint8) * 255).save(directory / f"{stem}_threshold_mask.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cutoff = float(checkpoint["threshold"])
    model = make_model(True, False)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    images = read_images(args.manifest)
    if not images:
        raise ValueError(f"Empty validation manifest: {args.manifest}")
    annotated_sources = {metadata["source"] for metadata in images.values() if metadata["masks"]}

    first_path = next(iter(images))
    with Image.open(first_path) as source:
        warm_image = source.convert("RGB")
    for _ in range(3):
        infer_heat(model, warm_image, device, args.batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    totals = defaultdict(lambda: {"images": 0, "instances": 0, "proposals": 0,
                                  "mask_tp": 0, "mask_fp": 0, "mask_fn": 0,
                                  "tiny_total": 0, "tiny_found_025": 0,
                                  "merge_predictions": 0, "split_extras": 0})
    records, latency_ms = [], []
    gallery_written = defaultdict(int)
    for index, (path, metadata) in enumerate(sorted(images.items()), 1):
        with Image.open(path) as source:
            image = source.convert("RGB")
        truth_mask, truths = ground_truth(metadata["masks"], image.size)
        started = time.perf_counter()
        heat = infer_heat(model, image, device, args.batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms.append((time.perf_counter() - started) * 1000)
        peak_rss = max(peak_rss, process.memory_info().rss)
        binary, proposals = boxes_from_heat(heat, cutoff)
        source_key = metadata["source"]
        scored_domains = (["ALL"] if source_key in annotated_sources else []) + [source_key]
        for domain in scored_domains:
            total = totals[domain]
            total["images"] += 1
            total["proposals"] += len(proposals)
            if source_key not in annotated_sources:
                continue
            total["instances"] += len(truths)
            tp, fp, fn = mask_counts(binary, truth_mask)
            total["mask_tp"] += tp
            total["mask_fp"] += fp
            total["mask_fn"] += fn
            tiny = [truth for truth in truths if truth["area"] <= 64]
            total["tiny_total"] += len(tiny)
            total["tiny_found_025"] += match_count(proposals, tiny, 0.25)
            for proposal in proposals:
                if sum(box_iou(proposal["box"], truth["box"]) >= 0.25 for truth in truths) >= 2:
                    total["merge_predictions"] += 1
            for truth in truths:
                total["split_extras"] += max(0, sum(box_iou(proposal["box"], truth["box"]) >= 0.25
                                                     for proposal in proposals) - 1)

        metrics = {"path": path, "source": source_key, "truth_instances": len(truths),
                   "proposals": len(proposals), "truth_areas": [item["area"] for item in truths]}
        for k in TOP_K:
            selected = proposals[:k]
            metrics[f"recall_at_{k}_iou025"] = match_count(selected, truths, 0.25)
            metrics[f"recall_at_{k}_iou050"] = match_count(selected, truths, 0.50)
        records.append(metrics)

        if gallery_written[source_key] < 3 and truths:
            matched = match_count(proposals[:20], truths, 0.25)
            # Keep one high-recall example, one miss, and one fragmented case where available.
            if matched == len(truths) or matched == 0 or len(proposals) >= 10:
                stem = f"{source_key}_{gallery_written[source_key] + 1:02d}"
                save_gallery(image, heat, binary, truths, proposals, args.output_dir / "gallery", stem)
                gallery_written[source_key] += 1
        if index % 100 == 0:
            print(f"Evaluated {index}/{len(images)} validation images", flush=True)

    report = {
        "split": "development validation only",
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "cutoff": cutoff,
        "tile": {"side_max": TILE_SIZE, "step": TILE_STEP, "stitching": "pixelwise maximum before threshold/components"},
        "component_filter": {"min_area_pixels": MIN_PROPOSAL_AREA},
        "ground_truth": "connected components from original raster masks; no padded classifier crops; mask dimensions verified",
        "matching": "one-to-one maximum valid pair count, then maximum IoU, on original-coordinate boxes",
        "tiny_instance_definition": "ground-truth mask component area <=64 pixels",
        "limits": ["Connected components in a raster mask are used as instances; touching labels in one mask may be merged.",
                   "Unannotated defects cannot be identified from this manifest.",
                   "This report is validation evidence and does not open the test split."],
        "images": len(images),
        "annotation_coverage": {
            "scored_sources_with_raster_masks": sorted(annotated_sources),
            "sources_without_raster_masks_excluded_from_false_alarm_scoring": sorted(
                {metadata["source"] for metadata in images.values()} - annotated_sources),
            "rule": "The ALL localization/mask metrics include only source domains with real raster masks. Sources with no masks remain visible as proposal counts but are not treated as clean negatives.",
        },
        "runtime": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "batch_size": args.batch,
            "warmup_images": 1,
            "warmup_passes": 3,
            "scope": "warmed tiling, tensor preprocessing, and U-Net forward pass; excludes image decode and downstream classifier",
            "p50_ms_per_image": float(np.percentile(latency_ms, 50)),
            "p95_ms_per_image": float(np.percentile(latency_ms, 95)),
            "peak_process_rss_mib": peak_rss / 2**20,
            "peak_gpu_allocated_mib": (torch.cuda.max_memory_allocated(device) / 2**20
                                        if device.type == "cuda" else None),
        },
        "domains": {},
        "per_image": records,
    }
    for domain, raw in totals.items():
        domain_metrics = dict(raw)
        domain_metrics["annotation_status"] = (
            "scored_with_raster_masks" if domain == "ALL" or domain in annotated_sources
            else "no_raster_masks_available; not scored as clean negatives")
        for k in TOP_K:
            for iou in IOU_THRESHOLDS:
                name = f"recall_at_{k}_iou{int(iou * 100):03d}"
                found = sum(row[name] for row in records if domain == "ALL" or row["source"] == domain)
                domain_metrics[name] = {"found": found, "total_instances": raw["instances"],
                                        "recall": found / max(1, raw["instances"])}
        domain_metrics["mean_proposals_per_image"] = raw["proposals"] / max(1, raw["images"])
        domain_metrics["pixel_dice"] = 2 * raw["mask_tp"] / max(1, 2 * raw["mask_tp"] + raw["mask_fp"] + raw["mask_fn"])
        domain_metrics["pixel_iou"] = raw["mask_tp"] / max(1, raw["mask_tp"] + raw["mask_fp"] + raw["mask_fn"])
        domain_metrics["tiny_recall_iou025"] = raw["tiny_found_025"] / max(1, raw["tiny_total"])
        report["domains"][domain] = domain_metrics
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
