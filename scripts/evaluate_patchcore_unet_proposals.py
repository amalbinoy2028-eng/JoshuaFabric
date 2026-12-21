"""Compare frozen PatchCore, U-Net, and their union on common validation images."""

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluate_localization_geometry import annotations_for, read_manifest, source_for
from localization_geometry import box_iou, maximum_cardinality_iou_assignment, tile_windows
from patchcore import channels_last, load_model, transform_for
from train_supervised import MEAN, STD, make_model


TOP_K = (1, 5, 10, 20)
IOU_CUTS = (0.25, 0.50)
MIN_AREA = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


def match_count(proposals, truths, cutoff):
    if not proposals or not truths:
        return 0
    matrix = np.asarray([[box_iou(pred["box"], gold["box"]) for gold in truths]
                         for pred in proposals], dtype=np.float64)
    return len(maximum_cardinality_iou_assignment(matrix, cutoff))


def components(binary, scores):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    found = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area < MIN_AREA:
            continue
        values = scores[labels == label]
        found.append({"box": (x, y, x + width, y + height), "area": area,
                      "mean_score": float(values.mean()), "peak_score": float(values.max())})
    found.sort(key=lambda row: (-row["mean_score"], -row["peak_score"], -row["area"],
                                row["box"][1], row["box"][0]))
    return found


def infer_pair(unet, patchcore, patch_transform, image, device, batch_size, pc_memory_format):
    width, height = image.size
    side = min(256, width, height)
    windows = tile_windows(width, height, side, max(1, side * 3 // 4))
    unet_heat = np.zeros((height, width), dtype=np.float32)
    patch_heat = np.zeros((height, width), dtype=np.float32)
    global_score = -float("inf")
    unet_tiles, pc_tiles = [], []
    for box in windows:
        tile = image.crop(box)
        resized = tile.resize((256, 256), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        unet_tiles.append((box, (tensor - MEAN) / STD))
        pc_tiles.append((box, patch_transform(tile)))
    with torch.inference_mode():
        for offset in range(0, len(windows), batch_size):
            batch_boxes = windows[offset:offset + batch_size]
            u_inputs = torch.stack([item[1] for item in unet_tiles[offset:offset + batch_size]]).to(device)
            p_inputs = torch.stack([item[1] for item in pc_tiles[offset:offset + batch_size]]).to(
                device, memory_format=pc_memory_format)
            u_predictions = unet(u_inputs).sigmoid().float().cpu().numpy()[:, 0]
            p_predictions = patchcore(p_inputs)
            p_maps = p_predictions.anomaly_map[:, 0].float().cpu().numpy()
            p_scores = p_predictions.pred_score.float().cpu().numpy()
            global_score = max(global_score, float(p_scores.max()))
            for box, u_map, p_map in zip(batch_boxes, u_predictions, p_maps, strict=True):
                x0, y0, x1, y1 = box
                size = (x1 - x0, y1 - y0)
                u_resized = cv2.resize(u_map, size, interpolation=cv2.INTER_LINEAR)
                p_resized = cv2.resize(p_map, size, interpolation=cv2.INTER_LINEAR)
                np.maximum(unet_heat[y0:y1, x0:x1], u_resized, out=unet_heat[y0:y1, x0:x1])
                np.maximum(patch_heat[y0:y1, x0:x1], p_resized, out=patch_heat[y0:y1, x0:x1])
    return unet_heat, patch_heat, global_score, windows


def save_example(image, unet_heat, patch_heat, unet_binary, patch_binary, combined_binary,
                 truths, proposals, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    base = image.copy()
    draw = ImageDraw.Draw(base)
    for truth in truths:
        draw.rectangle(truth["box"], outline="white", width=3)
    for index, item in enumerate(proposals[:20], 1):
        draw.rectangle(item["box"], outline="#ff3b30", width=2)
        draw.text((item["box"][0], max(0, item["box"][1] - 12)), str(index),
                  fill="white", stroke_width=1, stroke_fill="black")
    base.save(out / f"{stem}_overlay.png")
    for name, heat in (("unet_heat", unet_heat), ("patchcore_heat", patch_heat)):
        normalized = heat / max(1e-8, float(np.percentile(heat, 99.5)))
        cv2.imwrite(str(out / f"{stem}_{name}.png"),
                    cv2.applyColorMap(np.uint8(np.clip(normalized, 0, 1) * 255), cv2.COLORMAP_TURBO))
    for name, mask in (("unet_mask", unet_binary), ("patchcore_mask", patch_binary),
                       ("union_mask", combined_binary)):
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{stem}_{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Common C2 development validation manifest")
    parser.add_argument("--unet-checkpoint", type=Path, required=True)
    parser.add_argument("--patchcore-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    groups, crop_count = read_manifest(args.manifest)
    if not groups:
        raise ValueError(f"Empty manifest: {args.manifest}")
    unet_state = torch.load(args.unet_checkpoint, map_location="cpu", weights_only=True)
    unet = make_model(True, False)
    unet.load_state_dict(unet_state["model"], strict=True)
    unet.eval().to(device)
    patchcore, pc_config = load_model(args.patchcore_checkpoint, device)
    patch_transform = transform_for(pc_config)
    pc_memory_format = (torch.channels_last if channels_last(pc_config, device)
                        else torch.contiguous_format)
    thresholds_path = args.patchcore_checkpoint.with_name("thresholds.json")
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    pc_global_cutoff = float(thresholds["global"])
    pc_pixel_cutoff = float(thresholds["pixel"])
    unet_cutoff = float(unet_state["threshold"])

    warm_path = next(iter(groups))
    with Image.open(warm_path) as source:
        warm_image = source.convert("RGB")
    for _ in range(3):
        infer_pair(unet, patchcore, patch_transform, warm_image, device, args.batch, pc_memory_format)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    accumulator = {name: defaultdict(lambda: {str(k): {str(iou): {"tp": 0, "targets": 0}
                                                          for iou in IOU_CUTS} for k in TOP_K})
                   for name in ("unet", "patchcore", "unet_plus_patchcore")}
    totals = {name: defaultdict(lambda: {"images": 0, "targets": 0, "proposals": 0,
                                          "small_targets": 0, "small_found20_iou025": 0,
                                          "merges": 0, "split_extras": 0})
              for name in ("unet", "patchcore", "unet_plus_patchcore")}
    per_image, latency_ms, gallery_counts = [], [], defaultdict(int)
    for index, (path, crop_rows) in enumerate(groups.items(), 1):
        with Image.open(path) as source:
            image = source.convert("RGB")
        truths = annotations_for(path, image.size)
        started = time.perf_counter()
        unet_heat, patch_heat, pc_score, windows = infer_pair(
            unet, patchcore, patch_transform, image, device, args.batch, pc_memory_format)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms.append((time.perf_counter() - started) * 1000)
        unet_binary = unet_heat > unet_cutoff
        pc_binary = (patch_heat > pc_pixel_cutoff) & (pc_score > pc_global_cutoff)
        combined_score = np.maximum(unet_heat / max(unet_cutoff, 1e-8),
                                    patch_heat / max(pc_pixel_cutoff, 1e-8))
        combined_binary = unet_binary | pc_binary
        candidates = {
            "unet": components(unet_binary, unet_heat / max(unet_cutoff, 1e-8)),
            "patchcore": components(pc_binary, patch_heat / max(pc_pixel_cutoff, 1e-8)),
            "unet_plus_patchcore": components(combined_binary, combined_score),
        }
        image_results = {"path": path, "source": source_for(path),
                         "targets": len(truths), "unet_proposals": len(candidates["unet"]),
                         "patchcore_proposals": len(candidates["patchcore"]),
                         "union_proposals": len(candidates["unet_plus_patchcore"]),
                         "patchcore_max_tile_score": pc_score, "patchcore_global_threshold_pass": pc_score > pc_global_cutoff,
                         "tile_count": len(windows)}
        for model_name, proposals in candidates.items():
            source = image_results["source"]
            for domain in ("ALL", source):
                total = totals[model_name][domain]
                total["images"] += 1
                total["targets"] += len(truths)
                total["proposals"] += len(proposals)
                small = [target for target in truths
                         if (target["box"][2] - target["box"][0]) *
                            (target["box"][3] - target["box"][1]) <= 256]
                total["small_targets"] += len(small)
                total["small_found20_iou025"] += match_count(proposals[:20], small, 0.25)
                for proposal in proposals[:20]:
                    if sum(overlap(proposal["box"], target["box"]) >= 0.10 for target in truths) >= 2:
                        total["merges"] += 1
                for target in truths:
                    total["split_extras"] += max(0, sum(overlap(proposal["box"], target["box"]) >= 0.25
                                                               for proposal in proposals[:20]) - 1)
                for k in TOP_K:
                    for iou in IOU_CUTS:
                        metrics = accumulator[model_name][domain][str(k)][str(iou)]
                        metrics["tp"] += match_count(proposals[:k], truths, iou)
                        metrics["targets"] += len(truths)
        for model_name, proposals in candidates.items():
            image_results[f"{model_name}_top20_recall_iou025"] = (
                match_count(proposals[:20], truths, 0.25) / max(1, len(truths)))
        per_image.append(image_results)
        if gallery_counts[image_results["source"]] < 2 and truths:
            if match_count(candidates["unet_plus_patchcore"][:20], truths, 0.25) < len(truths):
                save_example(image, unet_heat, patch_heat, unet_binary, pc_binary, combined_binary,
                             truths, candidates["unet_plus_patchcore"], args.output_dir / "gallery",
                             f"{image_results['source']}_{gallery_counts[image_results['source']] + 1:02d}")
                gallery_counts[image_results["source"]] += 1
        if index % 50 == 0:
            print(f"Evaluated {index}/{len(groups)} validation images", flush=True)

    report = {
        "split": "common development validation; no test manifest read",
        "manifest": str(args.manifest), "crop_windows": crop_count, "images": len(groups),
        "unet_checkpoint": str(args.unet_checkpoint), "unet_sha256": digest(args.unet_checkpoint),
        "patchcore_checkpoint": str(args.patchcore_checkpoint),
        "patchcore_sha256": digest(args.patchcore_checkpoint),
        "annotation_match": "original sidecar boxes/polygons; one-to-one maximum valid pair count, then maximum IoU",
        "top_k": list(TOP_K), "iou_cutoffs": list(IOU_CUTS), "component_min_area": MIN_AREA,
        "tile": {"max_side": 256, "step_fraction": 0.75,
                 "stitching": "pixelwise maximum per model before thresholding and component extraction"},
        "frozen_thresholds": {"unet": unet_cutoff, "patchcore_global": pc_global_cutoff,
                              "patchcore_pixel": pc_pixel_cutoff},
        "proposal_ranking": "mean normalized heat in each component, then peak and area",
        "small_box_definition": "original annotation bounding-box area <=256 pixels",
        "limits": ["PatchCore global threshold was calibrated in prior development and is reused as frozen control.",
                   "PatchCore pixel maps and U-Net probabilities use different score scales; maps are normalized by their frozen thresholds for union ranking.",
                   "Unmatched proposals are candidate alarms, not confirmed false positives where annotations may be incomplete.",
                   "Precision/F1 are unavailable until the tested image regions are verified exhaustively annotated.",
                   "No actual raster masks are used in the C2 sidecar validation manifest."],
        "precision_f1": {"status": "UNAVAILABLE pending exhaustive annotation audit",
                         "precision": None, "f1": None},
        "models": {},
        "runtime": {"gpu_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "batch_size": args.batch, "warmup": "three passes over the first validation image; timed per-image wall time includes tiling, preprocessing, and both model forwards",
                    "p50_ms_per_image": float(np.percentile(latency_ms, 50)),
                    "p95_ms_per_image": float(np.percentile(latency_ms, 95))},
        "per_image": per_image,
    }
    for model_name in candidates:
        report["models"][model_name] = {}
        for domain, raw in totals[model_name].items():
            result = dict(raw)
            result["mean_proposals_per_image"] = raw["proposals"] / max(1, raw["images"])
            result["small_recall_top20_iou025"] = raw["small_found20_iou025"] / max(1, raw["small_targets"])
            for k in TOP_K:
                for iou in IOU_CUTS:
                    counts = accumulator[model_name][domain][str(k)][str(iou)]
                    result.setdefault("recall", {})[str(k)] = result.get("recall", {}).get(str(k), {})
                    result["recall"][str(k)][str(iou)] = {
                        **counts, "recall": counts["tp"] / max(1, counts["targets"]),
                        "precision": None, "f1": None}
            report["models"][model_name][domain] = result
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(groups), "models": report["models"],
                      "p50_ms": report["runtime"]["p50_ms_per_image"],
                      "p95_ms": report["runtime"]["p95_ms_per_image"],
                      "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
