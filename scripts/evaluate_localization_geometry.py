"""Score frozen U-Net proposals against original source boxes, not crop windows.

This is a regression evaluation on historical test images. The detector cutoff
and component-size rule come from the packaged U-Net checkpoint and are not
retuned here. Pixel-mask metrics are limited to FabriD's polygon annotations.
"""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from inspect_fabric import Inspector, overlap
from localization_geometry import box_iou, maximum_cardinality_iou_assignment


CLASS_NAMES = ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"]
SOURCE_NAMES = {
    "BDFD9": ["DropStitch", "Hole", "Horizontal LineMark", "Knot", "Oil Spot",
              "Setup", "Slub", "Vertical LineMark", "Yarn Dust"],
    "TILDA_OBB_V1": ["Cut", "Foreign Object", "Hole", "Stain", "Thread Defect"],
    "FABRID_V5_CLEAN": ["Needle Mark", "Hole", "Missing Yarn", "Stain"],
}
CLASS_MAP = {
    "BDFD9": {4: 1},
    "TILDA_OBB_V1": {2: 0, 3: 1, 4: 2},
    "FABRID_V5_CLEAN": {1: 0, 2: 2, 3: 1},
}
TOP_K = (1, 5, 10, 20)
IOU_CUTS = (0.25, 0.50)


def source_for(path):
    text = str(path).lower().replace("\\", "/")
    if "/bdfd9_v3/" in text:
        return "BDFD9"
    if "/tilda-obb-v1/" in text:
        return "TILDA_OBB_V1"
    if "/fabrid-v5/" in text:
        return "FABRID_V5_CLEAN"
    raise ValueError(f"Unknown source for image: {path}")


def sidecar_path(image_path):
    path = Path(image_path)
    if path.parent.name.lower() != "images":
        raise ValueError(f"Expected source images/ folder: {image_path}")
    return path.parent.parent / "labels" / f"{path.stem}.txt"


def normalized_box(coords, width, height):
    values = [min(1.0, max(0.0, float(value))) for value in coords]
    if len(values) == 4:
        cx, cy, box_w, box_h = values
        box = ((cx - box_w / 2) * width, (cy - box_h / 2) * height,
               (cx + box_w / 2) * width, (cy + box_h / 2) * height)
        return box, None
    if len(values) >= 6 and len(values) % 2 == 0:
        points = [(values[index] * width, values[index + 1] * height)
                  for index in range(0, len(values), 2)]
        xs, ys = zip(*points, strict=True)
        return (min(xs), min(ys), max(xs), max(ys)), points
    raise ValueError(f"Unsupported YOLO annotation coordinate count: {len(coords)}")


def annotations_for(image_path, image_size):
    source = source_for(image_path)
    label_path = sidecar_path(image_path)
    if not label_path.is_file():
        raise FileNotFoundError(label_path)
    annotations = []
    width, height = image_size
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        class_id = int(fields[0])
        if class_id not in range(len(SOURCE_NAMES[source])):
            raise ValueError(f"Class id outside {source} taxonomy: {label_path}:{line_number}")
        box, polygon = normalized_box(fields[1:], width, height)
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Empty annotation box: {label_path}:{line_number}")
        annotation = {
            "box": tuple(map(float, box)), "source_class": SOURCE_NAMES[source][class_id],
            "class_id": CLASS_MAP[source].get(class_id, 3),
            "mask_polygon": polygon if source == "FABRID_V5_CLEAN" else None,
        }
        annotations.append(annotation)
    return annotations


def components_from_heat(heat, threshold):
    binary = (heat > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area < 8:
            continue
        component_mask = labels == index
        pixels = heat[component_mask]
        result.append({
            "box": (x, y, x + width, y + height), "area": area,
            "mean_score": float(pixels.mean()), "peak_score": float(pixels.max()),
            "label_id": index,
        })
    result.sort(key=lambda item: (-item["mean_score"], -item["peak_score"],
                                  -item["area"], item["box"][1], item["box"][0]))
    return result, labels, stats


def assignment(proposals, targets, cutoff):
    if not proposals or not targets:
        return []
    matrix = np.asarray([[box_iou(pred["box"], gold["box"]) for gold in targets]
                         for pred in proposals], dtype=np.float64)
    return maximum_cardinality_iou_assignment(matrix, cutoff)


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["path"]].append({
            "box": tuple(map(float, ast.literal_eval(row["crop"]))),
            "class_id": int(row["label"]), "source_class": row["source_class"],
        })
    return groups, len(rows)


def component_mask(component, labels):
    return labels == component["label_id"]


def dice_iou(pred, gold):
    intersection = int(np.logical_and(pred, gold).sum())
    pred_area, gold_area = int(pred.sum()), int(gold.sum())
    return {
        "dice": 2 * intersection / max(1, pred_area + gold_area),
        "iou": intersection / max(1, pred_area + gold_area - intersection),
    }


def draw_dashed(draw, box, fill, width=1, dash=10, gap=6):
    x0, y0, x1, y1 = map(int, box)
    for start in range(x0, x1, dash + gap):
        draw.line((start, y0, min(start + dash, x1), y0), fill=fill, width=width)
        draw.line((start, y1, min(start + dash, x1), y1), fill=fill, width=width)
    for start in range(y0, y1, dash + gap):
        draw.line((x0, start, x0, min(start + dash, y1)), fill=fill, width=width)
        draw.line((x1, start, x1, min(start + dash, y1)), fill=fill, width=width)


def save_gallery(image, heat, threshold, tiles, crop_windows, targets, proposals,
                 matches, classifications, output, stem):
    output.mkdir(parents=True, exist_ok=True)
    base = image.copy()
    draw = ImageDraw.Draw(base)
    for tile in tiles:
        draw_dashed(draw, tile, "#00e5ff", 1)
    for target in targets:
        x0, y0, x1, y1 = map(int, target["box"])
        draw.rectangle((x0, y0, x1, y1), outline="white", width=3)
        draw.text((x0, max(0, y0 - 14)), target["source_class"], fill="white",
                  stroke_width=1, stroke_fill="black")
    for window in crop_windows:
        draw.rectangle(tuple(map(int, window["box"])), outline="#ffd400", width=1)
    matched = {pred: target for pred, target, _ in matches}
    for index, proposal in enumerate(proposals[:20]):
        x0, y0, x1, y1 = map(int, proposal["box"])
        color = "#22ff55" if index in matched else "#ff3b30"
        draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
        label = f"{index + 1}:{proposal['mean_score']:.2f}"
        if index in classifications:
            class_id, confidence, accepted = classifications[index]
            label += f" {CLASS_NAMES[class_id]} {confidence:.2f}{'' if accepted else ' review'}"
        draw.text((x0, min(image.height - 12, y1)), label, fill=color,
                  stroke_width=1, stroke_fill="black")
    base.save(output / f"{stem}_overlay.png")
    image.save(output / f"{stem}_original.png")
    raw = np.uint8(np.clip(heat, 0, 1) * 255)
    cv2.imwrite(str(output / f"{stem}_heatmap.png"), cv2.applyColorMap(raw, cv2.COLORMAP_TURBO))
    cv2.imwrite(str(output / f"{stem}_threshold_mask.png"),
                np.uint8(heat > threshold) * 255)


def select_gallery_targets(records, gallery):
    candidates = [item for item in records if item["annotations"]]
    if not candidates:
        return {}
    selected = {}
    stains = [item for item in candidates if any(a["class_id"] == 1 for a in item["annotations"])]
    if stains:
        selected["tiny_stain"] = min(
            stains, key=lambda item: min((a["box"][2] - a["box"][0]) *
                                         (a["box"][3] - a["box"][1])
                                         for a in item["annotations"] if a["class_id"] == 1))
    threads = [item for item in candidates if any(a["class_id"] == 2 for a in item["annotations"])]
    if threads:
        def thin_score(item):
            boxes = [a["box"] for a in item["annotations"] if a["class_id"] == 2]
            return min(min((b[2] - b[0]) / max(1, b[3] - b[1]),
                           (b[3] - b[1]) / max(1, b[2] - b[0])) for b in boxes)
        selected["thin_thread"] = min(threads, key=thin_score)
    edge = []
    for item in candidates:
        w, h = item["size"]
        distance = min(min(a["box"][0], a["box"][1], w - a["box"][2], h - a["box"][3])
                       for a in item["annotations"])
        edge.append((distance / max(1, min(w, h)), item))
    selected["edge_defect"] = min(edge, key=lambda pair: pair[0])[1]
    nearby = []
    for item in candidates:
        boxes = [a["box"] for a in item["annotations"]]
        centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        distances = [np.hypot(a[0] - b[0], a[1] - b[1]) / max(1, np.hypot(*item["size"]))
                     for i, a in enumerate(centers) for b in centers[i + 1:]]
        if distances:
            nearby.append((min(distances), item))
    if nearby:
        selected["nearby_defects"] = min(nearby, key=lambda pair: pair[0])[1]
    boundary = []
    for item in candidates:
        distances = []
        for annotation in item["annotations"]:
            x0, y0, x1, y1 = annotation["box"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            distances.extend(abs(cx - tile[0]) for tile in item["tiles"] if tile[0] not in (0, item["size"][0] - 256))
            distances.extend(abs(cy - tile[1]) for tile in item["tiles"] if tile[1] not in (0, item["size"][1] - 256))
        if distances:
            boundary.append((min(distances), item))
    if boundary:
        selected["tile_boundary"] = min(boundary, key=lambda pair: pair[0])[1]
    result = {}
    for label, item in selected.items():
        result.setdefault(item["path"], []).append(label)
    return result


def clean_subset(path, limit, seed):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("dataset") == "KAGGLE" and row.get("label") == "0"
                and row.get("final_split") == "val" and Path(row["path"]).is_file()]
    groups = {}
    for row in rows:
        groups.setdefault(row.get("group_id") or row["filename"], row)
    candidates = list(groups.values())
    random.Random(seed).shuffle(candidates)
    return candidates[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/classifier_c2_unknown/test_manifest.csv"))
    parser.add_argument("--prior-json", type=Path,
                        help="Optional frozen old-protocol report for a same-split comparison")
    parser.add_argument("--unet-checkpoint", type=Path,
                        default=Path("artifacts/final/unet_resnet34_baseline.pt"))
    parser.add_argument("--classifier-checkpoint", type=Path,
                        default=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/experiments/localization_repro/corrected_geometry"))
    parser.add_argument("--clean-manifest", type=Path,
                        default=Path("audit/local/final_dataset_manifest.csv"))
    parser.add_argument("--clean-images", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, crop_count = read_manifest(args.manifest)
    inspector = Inspector(args.device, unet_checkpoint=args.unet_checkpoint,
                          classifier_checkpoint=args.classifier_checkpoint)
    threshold = float(inspector.thresholds[0])
    stats = {str(k): {str(iou): {"tp": 0, "targets": 0, "proposals": 0}
                      for iou in IOU_CUTS} for k in TOP_K}
    by_source = defaultdict(lambda: {str(k): {str(iou): {"tp": 0, "targets": 0, "proposals": 0}
                                                   for iou in IOU_CUTS} for k in TOP_K})
    by_class = defaultdict(lambda: {str(k): {str(iou): {"tp": 0, "targets": 0}
                                                  for iou in IOU_CUTS} for k in TOP_K})
    failure = Counter()
    per_instance = []
    actual_total = proposal_total = 0
    source_targets = Counter()
    padded_window_matches = {str(cutoff): {"matched": 0, "windows": 0}
                             for cutoff in IOU_CUTS}
    per_image = []
    predictions_for_gallery = {}
    mask_scores = []
    confusion = np.zeros((4, 4), dtype=np.int64)
    known_total = known_correct_accepted = unknown_total = unknown_reviewed = unknown_false_accept = 0
    started = time.perf_counter()

    for index, (path, crop_windows) in enumerate(manifest.items(), 1):
        with Image.open(path) as source_image:
            image = source_image.convert("RGB")
        targets = annotations_for(path, image.size)
        original_boxes, heat = inspector.propose(image)
        components, component_labels, component_stats = components_from_heat(heat, threshold)
        if sorted(item["box"] for item in components) != sorted(original_boxes):
            raise AssertionError(f"Corrected component extraction changed frozen U-Net proposals: {path}")
        actual_total += len(targets)
        source_targets[source_for(path)] += len(targets)
        known_total += sum(target["class_id"] != 3 for target in targets)
        unknown_total += sum(target["class_id"] == 3 for target in targets)
        for cutoff in IOU_CUTS:
            pairs = assignment(crop_windows, targets, cutoff)
            padded_window_matches[str(cutoff)]["matched"] += len(pairs)
            padded_window_matches[str(cutoff)]["windows"] += len(crop_windows)
        proposal_total += len(components)
        source = source_for(path)
        max_heat_by_target = []
        threshold_pixels_by_target = []
        touching_by_target = []
        for target in targets:
            x0, y0, x1, y1 = map(int, target["box"])
            region = heat[max(0, y0):min(image.height, y1), max(0, x0):min(image.width, x1)]
            max_heat_by_target.append(float(region.max()) if region.size else 0.0)
            threshold_pixels_by_target.append(int((region > threshold).sum()) if region.size else 0)
            x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)
            ids = component_labels[y0c:y1c, x0c:x1c]
            touching_by_target.append(set(int(value) for value in np.unique(ids) if value > 0))
        image_record = {"path": path, "source": source, "size": image.size,
                        "annotations": targets, "tiles": inspector.last_tiles,
                        "heat": heat, "components": components,
                        "component_labels": component_labels,
                        "crop_windows": crop_windows}
        for k in TOP_K:
            ranked = components[:k]
            for iou_cut in IOU_CUTS:
                pairs = assignment(ranked, targets, iou_cut)
                box = stats[str(k)][str(iou_cut)]
                box["tp"] += len(pairs)
                box["targets"] += len(targets)
                box["proposals"] += len(ranked)
                group = by_source[source][str(k)][str(iou_cut)]
                group["tp"] += len(pairs)
                group["targets"] += len(targets)
                group["proposals"] += len(ranked)
                for target in targets:
                    by_class[target["source_class"]][str(k)][str(iou_cut)]["targets"] += 1
                for _, target_id, _ in pairs:
                    by_class[targets[target_id]["source_class"]][str(k)][str(iou_cut)]["tp"] += 1
        pairs20 = assignment(components[:20], targets, 0.25)
        matched_pred = {pred: (target, iou) for pred, target, iou in pairs20}
        classified = {}
        for pred_id, (target_id, iou) in matched_pred.items():
            target = targets[target_id]
            predicted, confidence, _ = inspector.classify(image, components[pred_id]["box"])
            accepted = inspector.accepts(predicted, confidence)
            final = predicted if accepted else 3
            confusion[target["class_id"], final] += 1
            classified[pred_id] = (predicted, confidence, accepted)
            if target["class_id"] == 3:
                if not accepted:
                    unknown_reviewed += 1
                else:
                    unknown_false_accept += 1
            else:
                if accepted and predicted == target["class_id"]:
                    known_correct_accepted += 1
            polygon = target.get("mask_polygon")
            if polygon:
                gt = Image.new("1", image.size, 0)
                ImageDraw.Draw(gt).polygon(polygon, fill=1)
                pred_mask = component_mask(components[pred_id], component_labels)
                mask_scores.append(dice_iou(pred_mask, np.asarray(gt, dtype=bool)))

        matched_gold = {target for _, target, _ in pairs20}
        matched_target_to_pred = {target: pred for pred, target, _ in pairs20}
        for target_id, target in enumerate(targets):
            box_ious = [overlap(component["box"], target["box"]) for component in components]
            valid_all = [index for index, iou in enumerate(box_ious) if iou >= 0.25]
            ranked_best = max(range(len(box_ious)), key=box_ious.__getitem__) if box_ious else None
            base_record = {
                "path": path, "source": source, "annotation_index": target_id,
                "source_class": target["source_class"], "class_id": target["class_id"],
                "box_xyxy": list(target["box"]),
                "box_area_pixels": max(0.0, target["box"][2] - target["box"][0]) *
                                   max(0.0, target["box"][3] - target["box"][1]),
                "max_stitched_heat_in_box": max_heat_by_target[target_id],
                "frozen_threshold": threshold,
                "thresholded_pixels_in_box": threshold_pixels_by_target[target_id],
                "threshold_components_touching_box": len(touching_by_target[target_id]),
                "eligible_components_iou_at_least_0_25": len(valid_all),
                "best_component_rank_by_frozen_score": (ranked_best + 1 if ranked_best is not None else None),
                "best_component_iou": (box_ious[ranked_best] if ranked_best is not None else 0.0),
            }
            if target_id in matched_gold:
                pred_id = matched_target_to_pred[target_id]
                predicted, confidence, accepted = classified[pred_id]
                correct = (not accepted if target["class_id"] == 3 else
                           accepted and predicted == target["class_id"])
                category = ("localized_and_correctly_routed" if correct else
                            "localized_but_reviewed_or_misclassified")
                failure[category] += 1
                base_record.update({
                    "matched": True, "matched_proposal_rank": pred_id + 1,
                    "matched_proposal_box_xyxy": list(components[pred_id]["box"]),
                    "matched_iou": next(iou for pred, gold, iou in pairs20 if pred == pred_id and gold == target_id),
                    "predicted_class_id": predicted, "predicted_class": CLASS_NAMES[predicted],
                    "confidence": confidence, "accepted_as_supported": accepted,
                    "first_failed_step": None if correct else "classifier_or_review_gate",
                })
                per_instance.append(base_record)
                continue
            ids = touching_by_target[target_id]
            if max_heat_by_target[target_id] <= 0.0:
                first_failed_step = "no_positive_unthresholded_stitched_heat_in_gold_box"
            elif max_heat_by_target[target_id] < threshold:
                first_failed_step = "positive_heat_below_frozen_threshold"
            elif ids and all(component_stats[item, cv2.CC_STAT_AREA] < 8 for item in ids):
                first_failed_step = "thresholded_components_removed_by_8px_area_filter"
            else:
                if valid_all:
                    valid_top20 = [index for index in valid_all if index < 20]
                    if valid_top20:
                        first_failed_step = "one_to_one_match_conflict_with_another_truth"
                    else:
                        first_failed_step = "valid_component_dropped_by_top20_ranking"
                elif len(ids) > 1:
                    first_failed_step = "multiple_components_touch_gold_box_split_or_fragmented"
                elif ids:
                    first_failed_step = "component_touches_gold_but_iou_below_0_25"
                else:
                    first_failed_step = "thresholded_signal_not_overlapping_gold_box"
            failure[first_failed_step] += 1
            base_record.update({"matched": False, "matched_proposal_rank": None,
                                "first_failed_step": first_failed_step})
            per_instance.append(base_record)
        merge_ids = sum(1 for component in components[:20]
                        if sum(overlap(component["box"], target["box"]) >= 0.10
                               for target in targets) > 1)
        duplicate_ids = sum(1 for pred, component in enumerate(components[:20])
                            if pred not in matched_pred and any(
                                overlap(component["box"], targets[target]["box"]) >= 0.25
                                for target in matched_gold))
        failure["proposal_components_overlapping_multiple_gold_boxes"] += merge_ids
        failure["extra_top20_proposals_overlapping_already_matched_gold"] += duplicate_ids
        per_image.append({"path": path, "source": source, "targets": len(targets),
                          "proposals": len(components), "top20_matches_iou025": len(pairs20)})
        predictions_for_gallery[path] = (image_record, pairs20, classified)
        if index % 50 == 0:
            print(f"Scored {index}/{len(manifest)} source images", flush=True)

    elapsed = time.perf_counter() - started
    report = {
        "protocol": ("common development validation; thresholds and component filters were not tuned here"
                     if "val" in args.manifest.stem.lower() else
                     "historical regression diagnostic; thresholds and component filters were frozen before evaluation"),
        "manifest": str(args.manifest), "crop_windows": crop_count,
        "images": len(manifest), "original_source_annotations": actual_total,
        "annotation_counts_by_source": dict(source_targets),
        "source_annotation_quality": "All sidecar box/polygon rows were included. Annotation completeness for every visible flaw was not independently reviewed; unmatched predictions remain unadjudicated candidate alarms, not confirmed false positives.",
        "matching": "maximum valid one-to-one pairs at each IoU cutoff, then maximum total IoU; original source boxes, not padded classifier crop windows",
        "precision_f1": {
            "status": "UNAVAILABLE: annotation exhaustiveness has not been independently verified for every evaluated image",
            "precision": None, "f1": None,
            "reason": "Unmatched proposals are candidate alarms, not confirmed false positives where visible defects may be unannotated.",
        },
        "padded_window_geometry_audit": {
            cutoff: {**value, "recall_against_source_boxes": value["matched"] / max(1, value["windows"])}
            for cutoff, value in padded_window_matches.items()
        },
        "iou_cutoffs": list(IOU_CUTS), "top_k_per_image": list(TOP_K),
        "threshold": threshold, "minimum_component_pixels": 8,
        "full_component_count": proposal_total,
        "proposal_budget_metrics": {}, "by_source": {}, "by_source_class": {},
        "failure_diagnosis": dict(failure),
        "per_instance_failure_records": per_instance,
        "localized_classification": {
            "matching_cutoff": 0.25, "matching_proposal_budget": 20,
            "known_annotations_matched": known_total,
            "correct_and_accepted_known_over_matched": known_correct_accepted,
            "correct_and_accepted_known_rate_over_matched": known_correct_accepted / max(1, known_total),
            "unknown_annotations_matched": unknown_total,
            "unknown_routed_to_review": unknown_reviewed,
            "unknown_false_known_accepts": unknown_false_accept,
            "note": "Missed annotations are not counted as classification successes; test sources have historical development exposure.",
        },
        "matched_confusion_matrix_accept_as_review": confusion.tolist(),
        "fabriD_real_polygon_mask_metrics": {
            "matched_instances_with_real_polygons": len(mask_scores),
            "mean_dice": float(np.mean([item["dice"] for item in mask_scores])) if mask_scores else None,
            "mean_iou": float(np.mean([item["iou"] for item in mask_scores])) if mask_scores else None,
            "note": "Only actual FabriD V5 polygon annotations are scored as masks; box-only sources are excluded.",
        },
        "inference_wall_ms_per_image": elapsed * 1000 / max(1, len(manifest)),
        "per_image": per_image,
    }
    for k in TOP_K:
        report["proposal_budget_metrics"][str(k)] = {}
        for iou_cut in IOU_CUTS:
            value = stats[str(k)][str(iou_cut)]
            report["proposal_budget_metrics"][str(k)][str(iou_cut)] = {
                **value,
                "recall": value["tp"] / max(1, value["targets"]),
                "precision": None,
                "f1": None,
                "proposals_per_image": value["proposals"] / max(1, len(manifest)),
            }
    for source, values in by_source.items():
        report["by_source"][source] = {}
        for k, cutoffs in values.items():
            report["by_source"][source][k] = {}
            for cutoff, value in cutoffs.items():
                report["by_source"][source][k][cutoff] = {
                    **value, "recall": value["tp"] / max(1, value["targets"]),
                }
    for name, values in by_class.items():
        report["by_source_class"][name] = {}
        for k, cutoffs in values.items():
            report["by_source_class"][name][k] = {
                cutoff: {**value, "recall": value["tp"] / max(1, value["targets"])}
                for cutoff, value in cutoffs.items()
            }

    if args.prior_json is not None and args.prior_json.is_file():
        report["previous_padded_crop_window_protocol"] = json.loads(args.prior_json.read_text(encoding="utf-8"))
    gallery_records = []
    for item in per_image:
        record = predictions_for_gallery[item["path"]][0]
        gallery_records.append({"path": item["path"], "source": item["source"],
                                "size": record["size"], "annotations": record["annotations"],
                                "tiles": record["tiles"]})
    gallery = select_gallery_targets(gallery_records, {})
    gallery_root = args.output / "gallery"
    gallery_root.mkdir(parents=True, exist_ok=True)
    selected_gallery = []
    for path, labels in gallery.items():
        record, matches, classified = predictions_for_gallery[path]
        stem = Path(path).stem
        save_gallery(Image.open(path).convert("RGB"), record["heat"], threshold,
                     record["tiles"], record["crop_windows"], record["annotations"],
                     record["components"], matches, classified, gallery_root, stem)
        selected_gallery.append({"path": path, "labels": labels, "source": record["source"]})
    report["gallery"] = selected_gallery

    clean_rows = clean_subset(args.clean_manifest, args.clean_images, 42)
    clean_results = []
    for row in clean_rows:
        with Image.open(row["path"]) as source_image:
            image = source_image.convert("RGB")
        boxes, heat = inspector.propose(image)
        components, _, _ = components_from_heat(heat, threshold)
        clean_results.append({"path": row["path"], "source_label": row["category"],
                              "proposals": len(components),
                              "top20_candidates": len(components[:20]),
                              "max_heat": float(heat.max()),
                              "tile_count": len(inspector.last_tiles)})
        save_gallery(image, heat, threshold, inspector.last_tiles, [], [], components, [], {},
                     args.output / "clean_patterned_gallery", Path(row["path"]).stem)
    report["clean_patterned_development_images"] = {
        "source": "Kaggle v3 image-level normal labels, common validation split",
        "images": len(clean_results),
        "results": clean_results,
        "note": "Image-level normal tags do not provide defect boxes; these are alert-load examples, not box-annotated false-positive counts.",
    }
    report_path = args.output / "localization_geometry_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {"images": report["images"], "crop_windows": crop_count,
               "original_source_annotations": actual_total,
               "full_components": proposal_total,
               "top20_recall_iou025": report["proposal_budget_metrics"]["20"]["0.25"]["recall"],
               "top20_recall_iou050": report["proposal_budget_metrics"]["20"]["0.5"]["recall"],
               "unmatched_candidates_not_confirmed_false_positives":
                   proposal_total - report["proposal_budget_metrics"]["20"]["0.25"]["tp"],
               "report": str(report_path), "gallery_images": len(selected_gallery),
               "clean_dev_images": len(clean_results)}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
