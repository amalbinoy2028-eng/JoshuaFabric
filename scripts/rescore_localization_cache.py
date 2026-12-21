"""Rescore the historical proposal cache without rerunning any model."""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_localization_geometry import annotations_for, source_for
from localization_geometry import box_iou, maximum_cardinality_iou_assignment


def legacy_greedy(proposals, targets, cutoff):
    """Reproduce inspect_fabric.paired_boxes ordering exactly."""
    ranked = sorted(((box_iou(pred, truth), i, j)
                     for i, pred in enumerate(proposals)
                     for j, truth in enumerate(targets)), reverse=True)
    used_pred, used_truth, result = set(), set(), []
    for iou, pred_id, truth_id in ranked:
        if iou >= cutoff and pred_id not in used_pred and truth_id not in used_truth:
            used_pred.add(pred_id)
            used_truth.add(truth_id)
            result.append((pred_id, truth_id, iou))
    return result


def corrected(proposals, targets, cutoff):
    if not proposals or not targets:
        return []
    matrix = np.asarray([[box_iou(pred, truth) for truth in targets]
                         for pred in proposals], dtype=np.float64)
    return maximum_cardinality_iou_assignment(matrix, cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("manifests/classifier_c2_unknown/test_manifest.csv"))
    parser.add_argument("--predictions", type=Path,
                        default=Path("results/experiments/localization_repro/frozen_controls/pipeline_crop_predictions.json"))
    parser.add_argument("--prior-report", type=Path,
                        default=Path("results/experiments/localization_repro/frozen_controls/pipeline_crop_test.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    windows_by_image = defaultdict(list)
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    for row in manifest_rows:
        windows_by_image[row["path"]].append(tuple(map(float, ast.literal_eval(row["crop"]))))

    prediction_rows = json.loads(args.predictions.read_text(encoding="utf-8"))
    by_prediction = {row["image"]: row for row in prediction_rows}
    manifest_paths, prediction_paths = set(windows_by_image), set(by_prediction)
    if manifest_paths != prediction_paths:
        raise ValueError(f"Cached image set differs from manifest: missing={len(manifest_paths-prediction_paths)}, "
                         f"extra={len(prediction_paths-manifest_paths)}")

    report = {
        "source": "cached frozen proposals; no model rerun",
        "manifest": str(args.manifest), "proposal_cache": str(args.predictions),
        "images": len(manifest_paths), "crop_windows": len(manifest_rows),
        "original_annotations": 0,
        "matching_protocols": {
            "legacy": "descending IoU greedy one-to-one; exact threshold comparison from inspect_fabric.paired_boxes",
            "corrected": "maximize valid one-to-one pairs, then total IoU; original source boxes/polygons are the event truth",
        },
        "by_geometry_and_matcher": {}, "crop_window_to_source_geometry": {},
        "by_source": {}, "per_image": [],
    }
    totals = defaultdict(Counter)
    source_totals = defaultdict(lambda: defaultdict(Counter))
    window_geometry = Counter()

    for path, windows in windows_by_image.items():
        cached = by_prediction[path]
        proposals = [tuple(map(float, box)) for box in cached["proposed_boxes"]]
        # Decode normalized source annotations at their original image dimensions.
        with Image.open(path) as source_image:
            size = source_image.size
        annotations = annotations_for(path, size)
        source_boxes = [item["box"] for item in annotations]
        source = source_for(path)
        report["original_annotations"] += len(source_boxes)

        window_pairs = corrected(windows, source_boxes, 0.25)
        window_pairs_050 = corrected(windows, source_boxes, 0.50)
        window_geometry["windows_matched_025"] += len(window_pairs)
        window_geometry["windows_matched_050"] += len(window_pairs_050)

        image_record = {"path": path, "source": source,
                        "crop_windows": len(windows), "source_annotations": len(source_boxes),
                        "raw_proposals": len(proposals), "pairs": {}}
        for geom_name, truths, truth_key in (
                ("padded_crop_windows", windows, "crop_windows"),
                ("original_source_annotations", source_boxes, "source_annotations")):
            for cutoff in (0.25, 0.50):
                old_pairs = legacy_greedy(proposals, truths, cutoff)
                new_pairs = corrected(proposals, truths, cutoff)
                for method, pairs in (("legacy_greedy", old_pairs),
                                      ("max_cardinality_then_iou", new_pairs)):
                    key = f"{geom_name}/{method}/iou_{cutoff:.2f}"
                    totals[key]["matched"] += len(pairs)
                    totals[key]["truths"] += len(truths)
                    totals[key]["proposals"] += len(proposals)
                    source_totals[source][key]["matched"] += len(pairs)
                    source_totals[source][key]["truths"] += len(truths)
                    image_record["pairs"][key] = len(pairs)

        # Maximum possible localization support in this cached set, independent
        # of the legacy crop-window matching step.
        for cutoff in (0.25, 0.50):
            supported = sum(any(box_iou(pred, truth) >= cutoff for pred in proposals)
                            for truth in source_boxes)
            key = f"proposal_support_iou_{cutoff:.2f}"
            image_record[key] = supported
            totals[key]["supported_truths"] += supported
            totals[key]["truths"] += len(source_boxes)
        report["per_image"].append(image_record)

    for key, values in totals.items():
        if key.startswith("proposal_support"):
            report["by_geometry_and_matcher"][key] = {
                "supported_truths": values["supported_truths"], "truths": values["truths"],
                "recall": values["supported_truths"] / max(1, values["truths"]),
            }
        else:
            report["by_geometry_and_matcher"][key] = {
                "matched": values["matched"], "truths": values["truths"],
                "proposals": values["proposals"],
                "recall": values["matched"] / max(1, values["truths"]),
            }
    report["crop_window_to_source_geometry"] = {
        "corrected_matches_iou_025": window_geometry["windows_matched_025"],
        "corrected_matches_iou_050": window_geometry["windows_matched_050"],
        "crop_windows": len(manifest_rows), "original_source_annotations": report["original_annotations"],
        "caution": "A crop window is a padded classifier input region, not the defect's ground-truth geometry.",
    }
    for source, metrics in source_totals.items():
        report["by_source"][source] = {
            key: {"matched": vals["matched"], "truths": vals["truths"],
                  "recall": vals["matched"] / max(1, vals["truths"])}
            for key, vals in metrics.items()
        }
    if args.prior_report.is_file():
        prior = json.loads(args.prior_report.read_text(encoding="utf-8"))
        report["historical_frozen_metrics"] = {
            "reported_matches": prior.get("matched_regions"),
            "reported_images": prior.get("images"),
            "reported_crop_windows": prior.get("annotated_defects"),
            "reported_proposals": prior.get("proposed_regions"),
            "reported_region_recall": prior.get("region_recall"),
            "reported_matching": prior.get("matching"),
            "cached_legacy_crop_greedy_reproduced": report["by_geometry_and_matcher"].get(
                "padded_crop_windows/legacy_greedy/iou_0.25", {}).get("matched"),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "images": report["images"],
                      "crop_windows": report["crop_windows"],
                      "original_annotations": report["original_annotations"],
                      "historical_reproduced": report.get("historical_frozen_metrics"),
                      "scores": report["by_geometry_and_matcher"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
