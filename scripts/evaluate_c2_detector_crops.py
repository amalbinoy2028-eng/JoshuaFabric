"""Evaluate C2 D0/D1 on actual frozen Nano proposals from development data.

Unmatched proposals on partly labeled positives are left unscored. Vetted
hard-negative crops provide an explicit clean-pattern subset for false-accept.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_supervised import MEAN, STD, make_model  # noqa: E402
from localization_geometry import box_iou, maximum_cardinality_iou_assignment  # noqa: E402


BASE = Path("runs/phase4/manifest.json")
PREDICTIONS = Path("runs/phase4/nano/print_val.json")
CATEGORIES = Path("runs/phase4/nano/category.json")
CLEAN_MANIFEST = Path("runs/phase5_controlled_nano/hardneg_manifest.json")
CLEAN_PREDICTIONS = Path("runs/phase5_controlled_nano/control/predictions/epoch0_dev_clean_hardneg.json")
CHECKPOINTS = {
    "D0": Path("models/experiments/classifier_c2_d0_resume36/best.pt"),
    "D1": Path("models/experiments/classifier_c2_d1_garment_resume24/best.pt"),
}
CLASSES = ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"]
OUT = Path("runs/phase5_c2_detector_crops")
TOTAL_SUPPORTED = {0: 136, 1: 257, 2: 215}


def crop_array(image: Image.Image, box: list[float], size: int = 160):
    width, height = image.size
    x0, y0, x1, y1 = box
    rect = (max(0, min(width - 1, int(x0 * width))),
            max(0, min(height - 1, int(y0 * height))),
            max(1, min(width, int(np.ceil(x1 * width)))),
            max(1, min(height, int(np.ceil(y1 * height)))))
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None
    return np.asarray(image.crop(rect).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for C2 crop inference")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(BASE.read_text(encoding="utf-8"))
    predictions = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    categories = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    if len(manifest["val"]) != len(predictions) or len(categories) != sum(len(r["boxes"]) for r in manifest["val"]):
        raise ValueError("Phase 4 proposal/category annotations do not align")
    truth_by_image = {}
    for record in categories:
        truth_by_image.setdefault(record["image"], {})[record["instance"]] = record["truth"]

    crops, metadata = [], []
    supported_targets = {key: 0 for key in TOTAL_SUPPORTED}
    strict_targets = {key: 0 for key in TOTAL_SUPPORTED}
    partial_targets = {key: 0 for key in TOTAL_SUPPORTED}
    duplicate_proposals = 0
    for image_index, (row, pred_record) in enumerate(zip(manifest["val"], predictions, strict=True)):
        if row["sha"] != pred_record["sha"]:
            raise ValueError("Nano prediction/manifest order mismatch")
        for cls in TOTAL_SUPPORTED:
            supported_targets[cls] += sum(value == cls for value in truth_by_image[image_index].values())
        preds = [item for item in pred_record["pred"] if item[4] >= 0.05]
        matrix = [[box_iou(item[:4], gt) for gt in row["boxes"]] for item in preds]
        matches50 = [(item[0], item[1]) for item in maximum_cardinality_iou_assignment(matrix, 0.50)]
        matches25 = [(item[0], item[1]) for item in maximum_cardinality_iou_assignment(matrix, 0.25)]
        strict_map = {pi: gi for pi, gi in matches50}
        loose_map = {pi: gi for pi, gi in matches25}
        for pi, gi in matches50:
            cls = truth_by_image[image_index][gi]
            if cls in strict_targets:
                strict_targets[cls] += 1
        for pi, gi in matches25:
            if pi not in strict_map:
                cls = truth_by_image[image_index][gi]
                if cls in partial_targets:
                    partial_targets[cls] += 1
        with Image.open(row["path"]) as opened:
            source_image = ImageOps.exif_transpose(opened).convert("RGB")
            for pi, item in enumerate(preds):
                if pi not in strict_map and any(value >= 0.50 for value in matrix[pi]):
                    duplicate_proposals += 1
                array = crop_array(source_image, item[:4])
                if array is None:
                    continue
                truth = truth_by_image[image_index].get(strict_map.get(pi))
                partial_truth = truth_by_image[image_index].get(loose_map.get(pi)) if pi not in strict_map else None
                crops.append(array)
                metadata.append({"split": "phase4_positive_dev", "image_index": image_index,
                                 "image_sha": row["sha"], "detector_score": item[4],
                                 "match_iou50_truth": truth, "partial_iou25_truth": partial_truth,
                                 "prediction_index": pi})

    clean_manifest = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8"))
    clean_rows = clean_manifest["dev_clean_hardneg"]
    clean_preds = json.loads(CLEAN_PREDICTIONS.read_text(encoding="utf-8"))
    if len(clean_rows) != len(clean_preds):
        raise ValueError("Hard-negative clean predictions are not aligned")
    for image_index, (row, pred_record) in enumerate(zip(clean_rows, clean_preds, strict=True)):
        if row["sha"] != pred_record["sha"]:
            raise ValueError("Clean prediction/manifest order mismatch")
        with Image.open(row["path"]) as opened:
            source_image = ImageOps.exif_transpose(opened).convert("RGB")
            for pi, item in enumerate(pred_record["pred"]):
                if item[4] < 0.05:
                    continue
                array = crop_array(source_image, item[:4])
                if array is None:
                    continue
                crops.append(array)
                metadata.append({"split": "verified_clean_hardneg_dev", "image_index": image_index,
                                 "image_sha": row["sha"], "detector_score": item[4],
                                 "match_iou50_truth": None, "partial_iou25_truth": None,
                                 "prediction_index": pi})

    inputs = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous()
    output = {"crop_count": len(crops), "matched_targets_iou50": strict_targets,
              "partial_targets_iou25_only": partial_targets,
              "supported_ground_truth_counts": supported_targets,
              "duplicate_proposals_overlapping_a_gt": duplicate_proposals,
              "models": {}}
    all_crop_rows = []
    for name, checkpoint_path in CHECKPOINTS.items():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("classes") != CLASSES:
            raise ValueError(f"Unexpected class order in {checkpoint_path}: {checkpoint.get('classes')}")
        threshold = float(checkpoint["threshold"])
        model = make_model(False, False, checkpoint.get("architecture", "mobilenet_v3_large"), num_classes=4).cuda()
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        preds, confidences = [], []
        with torch.inference_mode():
            for start in range(0, len(inputs), 64):
                batch = inputs[start:start + 64].to("cuda", non_blocking=True, memory_format=torch.channels_last)
                batch = (batch.float() / 255 - MEAN.to("cuda")) / STD.to("cuda")
                with torch.autocast("cuda"):
                    logits = model(batch).float()
                probs = logits.softmax(1)
                confidence, label = probs.max(1)
                preds.extend(label.cpu().tolist())
                confidences.extend(confidence.cpu().tolist())
        known_true, known_pred, accepted_correct = [], [], 0
        accepted_known = accepted_unknown = matched_known = matched_unknown = 0
        correct_e2e = {key: 0 for key in TOTAL_SUPPORTED}
        class_accept_on_clean = [0, 0, 0, 0]
        clean_stain_crops = clean_any_known_crops = 0
        clean_stain_images, clean_any_known_images = set(), set()
        partial_known, partial_accepted, partial_correct = 0, 0, 0
        crop_rows = []
        for index, (meta, predicted, confidence) in enumerate(zip(metadata, preds, confidences, strict=True)):
            accepted = predicted < 3 and confidence >= threshold
            truth = meta["match_iou50_truth"]
            if truth is not None:
                if truth < 3:
                    matched_known += 1
                    known_true.append(truth)
                    known_pred.append(predicted if accepted else 3)
                    if accepted:
                        accepted_known += 1
                        accepted_correct += predicted == truth
                    if accepted and predicted == truth:
                        correct_e2e[truth] += 1
                else:
                    matched_unknown += 1
                    accepted_unknown += accepted
            partial_truth = meta["partial_iou25_truth"]
            if partial_truth is not None and partial_truth < 3:
                partial_known += 1
                partial_accepted += accepted
                partial_correct += accepted and predicted == partial_truth
            if meta["split"] == "verified_clean_hardneg_dev":
                if accepted:
                    class_accept_on_clean[predicted] += 1
                    clean_any_known_images.add(meta["image_index"])
                    clean_any_known_crops += 1
                    if predicted == 1:
                        clean_stain_images.add(meta["image_index"])
                        clean_stain_crops += 1
            crop_rows.append({**meta, "classifier": name, "prediction": predicted,
                              "predicted_class": CLASSES[predicted], "confidence": confidence,
                              "threshold": threshold, "accepted": bool(accepted)})
        macro = f1_score(known_true, known_pred, labels=[0, 1, 2], average="macro", zero_division=0) if known_true else 0.0
        report = {"checkpoint": str(checkpoint_path.resolve()), "threshold": threshold,
                  "class_order": CLASSES,
                  "matched_known_crops_iou50": matched_known,
                  "accepted_known_crops": accepted_known,
                  "known_crop_coverage": accepted_known / max(1, matched_known),
                  "accepted_known_label_accuracy": accepted_correct / max(1, accepted_known),
                  "known_macro_f1_including_reviews_as_misses": macro,
                  "matched_unknown_crops_iou50": matched_unknown,
                  "unknown_crops_falsely_accepted_known": accepted_unknown,
                  "unknown_false_accept_rate": accepted_unknown / max(1, matched_unknown),
                  "correct_localized_and_named_over_all_608_supported_truths": sum(correct_e2e.values()),
                  "all_supported_truths": sum(TOTAL_SUPPORTED.values()),
                  "correct_named_by_class": correct_e2e,
                  "supported_truth_denominators_by_class": TOTAL_SUPPORTED,
                  "partial_crops_matched_iou25_but_not_iou50": partial_known,
                  "partial_known_crops_accepted": partial_accepted,
                  "partial_known_crops_accepted_correct": partial_correct,
                  "clean_hardneg_detector_crops": sum(m["split"] == "verified_clean_hardneg_dev" for m in metadata),
                  "clean_hardneg_crops_accepted_any_known": clean_any_known_crops,
                  "clean_hardneg_images_with_any_known_accept": len(clean_any_known_images),
                  "clean_hardneg_stain_crops_accepted": clean_stain_crops,
                  "clean_hardneg_images_with_stain_accept": len(clean_stain_images),
                  "unmatched_proposals_not_scored_as_false": sum(m["split"] == "phase4_positive_dev" and m["match_iou50_truth"] is None for m in metadata),
                  "proposals_used": "Frozen Nano epoch 7 top-20 post-NMS boxes, detector confidence >= .05; crop classifier ran on all proposals",
                  "limitations": ["Positive development images are not exhaustively annotated, so unmatched proposals are not scored as false positives.",
                                  "Clean denominator is 128 vetted WFDD hard-negative crops, not clean minutes.",
                                  "This is still-image development evidence, not an independent test or live event score."]}
        output["models"][name] = report
        del model
        torch.cuda.empty_cache()
        all_crop_rows.extend(crop_rows)
    if all_crop_rows:
        with (OUT / "crop_decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_crop_rows[0]))
            writer.writeheader()
            writer.writerows(all_crop_rows)
    report_path = OUT / "report.json"
    report_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
