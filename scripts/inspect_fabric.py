"""Run the trained FabricVision models on still images or a saved roll video."""

import argparse
import ast
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn.functional as F

from train_supervised import CLASSES, MEAN, STD, make_model


def overlap(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


class Inspector:
    def __init__(self, device, include_patchcore=False,
                 unet_checkpoint=Path("artifacts/final/unet_resnet34_baseline.pt"),
                 classifier_checkpoint=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"),
                 classifier_onnx=None, patchcore_checkpoint=Path("artifacts/final/patchcore_v4.pt")):
        self.device = torch.device(device)
        self.models, self.thresholds = [], []
        unet_state = torch.load(unet_checkpoint, map_location="cpu", weights_only=True)
        unet = make_model(True, False)
        unet.load_state_dict(unet_state["model"])
        self.models.append(unet.eval().to(self.device))
        self.thresholds.append(unet_state["threshold"])

        classifier_state = torch.load(classifier_checkpoint, map_location="cpu", weights_only=True)
        self.thresholds.append(classifier_state["threshold"])
        self.class_names = list(classifier_state.get("classes", CLASSES))
        self.review_index = next((index for index, name in enumerate(self.class_names)
                                  if name.lower() in {"unknown/review", "unknown", "unknown / needs review"}), None)
        self.classifier_session = None
        if classifier_onnx:
            if len(self.class_names) != 3:
                raise ValueError("The packaged ONNX models have three outputs; pair them with the C1 three-class checkpoint")
            import onnxruntime as ort
            self.classifier_session = ort.InferenceSession(str(classifier_onnx), providers=["CPUExecutionProvider"])
            self.models.append(None)
        else:
            classifier = make_model(False, False, classifier_state.get("architecture", "mobilenet_v3_small"),
                                    num_classes=len(self.class_names))
            classifier.load_state_dict(classifier_state["model"])
            self.models.append(classifier.eval().to(self.device))
        self.patchcore = None
        self.last_patchcore_score = None
        self.last_patchcore_map = None
        if include_patchcore:
            from patchcore import load_model, transform_for
            self.patchcore, config = load_model(patchcore_checkpoint, self.device)
            self.patch_transform = transform_for(config)
            self.patch_thresholds = json.loads(patchcore_checkpoint.with_name("thresholds.json").read_text())

    def tensor(self, image, size):
        array = np.array(image.resize((size, size), Image.Resampling.BILINEAR))
        return (torch.from_numpy(array).permute(2, 0, 1).float() / 255 - MEAN) / STD

    @torch.inference_mode()
    def propose(self, image):
        width, height = image.size
        side = min(256, width, height)
        step = max(1, side * 3 // 4)
        xs = sorted(set(range(0, width-side+1, step)) | {width-side})
        ys = sorted(set(range(0, height-side+1, step)) | {height-side})
        tiles = [(x, y, x+side, y+side) for y in ys for x in xs]
        heat = np.zeros((height, width), dtype=np.float32)
        self.last_patchcore_score = None
        self.last_patchcore_map = None
        for offset in range(0, len(tiles), 8):
            batch = tiles[offset:offset+8]
            data = torch.stack([self.tensor(image.crop(box), 256) for box in batch]).to(self.device)
            probabilities = self.models[0](data).sigmoid()
            for (x0, y0, x1, y1), tile in zip(batch, probabilities.cpu().numpy(), strict=True):
                area = heat[y0:y1, x0:x1]
                np.maximum(area, cv2.resize(tile[0], (side, side)), out=area)
        mask = heat > self.thresholds[0]
        if self.patchcore is not None:
            prediction = self.patchcore(self.patch_transform(image).unsqueeze(0).to(self.device))
            self.last_patchcore_score = float(prediction.pred_score[0])
            self.last_patchcore_map = cv2.resize(prediction.anomaly_map[0, 0].cpu().numpy(), (width, height))
            if float(prediction.pred_score[0]) > self.patch_thresholds["global"]:
                mask |= self.last_patchcore_map > self.patch_thresholds["pixel"]
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        return [(int(x), int(y), int(x+w), int(y+h)) for x, y, w, h, area in stats[1:] if area >= 8], heat

    @torch.inference_mode()
    def classify(self, image, box):
        x0, y0, x1, y1 = box
        pad = max(6, int(.2 * max(x1-x0, y1-y0)))
        crop = image.crop((max(0, x0-pad), max(0, y0-pad), min(image.width, x1+pad), min(image.height, y1+pad)))
        if self.classifier_session is not None:
            array = np.asarray(crop.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            mean = np.asarray([.485, .456, .406], dtype=np.float32)[None, None, :]
            std = np.asarray([.229, .224, .225], dtype=np.float32)[None, None, :]
            tensor = ((array - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
            logits = self.classifier_session.run(["logits"], {"input": tensor})[0][0]
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            index, score = int(probabilities.argmax()), float(probabilities.max())
        else:
            score, index = F.softmax(self.models[1](self.tensor(crop, 160).unsqueeze(0).to(self.device)), dim=1)[0].max(0)
            index, score = int(index), float(score)
        accepted = score >= self.thresholds[1] and index != self.review_index
        return index, score, self.class_names[index] if accepted else "Unknown / Needs Review"

    def accepts(self, index, score):
        return score >= self.thresholds[1] and index != self.review_index


def paired_boxes(predictions, actual):
    used_pred, used_actual = set(), set()
    ranked = sorted(((overlap(p, box), i, j) for i, p in enumerate(predictions)
                     for j, box in enumerate(actual)), reverse=True)
    for iou, i, j in ranked:
        if iou >= .25 and i not in used_pred and j not in used_actual:
            used_pred.add(i)
            used_actual.add(j)
            yield i, j


def crop_test(inspector, output, manifest):
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    by_image = {}
    for row in rows:
        by_image.setdefault(row["path"], []).append(row)
    actual_labels, predicted_labels, accepted = [], [], []
    evidence = []
    proposed = 0
    started = time.perf_counter()
    for i, (path, truth) in enumerate(by_image.items(), 1):
        with Image.open(path) as source:
            image = source.convert("RGB")
        boxes, heat = inspector.propose(image)
        proposed += len(boxes)
        labels = []
        for item in truth:
            left, top, right, bottom = ast.literal_eval(item["crop"])
            # Match the emitted proposal in the same padded crop space used by classifier training.
            labels.append((left, top, right, bottom))
        matches = list(paired_boxes(boxes, labels))
        proposals = []
        for pred, true in matches:
            index, score, _ = inspector.classify(image, boxes[pred])
            actual_labels.append(int(truth[true]["label"]))
            predicted_labels.append(index)
            accepted.append(inspector.accepts(index, score))
            proposals.append({"box": boxes[pred], "reference": inspector.class_names[int(truth[true]["label"])],
                              "top_class": inspector.class_names[index], "score": score,
                              "operator_review": not accepted[-1]})
        evidence.append({"image": path, "proposed_boxes": boxes, "matched_regions": proposals})
        if matches and not (output / "example_overlay.png").exists():
            from PIL import ImageDraw
            overlay = image.copy()
            draw = ImageDraw.Draw(overlay)
            for box in labels:
                draw.rectangle(box, outline="white", width=2)
            for proposal in proposals:
                box = proposal["box"]
                draw.rectangle(box, outline="#15eeaa", width=3)
                label = "Needs review" if proposal["operator_review"] else proposal["top_class"]
                draw.text((box[0], max(0, box[1]-13)), label, fill="#15eeaa", stroke_width=1, stroke_fill="black")
            overlay.save(output / "example_overlay.png")
            Image.fromarray(np.uint8(np.clip(heat, 0, 1)*255)).save(output / "example_unet_probability.png")
        if i % 50 == 0:
            print(f"Scored {i}/{len(by_image)} test images", flush=True)
    report = {
        "images": len(by_image), "annotated_defects": len(rows), "proposed_regions": proposed,
        "matched_regions": len(actual_labels), "region_recall": len(actual_labels)/len(rows),
        "unmatched_proposals": proposed-len(actual_labels), "operator_review_matched_regions": accepted.count(False),
        "matching": "Greedy one-to-one matching with box IoU >= 0.25 against annotated crop windows",
        "processing_ms_per_image": (time.perf_counter()-started)*1000/len(by_image),
    }
    if actual_labels:
        report["classification_on_matched_proposals"] = classification_report(
            actual_labels, predicted_labels, labels=list(range(len(inspector.class_names))),
            target_names=inspector.class_names,
            zero_division=0, output_dict=True)
        report["confusion_matrix"] = confusion_matrix(
            actual_labels, predicted_labels, labels=list(range(len(inspector.class_names)))).tolist()
    (output / "pipeline_crop_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "pipeline_crop_predictions.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(report, flush=True)


def video(inspector, path, roll, output):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    tracks, alerts = {}, []
    frame_index = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes, _ = inspector.propose(image)
            tracks = {key: state for key, state in tracks.items() if frame_index-state[1] <= 5}
            ids = list(tracks)
            expected = []
            for old_box, last, dx, dy in tracks.values():
                elapsed = frame_index-last
                expected.append(tuple(round(value + elapsed * (dx if axis % 2 == 0 else dy))
                                      for axis, value in enumerate(old_box)))
            matches = dict(paired_boxes(boxes, expected))
            for index, box in enumerate(boxes):
                dx = dy = 0.0
                if index in matches:
                    key = ids[matches[index]]
                    previous, last, _, _ = tracks[key]
                    elapsed = frame_index-last
                    dx = (box[0] + box[2] - previous[0] - previous[2]) / (2 * elapsed)
                    dy = (box[1] + box[3] - previous[1] - previous[3]) / (2 * elapsed)
                else:
                    key = len(alerts) + 1
                    _, score, label = inspector.classify(image, box)
                    snapshot = f"alert-{key:05d}.jpg"
                    evidence = image.copy()
                    from PIL import ImageDraw
                    ImageDraw.Draw(evidence).rectangle(box, outline="red", width=3)
                    evidence.save(output / snapshot)
                    alerts.append({"roll_id": roll, "alert_id": key, "video_seconds": frame_index/fps,
                                   "snapshot": snapshot, "category": label, "confidence": score, "box": box})
                tracks[key] = (box, frame_index, dx, dy)
            frame_index += 1
    finally:
        capture.release()
    if not frame_index:
        raise ValueError("Video has no decodable frames")
    report = {"roll_id": roll, "frames": frame_index, "seconds": frame_index/fps, "alerts": alerts,
              "end_to_end_ms_per_frame": (time.perf_counter()-started)*1000/frame_index}
    (output / "roll_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def inspect_image(inspector, path, output):
    image_path = Path(path)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    boxes, heat = inspector.propose(image)
    overlay = image.copy()
    from PIL import ImageDraw
    draw = ImageDraw.Draw(overlay)
    instances = []
    for index, box in enumerate(boxes, 1):
        class_index, confidence, category = inspector.classify(image, box)
        draw.rectangle(box, outline="#15eeaa", width=3)
        draw.text((box[0], max(0, box[1]-14)), f"{category} {confidence:.2f}", fill="#15eeaa",
                  stroke_width=1, stroke_fill="black")
        x0, y0, x1, y1 = box
        pad = max(6, int(.2 * max(x1-x0, y1-y0)))
        crop = image.crop((max(0, x0-pad), max(0, y0-pad), min(image.width, x1+pad), min(image.height, y1+pad)))
        crop.save(output / f"crop-{index:03d}.jpg")
        instances.append({"instance_id": index, "box_xyxy": box, "category": category,
                          "top_category": inspector.class_names[class_index], "confidence": confidence,
                          "reason": "The crop was proposed from the U-Net probability mask and, when enabled, PatchCore anomaly heatmap."})
    overlay.save(output / "inspection_overlay.jpg")
    probability = np.uint8(np.clip(heat, 0, 1) * 255)
    Image.fromarray(probability).save(output / "unet_probability.png")
    unet_color = cv2.applyColorMap(probability, cv2.COLORMAP_TURBO)
    unet_overlay = cv2.addWeighted(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), .62, unet_color, .38, 0)
    cv2.imwrite(str(output / "unet_heatmap_overlay.jpg"), unet_overlay)
    if inspector.last_patchcore_map is not None:
        patch_map = inspector.last_patchcore_map
        normalized_map = cv2.normalize(patch_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        patch_color = cv2.applyColorMap(normalized_map, cv2.COLORMAP_TURBO)
        patch_overlay = cv2.addWeighted(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), .62, patch_color, .38, 0)
        cv2.imwrite(str(output / "patchcore_heatmap_overlay.jpg"), patch_overlay)
    report = {"image": str(image_path), "width": image.width, "height": image.height,
              "quality_status": "not assessed by this CLI; a zero-candidate result is not certified Clean",
              "patchcore_image_score": inspector.last_patchcore_score, "instances": instances,
              "no_candidates_status": "No candidate above configured thresholds; quality review still required" if not instances else None}
    (output / "inspection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--crop-test", action="store_true")
    modes.add_argument("--image", type=Path)
    modes.add_argument("--video", type=Path)
    parser.add_argument("--roll")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unet-checkpoint", type=Path,
                        default=Path("artifacts/final/unet_resnet34_baseline.pt"))
    parser.add_argument("--classifier-checkpoint", type=Path,
                        default=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"))
    parser.add_argument("--classifier-onnx", type=Path,
                        help="Optional selected ONNX/QDQ classifier; use the checkpoint for its calibrated threshold")
    parser.add_argument("--patchcore-checkpoint", type=Path,
                        default=Path("artifacts/final/patchcore_v4.pt"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("models/classifier_mnv3_large_c1_tilda/test_manifest.csv"))
    args = parser.parse_args()
    if args.video and not args.roll:
        parser.error("--video requires --roll")
    args.output.mkdir(parents=True, exist_ok=True)
    inspector = Inspector(args.device, include_patchcore=bool(args.video or args.image),
                          unet_checkpoint=args.unet_checkpoint,
                          classifier_checkpoint=args.classifier_checkpoint,
                          classifier_onnx=args.classifier_onnx,
                          patchcore_checkpoint=args.patchcore_checkpoint)
    if args.crop_test:
        crop_test(inspector, args.output, args.manifest)
    elif args.image:
        inspect_image(inspector, args.image, args.output)
    else:
        video(inspector, args.video, args.roll, args.output)


if __name__ == "__main__":
    main()
