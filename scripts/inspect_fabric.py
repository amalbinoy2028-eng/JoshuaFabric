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
from localization_geometry import tile_windows


def overlap(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


class Inspector:
    def __init__(self, device, include_patchcore=False,
                 unet_checkpoint=Path("artifacts/final/unet_resnet34_baseline.pt"),
                 classifier_checkpoint=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"),
                 classifier_onnx=None, patchcore_checkpoint=Path("artifacts/final/patchcore_v4.pt"),
                 localizer_mode="unet"):
        if localizer_mode not in {"unet", "patchcore", "union"}:
            raise ValueError(f"Unsupported localizer mode: {localizer_mode}")
        if localizer_mode in {"patchcore", "union"} and not include_patchcore:
            raise ValueError(f"{localizer_mode} mode requires include_patchcore=True")
        self.device = torch.device(device)
        self.localizer_mode = localizer_mode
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
            import onnxruntime as ort
            self.classifier_session = ort.InferenceSession(str(classifier_onnx), providers=["CPUExecutionProvider"])
            input_names = [item.name for item in self.classifier_session.get_inputs()]
            output_names = [item.name for item in self.classifier_session.get_outputs()]
            output_shape = self.classifier_session.get_outputs()[0].shape
            if input_names != ["input"] or output_names != ["logits"]:
                raise ValueError("Classifier ONNX must expose the project input/logits names")
            if output_shape[-1] not in (None, len(self.class_names)):
                raise ValueError(
                    f"Classifier ONNX has {output_shape[-1]} outputs, but checkpoint lists "
                    f"{len(self.class_names)} classes")
            self.models.append(None)
        else:
            classifier = make_model(False, False, classifier_state.get("architecture", "mobilenet_v3_small"),
                                    num_classes=len(self.class_names))
            classifier.load_state_dict(classifier_state["model"])
            self.models.append(classifier.eval().to(self.device))
        self.patchcore = None
        self.last_patchcore_score = None
        self.last_patchcore_map = None
        self.last_unet_heat = None
        self.last_tiles = []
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
        tiles = tile_windows(width, height, side, step)
        self.last_tiles = tiles
        heat = np.zeros((height, width), dtype=np.float32)
        self.last_patchcore_score = None
        self.last_patchcore_map = None
        self.last_unet_heat = None
        if self.localizer_mode in {"unet", "union"}:
            for offset in range(0, len(tiles), 8):
                batch = tiles[offset:offset+8]
                data = torch.stack([self.tensor(image.crop(box), 256) for box in batch]).to(self.device)
                probabilities = self.models[0](data).sigmoid()
                for (x0, y0, x1, y1), tile in zip(batch, probabilities.cpu().numpy(), strict=True):
                    area = heat[y0:y1, x0:x1]
                    np.maximum(area, cv2.resize(tile[0], (side, side)), out=area)
            self.last_unet_heat = heat
        if self.localizer_mode == "unet":
            mask = heat > self.thresholds[0]
        elif self.localizer_mode in {"patchcore", "union"}:
            if self.patchcore is None:
                raise RuntimeError("PatchCore was not loaded for the selected localization mode")
            prediction = self.patchcore(self.patch_transform(image).unsqueeze(0).to(self.device))
            self.last_patchcore_score = float(prediction.pred_score[0])
            self.last_patchcore_map = cv2.resize(prediction.anomaly_map[0, 0].cpu().numpy(), (width, height))
            patch_mask = (self.last_patchcore_map > self.patch_thresholds["pixel"]
                          if self.last_patchcore_score > self.patch_thresholds["global"]
                          else np.zeros((height, width), dtype=bool))
            if self.localizer_mode == "patchcore":
                mask = patch_mask
            else:
                mask = (heat > self.thresholds[0]) | patch_mask
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        selected_heat = self.last_unet_heat if self.last_unet_heat is not None else self.last_patchcore_map
        if selected_heat is None:
            selected_heat = np.zeros((height, width), dtype=np.float32)
        return [(int(x), int(y), int(x+w), int(y+h)) for x, y, w, h, area in stats[1:] if area >= 8], selected_heat

    def classifier_crop(self, image, box):
        x0, y0, x1, y1 = box
        pad = max(6, int(.2 * max(x1-x0, y1-y0)))
        return image.crop((max(0, x0-pad), max(0, y0-pad),
                           min(image.width, x1+pad), min(image.height, y1+pad)))

    @torch.inference_mode()
    def classify_crop(self, crop):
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

    @torch.inference_mode()
    def classify(self, image, box):
        return self.classify_crop(self.classifier_crop(image, box))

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
    from video_tracking import TemporalTracker

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = TemporalTracker(max_gap_frames=max(2, round(.2 * fps)), min_hits=2)
    events = {}
    unconfirmed_dropped = 0
    prediction_path = output / "frame_predictions.csv"
    latency_ms = []
    frame_index = 0
    started = time.perf_counter()
    try:
        with prediction_path.open("w", encoding="utf-8", newline="") as stream:
            fields = ["frame_index", "video_seconds", "event_id", "box_xyxy", "observations", "confirmed"]
            predictions = csv.DictWriter(stream, fieldnames=fields)
            predictions.writeheader()
            while True:
                frame_started = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    break
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                boxes, _ = inspector.propose(image)
                assignments = tracker.update(boxes, frame_index)
                for detection_index, box in enumerate(boxes):
                    event_id = assignments[detection_index]
                    track = tracker.history[event_id]
                    sharp_crop = inspector.classifier_crop(image, box)
                    gray = cv2.cvtColor(np.asarray(sharp_crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    entry = events.setdefault(event_id, {
                        "roll_id": roll, "event_id": event_id,
                        "first_frame": frame_index, "first_seconds": frame_index / fps,
                        "best_frame": frame_index, "best_box": list(box),
                        "best_crop": sharp_crop, "best_sharpness": sharpness,
                        "last_frame": frame_index, "observations": track.hits,
                        "confirmed": track.confirmed(tracker.min_hits),
                    })
                    entry["last_frame"] = frame_index
                    entry["observations"] = track.hits
                    entry["confirmed"] = track.confirmed(tracker.min_hits)
                    if sharpness > entry["best_sharpness"]:
                        entry["best_frame"] = frame_index
                        entry["best_box"] = list(box)
                        entry["best_crop"] = sharp_crop
                        entry["best_sharpness"] = sharpness
                    predictions.writerow({
                        "frame_index": frame_index, "video_seconds": f"{frame_index / fps:.6f}",
                        "event_id": event_id, "box_xyxy": json.dumps(list(map(int, box))),
                        "observations": track.hits,
                        "confirmed": str(track.confirmed(tracker.min_hits)).lower(),
                    })
                active_ids = set(tracker.active)
                for event_id in list(events):
                    if event_id not in active_ids and not events[event_id]["confirmed"]:
                        del events[event_id]
                        unconfirmed_dropped += 1
                # Write a first-pass overlay with provisional event IDs. The
                # second pass below adds the final class from each best crop.
                for detection_index, box in enumerate(boxes):
                    event_id = assignments[detection_index]
                    track = tracker.history[event_id]
                    color = (0, 210, 255) if not track.confirmed(tracker.min_hits) else (30, 230, 80)
                    x0, y0, x1, y1 = map(int, box)
                    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                    tag = f"#{event_id}" if track.confirmed(tracker.min_hits) else f"candidate #{event_id}"
                    cv2.putText(frame, tag, (max(0, x0), max(18, y0 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
                latency_ms.append((time.perf_counter() - frame_started) * 1000)
                frame_index += 1
    finally:
        capture.release()
    if not frame_index:
        raise ValueError("Video has no decodable frames")

    confirmed_events = []
    event_labels = {}
    for event_id, entry in sorted(events.items()):
        if not entry["confirmed"]:
            continue
        class_index, confidence, category = inspector.classify_crop(entry["best_crop"])
        crop_name = f"event-{event_id:05d}-best-crop.jpg"
        overlay_name = f"event-{event_id:05d}-best-overlay.jpg"
        entry["best_crop"].save(output / crop_name)
        event = {
            "roll_id": roll, "event_id": event_id,
            "first_seconds": entry["first_seconds"],
            "last_seconds": entry["last_frame"] / fps,
            "observations": entry["observations"],
            "best_frame": entry["best_frame"],
            "best_crop": crop_name,
            "best_overlay": overlay_name,
            "best_crop_sharpness_laplacian_variance": entry["best_sharpness"],
            "class_index": class_index,
            "category": category,
            "confidence": confidence,
            "operator_action": "pending",
        }
        confirmed_events.append(event)
        event_labels[event_id] = event
        source_capture = cv2.VideoCapture(str(path))
        source_capture.set(cv2.CAP_PROP_POS_FRAMES, entry["best_frame"])
        ok, best_frame = source_capture.read()
        source_capture.release()
        if ok:
            x0, y0, x1, y1 = map(int, entry["best_box"])
            color = (30, 230, 80) if category != "Unknown / Needs Review" else (0, 180, 255)
            cv2.rectangle(best_frame, (x0, y0), (x1, y1), color, 3)
            cv2.putText(best_frame, f"Event {event_id}: {category} {confidence:.2f}",
                        (max(0, x0), max(22, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, color, 2, cv2.LINE_AA)
            cv2.imwrite(str(output / overlay_name), best_frame)

    events_path = output / "events.json"
    events_path.write_text(json.dumps(confirmed_events, indent=2), encoding="utf-8")
    with (output / "events.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["roll_id", "event_id", "first_seconds", "last_seconds", "observations",
                  "best_frame", "best_crop", "best_overlay", "category", "confidence", "operator_action"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: event.get(field) for field in fields} for event in confirmed_events)

    # Re-decode without inference so replay captions can show the final best-crop class.
    replay = output / "annotated_replay.mp4"
    playback = cv2.VideoCapture(str(path))
    video_writer = cv2.VideoWriter(str(replay), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not video_writer.isOpened():
        playback.release()
        raise RuntimeError(f"Could not create annotated replay: {replay}")
    with prediction_path.open("r", encoding="utf-8", newline="") as stream:
        reader = iter(csv.DictReader(stream))
        pending = next(reader, None)
        replay_index = 0
        try:
            while True:
                ok, frame = playback.read()
                if not ok:
                    break
                while pending is not None and int(pending["frame_index"]) == replay_index:
                    event_id = int(pending["event_id"])
                    box = json.loads(pending["box_xyxy"])
                    event = event_labels.get(event_id)
                    confirmed = event is not None
                    color = (30, 230, 80) if confirmed and event["category"] != "Unknown / Needs Review" else (0, 180, 255)
                    x0, y0, x1, y1 = map(int, box)
                    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                    label = (f"#{event_id} {event['category']} {event['confidence']:.2f}"
                             if confirmed else f"candidate #{event_id}")
                    cv2.putText(frame, label, (max(0, x0), max(18, y0 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
                    pending = next(reader, None)
                video_writer.write(frame)
                replay_index += 1
        finally:
            playback.release()
            video_writer.release()

    elapsed = time.perf_counter() - started
    report = {
        "roll_id": roll, "source_video": str(path), "localizer_mode": inspector.localizer_mode,
        "frames": frame_index, "seconds": frame_index / fps, "source_fps": fps,
        "confirmed_candidate_events": len(confirmed_events),
        "unconfirmed_candidate_tracks_expired": unconfirmed_dropped,
        "events": confirmed_events,
        "backend_frame_latency_ms": {
            "samples": len(latency_ms), "mean": float(np.mean(latency_ms)),
            "p50": float(np.percentile(latency_ms, 50)), "p95": float(np.percentile(latency_ms, 95)),
            "scope": "decode, localization, tracking and crop sharpness; excludes phone capture/display and replay encoding",
        },
        "offline_processed_fps": frame_index / max(elapsed, 1e-9),
        "dropped_frames": 0,
        "ground_truth": "unlabelled video; precision, recall, duplicate-event rate and false alerts are unavailable",
        "artifacts": {"event_json": str(events_path), "event_csv": str(output / "events.csv"),
                      "per_frame_csv": str(prediction_path), "annotated_replay": str(replay)},
    }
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
    if inspector.last_unet_heat is not None:
        probability = np.uint8(np.clip(inspector.last_unet_heat, 0, 1) * 255)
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
              "localizer_mode": inspector.localizer_mode,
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
    parser.add_argument("--localizer-mode", choices=["unet", "patchcore", "union"], default="union",
                        help="Select one localization model or their union; C2 remains the crop classifier")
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
    localizer_mode = args.localizer_mode if args.video or args.image else "unet"
    include_patchcore = bool((args.video or args.image) and localizer_mode in {"patchcore", "union"})
    inspector = Inspector(args.device, include_patchcore=include_patchcore,
                          unet_checkpoint=args.unet_checkpoint,
                          classifier_checkpoint=args.classifier_checkpoint,
                          classifier_onnx=args.classifier_onnx,
                          patchcore_checkpoint=args.patchcore_checkpoint,
                          localizer_mode=localizer_mode)
    if args.crop_test:
        crop_test(inspector, args.output, args.manifest)
    elif args.image:
        inspect_image(inspector, args.image, args.output)
    else:
        video(inspector, args.video, args.roll, args.output)


if __name__ == "__main__":
    main()
