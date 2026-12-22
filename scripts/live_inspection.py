"""Record a fabric camera stream while inspecting recent frames and logging gaps.

This is a local development application. It uses the shipped U-Net/PatchCore
proposal pipeline and MobileNet C2 crop classifier; it does not certify that a
blank frame is clean or that every part of a moving roll was covered.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import html
import json
import math
import queue
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.ops import box_convert, nms

from inspect_fabric import Inspector
from train_supervised import MEAN, STD, make_model
from video_tracking import TemporalTracker


class C2CropClassifier:
    """Load only the category model so live detector memory stays available."""

    def __init__(self, device: str, checkpoint_path: Path):
        self.device = torch.device(device)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.class_names = list(state["classes"])
        self.threshold = float(state["threshold"])
        self.review_index = next((i for i, name in enumerate(self.class_names)
                                  if name.lower() in {"unknown/review", "unknown",
                                                      "unknown / needs review"}), None)
        self.model = make_model(False, False,
                                state.get("architecture", "mobilenet_v3_small"),
                                num_classes=len(self.class_names))
        self.model.load_state_dict(state["model"])
        self.model = self.model.eval().to(self.device)
        self.mean = MEAN.to(self.device)
        self.std = STD.to(self.device)

    def classifier_crop(self, image: Image.Image, box: tuple) -> Image.Image:
        x0, y0, x1, y1 = box
        pad = max(6, int(.2 * max(x1 - x0, y1 - y0)))
        return image.crop((max(0, x0-pad), max(0, y0-pad),
                           min(image.width, x1+pad), min(image.height, y1+pad)))

    @torch.inference_mode()
    def classify_crop(self, crop: Image.Image):
        return self.classify_crops([crop])[0]

    @torch.inference_mode()
    def classify_crops(self, crops):
        if not crops:
            return []
        rgb = np.stack([np.asarray(crop.resize((160, 160), Image.Resampling.BILINEAR)) for crop in crops])
        tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(self.device).float() / 255
        probabilities = torch.softmax(self.model((tensor - self.mean) / self.std), dim=1)
        confidence, index = probabilities.max(1)
        results = []
        for i, value in zip(index.cpu().tolist(),confidence.cpu().tolist(),strict=True):
            accepted = value >= self.threshold and i != self.review_index
            category = self.class_names[i] if accepted else "Unknown / Needs Review"
            results.append((i,value,category))
        return results


class Phase4NanoInspector:
    """RF-DETR Nano proposal model paired with the existing C2 classifier."""

    def __init__(self, device: str, detector_checkpoint: Path,
                 detector_weights: Path, classifier_checkpoint: Path,
                 score_threshold: float, grouped_dev_preprocessing: bool = False):
        import sys

        src = Path("downloads/upstream/rf-detr/src").resolve()
        local_deps = Path("downloads/visiondeps").resolve()
        if local_deps.exists():
            sys.path.insert(0, str(local_deps))
        sys.path.insert(0, str(src))
        try:
            from rfdetr import RFDETRNano
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "RF-DETR dependencies are missing. Restore the local optional wheels under "
                "downloads/visiondeps or install the dependencies listed in "
                "downloads/upstream/rf-detr/pyproject.toml."
            ) from exc

        self.device = torch.device(device)
        torch.set_num_threads(3)
        self.classifier = C2CropClassifier(device, classifier_checkpoint)
        model = RFDETRNano(pretrain_weights=str(detector_weights.resolve()), device=device).model.model
        model.reinitialize_detection_head(2)
        state = torch.load(detector_checkpoint, map_location="cpu", weights_only=True)
        frozen = state.get("name") == "nano" and state.get("epoch") == 7
        continuation = (state.get("variant") in {"control", "hardneg", "spot", "stain_pattern", "combined", "small_spot"}
                        and "manifest_sha256" in state and "base_sha256" in state)
        if not (frozen or continuation):
            raise ValueError("Expected a Phase 4 Nano checkpoint or a recorded Nano continuation")
        model.load_state_dict(state["model"])
        self.model = model.to(self.device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[:, None, None]
        self.score_threshold = score_threshold
        self.grouped_dev_preprocessing = grouped_dev_preprocessing
        self.max_boxes = 20
        self.overlapping_tiles = False

    @torch.inference_mode()
    def propose(self, image: Image.Image):
        width, height = image.size
        if self.overlapping_tiles:
            from phase7_tiles import predict

            predictions = predict(self, image, tiled=True)["fusion"]
            boxes = []
            self.last_detection_scores = []
            for x0, y0, x1, y1, confidence in predictions:
                box = tuple(round(v * scale) for v, scale in zip((x0,y0,x1,y1),
                                                               (width,height,width,height)))
                if confidence >= self.score_threshold and box[0] < box[2] and box[1] < box[3]:
                    boxes.append(box)
                    self.last_detection_scores.append(confidence)
            return boxes, None
        if self.grouped_dev_preprocessing:
            rgb = np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR)).copy()
        else:
            rgb = cv2.resize(np.asarray(image), (384, 384), interpolation=cv2.INTER_LINEAR).copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device).float() / 255
        prediction = self.model(((tensor - self.mean) / self.std).unsqueeze(0))
        boxes = box_convert(prediction["pred_boxes"][0], "cxcywh", "xyxy").clamp(0, 1)
        scores = prediction["pred_logits"][0, :, 0].sigmoid()
        keep = nms(boxes, scores, .50)[:self.max_boxes]
        keep = keep[scores[keep].float() >= self.score_threshold]
        scale = boxes.new_tensor([width, height, width, height])
        mapped = (boxes[keep] * scale).round().to(torch.int64).cpu().tolist()
        clean = []
        clean_scores = []
        for (x0, y0, x1, y1), score in zip(mapped, scores[keep].cpu().tolist(), strict=True):
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
            if x1 > x0 and y1 > y0:
                clean.append((x0, y0, x1, y1))
                clean_scores.append(float(score))
        self.last_detection_scores = clean_scores
        return clean, None

    def classify_crop(self, crop):
        return self.classifier.classify_crop(crop)

    def classifier_crop(self, image, box):
        return self.classifier.classifier_crop(image, box)


class Phase4MobileInspector:
    """Faster R-CNN MobileNet detector paired with the existing C2 classifier."""

    def __init__(self, device: str, detector_checkpoint: Path, classifier_checkpoint: Path,
                 score_threshold: float, grouped_dev_preprocessing: bool = False):
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        self.device = torch.device(device)
        torch.set_num_threads(3)
        self.classifier = C2CropClassifier(device, classifier_checkpoint)
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=None, weights_backbone=None)
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, 2)
        state = torch.load(detector_checkpoint, map_location="cpu", weights_only=True)
        if state.get("name") != "mobile" or state.get("epoch") != 7:
            raise ValueError("Expected the verified Phase 4 Faster R-CNN Mobile best checkpoint")
        model.load_state_dict(state["model"])
        self.model = model.to(self.device).eval()
        self.score_threshold = score_threshold
        self.grouped_dev_preprocessing = grouped_dev_preprocessing
        self.max_boxes = 20

    @torch.inference_mode()
    def propose(self, image: Image.Image):
        width, height = image.size
        if self.grouped_dev_preprocessing:
            resized_w, resized_h = width, height
            rgb = np.asarray(image).copy()
        else:
            scale = min(320 / min(width, height), 640 / max(width, height))
            resized_w, resized_h = round(width * scale), round(height * scale)
            rgb = cv2.resize(np.asarray(image), (resized_w, resized_h), interpolation=cv2.INTER_LINEAR).copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device).float() / 255
        prediction = self.model([tensor])[0]
        scores = prediction["scores"]
        keep = torch.where(scores.float() >= self.score_threshold)[0][:self.max_boxes]
        boxes = prediction["boxes"][keep]
        mapped = boxes * boxes.new_tensor([width / resized_w, height / resized_h,
                                            width / resized_w, height / resized_h])
        clean = []
        clean_scores = []
        for (x0, y0, x1, y1), score in zip(mapped.round().to(torch.int64).cpu().tolist(),
                                            scores[keep].cpu().tolist(), strict=True):
            x0, x1 = max(0, min(width, x0)), max(0, min(width, x1))
            y0, y1 = max(0, min(height, y0)), max(0, min(height, y1))
            if x1 > x0 and y1 > y0:
                clean.append((x0, y0, x1, y1))
                clean_scores.append(float(score))
        self.last_detection_scores = clean_scores
        return clean, None

    def classify_crop(self, crop):
        return self.classifier.classify_crop(crop)

    def classifier_crop(self, image, box):
        return self.classifier.classifier_crop(image, box)


def parse_roi(value):
    try:
        a,b,c,d = map(float,value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI requires four comma-separated fractions") from exc
    if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
        raise argparse.ArgumentTypeError("ROI must have positive area inside the frame")
    return a,b,c,d


def roi_pixels(width, height, roi):
    a,b,c,d = roi
    return (math.floor(a*width),math.floor(b*height),math.ceil(c*width),math.ceil(d*height))


def roi_propose(inspector, image, roi):
    if roi is None:
        return inspector.propose(image)
    left,top,right,bottom = roi_pixels(*image.size,roi)
    boxes, heat = inspector.propose(image.crop((left,top,right,bottom)))
    return [(a+left,b+top,c+left,d+top) for a,b,c,d in boxes], heat


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_source(value: str):
    return int(value) if value.isdecimal() else value


def redacted_source(value) -> str:
    text = str(value)
    if "://" not in text:
        return text
    parts = urlsplit(text)
    host = parts.hostname or "camera"
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, "/<redacted>" if parts.path else "", "", ""))


def add_range(ranges: list[dict], frame_index: int, reason: str) -> None:
    """Coalesce adjacent dropped frame records into compact auditable ranges."""
    if ranges and ranges[-1]["reason"] == reason and ranges[-1]["last_frame"] + 1 == frame_index:
        ranges[-1]["last_frame"] = frame_index
        ranges[-1]["count"] += 1
    else:
        ranges.append({"first_frame": frame_index, "last_frame": frame_index,
                       "count": 1, "reason": reason, "recorded": True})


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def capture_worker(source, output: Path, frame_queue: queue.Queue,
                   stop_event: threading.Event, done_event: threading.Event,
                   state: dict, state_lock: threading.Lock, fallback_fps: float,
                   pace_video: bool) -> None:
    """Write every decoded frame to disk independently of the inference queue."""
    capture = cv2.VideoCapture(source)
    source_is_file = isinstance(source, str) and Path(source).is_file()
    writer = None
    timestamps = None
    frame_index = 0
    playback_started = time.monotonic()
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open camera/video source")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps < 1 or fps > 240:
            fps = fallback_fps
        with state_lock:
            state.update(source_fps=fps, width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        timestamps = (output / "capture_timestamps.jsonl").open("w", encoding="utf-8", buffering=1)
        while not stop_event.is_set():
            ok, frame = capture.read()
            if not ok:
                with state_lock:
                    state["source_ended"] = True
                    state["source_end_utc"] = utc_now()
                    state["source_end_reason"] = "end of input video" if source_is_file else "camera stream disconnected"
                    if not source_is_file:
                        state["source_error"] = "Frame read failed or camera stream disconnected"
                break
            if source_is_file and pace_video:
                deadline = playback_started + frame_index / fps
                remaining = deadline - time.monotonic()
                if remaining > 0 and stop_event.wait(remaining):
                    break
            now_utc, now_mono = utc_now(), time.monotonic()
            if writer is None:
                height, width = frame.shape[:2]
                fps = float(state.get("source_fps") or fallback_fps)
                writer = cv2.VideoWriter(str(output / "recording.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not create recording.mp4 (OpenCV mp4v encoder unavailable)")
                with state_lock:
                    state.update(width=width, height=height, source_fps=fps,
                                 recording_started_utc=now_utc)
            writer.write(frame)
            timestamp = {"frame_index": frame_index, "captured_utc": now_utc,
                         "monotonic_seconds": now_mono}
            timestamps.write(json.dumps(timestamp, separators=(",", ":")) + "\n")
            item = (frame_index, now_utc, now_mono, frame)
            try:
                frame_queue.put_nowait(item)
            except queue.Full:
                try:
                    dropped = frame_queue.get_nowait()
                    if dropped is not None:
                        with state_lock:
                            add_range(state["capture_queue_drops"], dropped[0], "inference queue overflow")
                except queue.Empty:
                    pass
                try:
                    frame_queue.put_nowait(item)
                except queue.Full:
                    with state_lock:
                        add_range(state["capture_queue_drops"], frame_index, "inference queue overflow")
            frame_index += 1
    except Exception as exc:  # surfaced to the operator and final report
        with state_lock:
            state["source_error"] = str(exc)
            state["source_ended"] = True
            state["source_end_utc"] = utc_now()
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        if timestamps is not None:
            timestamps.close()
        with state_lock:
            state["captured_frames"] = frame_index
            state["recording_finished_utc"] = utc_now()
        done_event.set()


def draw_overlay(frame: np.ndarray, boxes: list, assignments: dict,
                 tracker: TemporalTracker, event_rows: dict, status_lines: list[str]) -> np.ndarray:
    overlay = frame.copy()
    for index, box in enumerate(boxes):
        event_id = assignments[index]
        track = tracker.history[event_id]
        row = event_rows.get(event_id)
        confirmed = track.confirmed(tracker.min_hits)
        color = (50, 220, 80) if confirmed and row and row.get("category") != "Unknown / Needs Review" else (0, 180, 255)
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 2)
        if row and "category" in row:
            label = f"#{event_id} {row['category']} {row['category_confidence']:.2f}"
        else:
            label = f"candidate #{event_id}"
        cv2.putText(overlay, label, (max(0, x0), max(18, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    y = 24
    for line in status_lines[-4:]:
        cv2.putText(overlay, line[:130], (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (0, 70, 255), 2, cv2.LINE_AA)
        y += 22
    return overlay


def update_event(inspector: Inspector, output: Path, roll_id: str, event_id: int,
                 entry: dict, frame: np.ndarray, box: tuple, frame_index: int,
                 captured_utc: str, track) -> None:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    crop = inspector.classifier_crop(image, box)
    crop_gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
    if sharpness >= entry.get("best_sharpness", -1):
        index, category_confidence, category = inspector.classify_crop(crop)
        stamp = f"{event_id:06d}"
        crop_name, frame_name, overlay_name = (f"event-{stamp}-crop.jpg",
                                               f"event-{stamp}-frame.jpg",
                                               f"event-{stamp}-overlay.jpg")
        crop.save(output / "defects" / crop_name, quality=95)
        cv2.imwrite(str(output / "defects" / frame_name), frame)
        overlay = frame.copy()
        x0, y0, x1, y1 = map(int, box)
        color = (40, 220, 70) if category != "Unknown / Needs Review" else (0, 180, 255)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 3)
        cv2.putText(overlay, f"{category} {category_confidence:.2f}", (max(0, x0), max(20, y0-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        cv2.imwrite(str(output / "defects" / overlay_name), overlay)
        entry.update(best_sharpness=sharpness, best_frame=frame_index,
                     best_frame_utc=captured_utc, best_box=list(map(int, box)),
                     frame_width=int(frame.shape[1]), frame_height=int(frame.shape[0]),
                     best_box_area_pixels=max(0, int(box[2])-int(box[0])) * max(0, int(box[3])-int(box[1])),
                     class_index=index, category=category, category_confidence=category_confidence,
                     best_crop=f"defects/{crop_name}", best_frame_image=f"defects/{frame_name}",
                     best_overlay=f"defects/{overlay_name}")
    entry["last_frame"] = frame_index
    entry["last_seen_utc"] = captured_utc
    entry["observations"] = track.hits


def batch_first_evidence(classifier, output, frame, image, frame_index, utc, candidates):
    if not candidates:
        return {}
    crops = [classifier.classifier_crop(image, box) for _,box in candidates]
    classifications = classifier.classify_crops(crops)
    frame_name = f"frame-{frame_index:08d}.jpg"
    overlay_name = f"frame-{frame_index:08d}-overlay.jpg"
    overlay = frame.copy()
    rows = {}
    for (event_id,box),crop,(index,confidence,category) in zip(candidates,crops,classifications,strict=True):
        x0,y0,x1,y1 = box
        crop_name = f"event-{event_id:06d}-crop.jpg"
        crop.save(output/"defects"/crop_name,quality=90)
        color = (40,220,70) if category != "Unknown / Needs Review" else (0,180,255)
        cv2.rectangle(overlay,(x0,y0),(x1,y1),color,2)
        cv2.putText(overlay,f"{event_id} {category} {confidence:.2f}",(x0,max(16,y0-6)),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        rows[event_id] = dict(best_frame=frame_index,best_frame_utc=utc,best_box=list(box),
            frame_width=image.width,frame_height=image.height,best_box_area_pixels=(x1-x0)*(y1-y0),
            class_index=index,category=category,category_confidence=confidence,
            best_crop=f"defects/{crop_name}",best_frame_image=f"defects/{frame_name}",
            best_overlay=f"defects/{overlay_name}")
    for filename, pixels in ((frame_name,frame),(overlay_name,overlay)):
        if not cv2.imwrite(str(output/"defects"/filename),pixels,[cv2.IMWRITE_JPEG_QUALITY,87]):
            raise RuntimeError(f"Could not write evidence: {filename}")
    return rows


def make_html_report(output: Path, report: dict, events: list[dict]) -> None:
    categories = {}
    for event in events:
        categories[event["category"]] = categories.get(event["category"], 0) + 1
    counts = "".join(f"<li>{html.escape(name)}: {count}</li>" for name, count in sorted(categories.items())) or "<li>No confirmed candidates</li>"
    cards = []
    for event in events:
        category = html.escape(event["category"])
        detector_score = ("n/a" if event.get("detector_confidence") is None
                          else f"{event['detector_confidence']:.3f}")
        cards.append(
            f"<article><h2>Event {event['event_id']} · {category} · category confidence {event['category_confidence']:.2f}</h2>"
            f"<p>First seen {html.escape(event['first_seen_utc'])}; last seen {html.escape(event['last_seen_utc'])}; "
            f"detector score {detector_score}; "
            f"{event['observations']} observations; box {event['best_box']}; estimated box area {event['best_box_area_pixels']} px²; "
            f"operator action: {html.escape(event['operator_action'])}</p>"
            f"<img src='{html.escape(event['best_overlay'])}' alt='Event overlay'> "
            f"<img src='{html.escape(event['best_crop'])}' alt='Best defect crop'></article>")
    gaps = report["unprocessed_capture_frames"]
    gap_html = "".join(f"<li>Frames {r['first_frame']}–{r['last_frame']} ({r['count']}): {html.escape(r['reason'])}</li>" for r in gaps) or "<li>None observed by the inference queue</li>"
    warnings = "".join(f"<li>{html.escape(w['timestamp_utc'])}: {html.escape(w['message'])}</li>" for w in report["quality_warnings"])
    p95 = "n/a" if report["inference_p95_ms"] is None else f"{report['inference_p95_ms']:.1f}"
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>FabricVision roll {html.escape(report['roll_id'])}</title>
<style>body{{font:16px Arial,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}}h1,h2{{color:#134e4a}}article{{border-top:1px solid #aaa;padding:1rem 0;break-inside:avoid}}img{{max-width:48%;height:auto;vertical-align:top}}.warn{{color:#8a3500}}@media print{{body{{max-width:none}}article{{page-break-inside:avoid}}}}</style>
<h1>FabricVision inspection report</h1><p>Roll: <b>{html.escape(report['roll_id'])}</b> · Started: {html.escape(report['started_utc'])} · Ended: {html.escape(report['ended_utc'])}</p>
<p class="warn"><b>Coverage status: UNVERIFIED.</b> This run has no calibrated fabric-width/speed coverage proof. An empty prediction is not a verified clean section.</p>
<ul><li>Recorded frames: {report['captured_frames']}</li><li>Analyzed frames: {report['analyzed_frames']}</li><li>Confirmed candidate events: {len(events)}</li><li>Processing FPS: {report['processed_fps']:.2f}</li><li>Inference p95: {p95} ms</li><li>Capture frames skipped by inference: {report['dropped_frame_count']}</li></ul>
<h2>Category totals</h2><ul>{counts}</ul><h2 class="warn">Coverage gaps</h2><ul>{gap_html}</ul><h2 class="warn">Quality and system warnings</h2><ul>{warnings or '<li>None recorded</li>'}</ul><h2>Defect records</h2>{''.join(cards) or '<p>No confirmed candidates were recorded.</p>'}
<p>Generated from local model outputs. Alerts are candidates requiring operator verification; category and bounding-box area are estimates.</p></html>"""
    (output / "inspection_report.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True,
                        help="Camera index (0), video file, or OpenCV-compatible RTSP/MJPEG URL")
    parser.add_argument("--roll", required=True, help="Roll/batch identifier recorded with every alert")
    parser.add_argument("--output", type=Path, help="Output directory (defaults under results/live)")
    parser.add_argument("--device", default="cuda", help="Torch device such as cuda or cpu")
    parser.add_argument("--localizer-mode", choices=["unet", "patchcore", "union",
                                                       "phase4-mobile", "phase4-nano"], default="union")
    parser.add_argument("--unet-checkpoint", type=Path, default=Path("artifacts/final/unet_resnet34_baseline.pt"))
    parser.add_argument("--classifier-checkpoint", type=Path, default=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"))
    parser.add_argument("--patchcore-checkpoint", type=Path, default=Path("artifacts/final/patchcore_v4.pt"))
    parser.add_argument("--detector-checkpoint", type=Path, default=Path("runs/phase4/nano/best.pt"))
    parser.add_argument("--mobile-detector-checkpoint", type=Path, default=Path("runs/phase4/mobile/best.pt"))
    parser.add_argument("--detector-weights", type=Path, default=Path("downloads/rf-detr-nano.pth"))
    parser.add_argument("--detector-score-threshold", type=float, default=.05,
                        help="RF-DETR score threshold; thresholds are development settings, not phone-calibrated")
    parser.add_argument("--grouped-dev-preprocessing", action="store_true",
                        help="Use the detector input path used to score the Phase 6 clean rolls and spot images")
    parser.add_argument("--nano-tiles", action="store_true",
                        help="Evaluate full-frame and four overlapping Nano views per analyzed frame")
    parser.add_argument("--confirmation-hits", type=int, default=1,
                        help="Analyzed observations before alerting (1 keeps single-frame candidates visible)")
    parser.add_argument("--queue-size", type=int, default=2,
                        help="Maximum recent frames waiting for inference; all source frames are still recorded")
    parser.add_argument("--fallback-fps", type=float, default=30.0)
    parser.add_argument("--blur-warning", type=float, default=35.0,
                        help="Warn below this Laplacian variance; tune for this camera and lighting")
    parser.add_argument("--headless", action="store_true", help="Do not open an OpenCV preview window")
    parser.add_argument("--roi", type=parse_roi, help="Fixed inspection ROI as normalized left,top,right,bottom")
    parser.add_argument("--fast-path", action="store_true",
                        help="Limit CPU thread contention, check quality on a thumbnail and save the first confirmed evidence")
    parser.add_argument("--fp16", action="store_true", help="Use CUDA autocast for localization")
    parser.add_argument("--mobile-score-floor", type=float, default=None,
                        help="Override TorchVision's internal candidate floor for matched-rate calibration")
    parser.add_argument("--warmup", action="store_true", help="Warm CUDA localization and classification before capture")
    parser.add_argument("--batch-evidence", action="store_true",
                        help="Batch new crop labels and share the recorded evidence image per frame")
    parser.add_argument("--pace-video", action="store_true",
                        help="Replay a video file at its source FPS; ignored for live camera streams")
    args = parser.parse_args()
    if (args.queue_size < 1 or args.fallback_fps <= 0 or args.confirmation_hits < 1
            or not 0 <= args.detector_score_threshold <= 1):
        parser.error("queue/FPS/confirmation hits must be positive and detector threshold between zero and one")
    source = parse_source(args.source)
    if args.fp16 and not args.device.startswith("cuda"):
        parser.error("--fp16 requires a CUDA device")
    if args.mobile_score_floor is not None and (
        args.localizer_mode != "phase4-mobile" or not 0 <= args.mobile_score_floor <= args.detector_score_threshold
    ):
        parser.error("Mobile score floor requires Mobile mode and must not exceed the alert threshold")
    if args.warmup and (not args.device.startswith("cuda") or args.localizer_mode not in {"phase4-nano","phase4-mobile"}):
        parser.error("Warm-up requires a CUDA Nano or Mobile detector")
    if args.batch_evidence and (not args.fast_path or args.localizer_mode not in {"phase4-nano","phase4-mobile"}):
        parser.error("Batched evidence requires the Nano or Mobile fast path")
    if not args.headless and not cv2.currentUIFramework():
        parser.error("OpenCV has no GUI backend. Use --headless or an OpenCV build with preview support.")
    if args.fast_path:
        cv2.setNumThreads(1)
    if args.nano_tiles and args.localizer_mode != "phase4-nano":
        parser.error("--nano-tiles requires --localizer-mode phase4-nano")
    output = args.output or Path("results/live") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + args.roll)
    output.mkdir(parents=True, exist_ok=True)
    (output / "defects").mkdir(exist_ok=True)

    include_patchcore = args.localizer_mode in {"patchcore", "union"}
    if args.localizer_mode in {"phase4-mobile", "phase4-nano"}:
        detector_checkpoint = (args.detector_checkpoint if args.localizer_mode == "phase4-nano"
                               else args.mobile_detector_checkpoint)
        required = [detector_checkpoint]
        if args.localizer_mode == "phase4-nano":
            required += [args.detector_weights, Path("downloads/upstream/rf-detr/src/rfdetr")]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            parser.error(f"{args.localizer_mode} needs local detector files: " + ", ".join(missing))
        if args.localizer_mode == "phase4-nano":
            inspector = Phase4NanoInspector(args.device, args.detector_checkpoint,
                                            args.detector_weights, args.classifier_checkpoint,
                                            args.detector_score_threshold, args.grouped_dev_preprocessing)
            inspector.overlapping_tiles = args.nano_tiles
            checkpoints = {"detector": args.detector_checkpoint,
                           "detector_pretrained_weights": args.detector_weights,
                           "classifier": args.classifier_checkpoint}
        else:
            inspector = Phase4MobileInspector(args.device, args.mobile_detector_checkpoint,
                                              args.classifier_checkpoint,
                                              args.detector_score_threshold, args.grouped_dev_preprocessing)
            if args.mobile_score_floor is not None:
                inspector.model.roi_heads.score_thresh = args.mobile_score_floor
            checkpoints = {"detector": args.mobile_detector_checkpoint,
                           "classifier": args.classifier_checkpoint}
    else:
        inspector = Inspector(args.device, include_patchcore=include_patchcore,
                              unet_checkpoint=args.unet_checkpoint,
                              classifier_checkpoint=args.classifier_checkpoint,
                              patchcore_checkpoint=args.patchcore_checkpoint,
                              localizer_mode=args.localizer_mode)
        checkpoints = {"unet": args.unet_checkpoint, "classifier": args.classifier_checkpoint}
        if include_patchcore:
            checkpoints["patchcore"] = args.patchcore_checkpoint
    checkpoint_info = {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in checkpoints.items()}
    state = {"source_fps": args.fallback_fps, "width": 0, "height": 0,
             "captured_frames": 0, "capture_queue_drops": [], "source_ended": False,
             "source_error": None, "quality_warnings": []}
    state_lock = threading.Lock()
    warning_times: dict[str, float] = {}
    frame_queue: queue.Queue = queue.Queue(maxsize=args.queue_size)
    stop_event, done_event = threading.Event(), threading.Event()
    worker = threading.Thread(target=capture_worker,
                              args=(source, output, frame_queue, stop_event, done_event,
                                    state, state_lock, args.fallback_fps, args.pace_video), daemon=True)

    warmup_ms = None
    if args.warmup:
        start = time.perf_counter()
        warm_image = Image.new("RGB",(478,850))
        for _ in range(5):
            with torch.autocast("cuda",dtype=torch.float16,enabled=args.fp16):
                roi_propose(inspector,warm_image,args.roi)
        inspector.classify_crop(warm_image.crop((0,0,160,160)))
        torch.cuda.synchronize(inspector.device)
        warmup_ms = (time.perf_counter()-start)*1000

    tracker = TemporalTracker(max_gap_frames=5, min_hits=args.confirmation_hits,
                              minimum_iou=0.05, center_gate_fraction=0.70, max_area_ratio=6.0)
    events: dict[int, dict] = {}
    announced: set[int] = set()
    processed_fps_window: list[float] = []
    inference_ms: list[float] = []
    proposal_ms: list[float] = []
    quality_ms: list[float] = []
    evidence_ms: list[float] = []
    processed_index = 0
    last_source_frame = None
    run_error = None
    started_utc, started_mono = utc_now(), time.monotonic()
    no_new_frame_since = started_mono

    def warn(message: str, frame_index=None, key: str | None = None) -> None:
        warning_key = key or message.split("(")[0].strip()
        now = time.monotonic()
        if now - warning_times.get(warning_key, -float("inf")) < 5.0:
            return
        warning_times[warning_key] = now
        row = {"timestamp_utc": utc_now(), "frame_index": frame_index, "message": message}
        with state_lock:
            state["quality_warnings"].append(row)
        with (output / "quality_warnings.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"WARNING {row['timestamp_utc']} {message}", flush=True)

    print(f"FabricVision starting roll={args.roll}; source={redacted_source(args.source)}; output={output}", flush=True)
    print("Coverage remains UNVERIFIED until camera field of view and fabric travel are calibrated.", flush=True)
    observations = (output / "track_observations.jsonl").open("w", encoding="utf-8")
    worker.start()
    if not args.headless:
        cv2.namedWindow("FabricVision live inspection", cv2.WINDOW_NORMAL)
    try:
        while True:
            try:
                item = frame_queue.get(timeout=.2)
            except queue.Empty:
                if done_event.is_set():
                    break
                if time.monotonic() - no_new_frame_since >= 2.0:
                    warn("No recent camera frame received; inspection coverage is interrupted", key="no_frames")
                    no_new_frame_since = time.monotonic()
                if not args.headless:
                    blank = np.zeros((360, 640, 3), np.uint8)
                    cv2.putText(blank, "Waiting for camera frames", (20, 180), cv2.FONT_HERSHEY_SIMPLEX,
                                .8, (255, 255, 255), 2)
                    cv2.imshow("FabricVision live inspection", blank)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stop_event.set()
                        break
                continue
            if item is None:
                break
            source_index, captured_utc, captured_mono, frame = item
            no_new_frame_since = time.monotonic()
            if last_source_frame is not None and source_index > last_source_frame + 1:
                for missing in range(last_source_frame + 1, source_index):
                    add_range(state.setdefault("processed_frame_gaps", []), missing,
                              "recorded but not analyzed")
                warn(f"Inference skipped {source_index-last_source_frame-1} recorded frame(s); replay/coverage review required",
                     source_index, key="inference_gaps")
            last_source_frame = source_index

            quality_start = time.perf_counter()
            quality_frame = frame
            if args.fast_path:
                if args.roi:
                    a,b,c,d = roi_pixels(frame.shape[1],frame.shape[0],args.roi)
                    quality_frame = frame[b:d,a:c]
                if quality_frame.shape[1] > 320:
                    h,w = quality_frame.shape[:2]
                    quality_frame = cv2.resize(quality_frame,(320,max(1,round(320*h/w))),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(quality_frame, cv2.COLOR_BGR2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mean_brightness = float(gray.mean())
            frame_warnings = []
            if blur < args.blur_warning:
                frame_warnings.append(f"Blur warning (sharpness {blur:.1f})")
            if mean_brightness < 25 or mean_brightness > 235:
                frame_warnings.append(f"Lighting warning (mean brightness {mean_brightness:.0f}/255)")
            if frame_warnings:
                for warning in frame_warnings:
                    warn(warning, source_index, key="blur" if warning.startswith("Blur") else "lighting")

            quality_ms.append((time.perf_counter()-quality_start)*1000)
            inference_started = time.perf_counter()
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=args.fp16):
                boxes, _ = roi_propose(inspector,image,args.roi)
            proposal_ms.append((time.perf_counter()-inference_started)*1000)
            detection_scores = getattr(inspector, "last_detection_scores", [None] * len(boxes))
            assignments = tracker.update(boxes, processed_index)
            observations.write(json.dumps({
                "frame": source_index, "capture_utc": captured_utc,
                "tracks": [{"event_id": assignments[i], "box": box}
                           for i, box in enumerate(boxes)]
            }, separators=(",", ":")) + "\n")
            processed_fps_window.append(time.monotonic())
            processed_fps_window = [t for t in processed_fps_window if time.monotonic() - t <= 10]
            live_fps = len(processed_fps_window) / max(.1, processed_fps_window[-1] - processed_fps_window[0]) if len(processed_fps_window) > 1 else 0.0
            if processed_index > 5 and live_fps < 15 and processed_index % 20 == 0:
                warn(f"Processing speed below minimum target: {live_fps:.1f} analyzed FPS",
                     source_index, key="slow_fps")

            evidence_start = time.perf_counter()
            batched = {}
            if args.batch_evidence:
                pending = [(assignments[i],box) for i,box in enumerate(boxes)
                           if assignments[i] not in announced
                           and tracker.history[assignments[i]].confirmed(tracker.min_hits)]
                batched = batch_first_evidence(inspector.classifier,output,frame,image,
                                               source_index,captured_utc,pending)
            new_alerts = False
            for detection_index, box in enumerate(boxes):
                event_id = assignments[detection_index]
                track = tracker.history[event_id]
                entry = events.get(event_id)
                if entry is None:
                    entry = {"roll_id": args.roll, "event_id": event_id,
                             "first_frame": source_index, "first_seen_utc": captured_utc,
                             "observations": 0, "operator_action": "pending",
                             "created_utc": utc_now(), "best_sharpness": -1.0}
                    events[event_id] = entry
                detector_score = (detection_scores[detection_index]
                                  if detection_index < len(detection_scores) else None)
                if detector_score is not None and (entry.get("detector_confidence") is None
                                                    or detector_score > entry["detector_confidence"]):
                    entry["detector_confidence"] = float(detector_score)
                if track.confirmed(tracker.min_hits):
                    if event_id in batched:
                        entry.update(batched[event_id],last_frame=source_index,
                                     last_seen_utc=captured_utc,observations=track.hits)
                    elif not args.fast_path or event_id not in announced:
                        update_event(inspector, output, args.roll, event_id, entry,
                                     frame, box, source_index, captured_utc, track)
                    else:
                        entry.update(last_frame=source_index,last_seen_utc=captured_utc,observations=track.hits)
                    if event_id not in announced:
                        announced.add(event_id)
                        new_alerts = True
                        entry["alert_frame"] = source_index
                        print(f"ALERT roll={args.roll} event={event_id} category={entry['category']} "
                              f"category_confidence={entry['category_confidence']:.3f} "
                              f"detector_score={entry.get('detector_confidence')} box={entry['best_box']} "
                              f"time={entry['first_seen_utc']}", flush=True)
                        with (output / "alerts.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if new_alerts:
                save_json(output / "events.json", [events[k] for k in sorted(announced)])
            evidence_ms.append((time.perf_counter()-evidence_start)*1000)
            if not args.headless:
                overlay = draw_overlay(frame, boxes, assignments, tracker, events, frame_warnings)
                if args.roi:
                    a,b,c,d = roi_pixels(frame.shape[1],frame.shape[0],args.roi)
                    cv2.rectangle(overlay,(a,b),(c-1,d-1),(230,205,25),2)
            inference_ms.append((time.perf_counter() - inference_started) * 1000)
            if not args.headless:
                cv2.imshow("FabricVision live inspection", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break
            processed_index += 1
    except KeyboardInterrupt:
        print("Stopping inspection and finalizing report…", flush=True)
        stop_event.set()
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        warn(f"Analysis stopped unexpectedly: {run_error}", key="analysis_error")
        stop_event.set()
    finally:
        observations.close()
        stop_event.set()
        worker.join(timeout=10)
        if worker.is_alive():
            warn("Capture worker did not stop within 10 seconds; recording may be incomplete")
        elif state.get("source_error"):
            warn(state["source_error"], key="source_disconnect")
        if not args.headless:
            cv2.destroyAllWindows()

    confirmed_events = []
    for event_id in sorted(announced):
        row = events[event_id]
        confirmed_events.append({key: value for key, value in row.items() if key != "best_sharpness"})
    captured_total = state.get("captured_frames", 0)
    if captured_total and last_source_frame is None:
        add_range(state.setdefault("processed_frame_gaps", []), 0, "recorded but not analyzed")
        state["processed_frame_gaps"][-1]["last_frame"] = captured_total - 1
        state["processed_frame_gaps"][-1]["count"] = captured_total
    elif last_source_frame is not None and captured_total > last_source_frame + 1:
        for missing in range(last_source_frame + 1, captured_total):
            add_range(state.setdefault("processed_frame_gaps", []), missing, "recorded but not analyzed")
    elapsed = max(.001, time.monotonic() - started_mono)
    analyzed_gaps = state.get("processed_frame_gaps", [])
    report = {
        "roll_id": args.roll, "source": redacted_source(args.source), "started_utc": started_utc,
        "ended_utc": utc_now(), "recording": "recording.mp4",
        "capture_timestamps": "capture_timestamps.jsonl", "localizer_mode": args.localizer_mode,
        "track_observations": "track_observations.jsonl",
        "classifier": "MobileNet C2 with Unknown / Needs Review", "checkpoints": checkpoint_info,
        "detector_score_threshold": (args.detector_score_threshold
                                      if args.localizer_mode in {"phase4-mobile", "phase4-nano"} else None),
        "grouped_dev_preprocessing": args.grouped_dev_preprocessing,
        "roi_normalized": args.roi,
        "fast_path": args.fast_path,
        "fp16": args.fp16,
        "warmup_ms": warmup_ms,
        "batch_evidence": args.batch_evidence,
        "mobile_score_floor": args.mobile_score_floor,
        "stage_timing_ms": {name: {"p50": float(np.percentile(values,50)), "p95": float(np.percentile(values,95))}
                            for name,values in (("quality",quality_ms),("proposal",proposal_ms),
                                                ("evidence",evidence_ms)) if values},
        "nano_tiles": args.nano_tiles,
        "confirmation_hits": args.confirmation_hits,
        "captured_frames": captured_total, "analyzed_frames": processed_index,
        "source_fps": state.get("source_fps", args.fallback_fps),
        "frame_width": state.get("width", 0), "frame_height": state.get("height", 0),
        "processed_fps": processed_index / elapsed,
        "inference_p50_ms": float(np.percentile(inference_ms, 50)) if inference_ms else None,
        "inference_p95_ms": float(np.percentile(inference_ms, 95)) if inference_ms else None,
        "captured_inference_queue_gaps": analyzed_gaps,
        "unprocessed_capture_frames": analyzed_gaps,
        "dropped_frame_count": sum(x["count"] for x in analyzed_gaps),
        "capture_queue_overflow_ranges": state["capture_queue_drops"],
        "source_error": state.get("source_error"),
        "source_end_reason": state.get("source_end_reason"),
        "analysis_error": run_error,
        "source_ended": state.get("source_ended"),
        "quality_warnings": state.get("quality_warnings", []),
        "confirmed_events": len(confirmed_events),
        "coverage_status": "UNVERIFIED: no calibrated fabric travel/field-of-view coverage map",
        "event_deduplication": "motion-aware one-to-one tracks; duplicate rate requires annotated video validation",
        "box_area_note": "Bounding-box area is an estimate; it is not segmented defect area.",
        "artifacts": {"events_json": "events.json", "events_csv": "events.csv",
                      "alerts_jsonl": "alerts.jsonl", "report_html": "inspection_report.html",
                      "video": "recording.mp4", "timestamps": "capture_timestamps.jsonl"},
    }
    save_json(output / "events.json", confirmed_events)
    save_json(output / "inspection_summary.json", report)
    fields = ["roll_id", "event_id", "first_seen_utc", "last_seen_utc", "first_frame", "last_frame",
              "best_frame", "best_frame_utc", "best_box", "best_box_area_pixels", "observations",
              "category", "category_confidence", "detector_confidence", "best_crop",
              "best_frame_image", "best_overlay", "operator_action"]
    with (output / "events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for event in confirmed_events:
            writer.writerow({field: json.dumps(event.get(field), ensure_ascii=False) if isinstance(event.get(field), (list, dict)) else event.get(field) for field in fields})
    make_html_report(output, report, confirmed_events)
    print(f"Inspection finished. Recording and reports: {output}", flush=True)
    print(f"Frames recorded/analyzed: {report['captured_frames']}/{processed_index}; "
          f"confirmed candidates: {len(confirmed_events)}; dropped for inference: {report['dropped_frame_count']}", flush=True)
    if report["source_error"]:
        print(f"Source warning: {report['source_error']}", flush=True)


if __name__ == "__main__":
    main()
