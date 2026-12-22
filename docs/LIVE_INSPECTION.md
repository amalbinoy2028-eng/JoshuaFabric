# FabricVision live inspection prototype

This local application can connect an OpenCV-compatible camera or stream, record the source continuously while a separate worker analyzes recent frames, display candidate alerts, track candidates across analyzed frames, and save a best crop, full frame, overlay, category, confidence, roll ID, and timestamps. Its coverage and defect detection remain unverified against unseen moving-roll footage. Treat every alert as a review candidate and never treat a no-alert interval as proven clean.

## Camera and lighting setup

1. Fix the rear phone camera above the moving fabric. Aim squarely at the inspection area, secure the phone, and use diffuse steady lighting without glare. Keep the whole fabric width in view. Focus, exposure, and white balance should be locked where the phone/camera app permits.
2. For a phone, use a local camera-stream app or encoder that exposes an RTSP or MJPEG URL readable by OpenCV. A USB webcam/capture device is also supported. This prototype does not implement WebRTC signaling. Keep the computer and camera on a trusted local network; do not publish a camera URL. Credentials and URL paths are redacted in the console and report.
3. Restore the selected checkpoints from Git LFS if this is a fresh clone. The packaged-mode live command uses U-Net + PatchCore for region proposals and MobileNet C2 for category/review output. `--localizer-mode phase4-nano` and `phase4-mobile` run the two Phase 4 detectors with C2. These modes need the local Phase 4 checkpoint(s) under `runs/phase4/`; Nano also needs its RF-DETR upstream checkout and pretrained weights under `downloads/`. Uncertain crops remain `Unknown / Needs Review`.

## Run

From the project root in PowerShell, after [installing the RF-DETR files and checkpoints](TRAINING_HANDOFF.md):

```powershell
# Local webcam or capture card with the locked headless OpenCV environment
.\.venv\Scripts\python.exe scripts\live_inspection.py `
  --source 0 --roll ROLL-2026-001 --device cuda --localizer-mode phase4-nano --headless

# OpenCV-compatible phone RTSP/MJPEG feed
.\.venv\Scripts\python.exe scripts\live_inspection.py `
  --source "rtsp://PHONE-STREAM-ADDRESS/stream" `
  --roll ROLL-2026-001 --device cuda --localizer-mode phase4-nano --headless
```

Use Ctrl+C to stop and finalize a headless recording. To show preview, use an OpenCV build with a GUI backend and omit `--headless`. Press **q** to finish from the preview window. Modes are `phase4-nano` (recall-oriented development detector), `phase4-mobile`, `unet`, `patchcore`, and `union` (the latter three use packaged proposal models). Detector thresholds default to 0.05 and can be set with `--detector-score-threshold`. Mobile trades recall for fewer clean alerts at 0.50 on still-image development data. Nano flags nearly every clean image at 0.05. Calibrate with labeled phone video. Every alert needs operator review. `--confirmation-hits` defaults to 1 so a candidate seen in only one analyzed frame is still alerted. Measure the missed-defect and false-alert trade-off on labeled video before changing it.

For a saved clip, append `--pace-video` to replay at its source FPS. Without it, OpenCV decodes files as fast as possible and the bounded queue will skip frames; that mode is only useful for checking that recording/report outputs work.

## Per-roll output

The default folder is `results/live/<start-time>_<roll-id>/`; `--output` sets another directory. It contains:

- `recording.mp4` — frames are written on the capture thread regardless of inference speed.
- `capture_timestamps.jsonl` — source frame index, UTC capture time, and a monotonic clock value for every recorded frame.
- `alerts.jsonl`, `events.json`, and `events.csv` — alert records with review status, location, event time, class, raw category-model confidence, detector score when the selected localizer provides one, best image paths, observation count, and roll ID. These confidence values are not calibrated probabilities.
- `defects/` — clearest saved crop, original frame, and annotated overlay for each event.
- `inspection_summary.json` and printable `inspection_report.html` — category totals, processing rate, latency, quality warnings, source errors, and skipped inference-frame ranges. The HTML report can be printed to PDF from a browser.
- `quality_warnings.jsonl` — blur, extreme brightness, slow analysis, missing camera frames, and skipped analysis frames.

The detector reports boxes; box area is an estimate, not defect segmentation area. Tracking merges observations into one event ID while the candidate remains associated. It does not apply a same-category cooldown, so repeated physical defects remain eligible for separate records. The live preview shows one alert when a track is confirmed; low confidence/unsupported cases remain in review.

The capture queue is bounded (default 2 recent frames). If inference falls behind, older frames are dropped from analysis and the exact skipped source-frame ranges are reported. The video recording and timestamps continue independently. Any skipped frames mean the fabric section may be uninspected and must be replayed or manually reviewed. Camera disconnection ends the session and is written as a warning. Blur and brightness alerts use initial thresholds that need camera-specific calibration.

## What still needs real footage

This is a working local capture-and-review prototype, not proof of the final performance goal. The two Phase 4 detectors are optional live localizers paired with C2, but neither has been validated on moving video. Current image results show weak tiny-hole transfer and substantial false alerts. The prototype cannot verify that every part of the fabric crossed the camera's inspected band because camera geometry, fabric width, speed, and the minimum visible flaw size have not been calibrated.

Before using it for acceptance scoring, collect complete, timestamped, manually annotated videos from at least 20 unseen sessions across 5 rolls, with at least 300 distinct defects, 50 per supported category, 30 clean minutes, and 1,000 timed frames as specified in [INSPECTION_GOAL.md](INSPECTION_GOAL.md). Include print lookalikes, close defects, folds, blur, glare, speed changes, stopped fabric, stream disconnection, and recovery. Freeze thresholds before the held-out sessions. Report event-level precision/recall/F1, category macro-F1 including localization misses, duplicate events, clean alerts per minute, AP, mask metrics where pixel labels exist, analyzed FPS, p50/p95 alert delay, and coverage gaps. Keep all live acceptance targets **UNVERIFIED** until that evidence exists.
