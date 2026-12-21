# What the phone test needs

1. Mount the phone perpendicular to the moving cloth. Lock exposure and focus if available, record camera resolution, lens distance, fabric speed and lighting, and keep fabric edges visible to measure coverage.
2. Record independently confirmed clean plain and patterned runs, then known faint and small stains over print, close pairs of defects, folds and shadows. Give each physical defect a unique ID and annotate pixel boxes against the original recorded frame indices, including skipped frames.
3. Connect an OpenCV-readable local RTSP/MJPEG stream using LIVE_INSPECTION.md, or pass a recorded file with --pace-video. A timed phone-to-visible-overlay test also requires synchronized timestamps or a filmed timing reference. Backend inference time does not satisfy that gate.

The phone scorer takes the inspection output folder and a JSON annotation file. The file contains exhaustive=true, clean_seconds, clean_intervals as inclusive frame ranges, and defects as a list of objects with id, category, and boxes keyed by source frame index. Use the observed model categories for named recall. Annotate all physical defects for precision. The scorer pairs confirmed alerts to physical IDs using maximum same-frame IoU. Repeated alerts count as false alerts and are also reported separately as duplicates.

Run .\.venv\Scripts\python.exe scripts\score_phone_events.py path\to\inspection path\to\labels.json from the repo root. The output is phone_event_metrics.json in the inspection folder.

Final acceptance requires at least 20 fresh sessions, five rolls, 300 distinct defects, 30 confirmed clean minutes and 1,000 timed frames. Freeze settings before acceptance. The three supplied close-ups are replay evidence.
