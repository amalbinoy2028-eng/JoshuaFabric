# Phase 8 fixed-region GPU inspection

The experiment used the frozen Phase 6 Nano and frozen Faster R-CNN Mobile checkpoints and the same C2 D0 classifier. Development stayed isolated from the three supplied videos and personal images. The ROI was fixed at (0.10, 0.10, 0.90, 0.90) in fractional frame coordinates before replay. This covers the central 64% of frame area. It is an engineering test region. A physical installation should set the ROI from the visible fabric and measure fabric travel through it.

Full-frame video is still recorded. A detector inside the ROI maps its proposals back to original-frame pixels before tracking, evidence saving and scoring. The ROI boundaries appear in preview and in sampled evidence. Both detectors were calibrated separately from their own development predictions at seven alerts in the same 147 clean roll images. The Mobile candidate floor was lowered to .001 because the standard .05 floor was above the ROI threshold required for comparison. The exact deployment threshold was taken from development. The clip results were unavailable when the cutoffs were chosen.

| GPU mode | Clean alerts | All spot matches at IoU .50 | Fully inside the fixed ROI |
|---|---:|---:|---:|
| Nano full-frame FP32 | 7/147 | 66/449 | 61/366 |
| Nano ROI FP32 | 7/147 | 54/449 | 52/366 |
| Nano ROI FP16 | 7/147 | 56/449 | 54/366 |
| Mobile full-frame FP32 | 7/147 | 37/449 | 35/366 |
| Mobile ROI FP32 | 7/147 | 68/449 | 65/366 |
| Mobile ROI FP16 | 7/147 | 69/449 | 66/366 |

All annotated spots count in the main denominator, including 83 whose boxes cross or lie outside the fixed ROI. The clean samples come from only two grayscale industrial rolls. They cannot tell us how often designs on clean patterned phone footage generate alerts. Neither FP16 ROI beat its corresponding FP32 ROI by the predefined latency margin, so the replay used FP32.

The fast path limits OpenCV threading, uses a smaller preview for blur/lighting diagnostics and takes the first confirmed crop as evidence. The warmed run also pre-runs the CUDA detector and crop classifier before starting capture. New confirmed crops are then classified together and use shared source/overlay JPEGs when they originate from the same frame. Individual crop images and tracking IDs remain separate. The warm replay measures these two changes together.

## Learned anomaly pilot

EfficientAD-S completed 192 batch-size-one updates using the upstream teacher, ImageNette 160 auxiliary training images, and existing verified clean training rows (93 WFDD grid and 99 RAW-FABRID). An additional 32 clean training rows set the heatmap normalization. Official teacher archive SHA-256 and the ImageNette archive multipart ETag were verified. The pilot uses downsampled auxiliary images and a short schedule. It is specific to this development experiment.

At the same seven alerts across 147 clean development images, the model flagged 182/191 spot-positive images, but its simple heatmap-to-box conversion matched **1/449** annotations at IoU .50. Mean GPU map time including transferring the output to CPU was 40.9 ms on positive development images. Image-level sensitivity does not translate into stain location on these data. EfficientAD remains separate evidence. The test clip heatmaps in the EfficientAD folder are visual examples with per-frame scaling, and the NumPy arrays preserve raw values.

## Paced replay and decision

| Replay setting | Analyzed / recorded | Skips | FPS across clips |
|---|---:|---:|---:|
| Nano full-frame, cold fast path | 132/542 | 410 | 0.91–7.48 |
| Nano ROI, cold fast path | 170/542 | 372 | 1.92–11.17 |
| Nano ROI with warm-up and batched evidence | 271/542 | 271 | 12.33–13.67 |
| Mobile full-frame, cold fast path | 157/542 | 385 | 6.04–12.53 |
| Mobile ROI, cold fast path | 56/542 | 486 | 1.87–3.27 |
| Mobile ROI with warm-up and batched evidence | 161/542 | 381 | 6.85–11.25 |

All 18 runs recorded the complete clips without worker or source errors. Warmed Nano ROI is the throughput candidate for the next fixed-camera smoke test. It fell short of 15 FPS on all clips and lost 12 spot matches compared with full-frame Nano on development images. Keep full-frame Nano as the reference. Mobile ROI won the matched still-image comparison but the low threshold generated large candidate loads on the supplied fabric. The warmed Mobile ROI emitted 147 candidate records on the fabric-stain clip alone. These records have no exhaustive event labels.

On three sampled frames of the same shirt-ink spot, Nano ROI matched and named all three at IoU .50. Mobile ROI matched and named one. The sample is separate from paced replay and does not establish event recall. The galleries show the ROI, boxes, C2 names and PatchCore heat. EfficientAD produced a stronger response on the fabric/skin boundary than on the shirt ink in its midpoint sample.

For the next fixed-camera smoke test, set the ROI against the real fabric path and run a representative plain and patterned sequence at measured roll speed. Calibrate on new clean patterned sessions before using a phone threshold. Follow the [phone test protocol](PHONE_TEST.md) for physical event labels and timing. Continue profiling proposal and evidence throughput before making coverage claims. Event precision and recall, false alerts per clean minute, scan coverage and capture-to-visible latency remain unverified.

## Replay and recalibration

After [restoring the detector files](TRAINING_HANDOFF.md), use the checked-in development calibration to replay the clips from a fresh checkout.

```powershell
powershell -File scripts\phase8_replay.ps1 -SkipCompleted
powershell -File scripts\phase8_replay.ps1 -Warm -RoiOnly -SkipCompleted
.\.venv\Scripts\python.exe scripts\report_phase8_replay.py
```

With the Phase 6 development manifest and images restored, run `phase8_roi_benchmark.py` and then `phase8_roi_benchmark.py --exact-mobile`. Pass `-Calibration runs/phase8/development_exact.json` to replay using those new settings. `phase8_gallery.py` generates visual examples from the saved clips. `phase8_efficientad.py` requires the local training images, upstream teacher, and auxiliary images used by the anomaly pilot.
