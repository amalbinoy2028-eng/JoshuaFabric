# FabricVision phase checklist

Updated: 18 December 2026

This checklist separates measured still-image evidence from tasks that require a labeled moving-roll session. Camera capture is deferred per the current request.

| Phase | Status | Evidence / next gate |
|---|---|---|
| 1. Audit stored datasets and labels | **In progress** | Existing source inventory is in `audit/datasets.csv`. Fabric Anomaly Recognition v1 is downloaded, CRC-checked, decoded, and split; only 1,354 verified Hole/BrokenEnd boxes are usable. Its 842 oil photos have no paired boxes and one row is mislabeled. FabricSpotDefect is downloading; original images and augmented copies must be separated before use. |
| 2. Inventory trained models and baselines | **Complete** | See `MODEL_AUDIT_2026-12-18.md` and `MODEL_REPORT.md`. Current candidates: PatchCore V4, baseline U-Net, MobileNetV3-Large C2, RF-DETR Nano Phase 4, and Faster R-CNN Mobile Phase 4. Scores remain below the final acceptance targets. |
| 3. Calibrate Nano confidence | **Complete for the current checkpoint; fails generalization check** | Sweep: `results/phase4_confidence_calibration/nano/confidence_sweep.{json,csv,png}`. At 0.05: box recall 89.2% @ IoU .25, 70.7% @ .50; 729/730 clean images alerted. Cutoff 0.2909 flags 6/643 calibration-clean images but 25/87 challenge-clean images and retains only 49.3% box recall @ .25. No threshold reaches 95% recall. |
| 4. Mine hard negatives | **Complete for a short candidate experiment** | 642 top-scoring clean-image proposal crops, one per available image, from the 643-image WFDD calibration subset. Review gallery and manifest are under `results/phase4_hard_negatives/nano/`. These mined images become training data and cannot be reused as clean evaluation data. The separate 87-image challenge subset stays out of the mined set. |
| 5. Train a calibrated hard-negative candidate | **Pending** | Wait for the multi-spot archive audit. Then run a short controlled RF-DETR Nano fine-tune with verified positive boxes plus mined negatives, select on development validation only, and compare with the frozen Phase 4 checkpoint. Do not start a long run until the short candidate improves the false-alert/recall trade-off. |
| 6. Test on unseen defect images | **In progress** | Fabric Anomaly v1 has a grouped 196-image/202-box test split. It has no verified fabric/session IDs, so the split is image-level and broader material leakage is unmeasured. Do not load this test into training or checkpoint selection. The multi-spot test split will be added after archive audit. |
| 7. Re-score all existing verification manifests | **Existing scores complete; visual export in progress** | Stored reports cover U-Net, PatchCore, C2, and detector development splits. `scripts/export_unet_verification_gallery.py` has exported heatmap overlays for all 7,094 expanded U-Net test tiles from both retained baseline and rejected expanded candidate: 14,188 images under `results/verification_gallery/unet/`. |
| 8. Detection/category visual evidence | **Pending** | Export prediction and ground-truth box overlays for all eligible detector verification images and an HTML index after the external-source test is frozen. Keep class-agnostic box metrics separate from crop-category metrics. |
| 9. Stored-video offline check | **Pending** | Process the available 83-frame WhatsApp clip offline with a queue large enough to analyze every frame. It is unlabelled: report frame coverage, outputs, and timing only; do not report recall, precision, F1, duplicates, or defect accuracy. |
| 10. Live camera / moving-roll validation | **Deferred by user** | No camera or live stream is being run. FPS, camera-to-alert delay, tracking duplicates, inspection gaps, roll coverage, and false alerts per minute remain unverified. |
| 11. Product acceptance | **Not met** | Current evidence fails minimum box recall, mask IoU/Dice, and classification macro-F1 targets. Industrial readiness cannot be claimed until unseen fabric and labeled moving-roll tests meet every applicable gate. |

## Current blockers

- RF-DETR Nano has a strong low-threshold recall but an unusable clean-image alert rate. Raising its cutoff sacrifices recall; confidence calibration alone does not fix this checkpoint.
- The first added source is incomplete for stains: the oil-stain folder lacks box labels in the downloaded export.
- The current saved video has no defect or coverage annotations.
- The final operational targets require a separately captured, grouped, manually annotated moving-roll set.

## Reproduction

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts\phase4_calibration.py
.\.venv\Scripts\python.exe scripts\phase4_confidence_sweep.py
.\.venv\Scripts\python.exe scripts\mine_phase4_hard_negatives.py
.\.venv\Scripts\python.exe scripts\audit_fabric_anomaly_dataset.py
.\.venv\Scripts\python.exe scripts\export_unet_verification_gallery.py --split test
```
