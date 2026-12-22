# FabricVision codebase analysis

## Runtime paths

| Entry point or module | Responsibility and dependencies |
| --- | --- |
| [inspect_fabric.py](../scripts/inspect_fabric.py) | Runs a photo, offline roll, or crop-manifest check. It stitches overlapping U-Net tiles into a heatmap, optionally combines it with PatchCore, reads connected components as candidate boxes, then classifies padded crops. It writes JSON and visual evidence. |
| [patchcore.py](../scripts/patchcore.py), [localization.py](../scripts/localization.py) | Load the Anomalib checkpoint and its input configuration, score images and heatmaps, compute pixel metrics, and render localization evidence. PatchCore applies an image threshold as well as a pixel threshold when proposing regions. |
| [live_inspection.py](../scripts/live_inspection.py) | Records source frames and timestamps on a capture thread. A bounded queue feeds localization and C2 review. The RF-DETR Nano and Faster R-CNN Mobile paths load C2 without loading U-Net. The ROI path remaps candidates into full-frame coordinates before tracking and reporting. |
| [video_tracking.py](../scripts/video_tracking.py), [localization_geometry.py](../scripts/localization_geometry.py) | Implement temporal association, track expiry, geometry transformations, tiling, and one-to-one box matching. The physical-event evaluator reads source frame indices from inspection outputs. |
| [score_phone_events.py](../scripts/score_phone_events.py) | Scores confirmed events against exhaustive source-frame annotations. It accounts for duplicate alerts and confirmed clean intervals. |

The photo and live commands resolve model and configuration defaults relative to the repository root. The main photo entry point loads the U-Net and classifier checkpoints even when PatchCore supplies the only proposals. C1 ONNX inference requires the matching C1 Torch checkpoint for class names and threshold. [Selected model artifacts](MODEL_ARTIFACTS.md)

The capture thread records frames independently of inference. ROI, queue size, proposal throughput, and evidence writing affect which frames are analyzed. Review `inspection_summary.json` and timestamp sidecars before interpreting detections or frame coverage. [Live outputs](LIVE_INSPECTION.md)

## Training, data, and experiment entry points

| Workflow | Source |
| --- | --- |
| Publisher inventory and data integrity | [build_dataset_inventory.py](../scripts/build_dataset_inventory.py), [verify_dataset_sources.py](../scripts/verify_dataset_sources.py), dataset-specific `audit_*.py` scripts, and the [inventory](../audit/datasets.csv) |
| Baseline supervised models and C2 classification | [train_supervised.py](../scripts/train_supervised.py), [prepare_classifier_c2_unknown.py](../scripts/prepare_classifier_c2_unknown.py), [prepare_classifier_experiment_mixes.py](../scripts/prepare_classifier_experiment_mixes.py), and [train_classifier_c2_unknown.py](../scripts/train_classifier_c2_unknown.py) |
| PatchCore bank fitting and evaluation | [fit_patchcore.py](../scripts/fit_patchcore.py), [run_patchcore_pipeline.py](../scripts/run_patchcore_pipeline.py), and [patchcore.py](../scripts/patchcore.py) |
| Phase 6 controlled stain experiment and Phase 7 continuation | [prepare_phase6_grouped.py](../scripts/prepare_phase6_grouped.py), [prepare_phase7_training.py](../scripts/prepare_phase7_training.py), [train_phase5_pair_nano.py](../scripts/train_phase5_pair_nano.py), and [restore_training_handoff.py](../scripts/restore_training_handoff.py) |
| Private data export and hosted continuation | [pack_training_inputs.py](../scripts/pack_training_inputs.py) verifies and packages C2 splits or Nano caches. The [notebook](../notebooks/continue_training.ipynb) installs runtime add-ons and saves per-epoch continuation checkpoints. |
| Phase 8 ROI calibration and offline replay | [phase8_roi_benchmark.py](../scripts/phase8_roi_benchmark.py), [phase8_replay.ps1](../scripts/phase8_replay.ps1), [report_phase8_replay.py](../scripts/report_phase8_replay.py), and [phase8_efficientad.py](../scripts/phase8_efficientad.py) |

The supervised classification trainer reads train and validation manifests and leaves test scoring to separate evaluators. Restore Phase 7 source images into the repo-relative dataset layout, then rebuild the exact caches and bind a copy of the continuation checkpoint to the new manifest. Phase 8 replay reads a checked-in development configuration and the three test-only clips. Recalibration additionally needs the publisher datasets and local Phase 6 manifest. [Training handoff](TRAINING_HANDOFF.md)

Most Python files are script entry points or helpers imported directly by sibling scripts. The PowerShell experiment runners and archived commands use existing filenames. The docs describe these groups while keeping their entry points stable.

## Verification and open gaps

- The unit suite tests box matching, ROI remapping, tile edge coverage, clean-alert counting, shared evidence paths, tracking, and event scoring. The image and headless video checks in the [root README](../README.md) cover saved models, decoding, and report writing.
- The Windows dependency lock uses headless OpenCV. Live display needs an OpenCV build with a GUI backend. The CUDA and RF-DETR environment needs the pinned upstream snapshot and initialization file in addition to the project checkpoints. [Environment setup](TRAINING_HANDOFF.md)
- Localization still limits category recall. The reference Nano matched 66/449 annotated development spots at IoU .50 at 7/147 clean development alerts. Mobile ROI matched 68/449 at the same alert count and emitted many candidates on replay. The EfficientAD pilot matched 1/449 at the same clean alert budget. [Phase 8 report](PHASE8_REPORT.md)
- The replay clips lack exhaustive event labels. Phone capture-to-visible latency, inspected fabric coverage, precision and recall by physical defect, and false alerts per clean minute need fresh fixed-camera sessions. [Phone test](PHONE_TEST.md)
- Training reproducibility differs by workflow. Phase 7 binds source bytes and generated caches to its snapshot. C2 restores the optimizer and scaler but seeds a new sampler when restarted and requires the original or rebuilt train/validation manifests. A different GPU can also change numerical results. [Continuation instructions](TRAINING_HANDOFF.md)
