> [Phase 8 training handoff](TRAINING_HANDOFF.md) has current scores, portable resume checkpoints and setup instructions. [Phase 8 report](docs/PHASE8_REPORT.md) and [inspection targets](INSPECTION_GOAL.md) describe the measured results and remaining phone validation.

# JoshuaFabric

FabricVision is a research project for spotting fabric irregularities in images. It combines three models with different jobs:

- **PatchCore** flags areas that differ from clean fabric and produces an anomaly heatmap.
- **U-Net** proposes pixel regions from its learned defect mask.
- **MobileNetV3-Large** suggests hole/tear, stain/discolouration, or pulled/broken thread from a crop. Low confidence should go to review.

These models are adapted research components. The results below are measurements on the data described in the inventory, not claims of universal defect coverage or live production readiness.

## Baseline model scores · 16 December 2026

- **PatchCore:** V4 is the current best local checkpoint. On the shared 2,032-image validation set it reached 84.43% F1, versus 76.11% for V3. It is slower (14.40 ms/image GPU versus 6.13 ms). The best V5 candidate reached 82.86% F1, so it did not replace V4. On the reserved 3,207-image test, V4 reached 74.88% F1 and a 9.29% clean-image false-positive rate. AITEX had been used during development, so that test is not fully independent.
- **U-Net:** the retained baseline reached 54.85% Dice on its existing test report. A four-epoch experiment adding more polygon data improved FabriD localization but regressed AITEX, RAW-FABRID, and WFDD. In the U-Net + C2 full-image check it matched only 156/930 annotated crop windows and emitted 27,616 regions, so localization remains the main pipeline failure.
- **MobileNetV3-Large C2:** trained for 12 epochs with an explicit unknown/review output using FabriD V5, TILDA-OBB, and BDFD9 official train/validation crops. It reached 81.20% four-class validation macro-F1. At its frozen 0.80 cutoff it accepted 459/661 known test crops at 93.90% accuracy and falsely accepted 19/269 unknown test crops. On the same 647 known FabriD/TILDA test crops, known-class macro-F1 was 84.79% versus C1's 84.06%. BDFD9 train/validation were used, and the C1 BDFD9 test was previously inspected; this is a held-out split result, not an unseen-source test. C2 is the photo-mode review-aware candidate, not an autonomous factory classifier.
- **CPU classifier option:** the measured selective-INT8 ONNX is the three-class C1 model, not C2. It preserved C1 validation accuracy and macro-F1, reduced the file from 16.81 MB to 13.15 MB, and reduced CPU batch-one p50 from 1.83 ms to 1.44 ms. This model-only time excludes decoding, cropping, and preprocessing. Full INT8 was slower and less accurate. C2 has no ONNX export or CPU benchmark yet.
- **Live phone scanning:** not validated. No held-out annotated phone video was available.

See [MODEL_REPORT.md](MODEL_REPORT.md) for the detailed comparison and limitations, [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md) for the packaged models and checksums, [audit/datasets.csv](audit/datasets.csv) for the data inventory, and [audit/research_sources.md](audit/research_sources.md) for source and code provenance.

## Current development update · 18 December 2026

- **RF-DETR Nano calibration:** at confidence 0.05 it recalls 89.2% of development boxes at IoU .25 while alerting on 729/730 known-clean images. The development cutoff 0.2909 reduces calibration-clean image alerts to 6/643 but still flags 25/87 separate clean challenge images and retains only 49.3% box recall. No threshold reaches the 95% recall target.
- **Hard-negative mining:** 642 high-scoring proposals were cropped from known-clean development images. They are prepared for a short follow-up candidate only; they are no longer evaluation examples.
- **Heatmaps:** the U-Net test gallery includes overlays for every row in the 7,094-tile expanded test manifest for both baseline and expanded checkpoints. Open [all 14,188 U-Net heatmaps](results/verification_gallery/unet/index.html). The baseline remains the selected mask model.
- **New data:** Fabric Anomaly Recognition Dataset v1 has been downloaded and audited. Its 842 oil-stain photos have no paired localization labels in the archive export, so they are excluded from boxed training. See [its audit report](audit/fabric_anomaly_v1.json) and group-separated manifests under `manifests/fabric_anomaly_v1/`.
- **Live camera:** deferred. Current video work is offline and unlabeled media is used only for processing/coverage checks.

Track all phases, blockers, and acceptance gates in [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md). The full current audit is in [MODEL_AUDIT_2026-12-18.md](MODEL_AUDIT_2026-12-18.md).

## Start locally

The checked-in lock file describes the Windows/Python 3.14/CUDA 13.0 environment used for these runs. For CPU-only or other operating systems, select a matching PyTorch/Torchvision build instead of installing that CUDA wheel set.

To get the selected model files on a new device, install Git LFS, clone the repository, and pull the artifacts:

```powershell
git lfs install
git clone https://github.com/amalbinoy2028-eng/JoshuaFabric.git
cd JoshuaFabric
git lfs pull
```

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-optimization.txt
```

## Live inspection prototype

The local capture-and-review prototype records a camera feed while it analyzes a bounded queue of recent frames. It can show tracked candidate alerts and save a roll video, timestamp sidecar, per-defect images, category/review decisions, CSV/JSON event records, and a printable HTML report. Start with a local camera index or an OpenCV-compatible phone RTSP/MJPEG stream:

```powershell
.\.venv\Scripts\python.exe scripts\live_inspection.py `
  --source 0 --roll ROLL-2026-001 --device cuda --localizer-mode phase4-nano
```

Phone stream setup, output fields, warnings, and current limitations are in [LIVE_INSPECTION.md](LIVE_INSPECTION.md). Use `--localizer-mode phase4-nano` or `phase4-mobile` to pair either Phase 4 detector with C2; checkpoints and the RF-DETR files need to be present under `runs/` and `downloads/`. Packaged U-Net/PatchCore modes remain available. Coverage, continuous event metrics, and acceptance targets remain **UNVERIFIED** until evaluation on unseen, annotated moving-roll sessions. See the [latest model audit](MODEL_AUDIT_2026-12-18.md).

Raw dataset archives and images, local path manifests, training logs, predictions, and non-selected checkpoints are intentionally excluded. The selected model artifacts are included separately under `artifacts/final/`. Obtain datasets from their recorded publishers, follow their licences, restore them locally, and regenerate path manifests before running training. Never copy a test manifest into training or calibration.

Example photo inspection with the packaged models:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_fabric.py `
  --image path\to\fabric_photo.jpg `
  --output results\inspection `
  --device cuda
```

Example C1 classifier command after the matching data and manifests are restored:

```powershell
.\.venv\Scripts\python.exe scripts\train_supervised.py mobilenet `
  --reuse-manifests `
  --manifest-dir manifests\classifier_benchmarks\c1_fabrid_plus_tilda `
  --output-dir models\classifier_mnv3_large_c1_tilda `
  --architecture mobilenet_v3_large --epochs 8 --batch 24 `
  --freeze-epochs 1 --learning-rate 0.00025 --backbone-lr 0.00005 --defer-test
```

To rebuild and train the C2 review-aware candidate after restoring the audited BDFD9, TILDA-OBB, FabriD data and source manifests:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_classifier_c2_unknown.py
.\.venv\Scripts\python.exe scripts\train_classifier_c2_unknown.py `
  --epochs 12 --batch 24 --eval-batch 64 --patience 4 `
  --freeze-epochs 1 --learning-rate 0.00015 --backbone-lr 0.00002
```

Run `scripts\evaluate_classifier_c2_unknown.py` only after the validation-selected checkpoint and cutoff are frozen. The trainer intentionally does not read the test manifest.

## Repository contents

- `scripts/` — training, dataset auditing, evaluation, export, and inspection utilities.
- `manifests/class_mapping.json` — supported classes and conservative source-label rules.
- `audit/datasets.csv` — audited and skipped sources, counts, labels, licences, and intended uses.
- `audit/research_sources.md` — reviewed public implementations and data/weight provenance.
- `PROJECT_CHECKLIST.md` — active phase status, validation gates, and deferred live work.
- `artifacts/final/` and `MODEL_ARTIFACTS.md` — selected model checkpoints, runtime variants, configuration, and SHA-256 checksums.
- `requirements.lock.txt` and `requirements-optimization.txt` — training and optional ONNX dependencies.

Selected final model artifacts are versioned under `artifacts/final/` with Git LFS. Raw datasets, local-path manifests, run logs, prediction images, and non-selected checkpoints are excluded. Some source dataset terms are unstated or limited; review the inventory before redistributing model artifacts or using them commercially.
