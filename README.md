# JoshuaFabric

FabricVision is a research project for spotting fabric irregularities in images. It combines three models with different jobs:

- **PatchCore** flags areas that differ from clean fabric and produces an anomaly heatmap.
- **U-Net** proposes pixel regions from its learned defect mask.
- **MobileNetV3-Large** suggests hole/tear, stain/discolouration, or pulled/broken thread from a crop. Low confidence should go to review.

These models are adapted research components. The results below are measurements on the data described in the inventory, not claims of universal defect coverage or live production readiness.

## Verified status · 16 December 2026

- **PatchCore:** V4 is the current best local checkpoint. On the shared 2,032-image validation set it reached 84.43% F1, versus 76.11% for V3. It is slower (14.40 ms/image GPU versus 6.13 ms). The best V5 candidate reached 82.86% F1, so it did not replace V4. On the reserved 3,207-image test, V4 reached 74.88% F1 and a 9.29% clean-image false-positive rate. AITEX had been used during development, so that test is not fully independent.
- **U-Net:** the retained baseline reached 54.85% Dice on its existing test report. A four-epoch experiment adding more polygon data improved FabriD localization but regressed AITEX, RAW-FABRID, and WFDD; it is not selected as a general replacement.
- **MobileNetV3-Large:** C1 was trained for eight epochs using FabriD V5 crops plus mapped TILDA-OBB training crops. On the same 578 validation crops, macro-F1 rose from 76.34% (FabriD-only C0) to 81.55% (C1). A small independent-source BDFD9 check found only 10/14 Oil Spot crops as stain; just 4/14 passed the frozen 0.90 confidence cutoff. Of 148 out-of-taxonomy/ambiguous crops, the selected CPU candidate incorrectly accepted 67 as known classes. This is not reliable enough for automatic category decisions.
- **CPU classifier option:** selective INT8 quantization of only the classifier layers preserved validation accuracy and macro-F1, reduced the ONNX file from 16.81 MB to 13.15 MB, and reduced measured CPU batch-one p50 from 1.83 ms to 1.44 ms. This is model-only time; it excludes decoding, cropping, and image preprocessing. Full INT8 was substantially less accurate and slower, so it was rejected.
- **Live phone scanning:** not validated. No held-out annotated phone video was available.

See [MODEL_REPORT.md](MODEL_REPORT.md) for the detailed comparison and limitations, [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md) for the packaged models and checksums, [audit/datasets.csv](audit/datasets.csv) for the data inventory, and [audit/research_sources.md](audit/research_sources.md) for source and code provenance.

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

## Repository contents

- `scripts/` — training, dataset auditing, evaluation, export, and inspection utilities.
- `manifests/class_mapping.json` — supported classes and conservative source-label rules.
- `audit/datasets.csv` — audited and skipped sources, counts, labels, licences, and intended uses.
- `audit/research_sources.md` — reviewed public implementations and data/weight provenance.
- `artifacts/final/` and `MODEL_ARTIFACTS.md` — selected model checkpoints, runtime variants, configuration, and SHA-256 checksums.
- `requirements.lock.txt` and `requirements-optimization.txt` — training and optional ONNX dependencies.

Selected final model artifacts are versioned under `artifacts/final/` with Git LFS. Raw datasets, local-path manifests, run logs, prediction images, and non-selected checkpoints are excluded. Some source dataset terms are unstated or limited; review the inventory before redistributing model artifacts or using them commercially.
