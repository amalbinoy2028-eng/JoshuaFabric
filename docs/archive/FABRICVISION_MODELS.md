> [Inspection targets](../INSPECTION_GOAL.md) and the [Phase 8 report](../PHASE8_REPORT.md) have the current status.

# FabricVision model workflow

| Job | Implementation | Evaluation |
|---|---|---|
| Flag unusual fabric | Anomalib PatchCore with the verified V4 backbone | Original locked evaluation and a separate FabriD follow-up using only clean official training images for the candidate memory bank |
| Outline defects | Segmentation Models PyTorch U-Net with an ImageNet ResNet34 encoder | Held-out AITEX, RAW-FABRID rolls and WFDD tiles. Defect Dice, overlap, positive tile recall and false alarms |
| Name the defect | Torchvision MobileNetV3 Small with a three-class head | Held-out FabriD crops with source-name and perceptual overlap screening. Low confidence goes to operator review |

The local implementations follow the original PatchCore release and Anomalib, the ResNet34 U-Net supported by Segmentation Models PyTorch, and the official Torchvision MobileNetV3 implementation. GLASS is a useful related anomaly-localization reference and the WFDD source. The architectures serve different roles in the pipeline, and the selected checkpoints are judged on the local data. [Original PatchCore](https://github.com/amazon-science/patchcore-inspection) · [Anomalib](https://github.com/open-edge-platform/anomalib) · [GLASS](https://github.com/cqylunlun/GLASS) · [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch) · [Torchvision](https://github.com/pytorch/vision)

The dataset audit covers AITEX, RAW-FABRID, WFDD, Kaggle version 3 and FabriD version 5. The 26,950 cleaned benchmark hashes passed, and the official AITEX archives matched byte for byte. FabriD classifier crops come from verified polygon rows. Categories are hole, stain and thread damage, with needle marks and missing yarn grouped under thread damage. Tests with manually marked crops measure the classifier. Testing crops proposed by U-Net is the separate integration check. Dataset audit (`audit/dataset_source_verification.json`, local run output) · Segmentation split audit (`manifests/unet/mask_audit.json`, local run output)

U-Net and PatchCore can flag regions independently. MobileNetV3 receives a crop for each proposed region, and predictions below the saved confidence threshold go to the operator. Scores depend on the camera and fabric, so factory acceptance requires footage from the intended setup.

## Sources and reproducibility

- Installed release pins are Anomalib 2.9.1 (Apache-2.0), Segmentation Models PyTorch 0.6.0 (MIT), and Torchvision 0.29.1+cu130 (BSD). ResNet34 and MobileNetV3 Small start from the corresponding Torchvision ImageNet weights. Project weights are fitted locally, and Kaggle image labels serve the existing image-level benchmark. [Requirements lock](../../requirements.lock.txt)
- The additional repository review covered a binary ResNet18 AITEX baseline, patch-wise textile inspection and a plain-weave FCN with yarn tracking. These provide useful reference designs for roll boundaries and localized evaluation. Their reported scores use their own splits and their trained weights were not imported. [AITEX ResNet18](https://github.com/waquararshadkhan/fabric-defect-detection) · [Patch-wise inspection](https://github.com/jraad/fabric_defect_detection) · [Plain-weave FCN](https://github.com/weningerleon/TextileDefectDetection)
- RAW-FABRID 1 and FabriD 5 are published under CC BY 4.0. Kaggle version 3 metadata reports CC0. AITEX and WFDD archives and provenance are in the source audit. Separate data redistribution terms for those releases were not established in this run. [RAW-FABRID](https://data.mendeley.com/datasets/db6g85xsyg/1) · [FabriD](https://data.mendeley.com/datasets/vncdwps24r/5) · [Kaggle](https://www.kaggle.com/datasets/ziya07/multi-class-fabric-defect-detection-dataset) · Source audit (`audit/dataset_source_verification.json`, local run output)
- ZJU-Leaper has multiple fabric groups and valuable masks. Its linked download could not be verified as a complete local release. TSFabrics was listed as a restricted production sequence in the public release notes reviewed. Both remain candidate sources outside this run. [ZJU-Leaper](https://nico-zck.github.io/zju-leaper/) · [TSFabrics availability reference](https://github.com/RGZ1989/data/blob/main/DATASET_LINKS.md)

## Rerun commands

```powershell
.\.venv\Scripts\python.exe scripts/verify_dataset_sources.py
.\.venv\Scripts\python.exe scripts/prepare_unet_manifest.py
.\.venv\Scripts\python.exe scripts/adapt_patchcore_fabrid.py
.\.venv\Scripts\python.exe scripts/train_supervised.py unet --epochs 6 --batch 8 --reuse-manifests
.\.venv\Scripts\python.exe scripts/train_supervised.py mobilenet --epochs 10 --batch 24 --eval-batch 64 --patience 3
.\.venv\Scripts\python.exe scripts/audit_unet_test.py
.\.venv\Scripts\python.exe scripts/inspect_fabric.py --crop-test --output results/all-models
```

Omit `--reuse-manifests` when preparing the U-Net tile manifests from the source-image split for the first time. Interrupted runs reuse `last.pt`, while evaluation loads `best.pt` with its validation-selected threshold.

The completed U-Net run stopped after three consecutive epochs below the best validation Dice and tested with batch size 24. The MobileNetV3 run resumed after epoch three with a larger validation batch and stopped after epoch nine. Source images, labels and masks were preserved. Exact saved manifests and epoch history are alongside each checkpoint. Completed comparison (`results/all-models/SUMMARY.md`, local run output)

## Phone recording needed for the deployment test

Record continuous video from multiple rolls at the intended mounting height, lighting and feed speed. Assign each video a roll ID, a capture-session ID, frame rate and the fabric type. Keep separate clean footage of each fabric for calibration. Mark each physical defect with one ID, its first and last visible frame, its class and outline where visible. Include clean footage, uneven light, motion blur, folds and two nearby defects. Keep at least one whole roll and capture session out of calibration. Use those labels to count missed defects, false alerts per minute, duplicate alerts, merged alerts and processing delay. The saved-video runner accepts `--video`, `--roll` and `--output`.
