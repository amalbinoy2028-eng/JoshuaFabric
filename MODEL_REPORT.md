# FabricVision model report

**Run date:** 16 December 2026
**Machine:** RTX 3050 Laptop GPU, 6 GB VRAM; 15.69 GiB RAM; Python 3.14.10; PyTorch 2.14.1+cu130.
**Meaning of this report:** measured still-image experiments. It is not a live inspection certification.

## Plain-English result

The strongest current combination is PatchCore V4 for unusual-area heatmaps, the retained U-Net baseline for mask experiments, and MobileNetV3-Large C1 for crop suggestions. The classifier improved on its development validation data after adding TILDA examples. On the untouched BDFD9 source test it did less well: only 10 of 14 clearly mapped oil-stain crops received the right top class, and the 90% confidence rule accepted only four. It also confidently assigned a supported label to 67 of 148 crops whose source labels were ambiguous or outside the three supported categories.

Use these models to demonstrate research results with a person reviewing every alert. Do not call the pipeline ready for unsupervised factory use or claim it handles every fabric defect.

## Model training and comparison

### PatchCore — “Does this look unusual?”

PatchCore is fitted by building a memory bank of normal image features; it does not train through conventional epochs. V4 used 1,233 clean images across 17 fabric profiles and produced a 3,943 × 1,536 memory bank. Its reported fit took 25.34 seconds on the earlier CUDA run.

| Candidate | Validation images | Accuracy | Precision | Recall | F1 | AUROC | Clean-image FPR | GPU ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V3 | 2,032 | 90.21% | 80.25% | 72.37% | 76.11% | 73.59% | 4.89% | 6.13 |
| V4 | 2,032 | 93.16% | 82.86% | 86.07% | **84.43%** | **84.07%** | 4.89% | 14.40 |
| Best V5 candidate (256 px, tiled) | 2,032 | 92.57% | 82.39% | 83.33% | 82.86% | 84.52% | 4.89% | 33.50 |

V4 is the selection: V5 did not improve F1, and V4 was much faster than the best V5 tiling candidate. V4's reserved 3,207-image test result was 87.22% accuracy, 73.17% precision, 76.66% recall, 74.88% F1, 92.16% AUROC, and 9.29% false positives among clean images. Earlier AITEX use during development means this test is not fully independent. The selected V4 checkpoint is packaged at `artifacts/final/patchcore_v4.pt` using Git LFS.

### U-Net — “Which pixels look defective?”

The retained baseline's existing test report shows 54.85% Dice, 37.79% IoU, and 60.38% positive-tile recall, with 549 false-positive normal tiles at its 0.25 cutoff. A four-epoch experiment added more mask-labelled fabric data. It reached only 24.81% Dice and 14.16% IoU on 7,094 test tiles at its selected 0.55 cutoff, so it was not adopted.

The source-by-source comparison explains why an aggregate is misleading:

| Source | Baseline val Dice | Expanded val Dice | Baseline test Dice | Expanded test Dice |
|---|---:|---:|---:|---:|
| AITEX | 0.457 | 0.186 | 0.140 | 0.000 |
| FabriD V5 | 0.057 | 0.203 | 0.052 | 0.198 |
| RAW-FABRID | 0.639 | 0.449 | 0.712 | 0.484 |
| WFDD | 0.000 | 0.000 | 0.116 | 0.006 |

The larger-data candidate improved FabriD mask overlap but degraded the other three sources. Its masks and the baseline test have already been seen during project development; treat these as development evidence, not an untouched final benchmark.

### MobileNetV3-Large — “What category might this crop be?”

Three supported suggestions are hole/tear, stain/discolouration, and pulled/broken thread. Source labels that do not clearly match those classes remain Unknown/Needs Review.

| Training run | Training crops | Best epoch | Validation crops | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| C0 MobileNetV3-Large, FabriD only | 1,431 | 7 of 8 | 578 | 75.43% | 76.34% |
| C1 MobileNetV3-Large, FabriD + TILDA | 2,247 | 8 of 8 | 578 | **80.97%** | **81.55%** |
| EfficientNet-B0 C0 comparison | 1,431 | 8 of 8 | 578 | 71.63% | 72.64% |

C1 improved validation macro-F1 by 5.22 percentage points. On TILDA validation crops, accuracy rose from 61.09% to 75.57%; FabriD validation accuracy stayed about 84.3%. This is a useful domain-specific gain, not proof of broad garment or phone generalization. C0 test results were viewed during development; C1's old combined test was deliberately deferred.

C1 per-class validation results:

| Class | Precision | Recall | F1 | Crops |
|---|---:|---:|---:|---:|
| Hole/tear | 83.45% | 88.97% | 86.12% | 136 |
| Stain/discolouration | 79.31% | 81.06% | 80.17% | 227 |
| Pulled/broken thread | 81.09% | 75.81% | 78.37% | 215 |

### Locked BDFD9 external-source check

The BDFD9 v3 official test split contains 142 images and 162 instances from mobile-captured knit/woven fabric. BDFD9 was not used to train, select, or calibrate C1. The source reports Hole/DropStitch annotation disagreement, so only its 14 Oil Spot instances count as a supported stain-class evaluation. The other 148 instances were treated as out-of-taxonomy/ambiguous and should be sent to review.

| Frozen CPU model | Oil Spot crops named stain | Accepted as stain at 0.90 | Accepted stain accuracy | Out-of-taxonomy crops wrongly accepted as known |
|---|---:|---:|---:|---:|
| FP32 ONNX | 9/14 (64.3%) | 4/14 | 4/4 (100%; only 4 accepted) | 66/148 (44.6%) |
| Gemm-only INT8 ONNX | 10/14 (71.4%) | 4/14 | 4/4 (100%; only 4 accepted) | 67/148 (45.3%) |

The selected 90% cutoff rejects 10 of the 14 stains for review. The small sample does not justify a strong stain-generalization claim. Unknown rejection is weak, especially for Yarn Dust: the optimized model confidently assigned a known class to 24/26 such crops. The INT8 model agreed with FP32 on 98.15% of 162 crops; one extra mapped stain was correct and one extra out-of-taxonomy crop was wrongly accepted. Keep review in the loop.

### Inference optimization

| Version | Validation accuracy | Validation macro-F1 | CPU batch-one p50 / p95 | Artifact size | Decision |
|---|---:|---:|---:|---:|---|
| ONNX FP32 | 80.97% | 81.55% | 1.83 / 1.97 ms | 16.81 MB | Reference |
| Selective INT8 on classifier Gemm layers; encoder Conv layers FP32 | 80.97% | 81.55% | **1.44 / 1.82 ms** | **13.15 MB** | CPU candidate; 21.8% smaller and faster in this model-only test |
| Full static INT8 | 62.11% | 61.27% | 2.56 / 2.88 ms | 4.70 MB | Rejected: lower accuracy and slower |
| CUDA FP16 | Same top-1 validation score | Same macro-F1 | 6.60 ms GPU p50 vs 6.09 ms FP32 | GPU runtime | Rejected: slower on this RTX 3050 |

INT8 calibration used 256 crops from training groups only. The original 0.90 cutoff was retained for the locked test; no BDFD9 score was used to recalibrate it. Timing excludes image loading and preprocessing and should not be read as phone-to-overlay latency.

## Dataset sources

`audit/datasets.csv` lists 19 audited or considered sources, with version, licence, actual local counts, labels, splits, grouping, exclusions, and intended use. Important local training/evaluation sources:

- **AITEX/AFID:** 247 local images (141 normal, 106 defective), 107 masks; used for PatchCore/U-Net. The publisher page's count differs by two images; this is recorded.
- **Kaggle Multi-Class Fabric v3:** 3,067 raw images, 2,909 in the frozen clean benchmark; image-level source labels only. Used for PatchCore, not exact mask/category supervision.
- **WFDD:** 4,101 raw, 3,942 in the frozen benchmark, 241 masks; used for PatchCore/U-Net.
- **RAW-FABRID v1:** 19,852 benchmark patches plus 709 high-resolution source images; used for PatchCore/U-Net with roll-aware grouping.
- **FabriD V5:** source polygon labels used by U-Net and verified labelled crops used by C0/C1. `needle mark` is no longer forced into the thread class.
- **TILDA-OBB v1:** 1,562 unique images and 1,959 oriented boxes; C1 uses mapped Hole/Stain/Thread Defect crops. Alternate C1-C4 exports duplicate the `ALL` images and are not counted again.
- **Garment_condition_holes:** 761 images and 1,494 valid hole boxes, with three malformed boxes excluded. Kept out of training; its split has no official test and no stain/thread labels.
- **BDFD9 v3:** 1,088 verified images and 1,388 instances; used only for the frozen external crop check described above.

Other considered sources are recorded as skipped or unverified where appropriate. Examples: ZJU-Leaper's licence/split conversion is unresolved; TSFabrics and LUSITANOv2 were not downloaded (the latter's images are about 37.6 GB); FabricSpotDefect has no clean negatives and was not downloaded; StitchingNet-Seg's data rights chain is unresolved. Fashion-category datasets without exact defect regions are not counted as localization data.

## Prediction evidence

The BDFD9 crop gallery contains correct stain labels, misses, false confident labels for out-of-scope defects, and review cases. The full-image inspection of one annotated Oil Spot image also shows the present integration failure: U-Net split the frame into 44 candidate regions. It is an example, not a measured image-level benchmark. PatchCore's red heatmap region overlaps the visible stained area, but still-image heatmaps do not establish defect boundaries or live reliability.

Local images and result reports are not committed to Git. They are saved in:

- `results/local-patchcore-2026-12-15/final-test/visuals/prediction-gallery.png`
- `results/bdfd9-test-locked/visuals/bdfd9_classifier_gallery.png`
- `results/bdfd9-test-locked/full-image-inspection/`

## Best available artifacts

| Job | Packaged artifact | Why |
|---|---|---|
| PatchCore anomaly scoring | `artifacts/final/patchcore_v4.pt` | V4 beat the tested V3/V5 candidates on validation F1. |
| U-Net mask proposal | `artifacts/final/unet_resnet34_baseline.pt` | Better general-source choice than the expanded candidate, though its error rate remains high. |
| Crop classification | `artifacts/final/mobilenet_v3_large_c1_tilda.pt` | Best validation macro-F1 among the tested classifier candidates. |
| Faster CPU classifier | `artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx` | Preserved validation quality and reduced model-only CPU time/size. |

The selected PatchCore V4 and U-Net baseline checkpoints, MobileNetV3-Large C1 checkpoint, and its FP32 and selective-INT8 ONNX artifacts are packaged under `artifacts/final/` using Git LFS. No raw dataset files, local-path manifests, logs, or generated images are included. AITEX and WFDD redistribution terms were not established in this audit; review [audit/datasets.csv](audit/datasets.csv) before redistributing these model artifacts or using them commercially.

## Honest limitations and next data

- The BDFD9 stain check has only 14 eligible instances; test score slices are small.
- Unknown rejection is not reliable. Yarn Dust often becomes stain; DropStitch and true holes are hard to separate.
- U-Net masks are fragmented on the BDFD9 full frame, and the expanded U-Net candidate did not generalize across sources.
- Garment-hole data do not test garment stains or threads. BDFD9 photos are not moving video.
- No annotated phone video was available. Duplicate event rate, nearby-defect separation, false alerts/minute, frame drops, sustained FPS, motion coverage, and phone-to-overlay p95 are unmeasured.
- Collect separately held-out phone video and hard negatives (prints, seams, folds, shadows, glare). Add more manually verified stains, holes, and fine thread defects with capture-session IDs and instance masks before tuning the current model.

## Reproduce the locked crop evaluation

After downloading/licensing the data, restoring local paths, and recreating the audit manifests:

```powershell
.\.venv\Scripts\python.exe scripts\audit_bdfd9.py
.\.venv\Scripts\python.exe scripts\evaluate_classifier_domains.py `
  --checkpoint models\classifier_mnv3_large_c1_tilda\best.pt `
  --manifest manifests\classifier_bdfd9\test_all.csv `
  --batch-size 16 --output results\bdfd9-test-locked\pytorch_report.json
.\.venv\Scripts\python.exe scripts\evaluate_onnx_manifest.py `
  --fp32-onnx models\classifier_mnv3_large_c1_tilda\onnx\classifier_fp32.onnx `
  --optimized-onnx models\classifier_mnv3_large_c1_tilda\onnx\classifier_gemm_int8_qdq.onnx `
  --manifest manifests\classifier_bdfd9\test_all.csv --threshold 0.90 `
  --output results\bdfd9-test-locked\onnx_report.json --cpu-threads 4
```
