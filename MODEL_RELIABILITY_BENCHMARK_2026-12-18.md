> [Current verification targets](INSPECTION_GOAL.md) and [repository validation](runs/jf_live_inspection_20261218/PUBLIC_CHECK.md) supersede earlier targets and status below.

# FabricVision reliability benchmark — 18 December 2026

## Decision

The strongest current cross-source crop-classification candidate is the four-outcome MobileNetV3-Large D1 run. It adds the audited Garment_condition_holes training split and retains an explicit Unknown/Review output. On that source's held-out validation crops it reached 86.7% top-1 accuracy and 91.8% accuracy among accepted labels at 85.9% coverage. It also reduced false-known decisions on the existing C2 unknown test examples relative to the original 12-epoch C2 run at the same 0.80 threshold.

D1 is an experimental candidate, not a certified live-camera model. The higher pooled validation macro-F1 belongs to D0 after longer training, while D1 generalizes much better to the added garment-hole source. The segmentation and proposal results still limit full-frame defect detection, and there is no annotated phone video or phone-runtime benchmark in this workspace. The packaged `artifacts/final` checkpoints are therefore left unchanged.

## Candidate status

| Model | Latest verification | Status |
|---|---|---|
| PatchCore V4 | Frozen V4 bank has 3,943 × 1,536 features from 1,233 normal images. An additional source-specific bank comparison on 475 FabriD validation images raised AUROC from 0.531 to 0.652–0.661, but the frozen V4 threshold gave a 97–99% clean-image false-positive rate on that source. | Keep V4 for its prior benchmark; do not use one global cutoff across these sources. PatchCore has no SGD epochs. |
| ResNet34 U-Net | The lower-learning-rate D0 continuation selected epoch 9, then stopped at epoch 14 after validation stalled. On the shared test split it improved AITEX Dice but reduced RAW-FABRID and WFDD Dice (details below). | Keep the existing baseline as the broad default; retain the continuation as a source-specific candidate. More epochs did not produce a uniform cross-source gain. |
| MobileNetV3-Large C2 D0 | Continued from 24 epochs to 34; early stopping selected epoch 28 at 83.35% validation macro-F1. The 930-crop historical test reached 85.16% macro-F1. | Highest pooled score, but its validation-selected 0.65 cutoff was slightly below the 90% unknown-review target on test (27/269 unknown crops accepted). |
| MobileNetV3-Large C2 D1 | 24-epoch run; best epoch 22 at 82.16% shared validation macro-F1. Adds official Garment_condition_holes train images to C2 D0. | Best current cross-source hole-class candidate. Its frozen 0.80 threshold improves source-specific garment validation and test-set abstention; it trades a small amount of pooled macro-F1. |
| MobileNetV3-Large C2 D2 | 24-epoch source × class-balanced comparison; best epoch 22 at 81.65% validation macro-F1. | More conservative review behavior, with lower known-class coverage. Not selected over D1 for the garment-hole objective. |
| EfficientNet-B0 C2 D0 | 24 epochs; best validation macro-F1 80.40%. | Not selected; MobileNetV3-Large scored higher on the same validation mix. |

## Classifier evidence

All C2 candidates use the same frozen 973-crop validation and 930-crop test manifests, plus the same three supported defect labels and Unknown/Review output. The threshold in each report was selected on validation only.

| Candidate | Shared validation macro-F1 | Historical test macro-F1 | Test threshold | Known crops accepted | Accepted-known accuracy | Unknowns falsely accepted |
|---|---:|---:|---:|---:|---:|---:|
| Original C2, 12 epochs | 81.20% | 82.90% | 0.80 | 459 / 661 | 93.90% | 19 / 269 |
| D0, continued to epoch 34; best epoch 28 | 83.35% | 85.16% | 0.65 | 565 / 661 | 92.04% | 27 / 269 |
| D1, garment holes added; best epoch 22 | 82.16% | 83.28% | 0.80 | 466 / 661 | 94.21% | 13 / 269 |

D1's 128 held-out garment-hole crops had 111 correct top-1 predictions (86.7%). At its frozen 0.80 cutoff, it accepted 110/128 (85.9% coverage), with 101/110 accepted labels correct (91.8%). D0 scored 53/128 top-1 (41.4%) on the same crops; D2 scored 110/128 (85.9%) with 96/105 accepted labels correct (91.4%). The source has no official test split, and these crops measure classification inside padded annotation boxes, not finding the defect in a full frame.

At the stricter 0.90 diagnostic cutoff, D1 accepted 395/661 known test crops at 95.44% accepted-known accuracy and falsely accepted 7/269 unknown crops. On the TILDA unknown subset it falsely accepted 12/121 at the validation-selected 0.80 cutoff. The C2 test results are held-out from C2 fitting and threshold selection, but BDFD9 test crops were previously examined during C1 development and TILDA is represented in training. They are not a pristine unseen-source benchmark.

The garment source contributes 697 official train images and 1,366 valid box instances; the 64-image official validation split contributes 128 crops. Exact and perceptual overlap checks against the C2 images found no matches. It contains holes only and has no phone video, stains, or thread-defect labels.

## Segmentation and localization

The candidate U-Net was selected on shared validation data with its saved 0.25 threshold. Test results against the retained baseline:

| Source | Baseline Dice / positive-tile recall / normal false alarms | Lower-LR candidate Dice / positive-tile recall / normal false alarms |
|---|---|---|
| AITEX | 0.140 / 51.7% / 35 | 0.275 / 62.1% / 8 |
| RAW-FABRID | 0.712 / 89.2% / 491 | 0.682 / 75.8% / 55 |
| WFDD | 0.116 / 28.0% / 23 | 0.051 / 12.5% / 0 |

This is a clear false-alarm versus recall tradeoff, not a universal improvement. The earlier frozen full-image U-Net + C2 proposal check on 688 still test images found 156/930 annotated crop windows (16.8% proposal recall), emitted 27,616 regions, and averaged 129.8 ms/image on the local machine. The classifier cannot recover a defect that localization misses. These numbers use a crop-window match and are not pixel-mask or live-video scores.

## Mobile inference and live camera status

The repository has a saved-video inspection command, but this run has no recorded phone video, no camera-stream acceptance test, and no Android/iOS app. The video path uses U-Net region proposals, optional PatchCore heatmaps, and a crop classifier; the current 16.8% proposal recall is not ready for dependable live alerts. Mobile-device frame rate, sustained thermal behavior, dropped-frame rate, alert duplication, and phone-to-overlay latency remain unmeasured.

The C2 D1 checkpoint and its CPU ONNX export/optimization report are under `models/experiments/classifier_c2_d1_garment_resume24/`. The ONNX export is a crop classifier, not an end-to-end camera detector. CPU timing excludes camera capture, image decoding, U-Net proposals, tracking, and display, and was measured on this PC rather than a phone.

## Reproducible evidence files

- C2 D0 continuation log and selected checkpoint: `logs/experiments/classifier_c2_d0_resume36.log`, `models/experiments/classifier_c2_d0_resume36/best.pt`.
- D0 held-out test: `results/experiments/classifier_c2_d0_resume36/test_report.json`.
- D1 held-out test and garment validation: `results/experiments/classifier_c2_d1_garment_resume24/test_report.json`, `results/experiments/classifier_c2_d1_garment_resume24/garment_validation.json`.
- D2 garment validation: `results/experiments/classifier_c2_d2_source_balanced_resume24/garment_validation.json`.
- U-Net source comparison: `results/experiments/unet_d0_lowlr24_compare/unet_domain_comparison.json`.
- PatchCore source-bank comparison: `models/experiments/patchcore_bank_comparison/report.json`.
- Earlier full-image proposal evidence: `results/classifier_mnv3_large_c2_unknown/pipeline-test/pipeline_crop_test.json`.

## Next benchmark needed

Record and label continuous phone video from held-out fabrics and capture sessions. Track every physical defect across frames, include clean footage and lookalikes (prints, seams, folds, shadows and glare), and report per-defect recall, false alerts per clean minute, duplicate/merged alerts, frame rate, dropped frames and phone-to-overlay p95 latency. Keep at least one full roll/session out of model selection. Do not raise or lower the live threshold from the historical still-image test sets.
