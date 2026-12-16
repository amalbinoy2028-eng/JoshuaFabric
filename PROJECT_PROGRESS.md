# FabricVision progress

Updated 16 December 2026. This is the current verified handover record.

## Local machine

- Windows, Python 3.14.10, PyTorch 2.14.1+cu130.
- NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM; CUDA available.
- 15.69 GiB RAM installed; 6.16 GiB free when checked.
- Project drive: 157.1 GiB total, 102.2 GiB free when checked.

## Completed work

- Restored and checked the four original active datasets and their frozen project manifests. Existing PatchCore V3/V4 checkpoints and reports remain intact.
- Reproduced full V3/V4 comparison on the same 2,032-image validation split. V4 achieved 84.43% F1 and 84.07% AUROC; V3 achieved 76.11% F1 and 73.59% AUROC.
- Compared V5 candidates. Best V5 validation F1 was 82.86%; V4 remains the selected PatchCore model. V4 was evaluated on the 3,207-image reserved test, with 74.88% F1 and 9.29% false positives among clean images. Earlier AITEX use limits the test's independence.
- Kept the existing U-Net checkpoint. A four-epoch expanded-data candidate helped FabriD V5 mask overlap but regressed AITEX, RAW-FABRID, and WFDD on the same domain comparison; it is not selected as the general model.
- Trained MobileNetV3-Large C0 and C1 for eight epochs, and EfficientNet-B0 C0 for eight epochs. C1 adds TILDA-OBB training crops. On identical validation crops, MobileNet macro-F1 improved from 76.34% to 81.55%; EfficientNet-B0 reached 72.64% and was not selected.
- Trained MobileNetV3-Large C2 for 12 epochs with a fourth unknown/review output. It initializes from C1 and adds official BDFD9 train/validation crops plus TILDA Cut/Foreign Object review crops. The 12th epoch was selected at 81.20% four-class validation macro-F1; the frozen 0.80 cutoff accepted 386/608 known validation crops at 92.23% accuracy and routed 352/365 unknown crops to review.
- Exported and checked ONNX FP32. Selective classifier-head INT8 retained C1's validation accuracy and macro-F1 while reducing the model file from 16.81 MB to 13.15 MB. Full INT8 lost substantial accuracy and was rejected.
- Evaluated C2 once on 930 official test crops after freezing epoch and cutoff. At 0.80 it accepted 459/661 known crops at 93.90% accuracy and falsely accepted 19/269 unknown crops; C1 falsely accepted 100/269 at its original 0.90 cutoff. Pooled known-class macro-F1 on the same 647 FabriD/TILDA test crops was 84.79% for C2 and 84.06% for C1. C1's earlier BDFD9 result remains 10/14 Oil Spots named correctly, only 4/14 accepted at 0.90, and 67/148 out-of-taxonomy crops accepted.
- C2 did not use BDFD9 test crops for fitting, selection, or cutoff calibration, but BDFD9 train/validation data were used and the C1 test result had already been viewed. Treat the C2 result as an official held-out split check on a source known during training, not an unseen-source result. TILDA unknown test crops are also from a source represented in training.
- Ran U-Net + C2 on the same 688 full test images with one-to-one crop-window matching. U-Net emitted 27,616 regions but matched only 156/930 crop windows (16.77% recall); 27,460 proposals were unmatched. C2 macro-F1 was 74.03% on those 156 matched proposals. This confirms localization remains the dominant pipeline failure.
- Generated classifier success/failure examples and one full-image PatchCore/U-Net inspection. On that stained BDFD9 image, U-Net fragmented its proposals into 44 candidate regions; the integrated output is not ready for automatic use.

## Current model choices

| Job | Local checkpoint/artifact | Decision |
|---|---|---|
| Anomaly detection | `artifacts/final/patchcore_v4.pt` | PatchCore V4; strongest verified validation result among V3/V4/V5 candidates. |
| Pixel masks | `artifacts/final/unet_resnet34_baseline.pt` | Retain the baseline; expanded candidate is rejected as a general replacement. |
| Review-aware crop category | `artifacts/final/mobilenet_v3_large_c2_unknown.pt` | Current photo-mode candidate; explicit review output. Results are not evidence of unseen-source or factory readiness. |
| Faster CPU three-class reference | `artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx` | C1 validation quality matched FP32; measured model-only CPU p50 was 1.44 ms. Pair with C1 checkpoint; C2 has no measured CPU artifact yet. |

## Data inventory and limits

`audit/datasets.csv` contains 19 audited or considered data sources. Locally used sources include AITEX/AFID, Kaggle Multi-Class Fabric v3, WFDD, RAW-FABRID, FabriD V5, TILDA-OBB, the garment-hole snapshot for exploratory external checks, and BDFD9. C2 uses only BDFD9 official train/validation splits; only Oil Spot maps to stain, while Hole/DropStitch and other unsupported labels map to review. The BDFD9 test was not used to fit C2, select its epoch, or calibrate its cutoff.

The BDFD9 ZIP and nested ZIP passed CRC checks. Audit counts match its metadata: 1,088 images; 1,388 instances; 1,241 boxes; 147 original polygons; 0 corrupt images, missing labels, invalid box rows, exact cross-split duplicate groups, or group-ID leaks. The source's polygon export also contains box-shaped proxies, which are not treated as genuine masks.

The source inventory also records skipped candidates and why they were not used, including unresolved terms/splits, unavailable archives, large downloads, or labels unsuitable for the supported product categories. See `audit/research_sources.md`.

## Local evidence

Datasets, local manifests, training logs, generated prediction images, and non-selected checkpoints remain local and are excluded from Git. The selected final model artifacts are packaged under `artifacts/final/` using Git LFS. Key evidence paths:

- PatchCore gallery: `results/local-patchcore-2026-12-15/final-test/visuals/prediction-gallery.png`
- BDFD9 category gallery: `results/bdfd9-test-locked/visuals/bdfd9_classifier_gallery.png`
- BDFD9 full-image heatmaps: `results/bdfd9-test-locked/full-image-inspection/`
- Machine-readable BDFD9 audit and predictions: `audit/bdfd9_audit.json` and `results/bdfd9-test-locked/`
- C2 full-image pipeline report/gallery: `results/classifier_mnv3_large_c2_unknown/pipeline-test/`

## Resume point

Still-image training and the current official-split evaluation are complete. C2 has no ONNX export or measured CPU speed; the C1 selective-INT8 model remains the only measured CPU classifier option. No annotated moving-phone video is available, so tracking duplicates, false alerts per clean minute, frame drops, motion coverage, and phone-to-overlay latency remain unmeasured. The 14 eligible BDFD9 Oil Spot examples are too few for a strong stain-generalization claim, and C2 has not been evaluated on a genuinely new source after training. Next, collect separately held-out phone footage and new-source crops, especially small thread/hole defects and unfamiliar clean lookalikes. Treat BDFD9 test results as fixed evidence; do not tune C2 against them.

## GitHub handoff

The source, inventory, requirements, reports, corrected source-class mapping, selected model artifacts, and C2 training/evaluation workflow are published to `https://github.com/amalbinoy2028-eng/JoshuaFabric.git` on branch `main`. The first project commit is `0ff5587`; portable model packaging is in `47fe33b`; the C2 checkpoint and workflow are in `cdbf4a9`. Model files use Git LFS; datasets, local-path manifests, logs, generated images, and non-selected checkpoints remain excluded. AITEX and WFDD redistribution terms are not established in the source audit; review those records before redistributing the derived model artifacts or using them commercially.
