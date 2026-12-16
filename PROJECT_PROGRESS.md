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
- Audited TILDA-OBB v1, a pinned garment-hole dataset snapshot, and BDFD9 v3. The selected C1 classifier uses FabriD V5 and TILDA training data only; BDFD9 was kept out of fitting and threshold calibration.
- Exported and checked ONNX FP32. Selective classifier-head INT8 retained C1's validation accuracy and macro-F1 while reducing the model file from 16.81 MB to 13.15 MB. Full INT8 lost substantial accuracy and was rejected.
- Ran a locked BDFD9 v3 official-test check: 142 images and 162 annotated instances. Only 14 Oil Spot crops have an unambiguous match to the supported stain class. The optimized model named 10/14 correctly; only 4/14 passed the 0.90 confidence threshold. Of 148 ambiguous or unsupported source-class crops, it incorrectly accepted 67 as one of the three known classes.
- Generated classifier success/failure examples and one full-image PatchCore/U-Net inspection. On that stained BDFD9 image, U-Net fragmented its proposals into 44 candidate regions; the integrated output is not ready for automatic use.

## Current model choices

| Job | Local checkpoint/artifact | Decision |
|---|---|---|
| Anomaly detection | `artifacts/final/patchcore_v4.pt` | PatchCore V4; strongest verified validation result among V3/V4/V5 candidates. |
| Pixel masks | `artifacts/final/unet_resnet34_baseline.pt` | Retain the baseline; expanded candidate is rejected as a general replacement. |
| Crop category | `artifacts/final/mobilenet_v3_large_c1_tilda.pt` | Best validation classifier, but BDFD9 shows weak unfamiliar-class rejection. Use Needs Review; not autonomous classification. |
| Faster CPU crop category | `artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx` | Validation quality matched FP32; measured model-only CPU p50 was 1.44 ms. Keep FP32 available as comparison/fallback. |

## Data inventory and limits

`audit/datasets.csv` contains 19 audited or considered data sources. Locally used sources include AITEX/AFID, Kaggle Multi-Class Fabric v3, WFDD, RAW-FABRID, FabriD V5, TILDA-OBB, the garment-hole snapshot for exploratory external checks, and BDFD9 for an official-test crop check. BDFD9 was not used for training. Only its Oil Spot class was scored as stain; its Hole and DropStitch labels remain ambiguous, and other classes remain out of taxonomy.

The BDFD9 ZIP and nested ZIP passed CRC checks. Audit counts match its metadata: 1,088 images; 1,388 instances; 1,241 boxes; 147 original polygons; 0 corrupt images, missing labels, invalid box rows, exact cross-split duplicate groups, or group-ID leaks. The source's polygon export also contains box-shaped proxies, which are not treated as genuine masks.

The source inventory also records skipped candidates and why they were not used, including unresolved terms/splits, unavailable archives, large downloads, or labels unsuitable for the supported product categories. See `audit/research_sources.md`.

## Local evidence

Datasets, local manifests, training logs, generated prediction images, and non-selected checkpoints remain local and are excluded from Git. The selected final model artifacts are packaged under `artifacts/final/` using Git LFS. Key evidence paths:

- PatchCore gallery: `results/local-patchcore-2026-12-15/final-test/visuals/prediction-gallery.png`
- BDFD9 category gallery: `results/bdfd9-test-locked/visuals/bdfd9_classifier_gallery.png`
- BDFD9 full-image heatmaps: `results/bdfd9-test-locked/full-image-inspection/`
- Machine-readable BDFD9 audit and predictions: `audit/bdfd9_audit.json` and `results/bdfd9-test-locked/`

## Resume point

Still-image training and the current locked-source evaluation are complete. No annotated moving-phone video is available, so tracking duplicates, false alerts per minute, frame drops, motion coverage, and phone-to-overlay latency remain unmeasured. The 14 Oil Spot examples are too few to support a strong stain generalization claim. Next, collect separately held-out phone footage and a larger, carefully annotated mobile crop set, especially unfamiliar clean lookalikes and small thread/hole defects. Do not tune the current threshold against BDFD9 test results.

## GitHub handoff

The source, inventory, requirements, reports, corrected source-class mapping, and selected final model artifacts are published to `https://github.com/amalbinoy2028-eng/JoshuaFabric.git` on branch `main`. The first project commit is `0ff5587`; portable model packaging is in `47fe33b`. Model files use Git LFS; datasets, local-path manifests, logs, generated images, and non-selected checkpoints remain excluded. AITEX and WFDD redistribution terms are not established in the source audit; review those records before redistributing the derived model artifacts or using them commercially.
