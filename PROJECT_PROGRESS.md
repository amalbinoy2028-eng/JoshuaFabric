> Phase 8 is complete as a GPU replay experiment. [Current scores, checkpoints, and resume instructions](TRAINING_HANDOFF.md) supersede the historical entries below.

> [Current verification targets](INSPECTION_GOAL.md) and [repository validation](runs/jf_live_inspection_20261218/PUBLIC_CHECK.md) supersede earlier targets and status below.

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

## Continuous-inspection follow-up · 18 December 2026

- Audited the completed Phase 4 paired detector run and saved the consolidated result in `MODEL_AUDIT_2026-12-18.md`. RF-DETR Nano epoch 7 reached 70.7% IoU .50 recall on 976 development annotations, but alerted on 729/730 clean still images at score .05. Its end-to-end correct supported category count was 229/608. No acceptance gate is established by these still-image scores.
- Added `scripts/live_inspection.py` as a local camera capture-and-review prototype. It continuously writes a recording and timestamp sidecar on a separate capture worker, analyzes a bounded recent-frame queue, reports skipped frames and basic quality warnings, tracks candidate alerts, and exports event JSON/CSV, evidence images, and printable HTML.
- The prototype supports the packaged U-Net/PatchCore proposal pipeline with MobileNet C2 and optional Phase 4 Faster R-CNN Mobile or RF-DETR Nano localizers paired with C2. An unpaced Nano run on the 83-frame unlabelled WhatsApp clip produced the recording/report outputs but analyzed only 3/83 frames; that measures no video performance.
- Removed unused U-Net loading from the Phase 4 live detector modes so only the detector and C2 classifier occupy the inference path. A repeat source-FPS-paced Mobile replay of the same 2.76-second unlabelled clip analyzed 71/83 frames, reported 23.6 processed FPS and 38.9 ms per-frame pipeline p95, and logged 12 skipped frames. It demonstrates the end-to-end artifact path and capture continuity across analysis gaps. Results vary between short repeats; the clip is not an acceptance benchmark and the skipped frames fail the zero-gap requirement. No camera endpoint or labeled phone session was available.
- The Phase 4 Nano mode also completed a paced smoke run on that clip: 67/83 frames analyzed, 22.3 processed FPS, 48.5 ms per-frame pipeline p95, 16 skipped frames, and two review alerts. The clip has no defect labels, so these are software/throughput diagnostics only.
- See `LIVE_INSPECTION.md` for setup and limitations. Live recall, precision, AP, classification at event level, false alerts/minute, frame rate, delay, coverage gaps, duplicate rate, and record completeness remain UNVERIFIED. Capture unseen labeled phone sessions before attempting the user’s minimum and ideal gates.

## GitHub handoff

The source, inventory, requirements, reports, corrected source-class mapping, selected model artifacts, and C2 training/evaluation workflow are published to `https://github.com/amalbinoy2028-eng/JoshuaFabric.git` on branch `main`. The first project commit is `0ff5587`; portable model packaging is in `47fe33b`; the C2 checkpoint and workflow are in `cdbf4a9`. Model files use Git LFS; datasets, local-path manifests, logs, generated images, and non-selected checkpoints remain excluded. AITEX and WFDD redistribution terms are not established in the source audit; review those records before redistributing the derived model artifacts or using them commercially.

## Saved-media validation and hard-negative calibration · 18 December 2026

- The active phase-by-phase checklist is [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md). It records current gates, deferred work, and the evidence required to advance each phase.
- Downloaded Fabric Anomaly Recognition Dataset v1 from its CC BY 4.0 publisher record. ZIP CRC passed; local SHA-256 is `23bbf62946064bd7b062de7005a3dfc9cc5e15caf3d589b060f17d4113757477`. Audit decoded all 2,157 images. The export has 1,354 valid mapped boxes (689 Hole, 665 Broken End); its 842 oil-stain images have no paired boxes, one row is misclassified, and two Broken End images lack labels. Only valid Hole/Broken End boxes entered the group-separated manifests. No byte-identical overlap was found against 23,363 existing project-manifest images. dHash near-matches were not used for splitting because repeated fabric patterns caused false duplicate clusters.
- Ran the Nano threshold sweep before further detector training. At score 0.05, box recall was 89.2% @ IoU .25 and 70.7% @ .50, while 729/730 known-clean images alerted. The operating cutoff 0.2909 reduced the calibration-clean alerts to 6/643 but still flagged 25/87 challenge-clean images and retained only 49.3% recall @ IoU .25. No tested cutoff reaches the 95% recall target. See `results/phase4_confidence_calibration/nano/`.
- Mined 642 top-scoring clean-image proposals from the 643-image WFDD calibration subset. The crops and annotated source gallery are under `results/phase4_hard_negatives/nano/`; these are development training examples and are not reused for evaluation.
- Exported U-Net heatmap/ground-truth overlays for every row in the 7,094-tile expanded test manifest for both the baseline and expanded checkpoints (14,188 overlays). Open `results/verification_gallery/unet/index.html` to filter by model and source.
- No long detector retraining has started yet. The next detector run is a short hard-negative candidate, selected on development data only, then scored once on the separate downloaded-source test partitions. The stored 83-frame video remains unlabelled, and camera/live-capture validation remains deferred.
