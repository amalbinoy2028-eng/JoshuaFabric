> [Current verification targets](INSPECTION_GOAL.md) and [repository validation](runs/jf_live_inspection_20261218/PUBLIC_CHECK.md) supersede earlier targets and status below.

# FabricVision model refinement

## PatchCore

1. Compare the existing WideResNet50-2 bank at 256, 224, and 192 pixels with two newly fitted, source-balanced banks. Keep validation, normalization, scoring, and the GPU batch size fixed for comparison.
2. Select by F1 on the original 2,032 validation images. Allow a faster model when its F1 is within 0.5 percentage points, recall is within one point, and GPU forward time falls by at least 15%. Benchmark CPU tensor layout on matched validation images and preserve the faster layout only if its scores remain close.
3. Freeze checkpoint, image decision thresholds, and pixel threshold. Rerun the existing 3,207-image test as a reproducibility check. Evaluate the official FabriD V5 test images separately with the global threshold learned from the original validation data. Exclude exact matches and conservative perceptual-repeat candidates before scoring. FabriD does not participate in model selection.
4. Save the checkpoint, exact training rows, settings, reports, prediction files, CPU and GPU measurements, and limitations. Keep the previously frozen V4 and V5 results available as references.

## U-Net implementation plan

The image-level AITEX, RAW-FABRID and WFDD split files and mask audit are in [manifests/unet](manifests/unet). RAW-FABRID uses the patch representation. The 293 reserved defective patches from eligible training rolls have real masks and may be used for segmentation training. Rollo2A and Rollo4A remain validation and test respectively. WFDD defect masks remain reserved for testing. AITEX images with missing or empty defect masks were excluded.

1. Generate overlap tiles after assigning source images to their audited splits. Union multiple AITEX masks, preserve normal tiles with empty masks and prioritize positive tiles that retain small defects.
2. Smoke-test ResNet34 U-Net on mixed positive and normal tiles, then train a 256-pixel baseline with BCE plus Dice. Save resumable optimizer and model state and select using validation Dice and region recall.
3. Compare a smaller encoder and a larger tile only after the baseline is measurable. Tune mask and minimum-region thresholds on validation, freeze the winner, and test once on the locked split.
4. Measure normal-image false alarms, defect overlap, small-defect and multi-region recall, and CPU/GPU speed. Use actual camera footage for a separate deployment check. Keep U-Net and PatchCore decisions independent.
