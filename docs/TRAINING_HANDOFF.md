# FabricVision training handoff

Phase 6 stain Nano epoch 1 remains the reference. Warmed Nano ROI is the next fixed-camera throughput candidate. Mobile ROI had the best matched box count among the FP32 configurations and emitted many candidates on replay. EfficientAD remains an anomaly review pilot. The 15 FPS replay and coverage gates are still open. [Phase 8 results and evidence](PHASE8_REPORT.md)

## Install the inference and continuation weights

From the repository root, finish the [quick start](../README.md) and run the commands below in PowerShell. Phase 8 replay and Nano continuation use the pinned RF-DETR source. Photo and basic U-Net replay use the base environment alone.

Run `py -3.14 scripts/restore_training_handoff.py` to verify the ten handoff checkpoints. If the branch you cloned has source and metadata only, extract the verified private weight archive described below into the checkout and repeat the check. See the [hosted training guide](HOSTED_TRAINING.md) for Colab or Kaggle.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-rfdetr.txt
& $python -m pip check
New-Item -ItemType Directory -Force downloads/upstream | Out-Null
git clone https://github.com/roboflow/rf-detr.git downloads/upstream/rf-detr
git -C downloads/upstream/rf-detr checkout b2b16ff8c4287f5c7582fa9b4b97c4d9842f45d4
if (-not (Test-Path -LiteralPath downloads/rf-detr-nano.pth)) {
    curl.exe -fL https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth -o downloads/rf-detr-nano.pth
    if ($LASTEXITCODE -ne 0) { throw 'RF-DETR initialization download failed' }
}
$expected = 'D8D6B9EE57D4D0ED2B1F305163624712A0532CB7BCE0C747317984FC5457440D'
if ((Get-FileHash downloads/rf-detr-nano.pth -Algorithm SHA256).Hash -ne $expected) {
    throw 'RF-DETR initialization checksum mismatch'
}
& $python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
& $python scripts/restore_training_handoff.py --install-weights
```

The restore command checks every checkpoint's size and SHA-256. It installs matching weights at the locations expected by the scripts and refuses to overwrite a different checkpoint. If an experiment already occupies a destination, use a fresh checkout for handoff. [Checkpoint inventory and destinations](../artifacts/handoff/CHECKSUMS.json)

## Replay Phase 8 without datasets

Use the published calibration and committed test-only clips after installing the weights and RF-DETR files above. The warmed ROI command runs both detectors and writes six per-clip reports under `runs/phase8/replay_warm/`.

```powershell
powershell -File scripts/phase8_replay.ps1 -Warm -RoiOnly -SkipCompleted
```

To reproduce the full cold comparison also run `powershell -File scripts/phase8_replay.ps1 -SkipCompleted`. For a recalibrated experiment, pass `-Calibration runs/phase8/development_exact.json` after regenerating it with the development data. Use a fresh run directory or move prior output aside when comparing a different calibration. Keep original clips, extracted frames, and derived crops out of training, calibration, and model selection. [Phase 8 report](PHASE8_REPORT.md) and [replay clip inventory](../video/README.md)

## Restore source data privately

| Local transfer file | Contents |
| --- | --- |
| `runs/transfer/fabricvision-phase8-weights.zip` | Ten continuation and inference checkpoints, portable Phase 7 manifest, and the RF-DETR initialization file |
| `runs/transfer/fabricvision-phase7-source-images.zip` | The 5,309 publisher images required by the two frozen Phase 7 arms |
| `runs/transfer/SHA256SUMS.txt` | Checksums for both archives |
| `runs/transfer/fabricvision-phase7-exact-caches.zip` and `.zip.sha256` | Original Nano preprocessing outputs for another OS or image-library build |
| `runs/transfer/fabricvision-c2-training-inputs.zip` and `.zip.sha256` | D0 and D1 train/validation manifests with relative paths and 4,206 original images |

Copy the files you need from the first device by a private means consistent with publisher terms. Compare `Get-FileHash <archive> -Algorithm SHA256` with `SHA256SUMS.txt`. In a fresh checkout, extract selected archives into the root so that `artifacts/`, `downloads/`, and `datasets/` are populated. The weight archive is a fallback for the handoff checkpoints. The still-image files under `artifacts/final/` come from Git LFS. The source-image archive covers Phase 7 training and development and contains no test clips or sealed holdout material.

You can also restore the published source archives into the relative layout recorded in `artifacts/handoff/phase7_training.json.gz`. Use the original versions of FabriD V5, TILDA-OBB, BDFD9, Garment Condition Holes, WFDD, RAW-FABRID, and FabricSpotDefect. The restore command lists missing paths and checks original bytes and regenerated caches. `scripts/restore_datasets.py` is a legacy extractor/remapper for the earlier audit manifests and needs those audit CSVs. [Publisher inventory and source terms](../audit/datasets.csv)

## Continue the Phase 7 Nano experiments

```powershell
& $python scripts/restore_training_handoff.py --arm control --materialize
& $python scripts/train_phase5_pair_nano.py control --root runs/handoff_phase7 --initial-checkpoint runs/phase6_rolls/stain_pattern/epoch1.pt --epochs 2
```

Replace `control` with `small_spot` in both commands for the tighter-crop arm. Restore creates a host-local manifest, regenerates the 384×384 caches, verifies their original hashes, and creates a locally bound `last.pt` with the saved model, optimizer and RNG states. The included checkpoints are at epoch 1. The trainer takes an absolute epoch count, so `--epochs 2` adds one epoch. Use fresh development data for a new experiment. The historical tighter-crop arm regressed, and the control did not displace the Phase 6 reference.

## Continue the C2 D0/D1 classifiers

These two runs have their best and last states under `models/experiments/` after `--install-weights`. Verify and extract `fabricvision-c2-training-inputs.zip` at the repo root, or restore the source releases and regenerate the data with the repo's preparation scripts. Run the trainer from the repo root so relative image paths resolve correctly.

| Run | Saved epoch | Manifest directory | Checkpoint directory |
| --- | ---: | --- | --- |
| D0 | 34 | `manifests/experiments/classifier_c2_d0` | `models/experiments/classifier_c2_d0_resume36` |
| D1 | 24 | `manifests/experiments/classifier_c2_d1_garment_holes` | `models/experiments/classifier_c2_d1_garment_resume24` |

For regeneration, first prepare the FabriD and TILDA crops with `prepare_classifier_clean.py` and `audit_tilda_obb.py`. Then run `audit_bdfd9.py`, `prepare_classifier_evaluation_manifests.py`, and `prepare_classifier_c2_unknown.py`. Audit the pinned garment source with `audit_garment_holes.py` and `audit_garment_cross_source_duplicates.py`, then run `prepare_classifier_experiment_mixes.py`. All these tools are in [scripts/](../scripts/). Review their `--help` for source-layout options.

```powershell
& $python scripts/train_classifier_c2_unknown.py --resume --manifest-dir manifests/experiments/classifier_c2_d0 --output-dir models/experiments/classifier_c2_d0_resume36 --epochs 35 --batch 24 --eval-batch 64 --sampler class --steps-per-epoch 151
```

For D1, use the D1 directories and `--epochs 25`. Each command adds one epoch to its published state. The trainer resets its sampler seed from that epoch. Leave the resume learning-rate factor at 1.0 to keep the saved optimizer rates. The trainer reads train and validation only. Score the sealed test separately after freezing the new checkpoint and cutoff.

## Next phone capture

Mount a fixed camera, set the ROI against the actual fabric path, and label independent clean and defective sessions with source-frame indices. Measure physical events, frame coverage, and capture-to-visible timing using the [phone protocol](PHONE_TEST.md).
