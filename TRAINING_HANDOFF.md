# FabricVision training handoff

## Current decisions

Keep Phase 6 stain Nano epoch 1 as the reference detector. Warmed Nano ROI is the next fixed-camera throughput candidate. Mobile ROI wins the matched development box comparison but generates many candidates on the test clips. EfficientAD is available for anomaly review and did not pass the localization comparison.

| Phase 8 GPU configuration | Clean development alerts | Spot boxes matched at IoU .50 |
|---|---:|---:|
| Nano full frame FP32 | 7/147 | 66/449 |
| Nano ROI FP32 | 7/147 | 54/449 |
| Mobile full frame FP32 | 7/147 | 37/449 |
| Mobile ROI FP32 | 7/147 | 68/449 |
| EfficientAD-S pilot | 7/147 | 1/449 |

The ROI comparison counts all 449 spots, including 83 boxes that lie outside or cross the ROI. Development clean images come from two grayscale rolls. The 18 replay runs used three test-only clips and no verified moving-roll event labels. Warmed Nano ROI analyzed 271/542 frames at 12.33–13.67 FPS, versus 170/542 for the cold ROI. Warmed Mobile ROI analyzed 161/542 at 6.85–11.25 FPS. The 15 FPS replay gate and coverage goal remain unmet. Physical-event precision and recall, alerts per clean minute, and phone capture-to-overlay delay remain unverified. The official Phase 6 spot holdout remains historical, with 41/535 strict matches for the reference Nano.

Machine-readable evidence is in [docs/evidence](docs/evidence). Checkpoint hashes, sizes and restore destinations are in [CHECKSUMS.json](artifacts/handoff/CHECKSUMS.json). The bundle includes the Nano Phase 7 and C2 D0/D1 continuation states in addition to the inference checkpoints.

## Set up the second device

These commands use the validated Windows PowerShell environment. Use Python 3.14 and a CUDA-capable driver for the locked environment. For another operating system or PyTorch build, verify CUDA and the generated image caches before attempting an exact resume.

```powershell
git lfs install
git clone --branch codex/localization-data-mixes https://github.com/amalbinoy2028-eng/JoshuaFabric.git
Set-Location JoshuaFabric
git lfs pull
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install pydantic==2.14.1 supervision==0.34.0 torch-hungarian==0.2.0 "pyDeprecate>=0.12,<0.17"
New-Item -ItemType Directory -Force downloads\upstream | Out-Null
git clone https://github.com/roboflow/rf-detr.git downloads/upstream/rf-detr
git -C downloads/upstream/rf-detr checkout b2b16ff8c4287f5c7582fa9b4b97c4d9842f45d4
curl.exe -fL https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth -o downloads/rf-detr-nano.pth
Get-FileHash downloads/rf-detr-nano.pth -Algorithm SHA256
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe scripts\restore_training_handoff.py
```

Expected RF-DETR initialization SHA-256: `d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d`. The matcher used SciPy on Windows during the prior CUDA runs. Check GPU availability before training with `nvidia-smi` and `torch.cuda.is_available()`.

## Restore data and resume

1. Restore the lawfully acquired publisher files or copy the corresponding dataset directories privately from the first device. The Nano continuation needs FabriD V5, TILDA-OBB, BDFD9, Garment Condition Holes, WFDD, RAW-FABRID, and FabricSpotDefect. The [source inventory](audit/datasets.csv) lists publisher links and usage terms. The repo-relative paths in the bundle preserve the original extraction layout. The restore command reports missing paths and rejects source images or regenerated caches that differ from the recorded checksums.
2. For reproduction, restore one or both Phase 7 arms. The restore utility installs the saved best reference and comparator weights at the paths expected by the scripts. It rebuilds the caches, verifies the original manifest binding, and writes a local copy of each requested resume checkpoint bound to the restored manifest. The model, optimizer, and RNG states are preserved.
3. Use new data and an independent development split for a new reliability experiment. The saved Phase 7 tighter-crop run regressed and the replay control did not justify promotion. An unchanged continuation is for reproduction or a deliberate comparison. Keep personal images, clips, and sealed test material outside training and calibration.

```powershell
.\.venv\Scripts\python.exe scripts\restore_training_handoff.py --arm control --materialize
.\.venv\Scripts\python.exe scripts\train_phase5_pair_nano.py control --root runs/handoff_phase7 --initial-checkpoint runs/phase6_rolls/stain_pattern/epoch1.pt --epochs 2
```

Replace `control` with `small_spot` in both commands to resume the tighter-crop arm. The copy starts from saved epoch 1, so `--epochs 2` adds one epoch. The original published checkpoint is read-only input. A different host or GPU can change floating-point results even when preprocessing and optimizer state match.

## Next phone capture

Use a fixed camera and set the ROI against the actual fabric path. Record confirmed clean plain and patterned intervals plus faint stains, close pairs and visible structural defects. Keep the final sessions separate from threshold selection. Use [the phone protocol](docs/PHONE_TEST.md) for physical event labels, speed, coverage and capture-to-visible timing.

The three explicitly supplied [test-only clips](video/README.md) are included for replay. Publisher datasets, personal stills, clip-derived crops and machine-local runs stay local. The Git LFS artifacts here are experiment checkpoints. Retain publisher licenses and review terms before commercial use.
