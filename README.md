# JoshuaFabric / FabricVision

FabricVision is a research prototype for fabric inspection. It proposes defect regions, classifies crops as hole/tear, stain/discolouration, thread damage, or review, and records evidence during video inspection. Start with the steps below on a second Windows device.

## Quick start

Use Git with Git LFS, PowerShell, and 64-bit Python 3.14. The Windows lock uses PyTorch CUDA 13.0 wheels. The photo smoke test uses the CPU, so it can run without an NVIDIA GPU on this setup. Nano training and Phase 8 replay require CUDA. Other OS and PyTorch combinations need a compatible environment and separate verification.

```powershell
git lfs install
git clone https://github.com/amalbinoy2028-eng/JoshuaFabric.git
Set-Location JoshuaFabric
git lfs pull
git lfs fsck
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.lock.txt
& $python -m pip check
& $python -m unittest discover -s tests
```

Run a still-image smoke test with the packaged models and a generated image.

```powershell
& $python -c "from pathlib import Path; from PIL import Image; Path('results').mkdir(exist_ok=True); Image.new('RGB', (256, 256), (128, 128, 128)).save('results/smoke-input.png')"
& $python scripts/inspect_fabric.py --image results/smoke-input.png --output results/smoke-photo --device cpu
Get-Content results/smoke-photo/inspection_report.json
```

For a dataset-free video check, use the packaged U-Net and C2 with a committed test-only clip.

```powershell
& $python scripts/live_inspection.py --source 'video/shirt ink.mp4' --roll SMOKE --output results/smoke-replay --device cpu --localizer-mode unet --headless --pace-video --fast-path
Get-Content results/smoke-replay/inspection_summary.json
```

The summary records captured and analyzed frames. The bounded queue can skip analysis while the recording continues. This check exercises file I/O, inference, and reporting using unlabeled media.

## Workflows and files

| Goal | Start here |
| --- | --- |
| Understand the code, dependencies, and gaps | [Codebase analysis](docs/CODEBASE.md) |
| Restore detector weights, run Phase 8 replay, or resume training | [Training handoff](docs/TRAINING_HANDOFF.md) |
| Resume in Colab, Kaggle, or another Linux GPU notebook | [Hosted training](docs/HOSTED_TRAINING.md) and [notebook](notebooks/continue_training.ipynb) |
| Use a phone or webcam and interpret the output | [Live inspection](docs/LIVE_INSPECTION.md) |
| Read current results and plan the next evaluation | [Phase 8 report](docs/PHASE8_REPORT.md), [inspection targets](docs/INSPECTION_GOAL.md), and [phone protocol](docs/PHONE_TEST.md) |
| Locate checkpoints, dataset sources, and historical reports | [Documentation index](docs/README.md) |

The source and tests are in `scripts/` and `tests/`. Git LFS stores the selected weights in `artifacts/final/`. Portable checkpoints go in `artifacts/handoff/` and public aggregate evidence lives in `docs/evidence/`. Publisher archives, extracted datasets, absolute-path manifests, and generated runs stay local. Exact training continuation needs the matching source images. The [training handoff](docs/TRAINING_HANDOFF.md) covers checkpoint retrieval, private transfer, and data restoration.

Phase 6 stain Nano epoch 1 remains the reference detector. Warmed Nano ROI processed 271 of 542 replay frames at 12.33–13.67 FPS across the three clips, below the 15 FPS goal. Physical-event accuracy and phone capture-to-overlay timing still need annotated moving-roll sessions.
