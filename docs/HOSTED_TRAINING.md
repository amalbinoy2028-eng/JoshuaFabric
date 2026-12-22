# Continue training on Linux, Colab, or Kaggle

Use [continue_training.ipynb](../notebooks/continue_training.ipynb) in a Linux GPU notebook. The notebook installs Python add-ons in an isolated environment that reuses the platform's CUDA-enabled PyTorch and Torchvision. It records the Git revision and verifies CUDA, Torchvision NMS, and the transferred archive hashes before offering to train. Windows uses the [Windows handoff](TRAINING_HANDOFF.md) and its CUDA lock.

## What to bring

Copy the files from `runs/transfer/` on the first device. Keep the files private and use a hosted service only where publisher terms permit it. The notebook accepts the following sets.

| Experiment | Private input files | Starting point |
| --- | --- | --- |
| Phase 7 Nano control or tighter crop | `fabricvision-phase8-weights.zip`, `fabricvision-phase7-source-images.zip`, and `SHA256SUMS.txt` | Epoch 1, including model, optimizer, and RNG |
| Phase 7 exact caches for a different host | Add `fabricvision-phase7-exact-caches.zip` and its `.zip.sha256` | Original 384×384 arrays, verified against the frozen manifest |
| C2 D0 or D1 | `fabricvision-phase8-weights.zip`, `SHA256SUMS.txt`, `fabricvision-c2-training-inputs.zip`, and its `.zip.sha256` | D0 epoch 34 or D1 epoch 24, including optimizer and scaler |

The C2 bundle has repo-relative train and validation manifests, plus the exact 4,206 associated original images. It has no test manifest. The optional Nano cache bundle avoids dependencies on identical OpenCV and Pillow preprocessing across operating systems. Nano still checks the original source bytes. Neither data bundle includes any of the three test-only clips.

## Start a notebook

1. In Colab, open the notebook from GitHub and select a GPU runtime. Mount your private Drive in a setup cell if you use Drive storage. Set `ARCHIVE_DIR` and `SAVE_DIR` to directories you control. The runtime's temporary files disappear when its VM is recycled. [Colab FAQ](https://research.google.com/colaboratory/faq.html)
2. In Kaggle, import the same notebook, enable the GPU accelerator and Internet access, and attach your private input containing the archives. Set `ARCHIVE_DIR` to its mounted directory under `/kaggle/input`. Keep the notebook private. The notebook writes checkpoints under `/kaggle/working/fabricvision-checkpoints` by default. Save or download those outputs before ending the session. [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks)
3. Set `EXPERIMENT` to `nano-control`, `nano-small-spot`, `c2-d0`, or `c2-d1`. Run the setup and restore cells. Confirm that the printed starting epoch matches the table. Enable `TRAIN_ONE_EPOCH` only when ready, then rerun that final cell once for each additional epoch.
4. Keep `last.pt`, the matching Nano manifest if applicable, and the run's configuration and results together. Reuse them through `SAVE_DIR` or a new private input. The notebook keeps the checkout under `/tmp/JoshuaFabric` on both hosted services so the rebound Nano manifest remains usable across fresh sessions. On Kaggle, copy prior checkpoint output into the writable `SAVE_DIR` before the restore cell when starting with a read-only input.

Use Python 3.11 or newer and the host's matching PyTorch/Torchvision GPU pair. The notebook tests both before restoring training. Keep Windows-only package versions out of the hosted environment. The verified caches preserve the inputs across OS changes. Host GPU, CUDA kernels, and library builds can still change numerical results.

## Re-create private bundles

From the original repo, with the matching C2 experiment manifests and source files present, run `python scripts/pack_training_inputs.py c2`. To export Phase 7 caches, first materialize both Phase 7 arms in a clean checkout and then run `python scripts/pack_training_inputs.py phase7-caches --cache-checkout /path/to/that/checkout`. The exporter verifies the frozen cache hashes or C2 manifest hashes, and writes both archives and checksum sidecars under the exporting repo's `runs/transfer/`.

The historical default for a new comparison remains the reference Nano and a fresh development split. The published epoch states allow continuation of the recorded experiments and the supplied videos remain reserved for replay. [Codebase analysis](CODEBASE.md) and [training handoff](TRAINING_HANDOFF.md)
