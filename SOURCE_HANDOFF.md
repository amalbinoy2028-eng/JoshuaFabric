# Training from the source and video branch

This branch contains the Phase 8 source, scores, portable manifests and three test-only videos. The LFS-backed checkpoint branch is maintained separately as `codex/localization-data-mixes`. A private archive transfer from the first device is available while the new checkpoint binaries are being uploaded.

1. Clone this branch with `git clone --branch codex/phase8-source https://github.com/amalbinoy2028-eng/JoshuaFabric.git`.
2. Copy the two archives from `runs/transfer/` on the first device to the second device. Check their SHA-256 values against the accompanying `SHA256SUMS.txt`.
3. Extract `fabricvision-phase8-weights.zip` and `fabricvision-phase7-source-images.zip` into the cloned repository root. The private source-image archive contains only originals needed by the two Phase 7 manifests. Respect the publisher terms and keep it private.
4. Follow [TRAINING_HANDOFF.md](TRAINING_HANDOFF.md) from the environment setup onward. The RF-DETR initialization file is already in the weight archive. Run the restore command with `--materialize --arm control` or `--materialize --arm small_spot`.

The local restore checks each original image, recreated cache, checkpoint and manifest binding before installing the continuation state. The clips committed here are excluded from that workflow.
