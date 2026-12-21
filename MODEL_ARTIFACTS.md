> [Current verification targets](INSPECTION_GOAL.md) and [repository validation](runs/jf_live_inspection_20261218/PUBLIC_CHECK.md) supersede earlier targets and status below.

# Selected model artifacts

The files below are the selected still-image model artifacts for this project. They are stored with Git LFS so a clone can retrieve the weights without including datasets, local manifests, training logs, or generated result images. They are copies of the selected local checkpoints; the original training outputs remain untouched.

| File | Role | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `artifacts/final/patchcore_v4.pt` | PatchCore V4 normal-feature memory bank; anomaly scoring | 123,928,007 | `2b5887ac3a23a161d088fe56f92ebe25c3bc75fe6daf5c35058d9787412d21b5` |
| `artifacts/final/unet_resnet34_baseline.pt` | Retained U-Net ResNet34 mask-proposal checkpoint | 97,904,319 | `a906eb780e0429004f4f19c8ebc56e09ee60cb6be96a96a6a48ec2941d4c87ff` |
| `artifacts/final/mobilenet_v3_large_c1_tilda.pt` | MobileNetV3-Large C1 crop classifier | 17,017,877 | `4bbfef991c05ca83393476692a15c34a993894442c11d9adb7a4191bdba18a5f` |
| `artifacts/final/mobilenet_v3_large_c2_unknown.pt` | C2 review-aware crop classifier, initialized from C1 | 17,039,695 | `c22774b9ce4022f562548765f14232bf58524e78bd287a432bf64160c84624af` |
| `artifacts/final/mobilenet_v3_large_c1_tilda_fp32.onnx` | FP32 ONNX classifier reference | 16,813,508 | `b04bb523ca216e38e1a194febd40d48c812ef5b2853506dc616003a15f2da0b2` |
| `artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx` | Selective INT8 ONNX candidate for CPU | 13,153,991 | `be82e4da2c990f90f9507b04e6cd73cf6b75f16891cee818f17f0bc7de1ad1ec` |

Small configuration files and PatchCore thresholds are alongside the models. C2 is the current photo-mode crop classifier: it has the three supported classes plus an explicit `unknown/review` output. It was trained for 12 epochs on 3,610 crops, selecting epoch 12 on 973 validation crops. Its 0.80 validation cutoff accepted 386/608 known validation crops at 92.23% accuracy and routed 352/365 unknown validation crops for review.

On the 930-crop test manifest, C2 reached 82.90% four-class macro-F1. At its frozen 0.80 cutoff it accepted 459/661 known crops at 93.90% accuracy and incorrectly accepted 19/269 unknown crops as known. C1 accepted 100/269 unknown crops at its original 0.90 cutoff on the same manifest; at a matched 0.80 cutoff C1 accepted 144/269. C2's BDFD9 training and validation data make BDFD9 a familiar source to C2; its test result is a held-out split result, not a fresh source-independent result. TILDA unknown examples are also from a source represented in training. Keep an operator in the loop.

The integrated U-Net + C2 still-image check matched only 156 of 930 annotated padded crop windows (16.77% one-to-one recall) and emitted 27,616 regions. Localization remains the dominant failure; a candidate can be missed before C2 sees it.

## Run an image inspection

After installing the locked environment and pulling LFS files:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_fabric.py `
  --image path\to\fabric_photo.jpg `
  --output results\inspection `
  --device cuda
```

The inspector defaults to the packaged U-Net, C2 MobileNetV3 checkpoint, and PatchCore V4 checkpoint. The measured CPU ONNX files are C1 three-class artifacts. To use the selective INT8 C1 option, pair its checkpoint and ONNX file:

```powershell
--classifier-checkpoint artifacts\final\mobilenet_v3_large_c1_tilda.pt `
--classifier-onnx artifacts\final\mobilenet_v3_large_c1_tilda_selective_int8.onnx
```

The ONNX model expects a normalized 160×160 RGB float tensor; the inspector performs the resize and normalization. Its 1.44 ms p50 / 1.82 ms p95 measurements exclude image decoding and preprocessing. Install `requirements-optimization.txt` to use ONNX Runtime. C2 has no ONNX export or measured CPU latency yet.

## Limits and provenance

These are research checkpoints, not a factory release candidate. The U-Net can fragment one defect into many regions. C2 substantially reduced confident known labels on the evaluated unfamiliar/ambiguous crops, but it has not been tested on a genuinely new source after training, and its review behavior is not a guarantee for future defect types. PatchCore V4 has the best validation F1 among the tested candidates, with a slower GPU pass than V3. Read [MODEL_REPORT.md](MODEL_REPORT.md) and [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) before using the artifacts.

The C1 classifier uses FabriD V5 and mapped TILDA-OBB known crops. C2 also uses official BDFD9 train/validation crops and TILDA Cut/Foreign Object training examples as unknown/review. PatchCore and U-Net use the sources listed in the report and dataset inventory. AITEX and WFDD redistribution terms were not established in this audit. Check source terms and the pretrained-weight provenance before redistributing these artifacts or using them commercially.
