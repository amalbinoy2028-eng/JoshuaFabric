# Selected model artifacts

The files below are the selected still-image model artifacts for this project. They are stored with Git LFS so a clone can retrieve the weights without including datasets, local manifests, training logs, or generated result images. They are copies of the selected local checkpoints; the original training outputs remain untouched.

| File | Role | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `artifacts/final/patchcore_v4.pt` | PatchCore V4 normal-feature memory bank; anomaly scoring | 123,928,007 | `2b5887ac3a23a161d088fe56f92ebe25c3bc75fe6daf5c35058d9787412d21b5` |
| `artifacts/final/unet_resnet34_baseline.pt` | Retained U-Net ResNet34 mask-proposal checkpoint | 97,904,319 | `a906eb780e0429004f4f19c8ebc56e09ee60cb6be96a96a6a48ec2941d4c87ff` |
| `artifacts/final/mobilenet_v3_large_c1_tilda.pt` | MobileNetV3-Large C1 crop classifier | 17,017,877 | `4bbfef991c05ca83393476692a15c34a993894442c11d9adb7a4191bdba18a5f` |
| `artifacts/final/mobilenet_v3_large_c1_tilda_fp32.onnx` | FP32 ONNX classifier reference | 16,813,508 | `b04bb523ca216e38e1a194febd40d48c812ef5b2853506dc616003a15f2da0b2` |
| `artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx` | Selective INT8 ONNX candidate for CPU | 13,153,991 | `be82e4da2c990f90f9507b04e6cd73cf6b75f16891cee818f17f0bc7de1ad1ec` |

Small configuration files and PatchCore thresholds are alongside the models. The classifier accepts three supported classes: hole/tear, stain/discolouration, and pulled/broken thread. Its 0.90 validation-selected threshold routes low-confidence crops for review. It has no trained unknown class; the BDFD9 evaluation found overconfident predictions on unfamiliar and ambiguous defects. Keep an operator in the loop.

## Run an image inspection

After installing the locked environment and pulling LFS files:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_fabric.py `
  --image path\to\fabric_photo.jpg `
  --output results\inspection `
  --device cuda
```

The inspector defaults to the packaged U-Net, MobileNetV3 checkpoint, and PatchCore V4 checkpoint. For the measured CPU classifier candidate, add:

```powershell
--classifier-onnx artifacts\final\mobilenet_v3_large_c1_tilda_selective_int8.onnx
```

The ONNX model expects a normalized 160×160 RGB float tensor; the inspector performs the resize and normalization. Its 1.44 ms p50 / 1.82 ms p95 measurements exclude image decoding and preprocessing. Install `requirements-optimization.txt` to use ONNX Runtime.

## Limits and provenance

These are research checkpoints, not a factory release candidate. The U-Net can fragment one defect into many regions. The classifier was trained before an unknown/review output existed and confidently labelled many BDFD9 out-of-taxonomy crops. PatchCore V4 has the best validation F1 among the tested candidates, with a slower GPU pass than V3. Read [MODEL_REPORT.md](MODEL_REPORT.md) and [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) before using the artifacts.

The classifier uses FabriD V5 and TILDA-OBB training crops; PatchCore and U-Net use the sources listed in the report and dataset inventory. AITEX and WFDD redistribution terms were not established in this audit. Check source terms and the pretrained-weight provenance before redistributing these artifacts or using them commercially.
