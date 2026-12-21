"""Run frozen C1 FP32, C1 INT8 ONNX and C2 on one identical labelled crop."""

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from train_supervised import MEAN, STD, make_model, normalized


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = list(checkpoint.get("classes", ["hole", "stain", "thread damage"]))
    architecture = checkpoint.get("architecture", "mobilenet_v3_large")
    model = make_model(False, False, architecture, num_classes=len(classes))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().to(device)
    return model, checkpoint, classes


def score(logits, classes, threshold, review_names=()):
    probabilities = F.softmax(logits.float(), dim=1)[0]
    confidence, index = probabilities.max(0)
    index, confidence = int(index), float(confidence)
    label = classes[index]
    accepted = confidence >= threshold and label.lower() not in {name.lower() for name in review_names}
    return {"predicted_index": index, "predicted_label": label,
            "confidence": confidence, "threshold": float(threshold),
            "accepted_as_supported": accepted,
            "decision": label if accepted else "Needs Review",
            "probabilities": probabilities.cpu().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/classifier_c2_unknown/val_manifest.csv"))
    parser.add_argument("--image", type=Path,
                        default=Path(r"datasets/FabriD-V5/FabriDFabric Defect Detection Dataset/Febric Defect Detection and Segm.yolov11(annotation dataset)/valid/images/IMG_20260506_000709_jpg.rf.d32dedad75142f8b29b855fe21f8704d.jpg"))
    parser.add_argument("--c1-checkpoint", type=Path, default=Path("artifacts/final/mobilenet_v3_large_c1_tilda.pt"))
    parser.add_argument("--c1-onnx", type=Path, default=Path("artifacts/final/mobilenet_v3_large_c1_tilda_selective_int8.onnx"))
    parser.add_argument("--c2-checkpoint", type=Path, default=Path("artifacts/final/mobilenet_v3_large_c2_unknown.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rows = []
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if Path(row["path"]).resolve() == args.image.resolve()]
    if not rows:
        raise ValueError(f"No labelled classifier crop for {args.image} in {args.manifest}")
    row = rows[0]
    crop_box = tuple(map(int, ast.literal_eval(row["crop"])))
    x0, y0, x1, y1 = crop_box
    with Image.open(args.image) as source:
        crop = source.convert("RGB").crop(crop_box)
    if crop.width <= 0 or crop.height <= 0:
        raise ValueError(f"Invalid crop window {crop_box}")
    array = np.asarray(crop.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
    image_tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    device = torch.device(args.device)
    inputs = normalized(image_tensor, device)

    c1_model, c1_checkpoint, c1_classes = load_model(args.c1_checkpoint, device)
    c2_model, c2_checkpoint, c2_classes = load_model(args.c2_checkpoint, device)
    with torch.inference_mode():
        c1_logits = c1_model(inputs)
        c2_logits = c2_model(inputs)
    c1_cutoff = float(c1_checkpoint.get("threshold", 0.90))
    c2_cutoff = float(c2_checkpoint.get("threshold", 0.80))

    import onnxruntime as ort
    session = ort.InferenceSession(str(args.c1_onnx), providers=["CPUExecutionProvider"])
    c1_onnx_logits = session.run(["logits"], {"input": inputs.cpu().numpy()})[0]

    result = {
        "image": str(args.image), "crop_xyxy_source_pixels": list(crop_box),
        "crop_source_label": row["source_class"], "crop_label_id": int(row["label"]),
        "crop_manifest": str(args.manifest), "crop_pixels": [crop.width, crop.height],
        "input_shape": [1, 3, 160, 160], "preprocessing": "RGB; bilinear 160x160; /255; ImageNet mean/std",
        "device_for_pytorch": str(device),
        "models": {
            "C1_FP32": {"checkpoint": str(args.c1_checkpoint), "classes": c1_classes,
                        **score(c1_logits, c1_classes, c1_cutoff)},
            "C1_selective_INT8_ONNX_CPU": {"checkpoint": str(args.c1_checkpoint),
                                           "onnx": str(args.c1_onnx), "classes": c1_classes,
                                           **score(torch.from_numpy(c1_onnx_logits), c1_classes, c1_cutoff)},
            "C2_FP32": {"checkpoint": str(args.c2_checkpoint), "classes": c2_classes,
                        **score(c2_logits, c2_classes, c2_cutoff,
                                ("unknown/review", "unknown", "unknown / needs review"))},
        },
        "C1_ONNX_vs_PyTorch_max_abs_logit_difference": float(
            np.max(np.abs(c1_onnx_logits - c1_logits.detach().cpu().numpy()))),
        "interpretation": "This is an ideal labelled crop with context, not a detector-produced crop or an event-level result.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    crop_path = args.output / "truth_crop.png"
    crop.save(crop_path)
    result["crop_artifact"] = str(crop_path)
    report_path = args.output / "truth_crop_comparison.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
