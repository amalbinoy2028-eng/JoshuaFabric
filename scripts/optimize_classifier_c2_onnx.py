"""Export a four-outcome C2 checkpoint and compare FP32/FP16/selective INT8.

INT8 calibration is restricted to the supplied training manifest. The script
does not accept or read a test manifest; quantized thresholds are selected on
the development validation manifest only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from optimize_classifier_onnx import (CropReader, benchmark_cpu, calibration_sample,
                                      create_sessions, ort_logits, read_manifest)
from train_classifier_c2_unknown import CLASSES, decision_metrics
from train_supervised import Fabric, make_model, normalized


def torch_logits(model, rows, device="cpu", batch=64):
    dataset = Fabric([(row["path"], row["crop"], row["masks"], row["label"], row["dataset"])
                      for row in rows], False, False)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)
    outputs = []
    with torch.inference_mode():
        for images, _, _ in loader:
            outputs.extend(model(normalized(images, device)).float().cpu().numpy())
    return np.asarray(outputs, dtype=np.float32)


def decisions(rows, logits, threshold):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    metrics = decision_metrics(labels, predictions, confidence, threshold)
    return {"metrics": metrics, "predictions": predictions, "confidence": confidence,
            "labels": labels}


def select_threshold(rows, logits, original_threshold):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    candidates = sorted(set([0.5, 0.65, 0.8, 0.9, 0.95, *confidence.tolist()]))
    eligible = []
    for threshold in candidates:
        item = decision_metrics(labels, predictions, confidence, threshold)
        if (item["accepted_known_accuracy"] is not None
                and item["accepted_known_accuracy"] >= 0.90
                and item["unknown_review_recall"] >= 0.90
                and item["known_accepted"] > 0):
            eligible.append((item["known_accepted"], -threshold, float(threshold), item))
    if not eligible:
        return {"threshold": float(original_threshold), "constraint_met": False,
                "metrics": decision_metrics(labels, predictions, confidence, original_threshold)}
    _, _, threshold, item = max(eligible, key=lambda row: (row[0], row[1]))
    return {"threshold": threshold, "constraint_met": True, "metrics": item}


def decision_agreement(reference, candidate, threshold):
    ref = decisions(reference[0], reference[1], threshold)
    out = decisions(candidate[0], candidate[1], threshold)
    return {
        "class_agreement": float(np.mean(ref["predictions"] == out["predictions"])),
        "accepted_decision_agreement": float(np.mean(
            ((ref["confidence"] >= threshold) & (ref["predictions"] < 3)) ==
            ((out["confidence"] >= threshold) & (out["predictions"] < 3)))),
    }


def fp16_check(model, rows, threshold, repeats=100):
    model = model.cuda().eval()
    fp32_parts, fp16_parts = [], []
    dataset = Fabric([(row["path"], row["crop"], row["masks"], row["label"], row["dataset"])
                      for row in rows], False, False)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for images, _, _ in loader:
            inputs = normalized(images, "cuda")
            fp32_parts.extend(model(inputs).float().cpu().numpy())
            with torch.autocast("cuda", dtype=torch.float16):
                fp16_parts.extend(model(inputs).float().cpu().numpy())
    fp32 = np.asarray(fp32_parts, dtype=np.float32)
    fp16 = np.asarray(fp16_parts, dtype=np.float32)
    rows_for_metrics = read_manifest_from_rows(rows)
    result = {
        "validation_class_agreement_vs_fp32": float(np.mean(fp32.argmax(1) == fp16.argmax(1))),
        "validation_max_abs_logit_difference": float(np.max(np.abs(fp32 - fp16))),
        "validation_mean_abs_logit_difference": float(np.mean(np.abs(fp32 - fp16))),
        "fp32_validation": decisions(rows_for_metrics, fp32, threshold)["metrics"],
        "fp16_validation": decisions(rows_for_metrics, fp16, threshold)["metrics"],
    }
    sample = torch.from_numpy(np.zeros((1, 3, 160, 160), dtype=np.float32)).cuda()
    sample = normalized(sample, "cuda")
    result["batch1_latency"] = {}
    for name, autocast in (("fp32", False), ("fp16", True)):
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
                model(sample)
        torch.cuda.synchronize()
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
                model(sample)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        result["batch1_latency"][name] = {
            "warmup_runs": 20, "measured_runs": repeats,
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
        }
    del model
    torch.cuda.empty_cache()
    return result


def read_manifest_from_rows(rows):
    if not rows or isinstance(rows[0], dict):
        return rows
    return [{"path": row[0], "crop": row[1], "masks": row[2], "label": row[3], "dataset": row[4]}
            for row in rows]


def package_bytes(package_root):
    return sum(path.stat().st_size for path in package_root.rglob("*") if path.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True,
                        help="Training-only crop manifest; filename must identify a train split")
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-limit", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if "train" not in args.calibration_manifest.stem.lower():
        parser.error("--calibration-manifest must be a training split manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("FP16 comparison and selected C2 export require the configured CUDA device")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = list(checkpoint.get("classes", []))
    if classes != CLASSES:
        raise ValueError(f"Unsupported C2 class order in checkpoint: {classes}")
    architecture = checkpoint.get("architecture", "mobilenet_v3_large")
    model = make_model(False, False, architecture, num_classes=len(classes)).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    training_rows = read_manifest(args.calibration_manifest)
    validation_rows = read_manifest(args.val_manifest)
    if not training_rows or not validation_rows:
        raise ValueError("Calibration and validation manifests must be nonempty")
    train_paths = {row["path"] for row in training_rows}
    val_paths = {row["path"] for row in validation_rows}
    if train_paths & val_paths:
        raise ValueError(f"Calibration and validation images overlap: {len(train_paths & val_paths)} exact paths")
    calibration = calibration_sample(training_rows, args.calibration_limit)

    fp32_path = args.output_dir / "classifier_fp32.onnx"
    preprocessed_path = args.output_dir / "classifier_fp32_preprocessed.onnx"
    int8_path = args.output_dir / "classifier_gemm_int8_qdq.onnx"
    dummy = torch.zeros(1, 3, 160, 160, dtype=torch.float32)
    torch.onnx.export(model, dummy, fp32_path, opset_version=18, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"},
                      "logits": {0: "batch"}}, dynamo=False)
    onnx.checker.check_model(str(fp32_path), full_check=True)
    quant_pre_process(str(fp32_path), str(preprocessed_path))
    onnx.checker.check_model(str(preprocessed_path), full_check=True)
    reader = CropReader(calibration)
    quantize_static(str(preprocessed_path), str(int8_path), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=True,
                    op_types_to_quantize=["Gemm"])
    onnx.checker.check_model(str(int8_path), full_check=True)
    fp32_session, int8_session = create_sessions(fp32_path, int8_path, args.cpu_threads)

    parity_rows = calibration[:min(64, len(calibration))]
    parity_dataset = Fabric([(row["path"], row["crop"], row["masks"], row["label"], row["dataset"])
                             for row in parity_rows], False, False)
    parity_inputs = []
    for images, _, _ in DataLoader(parity_dataset, batch_size=64, shuffle=False, num_workers=0):
        parity_inputs.append(normalized(images, "cpu").numpy().astype(np.float32))
    parity_input = np.concatenate(parity_inputs, axis=0)
    with torch.inference_mode():
        torch_ref = model(torch.from_numpy(parity_input)).numpy()
    ort_fp32 = ort_logits(fp32_session, parity_input)
    ort_int8 = ort_logits(int8_session, parity_input)
    parity = {
        "class_order": classes,
        "training_group_samples": len(parity_rows),
        "fp32_max_abs_logit_difference": float(np.max(np.abs(torch_ref - ort_fp32))),
        "fp32_mean_abs_logit_difference": float(np.mean(np.abs(torch_ref - ort_fp32))),
        "fp32_class_agreement": float(np.mean(torch_ref.argmax(1) == ort_fp32.argmax(1))),
        "int8_max_abs_logit_difference": float(np.max(np.abs(torch_ref - ort_int8))),
        "int8_mean_abs_logit_difference": float(np.mean(np.abs(torch_ref - ort_int8))),
        "int8_class_agreement": float(np.mean(torch_ref.argmax(1) == ort_int8.argmax(1))),
    }

    val_fp32_torch = torch_logits(model, validation_rows)
    val_dataset = Fabric([(row["path"], row["crop"], row["masks"], row["label"], row["dataset"])
                          for row in validation_rows], False, False)
    val_fp32_onnx_parts, val_int8_parts = [], []
    for images, _, _ in DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0):
        inputs = normalized(images, "cpu").numpy().astype(np.float32)
        val_fp32_onnx_parts.append(ort_logits(fp32_session, inputs))
        val_int8_parts.append(ort_logits(int8_session,
                            inputs))
    val_fp32_onnx = np.concatenate(val_fp32_onnx_parts, axis=0)
    val_int8 = np.concatenate(val_int8_parts, axis=0)
    if len(val_fp32_torch) != len(validation_rows) or len(val_int8) != len(validation_rows):
        raise ValueError("Validation logit count does not match the C2 validation manifest")

    threshold = float(checkpoint["threshold"])
    original_threshold_reports = {
        "torch_fp32": decisions(validation_rows, val_fp32_torch, threshold)["metrics"],
        "onnx_fp32": decisions(validation_rows, val_fp32_onnx, threshold)["metrics"],
        "onnx_int8": decisions(validation_rows, val_int8, threshold)["metrics"],
    }
    int8_threshold = select_threshold(validation_rows, val_int8, threshold)
    val_report = {
        "original_checkpoint_threshold": threshold,
        "original_threshold_metrics": original_threshold_reports,
        "int8_threshold_recalibrated_on_validation": int8_threshold,
        "fp32_torch_vs_onnx": {
            "class_agreement": float(np.mean(val_fp32_torch.argmax(1) == val_fp32_onnx.argmax(1))),
            "max_abs_logit_difference": float(np.max(np.abs(val_fp32_torch - val_fp32_onnx))),
        },
        "int8_vs_fp32_onnx_class_agreement": float(np.mean(val_fp32_onnx.argmax(1) == val_int8.argmax(1))),
        "int8_vs_fp32_onnx_decision_agreement_at_original_threshold": decision_agreement(
            (validation_rows, val_fp32_onnx), (validation_rows, val_int8), threshold),
        "int8_validation_metrics_at_recalibrated_threshold": decisions(
            validation_rows, val_int8, int8_threshold["threshold"])["metrics"],
    }

    cpu_bench = {
        "fp32": benchmark_cpu(fp32_session, parity_input, threads=args.cpu_threads),
        "gemm_int8": benchmark_cpu(int8_session, parity_input, threads=args.cpu_threads),
        "runtime": "ONNX Runtime CPUExecutionProvider, batch 1, normalized tensors; no image loading/preprocessing",
    }
    fp16_bench = fp16_check(model, validation_rows, threshold)
    ort_root = Path(ort.__file__).parent
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "architecture": architecture, "class_order": classes,
        "calibration_manifest": str(args.calibration_manifest),
        "calibration_samples": len(calibration), "calibration_policy":
        "training manifest only; source × class round-robin; validation rows are never used for ranges",
        "validation_manifest": str(args.val_manifest), "validation_examples": len(validation_rows),
        "quantization": "Static QDQ INT8 on Gemm/classifier layers only; convolution encoder remains FP32.",
        "threshold_policy": "Compare original threshold first; recalibrate INT8 on development validation only.",
        "onnxruntime_version": ort.__version__, "onnx_version": onnx.__version__,
        "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name(0),
        "onnxruntime_package_bytes": package_bytes(ort_root),
        "artifacts": {path.name: path.stat().st_size for path in
                      (fp32_path, preprocessed_path, int8_path, args.checkpoint)},
        "parity": parity, "validation": val_report, "cpu_batch1_latency": cpu_bench,
        "cuda_amp_fp16": fp16_bench,
    }
    (args.output_dir / "optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
