"""Export, verify, statically quantize, and benchmark a selected crop classifier."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                     QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from train_supervised import CLASSES, Fabric, make_model, normalized


def read_manifest(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{**row, "crop": json.loads(row["crop"]), "masks": json.loads(row["masks"]),
                 "label": int(row["label"])} for row in csv.DictReader(stream)]


def calibration_sample(rows, limit=256):
    groups = {}
    for row in rows:
        key = (row["dataset"], str(row["label"]))
        groups.setdefault(key, []).append(row)
    selected = []
    keys = sorted(groups)
    index = 0
    while len(selected) < min(limit, len(rows)):
        changed = False
        for key in keys:
            if index < len(groups[key]) and len(selected) < limit:
                selected.append(groups[key][index])
                changed = True
        if not changed:
            break
        index += 1
    return selected


class CropReader(CalibrationDataReader):
    def __init__(self, rows):
        self.rows = rows
        self.rewind()

    def rewind(self):
        self.position = 0

    def get_next(self):
        if self.position >= len(self.rows):
            return None
        row = self.rows[self.position]
        self.position += 1
        image, _, _ = Fabric([tuple(row[key] for key in ("path", "crop", "masks", "label", "dataset"))],
                             False, False)[0]
        tensor = normalized(image[None], "cpu").numpy().astype(np.float32)
        return {"input": tensor}


def create_sessions(fp32_path, int8_path, threads=4):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    fp32 = ort.InferenceSession(str(fp32_path), sess_options=options, providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(str(int8_path), sess_options=options, providers=["CPUExecutionProvider"])
    return fp32, int8


def ort_logits(session, images):
    return session.run(["logits"], {"input": images.astype(np.float32)})[0]


def batch_inputs(rows):
    dataset = Fabric([(row["path"], row["crop"], row["masks"], row["label"], row["dataset"]) for row in rows],
                     False, False)
    return DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)


def metrics(rows, logits, threshold):
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    probs = torch.from_numpy(logits).softmax(1).numpy()
    conf, pred = probs.max(1), probs.argmax(1)
    known = labels >= 0
    accepted = conf >= threshold
    selected = known & accepted
    present = sorted(set(labels[known].tolist()))
    known_report = {}
    if known.any():
        known_report = {
            "examples": int(known.sum()),
            "correct_top1": int((pred[known] == labels[known]).sum()),
            "accuracy": float((pred[known] == labels[known]).mean()),
            "macro_f1_present_classes": float(f1_score(labels[known], pred[known], labels=present,
                                                         average="macro", zero_division=0)),
            "class_report": classification_report(labels[known], pred[known], labels=[0, 1, 2],
                target_names=CLASSES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels[known], pred[known], labels=[0, 1, 2]).tolist(),
            "accepted": int(selected.sum()), "review_count": int((known & ~accepted).sum()),
            "review_rate": float((known & ~accepted).mean()),
            "accepted_accuracy": float((pred[selected] == labels[selected]).mean()) if selected.any() else None,
        }
    unknown = labels < 0
    unknown_report = {"examples": int(unknown.sum()), "false_confident_accepts": int((unknown & accepted).sum()),
                      "rejected_as_unknown": int((unknown & ~accepted).sum()),
                      "unknown_rejection_rate": float((~accepted[unknown]).mean()) if unknown.any() else None}
    return {"threshold": threshold, "known": known_report, "unknown": unknown_report}


def infer_manifest(session, rows):
    outputs = []
    for image, _, _ in batch_inputs(rows):
        tensor = normalized(image, "cpu").numpy().astype(np.float32)
        outputs.extend(ort_logits(session, tensor))
    return np.asarray(outputs, dtype=np.float32)


def calibrate_threshold(rows, logits, original_threshold, target_accuracy=.90):
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    known = labels >= 0
    probs = torch.from_numpy(logits).softmax(1).numpy()
    conf, pred = probs.max(1), probs.argmax(1)
    original = metrics(rows, logits, original_threshold)
    candidates = sorted(set([0.5, 0.65, 0.8, 0.9, 0.95, *conf[known].tolist()]))
    eligible = []
    for cutoff in candidates:
        accepted = known & (conf >= cutoff)
        if accepted.sum() and (pred[accepted] == labels[accepted]).mean() >= target_accuracy:
            eligible.append((int(accepted.sum()), cutoff))
    chosen = min(eligible, key=lambda item: (-item[0], item[1]))[1] if eligible else original_threshold
    return {"original_threshold": original_threshold, "original_threshold_validation": original,
            "target_accepted_accuracy": target_accuracy, "calibrated_threshold": float(chosen),
            "calibrated_threshold_validation": metrics(rows, logits, float(chosen))}


def benchmark_cpu(session, images, repeats=100, threads=4):
    sample = images[:1].astype(np.float32)
    for _ in range(20):
        ort_logits(session, sample)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        ort_logits(session, sample)
        timings.append((time.perf_counter() - start) * 1000)
    return {"warmup_runs": 20, "measured_runs": repeats,
            "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
            "mean_ms": float(statistics.mean(timings)), "provider": session.get_providers(),
            "intra_op_threads": threads}


def torch_precision_check(model, rows, threshold, repeats=100):
    result = {"cuda_device": torch.cuda.get_device_name(0), "batch": 1}
    model = model.cuda().eval()
    fp32_logits, fp16_logits, labels = [], [], []
    with torch.inference_mode():
        for images, targets, _ in batch_inputs(rows):
            x = normalized(images, "cuda")
            fp32_logits.extend(model(x).float().cpu().numpy())
            with torch.autocast("cuda", dtype=torch.float16):
                fp16_logits.extend(model(x).float().cpu().numpy())
            labels.extend(targets.tolist())
        fp32_array, fp16_array = np.asarray(fp32_logits), np.asarray(fp16_logits)
        result["validation_images"] = len(labels)
        result["validation_class_agreement_vs_fp32"] = float(np.mean(fp32_array.argmax(1) == fp16_array.argmax(1)))
        result["validation_max_abs_logit_difference"] = float(np.max(np.abs(fp32_array - fp16_array)))
        result["validation_mean_abs_logit_difference"] = float(np.mean(np.abs(fp32_array - fp16_array)))
        result["fp32_validation"] = metrics(rows, fp32_array, threshold)
        result["fp16_validation"] = metrics(rows, fp16_array, threshold)
        try:
            sample = next(iter(batch_inputs(rows)))[0][:1]
            x = normalized(sample, "cuda")
            for mode in ("fp32", "fp16"):
                timings = []
                for _ in range(20):
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(mode == "fp16")):
                        model(x)
                torch.cuda.synchronize()
                for _ in range(repeats):
                    start = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(mode == "fp16")):
                        model(x)
                    torch.cuda.synchronize()
                    timings.append((time.perf_counter() - start) * 1000)
                result[mode] = {"warmup_runs": 20, "measured_runs": repeats,
                    "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95))}
        except Exception as exc:
            result["fp16_status"] = f"unsupported: {type(exc).__name__}: {exc}"
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True,
                        help="Training-group crops only; never pass validation or test rows")
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-limit", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--target-accepted-accuracy", type=float, default=.90)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    architecture = state.get("architecture", "mobilenet_v3_small")
    model = make_model(False, False, architecture).eval()
    model.load_state_dict(state["model"], strict=True)
    model_config = {"architecture": architecture, "input_shape": [1, 3, 160, 160],
                    "normalization_mean": [.485, .456, .406], "normalization_std": [.229, .224, .225],
                    "class_names": CLASSES, "checkpoint_threshold": float(state["threshold"])}
    fp32_path = args.output_dir / "classifier_fp32.onnx"
    preprocessed_path = args.output_dir / "classifier_fp32_preprocessed.onnx"
    int8_path = args.output_dir / "classifier_int8_qdq.onnx"
    dummy = torch.zeros(1, 3, 160, 160, dtype=torch.float32)
    torch.onnx.export(model, dummy, fp32_path, opset_version=18, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      dynamo=False)
    onnx.checker.check_model(str(fp32_path), full_check=True)
    quant_pre_process(str(fp32_path), str(preprocessed_path))
    onnx.checker.check_model(str(preprocessed_path), full_check=True)
    calibration_rows = calibration_sample(read_manifest(args.calibration_manifest), args.calibration_limit)
    calibration_reader = CropReader(calibration_rows)
    quantize_static(str(preprocessed_path), str(int8_path), calibration_reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=True,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"])
    onnx.checker.check_model(str(int8_path), full_check=True)
    fp32_session, int8_session = create_sessions(fp32_path, int8_path, args.cpu_threads)

    # Numerical parity on a representative training crop subset, before any benchmark results.
    parity_rows = calibration_rows[:min(64, len(calibration_rows))]
    parity_inputs = []
    for images, _, _ in batch_inputs(parity_rows):
        parity_inputs.append(normalized(images, "cpu").numpy().astype(np.float32))
    parity_input = np.concatenate(parity_inputs, axis=0)
    with torch.inference_mode():
        torch_logits = model(torch.from_numpy(parity_input)).numpy()
    ort_logits_fp32 = ort_logits(fp32_session, parity_input)
    ort_logits_int8 = ort_logits(int8_session, parity_input)
    parity = {"fp32_max_abs_logit_difference": float(np.max(np.abs(torch_logits - ort_logits_fp32))),
              "fp32_mean_abs_logit_difference": float(np.mean(np.abs(torch_logits - ort_logits_fp32))),
              "fp32_class_agreement": float(np.mean(torch_logits.argmax(1) == ort_logits_fp32.argmax(1))),
              "int8_max_abs_logit_difference": float(np.max(np.abs(torch_logits - ort_logits_int8))),
              "int8_mean_abs_logit_difference": float(np.mean(np.abs(torch_logits - ort_logits_int8))),
              "int8_class_agreement": float(np.mean(torch_logits.argmax(1) == ort_logits_int8.argmax(1))),
              "parity_images_from_training_groups": len(parity_rows)}

    val_rows = read_manifest(args.val_manifest)
    val_fp32 = infer_manifest(fp32_session, val_rows)
    val_int8 = infer_manifest(int8_session, val_rows)
    original_threshold = float(state["threshold"])
    int8_calibration = calibrate_threshold(val_rows, val_int8, original_threshold,
                                           args.target_accepted_accuracy)
    val_reports = {"fp32_original_threshold": metrics(val_rows, val_fp32, original_threshold),
                   "int8_original_threshold": metrics(val_rows, val_int8, original_threshold),
                   "int8_recalibrated_on_validation": int8_calibration}

    cpu_bench = {"fp32": benchmark_cpu(fp32_session, parity_input, threads=args.cpu_threads),
                 "int8": benchmark_cpu(int8_session, parity_input, threads=args.cpu_threads)}
    fp16_bench = torch_precision_check(model, val_rows, original_threshold)

    test_reports = None
    if args.test_manifest:
        test_rows = read_manifest(args.test_manifest)
        test_fp32 = infer_manifest(fp32_session, test_rows)
        test_int8 = infer_manifest(int8_session, test_rows)
        test_reports = {"protocol": "locked test evaluated only after checkpoint and INT8 validation threshold were fixed",
                        "fp32_original_threshold": metrics(test_rows, test_fp32, original_threshold),
                        "int8_original_threshold": metrics(test_rows, test_int8, original_threshold),
                        "int8_validation_recalibrated_threshold": metrics(
                            test_rows, test_int8, int8_calibration["calibrated_threshold"])}

    config = {**model_config, "quantization": {"format": "QDQ static PTQ", "activation_type": "QUInt8",
        "weight_type": "QInt8", "per_channel": True, "calibration_method": "MinMax",
        "calibration_manifest": str(args.calibration_manifest), "calibration_rows_used": len(calibration_rows),
        "calibration_groups": "training split only", "providers": ["CPUExecutionProvider"]},
        "artifacts": {fp32_path.name: fp32_path.stat().st_size, preprocessed_path.name:preprocessed_path.stat().st_size,
                      int8_path.name: int8_path.stat().st_size,
                      "pytorch_checkpoint": args.checkpoint.stat().st_size}}
    report = {"config": config, "onnxruntime_version": ort.__version__, "onnx_version": onnx.__version__,
              "torch_version": torch.__version__, "device": torch.cuda.get_device_name(0),
              "parity": parity, "validation": val_reports, "cpu_batch1_latency": cpu_bench,
              "cuda_amp_fp16": fp16_bench, "locked_test": test_reports}
    (args.output_dir / "optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
