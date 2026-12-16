"""Try a mixed-precision ONNX PTQ candidate that leaves every Conv in FP32."""

import argparse
import json
from pathlib import Path

import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from optimize_classifier_onnx import (CropReader, benchmark_cpu, calibration_sample, create_sessions,
                                      infer_manifest, metrics, read_manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-onnx", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path,
                        help="Locked external test; report only after validation selection is frozen")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calibration = calibration_sample(read_manifest(args.calibration_manifest), 256)
    reader = CropReader(calibration)
    preprocessed = args.output.with_name("classifier_fp32_preprocessed.onnx")
    quant_pre_process(str(args.fp32_onnx), str(preprocessed))
    quantized = args.output.with_name("classifier_gemm_int8_qdq.onnx")
    quantize_static(str(preprocessed), str(quantized), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=True,
                    op_types_to_quantize=["Gemm"])
    onnx.checker.check_model(str(quantized), full_check=True)
    fp32, qdq = create_sessions(args.fp32_onnx, quantized, args.cpu_threads)
    rows = read_manifest(args.val_manifest)
    fp32_logits = infer_manifest(fp32, rows)
    qdq_logits = infer_manifest(qdq, rows)
    threshold = 0.9
    parity = {"max_abs_logit_difference": float(abs(fp32_logits - qdq_logits).max()),
              "mean_abs_logit_difference": float(abs(fp32_logits - qdq_logits).mean()),
              "class_agreement": float((fp32_logits.argmax(1) == qdq_logits.argmax(1)).mean())}
    # Fixed input timing excludes image decode and preprocessing; batch size is one.
    import numpy as np
    sample = np.zeros((1, 3, 160, 160), dtype=np.float32)
    report = {"strategy": "QDQ static INT8 on Gemm/classifier layers only; Conv encoder stays FP32",
              "calibration_samples": len(calibration), "calibration_source": "training groups only",
              "onnxruntime_version": ort.__version__, "threshold": threshold,
              "validation": {"fp32": metrics(rows, fp32_logits, threshold),
                             "gemm_int8": metrics(rows, qdq_logits, threshold)},
              "parity": parity,
              "batch1_cpu_latency": {"fp32": benchmark_cpu(fp32, sample, threads=args.cpu_threads),
                                     "gemm_int8": benchmark_cpu(qdq, sample, threads=args.cpu_threads)},
              "artifacts": {"fp32_bytes": args.fp32_onnx.stat().st_size,
                            "gemm_int8_bytes": quantized.stat().st_size}}
    if args.test_manifest:
        test_rows = read_manifest(args.test_manifest)
        fp32_test_logits = infer_manifest(fp32, test_rows)
        qdq_test_logits = infer_manifest(qdq, test_rows)
        report["locked_test"] = {
            "manifest": str(args.test_manifest),
            "threshold": threshold,
            "threshold_source": "frozen development-validation threshold; no test recalibration",
            "fp32": metrics(test_rows, fp32_test_logits, threshold),
            "gemm_int8": metrics(test_rows, qdq_test_logits, threshold),
            "class_agreement": float((fp32_test_logits.argmax(1) == qdq_test_logits.argmax(1)).mean()),
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
