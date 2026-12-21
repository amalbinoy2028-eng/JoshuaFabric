"""Record hashes and provenance for the current frozen FabricVision candidates."""

import hashlib
import json
from pathlib import Path


OUT = Path("runs/phase5_stain/frozen_baseline.json")
MANIFEST = Path("runs/phase4/manifest.json")
MODELS = {
    "rf_detr_nano_phase4_epoch7": {
        "checkpoint": "runs/phase4/nano/best.pt", "last": "runs/phase4/nano/last.pt",
        "label_order": ["defect (class-agnostic)"], "thresholds": {"diagnostic": 0.05, "operating_comparison": 0.50},
        "resume": "last.pt contains model, optimizer, history, digest and RNG state"},
    "faster_rcnn_mobile_phase4_epoch7": {
        "checkpoint": "runs/phase4/mobile/best.pt", "last": "runs/phase4/mobile/last.pt",
        "label_order": ["background", "defect"], "thresholds": {"diagnostic": 0.05, "operating_comparison": 0.50},
        "resume": "last.pt contains model, optimizer, history, digest and RNG state"},
    "patchcore_v4": {
        "checkpoint": "artifacts/final/patchcore_v4.pt", "label_order": ["normal", "anomaly score"],
        "thresholds": {"use": "existing V4 threshold; see current PatchCore report"},
        "resume": "frozen inference bank; no optimizer state"},
    "unet_resnet34_baseline": {
        "checkpoint": "artifacts/final/unet_resnet34_baseline.pt", "label_order": ["normal", "defect"],
        "thresholds": {"pixel": 0.25}, "resume": "frozen inference artifact; no optimizer state"},
    "c2_d0": {
        "checkpoint": "models/experiments/classifier_c2_d0_resume36/best.pt",
        "last": "models/experiments/classifier_c2_d0_resume36/last.pt",
        "label_order": ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"],
        "thresholds": {"unknown_review": 0.65},
        "resume": "last.pt contains optimizer/scaler/history"},
    "c2_d1": {
        "checkpoint": "models/experiments/classifier_c2_d1_garment_resume24/best.pt",
        "last": "models/experiments/classifier_c2_d1_garment_resume24/last.pt",
        "label_order": ["hole/tear", "stain/discolouration", "thread damage", "unknown/review"],
        "thresholds": {"unknown_review": 0.80},
        "resume": "last.pt contains optimizer/scaler/history"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    models = {}
    for name, config in MODELS.items():
        entry = dict(config)
        checkpoint = Path(config["checkpoint"])
        if not checkpoint.is_file():
            entry["exists"] = False
        else:
            entry["exists"] = True
            entry["sha256"] = sha256(checkpoint)
            entry["bytes"] = checkpoint.stat().st_size
        if "last" in config:
            last = Path(config["last"])
            if last.is_file():
                entry["last_sha256"] = sha256(last)
                entry["best_equals_last"] = entry.get("sha256") == entry["last_sha256"]
        models[name] = entry
    report = {
        "phase": "phase5_audit_and_controlled_nano_pilot",
        "captured_utc": "2026-12-21",
        "phase4_manifest": str(MANIFEST.resolve()),
        "phase4_manifest_sha256": sha256(MANIFEST),
        "phase4_training": {"rows": 5516, "seed": 431, "batch": 8, "lr": 0.00005,
                            "epochs_completed": 7, "updates_per_epoch": 690,
                            "input": "Nano direct 384x384 RGB; Mobile 320 short side; FP32; frozen backbone"},
        "frozen_models": models,
        "baseline_evidence": {
            "nano_phase4_epoch7": "runs/phase4/nano/epoch7.json and runs/phase4/nano/scores.json",
            "mobile_phase4_epoch7": "runs/phase4/mobile/epoch7.json and runs/phase4/mobile/scores.json",
            "c2_d0_d1": "MODEL_RELIABILITY_BENCHMARK_2026-12-18.md",
        },
        "preservation": "Existing candidate checkpoints and reports are read-only during Phase 5; exploratory and challenger outputs use separate folders.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
