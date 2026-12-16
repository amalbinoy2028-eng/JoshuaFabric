"""Select a completed PatchCore using validation, freeze it, and publish the package."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from benchmark_patchcore_layout import benchmark
from patchcore import sha256
from restore_datasets import AUDIT, ROOT

WORK = ROOT / "results/patchcore-refinement"
MODELS = ROOT / "models/patchcore-refinement"
PACKAGE = ROOT / "models/patchcore_final"
LOGS = ROOT / "logs/patchcore-refinement"
CANDIDATES = {
    "v4-256": ROOT / "models/patchcore_v4/patchcore_v4.pt",
    "v4-224": MODELS / "v4-224.pt",
    "v4-192": MODELS / "v4-192.pt",
    "balanced-3k": MODELS / "balanced-3k/checkpoint.pt",
    "balanced-6k": MODELS / "balanced-6k/checkpoint.pt",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(script, stage, *arguments):
    print(f"Running {stage}", flush=True)
    with (LOGS / f"{stage}.log").open("a", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, arguments)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def train_provenance(winner):
    if winner.startswith("balanced"):
        training = read(CANDIDATES[winner].with_name("training_report.json"))
        hashes = {digest for profile in training["profiles"].values() for digest in profile["image_hashes"]}
        source = AUDIT / "local/patchcore_train_normal.csv"
    else:
        training = read(ROOT / "models/patchcore_v4/training_report.json")
        source = AUDIT / "local/patchcore_v3_balanced.csv"
        hashes = None
    with source.open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if hashes is None or row["hash"] in hashes]
    expected = training.get("images", training.get("training_images"))
    if len(rows) != expected or any(row["label"] != "0" or row["final_split"] != "train" for row in rows):
        raise ValueError("Saved training manifest does not match the normal fit data")
    with (PACKAGE / "training_manifest.csv").open("w", encoding="utf-8", newline="") as file:
        csv_writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    write(PACKAGE / "training_report.json", {**training, "manifest": str(source.relative_to(ROOT))})


def main():
    reports = {name: read(WORK / name / "report.json") for name in CANDIDATES}
    for name, source in CANDIDATES.items():
        report = reports[name]
        if report["split"] != "val" or report["scope"] != "full" or report["checkpoint_sha256"] != sha256(source):
            raise ValueError(f"Invalid validation report for {name}")
    best = max(reports, key=lambda n: reports[n]["calibrated"]["f1"])
    leader = reports[best]
    tolerance = [n for n, r in reports.items()
                 if r["calibrated"]["f1"] >= leader["calibrated"]["f1"] - 0.005
                 and r["calibrated"]["recall"] >= leader["calibrated"]["recall"] - 0.01
                 and r["performance"]["model_ms_per_image"] <= 0.85 * leader["performance"]["model_ms_per_image"]]
    winner = min(tolerance, key=lambda n: reports[n]["performance"]["model_ms_per_image"]) if tolerance else best
    print(f"Validation selected {winner}; highest F1: {best}", flush=True)
    PACKAGE.mkdir(parents=True, exist_ok=True)
    layout_path = WORK / "cpu-layout.json"
    if not layout_path.exists():
        write(layout_path, benchmark(CANDIDATES[winner], repeats=2, images_per_dataset=12))
    layout = read(layout_path)
    if layout["checkpoint_sha256"] != sha256(CANDIDATES[winner]):
        raise ValueError("Saved speed benchmark does not match the selected checkpoint")
    times = layout["layouts"]
    faster_cpu = (layout["max_absolute_score_difference"] <= 0.02
                  and times["channels_last"]["median_end_to_end_ms"] < 0.95 * times["contiguous"]["median_end_to_end_ms"])
    fingerprint = {"candidate": winner, "highest_validation_f1": best, "cpu_channels_last": faster_cpu,
                   "basis": "Highest full validation F1, or at least 15% faster within 0.5 percentage points F1 and 1 point recall"}
    selection = PACKAGE / "selection.json"
    if selection.exists() and read(selection) != fingerprint:
        raise ValueError("A different final selection is already frozen")
    checkpoint = PACKAGE / "patchcore_final.pt"
    if not checkpoint.exists():
        staging = checkpoint.with_suffix(".part")
        if faster_cpu:
            state = torch.load(CANDIDATES[winner], map_location="cpu", weights_only=True)
            state["cpu_channels_last"] = True
            torch.save(state, staging)
        else:
            shutil.copyfile(CANDIDATES[winner], staging)
        staging.rename(checkpoint)
    write(selection, fingerprint)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bank = config["state_dict"]["memory_bank"]
    write(PACKAGE / "model_config.json", {
        **{key: config[key] for key in ("backbone", "layers", "num_neighbors", "image_size", "mean", "std")},
        "bank_shape": list(bank.shape), "cpu_channels_last": faster_cpu, "sha256": sha256(checkpoint),
    })
    train_provenance(winner)
    final_validation = WORK / "final-validation"
    if not (final_validation / "report.json").exists():
        run("patchcore.py", "final-validation", "--checkpoint", checkpoint, "--output", final_validation,
            "--batch", 4, "--localization")
    validation_report = final_validation / "report.json"
    validation = read(validation_report)
    if validation["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Final validation does not verify the published checkpoint")
    shutil.copyfile(validation_report, PACKAGE / "validation_report.json")
    write(PACKAGE / "thresholds.json", {**validation["thresholds"], "pixel": validation["localization"]["threshold"]})
    final_test = WORK / "final-test"
    if not (final_test / "report.json").exists():
        run("patchcore.py", "final-test", "--checkpoint", checkpoint, "--output", final_test,
            "--batch", 2, "--localization", "--test-with", validation_report)
    test = read(final_test / "report.json")
    if test["checkpoint_sha256"] != sha256(checkpoint) or test["calibrated"]["images"] != 3207:
        raise ValueError("Final test report does not match the frozen checkpoint or cohort")
    shutil.copyfile(final_test / "report.json", PACKAGE / "test_report.json")
    write(PACKAGE / "inference_benchmark.json", {"cpu": layout, "gpu_heldout": test["performance"]})
    print(f"Saved {checkpoint} and frozen test report", flush=True)


if __name__ == "__main__":
    main()
