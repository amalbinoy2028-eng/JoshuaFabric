"""Run the restored benchmark, fit V5 candidates, and test one frozen selection."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from restore_datasets import ROOT


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_rank(report):
    calibrated = report["calibrated"]
    pixel_iou = report.get("localization", {}).get("pixel_iou", 0)
    return (calibrated["f1"], calibrated["recall"], calibrated["auroc"],
            -calibrated["false_positive_rate"], pixel_iou, -report["performance"]["model_ms_per_image"])


def run(script, args, log):
    print(f"Running {script}. See {log}", flush=True)
    stage = log.parent / "stage.json"
    stage.write_text(json.dumps({
        "stage": log.stem, "script": script, "log": str(log.relative_to(ROOT)),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    with log.open("a", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                       check=True, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)


def append_update(heading, body):
    progress = ROOT / "PROJECT_PROGRESS.md"
    marker = f"## {heading}"
    if marker not in progress.read_text(encoding="utf-8"):
        with progress.open("a", encoding="utf-8") as file:
            file.write(f"\n{marker}\n\n{body}\n")


def validation_summary(candidates):
    table = [
        "| Candidate | Images | Accuracy | Precision | Recall | F1 | AUROC | FPR | GPU ms/image |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _, _, report in candidates:
        m = report["calibrated"]
        p = report["performance"]
        table.append(f"| {name} | {m['images']} | {m['accuracy']:.2%} | {m['precision']:.2%} | "
                     f"{m['recall']:.2%} | {m['f1']:.2%} | {m['auroc']:.2%} | "
                     f"{m['false_positive_rate']:.2%} | {p['model_ms_per_image']:.2f} |")
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not args.run_name.replace("-", "").replace("_", "").isalnum():
        parser.error("Run name must contain only letters, digits, hyphens, or underscores")
    results = ROOT / "results" / args.run_name
    models = ROOT / "models" / args.run_name
    logs = ROOT / "logs" / args.run_name
    logs.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    run("restore_datasets.py", ["--extract", "all", "--verify-hash"], logs / "restore.log")

    def validate(name, checkpoint):
        work = results / name
        report_path = work / "report.json"
        if not report_path.exists():
            run("patchcore.py", ["--checkpoint", checkpoint, "--output", work, "--localization",
                                 "--batch", 2], logs / f"{name}.log")
        return name, checkpoint, report_path, read_json(report_path)

    baseline = [
        validate(name, ROOT / "models" / f"patchcore_{name}" / f"patchcore_{name}.pt")
        for name in ("v4", "v3")
    ]
    append_update(f"Full V4 and V3 validation · {args.run_name}", validation_summary(baseline))
    best_backbone = max(baseline, key=lambda candidate: validation_rank(candidate[3]))[1]
    candidates = list(baseline)
    for name, size, tiled in (("v5-256", 256, False), ("v5-256-tiled", 256, True), ("v5-512-tiled", 512, True)):
        directory = models / name
        if not (directory / "training_report.json").exists():
            options = ["--tile"] if tiled else []
            run("fit_patchcore.py", ["--backbone-checkpoint", best_backbone, "--output", directory,
                                    "--size", size, "--batch", 2, *options], logs / f"{name}-fit.log")
        candidates.append(validate(name, directory / "checkpoint.pt"))
    best_v5 = max(candidates[len(baseline):], key=lambda candidate: validation_rank(candidate[3]))
    name, shared_checkpoint, _, _ = best_v5
    profile_checkpoint = shared_checkpoint.with_name("profile-checkpoint.pt")
    if not profile_checkpoint.exists():
        import torch

        state = torch.load(shared_checkpoint, map_location="cpu", weights_only=True)
        profiles = read_json(shared_checkpoint.with_name("training_report.json"))["profiles"]
        state["profile_banks"] = {
            profile: [entry["bank_start"], entry["bank_start"] + entry["vectors"]]
            for profile, entry in profiles.items() if entry["vectors"] >= state["num_neighbors"]
        }
        staging = profile_checkpoint.with_suffix(".part")
        torch.save(state, staging)
        staging.rename(profile_checkpoint)
    candidates.append(validate(f"{name}-profile-banks", profile_checkpoint))
    append_update(f"V5 candidate validation · {args.run_name}", validation_summary(candidates))
    winner, checkpoint, validation_path, validation = max(candidates, key=lambda candidate: validation_rank(candidate[3]))
    final_model = models / "final"
    final_model.mkdir(parents=True, exist_ok=True)
    selected = {
        "candidate": winner, "checkpoint_sha256": validation["checkpoint_sha256"],
        "selection_order": ["calibrated F1", "recall", "AUROC", "lower FPR", "pixel IoU", "lower GPU latency"],
        "validation_reports": {name: str(path.relative_to(ROOT)) for name, _, path, _ in candidates},
        "limitations": [
            "Earlier AITEX development limits independence of AITEX test results.",
            "Dataset-specific thresholds are experimental and mobile-camera deployment needs local calibration.",
            "The profile candidate uses fabric IDs where known and the shared bank for new or unknown profiles.",
            "Pixel metrics cover defects with verified masks, and exclude normal images and unlabeled defects.",
        ],
    }
    selection_file = final_model / "selection.json"
    if selection_file.exists() and read_json(selection_file) != selected:
        raise ValueError("A final model was already frozen with a different selection")
    frozen_checkpoint = final_model / "checkpoint.pt"
    if not frozen_checkpoint.exists():
        staging = final_model / "checkpoint.part"
        shutil.copyfile(checkpoint, staging)
        staging.rename(frozen_checkpoint)
    frozen_report = final_model / "validation_report.json"
    if not frozen_report.exists():
        shutil.copyfile(validation_path, frozen_report)
    selection_file.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    if not (results / "final-test" / "report.json").exists():
        run("patchcore.py", ["--checkpoint", frozen_checkpoint, "--output", results / "final-test",
                             "--test-with", frozen_report, "--batch", 2, "--localization"], logs / "final-test.log")
    if not (results / "final-cpu-aitex" / "report.json").exists():
        run("patchcore.py", ["--checkpoint", frozen_checkpoint, "--output", results / "final-cpu-aitex",
                             "--device", "cpu", "--batch", 1, "--aitex-smoke"], logs / "final-cpu-aitex.log")
    test = read_json(results / "final-test" / "report.json")
    with frozen_checkpoint.open("rb") as file:
        actual_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    if test["calibrated"]["images"] != 3207 or test["checkpoint_sha256"] != actual_sha256:
        raise ValueError("Final report does not verify the frozen checkpoint on all 3,207 test images")
    shutil.copyfile(results / "final-test" / "report.json", final_model / "test_report.json")
    shutil.copyfile(results / "final-cpu-aitex" / "report.json", final_model / "cpu_report.json")
    append_update(f"Frozen PatchCore test · {args.run_name}", validation_summary([(winner, None, None, test)])
                  + f"\n\nThe frozen checkpoint and thresholds are in `{final_model.relative_to(ROOT)}`."
                  + "\n\n" + " ".join(selected["limitations"]))
    (logs / "stage.json").write_text(json.dumps({
        "stage": "complete", "candidate": winner, "checkpoint": str(frozen_checkpoint.relative_to(ROOT)),
        "sha256": actual_sha256, "test_report": str((final_model / "test_report.json").relative_to(ROOT)),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"Finished {winner}. Final results: {results / 'final-test' / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
