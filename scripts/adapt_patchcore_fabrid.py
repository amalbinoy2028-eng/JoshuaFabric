"""Fit a fabric-specific normal bank and freeze the FabriD cutoff before scoring test."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_fabrid_patchcore import fingerprint
from fit_patchcore import select_coreset
from patchcore import fit_threshold, load_model, metrics, score_rows, sha256, transform_for


def group(path):
    return Path(path).stem.split(".rf.")[0]


def rows(directory, split, normals_only=False):
    result = []
    for path in sorted((directory / split / "images").iterdir()):
        label = int(bool((directory / split / "labels" / (path.stem + ".txt")).read_text().strip()))
        if normals_only and label:
            continue
        result.append({"path": str(path.resolve()), "label": label, "dataset": "FABRID_V5",
                       "fabric": "unknown", "roll_id": "", "signature": fingerprint(path)[1]})
    return result


def remove_overlap(candidates, reference):
    signatures = np.asarray([row["signature"] for row in reference], dtype=np.uint64)
    names = {group(row["path"]) for row in reference}
    return [row for row in candidates if group(row["path"]) not in names and
            not np.any(np.bitwise_count(signatures ^ np.uint64(row["signature"])) <= 4)]


@torch.inference_mode()
def build_bank(model, config, training):
    rng = torch.Generator().manual_seed(42)
    transform = transform_for(config)
    candidates = []
    for start in range(0, len(training), 4):
        inputs = []
        for row in training[start:start + 4]:
            with Image.open(row["path"]) as image:
                inputs.append(transform(image.convert("RGB")))
        maps = model.feature_extractor(torch.stack(inputs).cuda())
        maps = {name: model.feature_pooler(tensor) for name, tensor in maps.items()}
        patches = model.reshape_embedding(model.generate_embedding(maps))
        patches = patches.reshape(len(inputs), -1, patches.shape[-1])
        selected = torch.randperm(patches.shape[1], generator=rng)[:12].cuda()
        candidates.append(patches[:, selected].flatten(0, 1))
    return select_coreset(torch.cat(candidates), 1800)


def main():
    source = Path("models/patchcore_final/patchcore_final.pt")
    output = Path("models/patchcore_fabrid_adapted")
    output.mkdir(exist_ok=True)
    directory = next(Path("datasets/FabriD-V5").rglob("*annotation dataset*"))
    with Path("results/patchcore-refinement/fabrid-v5/external_manifest.csv").open(encoding="utf-8") as file:
        test = list(csv.DictReader(file))
    for row in test:
        row["signature"] = fingerprint(row["path"])[1]
    validation = remove_overlap(rows(directory, "valid"), test)
    training = remove_overlap(rows(directory, "train", normals_only=True), test + validation)
    print(f"{len(training)} training normals, {len(validation)} validation images, {len(test)} test images", flush=True)
    model, config = load_model(source, "cuda")
    original_bank = model.memory_bank
    banks = {"original_recalibrated": original_bank, "fabrid_normal_bank": build_bank(model, config, training)}
    candidates = {}
    for name, bank in banks.items():
        model.memory_bank = bank
        cohort = [row.copy() for row in validation]
        timing = score_rows(model, config, cohort, torch.device("cuda"), 4)
        threshold = fit_threshold(cohort)
        candidates[name] = {"threshold": threshold, "metrics": metrics(cohort, lambda row: row["score"] > threshold),
                            "timing": timing}
    winner = max(candidates, key=lambda name: candidates[name]["metrics"]["f1"])
    model.memory_bank = banks[winner]
    config["memory_bank"] = model.memory_bank.cpu()
    config["state_dict"] = {key: value.cpu() for key, value in model.state_dict().items()}
    checkpoint = output / "patchcore_fabrid.pt"
    threshold = candidates[winner]["threshold"]
    torch.save(config, checkpoint)
    (output / "selection.json").write_text(json.dumps({
        "source_sha256": sha256(source), "selected": winner, "validation": candidates, "cutoff": threshold,
        "training_images": [row["path"] for row in training], "validation_images": [row["path"] for row in validation],
        "test_protocol": "Follow-up on the previous FabriD cohort after normal-bank adaptation and validation-only calibration",
    }, indent=2), encoding="utf-8")
    model, config = load_model(checkpoint, "cuda")
    timing = score_rows(model, config, test, torch.device("cuda"), 2)
    report = {"selected": winner, "checkpoint_sha256": sha256(checkpoint), "cutoff": threshold,
              "test": metrics(test, lambda row: row["score"] > threshold), "timing": timing}
    (output / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
