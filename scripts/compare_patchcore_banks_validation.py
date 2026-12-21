"""Compare V4 and FabriD-normal PatchCore memory banks on official validation."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_fabrid_patchcore import fingerprint
from fit_patchcore import select_coreset
from patchcore import fit_threshold, load_model, metrics, score_rows, sha256, transform_for


BANK_VECTORS = 800
PATCHES_PER_IMAGE = 8
CANDIDATE_LIMIT = 8192


def group(path):
    return Path(path).stem.split(".rf.")[0]


def records(directory, split, normals_only=False):
    result = []
    image_dir = directory / split / "images"
    label_dir = directory / split / "labels"
    for path in sorted(image_dir.iterdir()):
        if not path.is_file():
            continue
        label_path = label_dir / f"{path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        label = int(bool(label_path.read_text(encoding="utf-8-sig").strip()))
        if normals_only and label:
            continue
        exact, dhash, size = fingerprint(path, exact=True)
        result.append({"path": str(path.resolve()), "filename": path.name, "dataset": "FABRID_V5",
                       "label": label, "hash": exact, "dhash": int(dhash),
                       "width": size[0], "height": size[1], "roll_id": "", "fabric": "unknown"})
    return result


def select_candidate_rows(candidates, validation, existing_train):
    val_groups = {group(row["path"]) for row in validation}
    val_exact = {row["hash"] for row in validation}
    val_dhash = np.asarray([row["dhash"] for row in validation], dtype=np.uint64)
    old_fingerprints = [fingerprint(row["path"], exact=True) for row in existing_train]
    old_exact = {item[0] for item in old_fingerprints}
    old_dhash = np.asarray([item[1] for item in old_fingerprints], dtype=np.uint64)
    kept, excluded = [], {"same_base_filename_group_as_valid": 0,
                          "exact_hash_as_valid_or_v4_train": 0,
                          "near_duplicate_dhash_le_4_as_valid": 0,
                          "near_duplicate_dhash_le_4_as_v4_train": 0,
                          "exact_duplicate_within_new_train": 0,
                          "near_duplicate_dhash_le_4_within_new_train": 0}
    seen_hashes, seen_dhashes = set(), []
    for row in candidates:
        if group(row["path"]) in val_groups:
            excluded["same_base_filename_group_as_valid"] += 1
            continue
        if row["hash"] in val_exact or row["hash"] in old_exact:
            excluded["exact_hash_as_valid_or_v4_train"] += 1
            continue
        if val_dhash.size and np.any(np.bitwise_count(val_dhash ^ np.uint64(row["dhash"])) <= 4):
            excluded["near_duplicate_dhash_le_4_as_valid"] += 1
            continue
        if old_dhash.size and np.any(np.bitwise_count(old_dhash ^ np.uint64(row["dhash"])) <= 4):
            excluded["near_duplicate_dhash_le_4_as_v4_train"] += 1
            continue
        if row["hash"] in seen_hashes:
            excluded["exact_duplicate_within_new_train"] += 1
            continue
        if seen_dhashes and np.any(np.bitwise_count(
                np.asarray(seen_dhashes, dtype=np.uint64) ^ np.uint64(row["dhash"])) <= 4):
            excluded["near_duplicate_dhash_le_4_within_new_train"] += 1
            continue
        kept.append(row)
        seen_hashes.add(row["hash"])
        seen_dhashes.append(row["dhash"])
    return kept, excluded


@torch.inference_mode()
def build_new_source_bank(model, config, training, device):
    transform = transform_for(config)
    rng = torch.Generator().manual_seed(42)
    candidates = []
    for start in range(0, len(training), 4):
        images = []
        for row in training[start:start + 4]:
            with Image.open(row["path"]) as source:
                images.append(transform(source.convert("RGB")))
        inputs = torch.stack(images).to(device)
        features = model.feature_extractor(inputs)
        features = {name: model.feature_pooler(value) for name, value in features.items()}
        patches = model.reshape_embedding(model.generate_embedding(features))
        patches = patches.reshape(len(images), -1, patches.shape[-1])
        patch_count = min(PATCHES_PER_IMAGE, patches.shape[1])
        selected = torch.randperm(patches.shape[1], generator=rng)[:patch_count].to(device)
        candidates.append(patches[:, selected].flatten(0, 1).cpu())
        if start == 0 or (start + len(images)) % 100 == 0 or start + len(images) >= len(training):
            print(f"Embedded {min(start + len(images), len(training))}/{len(training)} FabriD clean images",
                  flush=True)
    candidates = torch.cat(candidates)
    if len(candidates) > CANDIDATE_LIMIT:
        selection = torch.randperm(len(candidates), generator=rng)[:CANDIDATE_LIMIT]
        candidates = candidates[selection]
    return select_coreset(candidates.to(device), BANK_VECTORS).cpu()


def save_candidate(model, config, bank, directory, name):
    output = directory / name
    output.mkdir(parents=True, exist_ok=False)
    model.memory_bank = bank.to(model.memory_bank.device)
    config_copy = dict(config)
    config_copy["memory_bank"] = model.memory_bank.detach().cpu()
    config_copy["state_dict"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    checkpoint = output / "checkpoint.pt"
    torch.save(config_copy, checkpoint)
    return checkpoint


def evaluate_bank(model, bank, config, validation, device, original_threshold, output_batch=4):
    model.memory_bank = bank.to(device)
    cohort = [row.copy() for row in validation]
    timing = score_rows(model, config, cohort, device, output_batch)
    calibrated = fit_threshold(cohort)
    return {
        "frozen_v4_threshold": original_threshold,
        "frozen_v4_threshold_metrics": metrics(cohort, lambda row: row["score"] > original_threshold),
        "validation_calibrated_threshold": calibrated,
        "validation_calibrated_metrics": metrics(cohort, lambda row: row["score"] > calibrated),
        "timing": timing,
        "scores": [{"path": row["path"], "label": int(row["label"]), "score": float(row["score"])}
                   for row in cohort],
    }


def main():
    directory = next(Path("datasets/FabriD-V5").rglob("*annotation dataset*"))
    source = Path("models/patchcore_final/patchcore_final.pt")
    output = Path("models/experiments/patchcore_bank_comparison")
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing PatchCore comparison: {output}")
    output.mkdir(parents=True)
    train_all = records(directory, "train")
    validation = records(directory, "valid")
    existing_train_path = Path("models/patchcore_final/training_manifest.csv")
    with existing_train_path.open(encoding="utf-8-sig", newline="") as stream:
        existing_train = list(csv.DictReader(stream))
    clean_train = [row for row in train_all if row["label"] == 0]
    clean_train, exclusions = select_candidate_rows(clean_train, validation, existing_train)
    if not clean_train or not validation or {row["label"] for row in validation} != {0, 1}:
        raise ValueError("FabriD V5 official train normals and validation classes are required")
    print(f"FabriD V5 train normals after overlap exclusions: {len(clean_train)}; "
          f"official validation images: {len(validation)}", flush=True)

    for name, rows in (("clean_train_manifest.csv", clean_train),
                       ("official_validation_manifest.csv", validation)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            fields = ["path", "filename", "dataset", "label", "hash", "dhash", "width", "height"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: row[field] for field in fields} for row in rows)

    device = torch.device("cuda")
    model, config = load_model(source, device)
    thresholds = json.loads(source.with_name("thresholds.json").read_text(encoding="utf-8"))
    original_threshold = float(thresholds["global"])
    original_bank = model.memory_bank.detach().clone()
    new_bank = build_new_source_bank(model, config, clean_train, device)
    old_balanced = select_coreset(original_bank.to(device), BANK_VECTORS).cpu()
    banks = {
        "D0_v4_reference": original_bank,
        "D1_v4_plus_fabrid_clean": torch.cat([original_bank.cpu(), new_bank]),
        "D2_source_balanced_v4_fabrid": torch.cat([old_balanced, new_bank]),
    }
    report = {
        "split": "FabriD V5 official validation only; official test split was not opened",
        "source": "FabriD V5 local Mendeley v5 / Roboflow export",
        "checkpoint_sha256": sha256(source),
        "training_policy": "PatchCore normal-feature memory banks; no SGD epochs",
        "fixed_backbone": config["backbone"], "fixed_layers": config["layers"],
        "fixed_image_size": config["image_size"], "tiling": config.get("tile_wide_images", False),
        "new_clean_train_images_before_exclusion": sum(row["label"] == 0 for row in train_all),
        "new_clean_train_images_used": len(clean_train),
        "overlap_exclusions": exclusions,
        "existing_bank_shape": list(original_bank.shape), "FabriD_bank_shape": list(new_bank.shape),
        "split_counts": {"official_train_images": len(train_all), "official_valid_images": len(validation),
                         "valid_labels": {str(label): sum(int(row["label"]) == label for row in validation)
                                          for label in (0, 1)}},
        "near_duplicate_rule": "same base filename group, exact RGB SHA256, or grayscale dHash distance <=4",
        "data_hashes": {"validation_paths": sorted(row["hash"] for row in validation),
                        "clean_train_paths": sorted(row["hash"] for row in clean_train)},
        "banks": {},
        "limits": ["Validation images are source-specific development data, not an independent test.",
                   "FabriD V5 contributes clean-only memory vectors; no box or polygon is used to fit the bank.",
                   "Unmatched high anomaly regions require annotation review before calling them false alerts."],
    }
    for name, bank in banks.items():
        bank_result = evaluate_bank(model, bank, config, validation, device, original_threshold)
        report["banks"][name] = {key: value for key, value in bank_result.items() if key != "scores"}
        report["banks"][name]["memory_bank_shape"] = list(bank.shape)
        if name != "D0_v4_reference":
            path = save_candidate(model, config, bank, output, name)
            report["banks"][name]["checkpoint"] = str(path)
            report["banks"][name]["checkpoint_sha256"] = sha256(path)
        score_path = output / f"{name}_validation_scores.csv"
        with score_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "label", "score"])
            writer.writeheader()
            writer.writerows(bank_result["scores"])
        report["banks"][name]["scores_csv"] = str(score_path)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({name: {"memory_bank_shape": entry["memory_bank_shape"],
                             "validation_calibrated_threshold": entry["validation_calibrated_threshold"],
                             "validation_calibrated_metrics": entry["validation_calibrated_metrics"]}
                      for name, entry in report["banks"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
