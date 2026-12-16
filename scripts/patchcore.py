"""Restore and score historical PatchCore checkpoints on the frozen splits."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from localization import PixelMetrics
from restore_datasets import AUDIT, local_path

VALIDATION = {"AITEX": 50, "KAGGLE": 525, "RAW_FABRID": 756, "WFDD": 701}
TEST = {"AITEX": 49, "KAGGLE": 547, "RAW_FABRID": 2184, "WFDD": 427}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_model(checkpoint, device):
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = config["state_dict"]
    bank = state.get("memory_bank", config.get("memory_bank"))
    if not isinstance(bank, torch.Tensor):
        raise ValueError("Checkpoint has no memory bank tensor")
    if bank.ndim != 2 or len(bank) < config["num_neighbors"] or not torch.isfinite(bank).all():
        raise ValueError("Invalid checkpoint memory bank")
    for start, stop in config.get("profile_banks", {}).values():
        if not 0 <= start < stop <= len(bank) or stop - start < config["num_neighbors"]:
            raise ValueError("Invalid profile memory bank offsets")
    if "memory_bank" in config and not torch.equal(config["memory_bank"], bank):
        raise ValueError("Checkpoint contains inconsistent memory banks")
    state.setdefault("memory_bank", bank)
    model = PatchcoreModel(
        backbone=config["backbone"], layers=config["layers"],
        num_neighbors=config["num_neighbors"], pre_trained=False,
    )
    model.memory_bank = torch.empty_like(bank)
    model.load_state_dict(state, strict=True)
    model = model.eval().to(device)
    if channels_last(config, torch.device(device)):
        model.to(memory_format=torch.channels_last)
    return model, config


def channels_last(config, device):
    return config.get("channels_last", False) or (device.type == "cpu" and config.get("cpu_channels_last", False))


def manifest_rows(split, subset):
    with (AUDIT / "local" / f"{split}_manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with (AUDIT / f"{split}_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        for source, local in zip(csv.DictReader(file), rows, strict=True):
            source["path"] = str(local_path(source["path"]))
            if source != local:
                raise ValueError("The mapped manifest differs from the frozen source")
    expected = VALIDATION if split == "val" else TEST
    if Counter(row["dataset"] for row in rows) != expected or any(row["final_split"] != split for row in rows):
        raise ValueError(f"Unexpected {split} manifest composition")
    if Counter(int(row["label"]) for row in rows) != ({0: 1594, 1: 438} if split == "val" else {0: 2410, 1: 797}):
        raise ValueError(f"Unexpected {split} label counts")
    if subset:
        rows = [row for row in rows if row["dataset"] in subset]
    missing = [row["path"] for row in rows if not Path(row["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest files missing. First: {missing[0]}")
    return rows


def transform_for(config):
    size = config["image_size"]
    if isinstance(size, int):
        size = (size, size)
    return Compose([Resize(size), ToTensor(), Normalize(config["mean"], config["std"])])


def image_tensor(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def image_tiles(path, transform, tiled):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if not tiled:
        return [(transform(image), (0, 0, image.width, image.height))]
    side = min(image.size)
    step = max(1, side * 3 // 4)
    xs = sorted(set([*range(0, image.width - side + 1, step), image.width - side]))
    ys = sorted(set([*range(0, image.height - side + 1, step), image.height - side]))
    boxes = [(x, y, x + side, y + side) for y in ys for x in xs]
    return [(transform(image.crop(box)), box) for box in boxes]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def score_rows(model, config, rows, device, batch, pixel_metrics=None):
    transform = transform_for(config)
    memory_format = torch.channels_last if channels_last(config, device) else torch.contiguous_format
    warmup = image_tensor(rows[0]["path"], transform).unsqueeze(0).to(device, memory_format=memory_format)
    for _ in range(3):
        model(warmup)
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    model_seconds = 0.0
    inference_seconds = 0.0
    tiled = config.get("tile_wide_images", False)
    profiles = config.get("profile_banks", {})
    bank = model.memory_bank
    profile_counts = Counter()
    for offset in range(0, len(rows), batch):
        start = time.perf_counter()
        chunk = rows[offset:offset + batch]
        tiles = [(index, tile, box) for index, row in enumerate(chunk)
                 for tile, box in image_tiles(row["path"], transform, tiled)]
        maps = [[] for _ in chunk]
        for row in chunk:
            row["score"] = -float("inf")
        by_profile = defaultdict(list)
        locations = []
        for row in chunk:
            fabric = row["roll_id"] or row["fabric"]
            key = f"{row['dataset']}/{fabric}"
            location = profiles.get(key) if fabric and fabric != "unknown" else None
            profile_counts[key if location else "shared"] += 1
            locations.append(tuple(location) if location else None)
        for tile in tiles:
            by_profile[locations[tile[0]]].append(tile)
        for location, routed_tiles in by_profile.items():
            model.memory_bank = bank[slice(*location)] if location else bank
            for tile_start in range(0, len(routed_tiles), batch):
                tile_batch = routed_tiles[tile_start:tile_start + batch]
                inputs = torch.stack([tile for _, tile, _ in tile_batch]).to(device, memory_format=memory_format)
                synchronize(device)
                forward_start = time.perf_counter()
                predictions = model(inputs)
                synchronize(device)
                model_seconds += time.perf_counter() - forward_start
                for (index, _, _), score in zip(tile_batch, predictions.pred_score.cpu().tolist(), strict=True):
                    chunk[index]["score"] = max(chunk[index]["score"], score)
                if pixel_metrics:
                    for (index, _, box), heat in zip(tile_batch, predictions.anomaly_map.cpu().numpy(), strict=True):
                        maps[index].append((box, heat))
        inference_seconds += time.perf_counter() - start
        if pixel_metrics:
            for row, heatmaps in zip(chunk, maps, strict=True):
                pixel_metrics.collect(row, heatmaps)
        peak_rss = max(peak_rss, process.memory_info().rss)
        if offset == 0 or (offset + len(chunk)) % 100 == 0 or offset + len(chunk) == len(rows):
            print(f"Scored {offset + len(chunk)}/{len(rows)}", flush=True)
    if not np.isfinite([row["score"] for row in rows]).all():
        raise ValueError("Nonfinite anomaly score")
    model.memory_bank = bank
    return {
        "model_ms_per_image": model_seconds * 1000 / len(rows),
        "end_to_end_ms_per_image": inference_seconds * 1000 / len(rows),
        "max_sampled_process_rss_mib": peak_rss / 2**20,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "batch_size": batch,
        "scored_with_bank": dict(profile_counts),
    }


def fit_threshold(rows):
    normal = sorted(row["score"] for row in rows if int(row["label"]) == 0)
    if not normal:
        raise ValueError("Cannot calibrate with zero normal images")
    return normal[len(normal) - len(normal) // 20 - 1]


def metrics(rows, predict):
    label = np.asarray([int(row["label"]) for row in rows], dtype=bool)
    prediction = np.asarray([predict(row) for row in rows], dtype=bool)
    scores = [row["score"] for row in rows]
    tp, tn = int((label & prediction).sum()), int((~label & ~prediction).sum())
    fp, fn = int((~label & prediction).sum()), int((label & ~prediction).sum())
    both_classes = label.any() and not label.all()
    return {
        "images": len(rows), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (tp + fn) if tp + fn else None,
        "auroc": roc_auc_score(label, scores) if both_classes else None,
        "average_precision": average_precision_score(label, scores) if both_classes else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--aitex-smoke", action="store_true")
    scope.add_argument("--validation-dataset", choices=list(VALIDATION), action="append")
    parser.add_argument("--localization", action="store_true")
    parser.add_argument("--test-with", type=Path, help="Full validation report containing frozen thresholds")
    args = parser.parse_args()
    subset = ["AITEX"] if args.aitex_smoke else args.validation_dataset
    if args.batch < 1 or (subset and args.test_with):
        parser.error("Use a positive batch size and keep partial runs on validation")
    if args.output.exists():
        parser.error("Use a new output directory for each run")
    checkpoint_digest = sha256(args.checkpoint)
    split = "test" if args.test_with else "val"
    frozen = json.loads(args.test_with.read_text(encoding="utf-8")) if args.test_with else None
    if args.test_with and (
        not isinstance(frozen, dict) or frozen.get("split") != "val" or frozen.get("scope") != "full"
        or frozen.get("checkpoint_sha256") != checkpoint_digest
        or frozen.get("source_manifest_sha256") != sha256(AUDIT / "val_manifest.csv")
    ):
        raise ValueError("Frozen thresholds must come from full validation of this checkpoint")
    rows = manifest_rows(split, subset)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this PyTorch environment")
    if device.type == "cpu":
        torch.set_num_threads(4)
    model, config = load_model(args.checkpoint, device)
    print(f"Loaded {config['backbone']} with bank {tuple(model.memory_bank.shape)} on {device}", flush=True)
    pixel_metrics = None
    if args.localization:
        pixel_threshold = frozen.get("localization", {}).get("threshold") if frozen else None
        if frozen and pixel_threshold is None:
            raise ValueError("Test localization requires a pixel threshold fitted during full validation")
        pixel_metrics = PixelMetrics([pixel_threshold] if frozen else None)
    timing = score_rows(model, config, rows, device, args.batch, pixel_metrics)
    groups = {name: [row for row in rows if row["dataset"] == name] for name in sorted({row["dataset"] for row in rows})}
    profiles = defaultdict(list)
    for row in rows:
        fabric = row["roll_id"] or row["fabric"] or "unknown"
        profiles[f"{row['dataset']}/{fabric}"].append(row)
    thresholds = frozen["thresholds"] if frozen else {
        "global": fit_threshold(rows), "by_dataset": {name: fit_threshold(group) for name, group in groups.items()},
    }
    for row in rows:
        row["global_prediction"] = int(row["score"] > thresholds["global"])
        row["calibrated_prediction"] = int(row["score"] > thresholds["by_dataset"][row["dataset"]])
    report = {
        "split": split, "scope": "AITEX smoke" if args.aitex_smoke else ("partial" if subset else "full"),
        "device": args.device, "torch": torch.__version__,
        "checkpoint_sha256": checkpoint_digest, "backbone": config["backbone"],
        "source_manifest_sha256": sha256(AUDIT / f"{split}_manifest.csv"),
        "image_size": config["image_size"], "tile_wide_images": config.get("tile_wide_images", False),
        "thresholds": thresholds,
        "global": metrics(rows, lambda row: row["global_prediction"]),
        "calibrated": metrics(rows, lambda row: row["calibrated_prediction"]),
        "per_dataset": {name: metrics(group, lambda row: row["calibrated_prediction"]) for name, group in groups.items()},
        "per_profile": {name: metrics(group, lambda row: row["calibrated_prediction"]) for name, group in sorted(profiles.items())},
        "performance": timing,
    }
    if pixel_metrics:
        report["localization"] = pixel_metrics.report()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
