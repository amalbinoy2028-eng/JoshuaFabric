"""Fit a bounded, profile-balanced PatchCore bank from the frozen normal split."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import time

import torch

from patchcore import image_tiles, load_model, sha256, transform_for
from restore_datasets import local_path
from restore_datasets import AUDIT


def round_robin(groups, limit):
    queues = list(groups.values())
    for index in range(max(map(len, queues))):
        for queue in queues:
            if index < len(queue):
                yield queue[index]
                limit -= 1
                if limit == 0:
                    return


def selected_profiles(rng, limit):
    with (AUDIT / "local/patchcore_train_normal.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with (AUDIT / "patchcore_train_normal.csv").open(encoding="utf-8-sig", newline="") as file:
        for source, local in zip(csv.DictReader(file), rows, strict=True):
            source["path"] = str(local_path(source["path"]))
            if source != local:
                raise ValueError("The mapped normal training candidates differ from the frozen manifest")
    if len(rows) != 13985 or any(row["final_split"] != "train" or row["label"] != "0" for row in rows):
        raise ValueError("Training manifest must be the frozen 13,985 normal training images")
    if len({row["hash"] for row in rows}) != len(rows):
        raise ValueError("Duplicate hash in normal training manifest")
    profiles = defaultdict(lambda: defaultdict(list))
    for row in rows:
        profile = row["roll_id"] or row["fabric"]
        profiles[(row["dataset"], profile)][row["parent_raw"] or row["group_id"]].append(row)
    for profile, sources in sorted(profiles.items()):
        queues = list(sources.values())
        rng.shuffle(queues)
        for queue in queues:
            rng.shuffle(queue)
        selected = list(round_robin(dict(enumerate(queues)), limit))
        for row in selected:
            if not Path(row["path"]).is_file():
                raise FileNotFoundError(row["path"])
        yield profile, selected


def select_coreset(candidates, count):
    """Greedily select centers in the original embedding space."""
    if len(candidates) <= count:
        return candidates
    norms = candidates.square().sum(dim=1)
    best = torch.full_like(norms, torch.inf)
    selected = []
    index = norms.argmax()
    for _ in range(count):
        selected.append(index)
        distance = norms + norms[index] - 2 * (candidates @ candidates[index])
        best = torch.minimum(best, distance.clamp_min(0))
        best[index] = -1
        index = best.argmax()
    return candidates[torch.stack(selected)]


@torch.inference_mode()
def fit(args):
    model, config = load_model(args.backbone_checkpoint, args.device)
    for field in ("state_dict", "memory_bank", "patches_per_image", "coreset_ratio"):
        config.pop(field, None)
    config.update(image_size=[args.size, args.size], tile_wide_images=args.tile,
                  training_seed=args.seed, backbone_checkpoint_sha256=sha256(args.backbone_checkpoint))
    transform = transform_for(config)
    rng = random.Random(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    bank_parts = []
    summary = {}
    start = time.perf_counter()
    work = args.output.with_name(f"{args.output.name}.work")
    work.mkdir(parents=True, exist_ok=True)
    parameters = {**vars(args), "backbone_checkpoint": str(args.backbone_checkpoint), "output": str(args.output)}
    fingerprint = {
        "parameters": parameters, "backbone_sha256": config["backbone_checkpoint_sha256"],
        "training_manifest_sha256": sha256(AUDIT / "patchcore_train_normal.csv"),
    }
    fingerprint_file = work / "fit_configuration.json"
    if fingerprint_file.exists() and json.loads(fingerprint_file.read_text(encoding="utf-8")) != fingerprint:
        raise ValueError(f"Saved fitting progress uses different inputs: {work}")
    fingerprint_file.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    for (dataset, fabric), rows in selected_profiles(rng, args.images_per_profile):
        profile = f"{dataset}/{fabric}"
        image_hashes = [row["hash"] for row in rows]
        saved_profile = work / f"profile-{len(bank_parts):02d}.pt"
        if saved_profile.is_file():
            saved = torch.load(saved_profile, map_location="cpu", weights_only=True)
            if saved["profile"] != profile or saved["summary"]["image_hashes"] != image_hashes:
                raise ValueError(f"Saved coreset does not match the selected training rows for {profile}")
            generator.set_state(saved["generator_state"])
            summary[profile] = saved["summary"]
            bank_parts.append(saved["centers"])
            print(f"Resumed {profile}: {len(rows)} images, {len(saved['centers'])} memory vectors", flush=True)
            continue
        tile_batch = []
        features = []

        def embed_batch():
            tensor = torch.stack(tile_batch).to(args.device)
            maps = model.feature_extractor(tensor)
            maps = {name: model.feature_pooler(value) for name, value in maps.items()}
            patches = model.reshape_embedding(model.generate_embedding(maps))
            patches = patches.reshape(len(tensor), -1, patches.shape[-1])
            indices = torch.randperm(patches.shape[1], generator=generator)[:args.patches_per_tile]
            features.append(patches[:, indices.to(args.device)].flatten(0, 1).cpu())
            tile_batch.clear()

        for row in rows:
            for tile, _ in image_tiles(row["path"], transform, args.tile):
                tile_batch.append(tile)
                if len(tile_batch) == args.batch:
                    embed_batch()
        if tile_batch:
            embed_batch()
        candidates = torch.cat(features)
        if len(candidates) > args.candidates_per_profile:
            indices = torch.randperm(len(candidates), generator=generator)[:args.candidates_per_profile]
            candidates = candidates[indices]
        centers = select_coreset(candidates.to(args.device), args.vectors_per_profile).cpu()
        summary[profile] = {
            "images": len(rows), "sampled_candidates": len(candidates), "vectors": len(centers),
            "bank_start": sum(map(len, bank_parts)), "image_hashes": image_hashes,
        }
        bank_parts.append(centers)
        staging = saved_profile.with_suffix(".part")
        torch.save({"profile": profile, "summary": summary[profile], "centers": centers,
                    "generator_state": generator.get_state()}, staging)
        staging.replace(saved_profile)
        print(f"Fit {profile}: {len(rows)} images, {len(centers)} memory vectors", flush=True)
    bank = torch.cat(bank_parts)
    if not torch.isfinite(bank).all():
        raise ValueError("Training produced a nonfinite memory bank")
    model = model.cpu()
    model.memory_bank = bank
    config.update(state_dict=model.state_dict(), memory_bank=bank)
    publication = work / "publication"
    publication.mkdir(exist_ok=True)
    torch.save(config, publication / "checkpoint.pt")
    report = {
        "images": sum(profile["images"] for profile in summary.values()), "profiles": summary,
        "memory_bank_shape": list(bank.shape), "seconds": time.perf_counter() - start,
        "parameters": parameters,
    }
    (publication / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    publication.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--tile", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--images-per-profile", type=int, default=1200)
    parser.add_argument("--patches-per-tile", type=int, default=8)
    parser.add_argument("--candidates-per-profile", type=int, default=8192)
    parser.add_argument("--vectors-per-profile", type=int, default=400)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new training experiment directory")
    if min(args.batch, args.images_per_profile, args.patches_per_tile, args.candidates_per_profile,
           args.vectors_per_profile) < 1:
        parser.error("Training limits must be positive")
    if args.device == "cpu":
        torch.set_num_threads(4)
    fit(args)


if __name__ == "__main__":
    main()
