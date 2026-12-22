"""Verify the portable checkpoint bundle or restore it into local work directories."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "artifacts/handoff"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_weights():
    weights = json.loads((HANDOFF / "CHECKSUMS.json").read_text(encoding="utf-8"))
    for artifact in weights.values():
        source = HANDOFF / artifact["file"]
        if not source.is_file() or source.stat().st_size != artifact["bytes"] or digest(source) != artifact["sha256"]:
            raise ValueError(f"Missing or mismatched artifact: {source}. Run git lfs pull or restore the private weight archive.")
    print(f"Verified {len(weights)} handoff checkpoints.", flush=True)
    return weights


def install_weights(weights, *, include_classifier_state):
    pending = []
    for target, artifact in weights.items():
        if target.endswith("resume-source.pt"):
            continue
        if target.startswith("models/") and target.endswith("/last.pt") and not include_classifier_state:
            continue
        destination = ROOT / target
        if destination.exists():
            if destination.stat().st_size != artifact["bytes"] or digest(destination) != artifact["sha256"]:
                raise FileExistsError(f"A different checkpoint exists: {destination}")
        else:
            pending.append((HANDOFF / artifact["file"], destination))

    for source, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".pt.part")
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def cache_array(row, path):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    if row["cache_path"].startswith("datasets/derived/phase4/"):
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or list(bgr.shape[1::-1]) != row["size"]:
            raise ValueError(f"Unexpected original image geometry: {path}")
        if "crop" in row:
            x, y, side = row["crop"]
            bgr = bgr[y:y + side, x:x + side]
        return cv2.cvtColor(cv2.resize(bgr, (384, 384)), cv2.COLOR_BGR2RGB)
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        if "crop_xyxy_px" in row:
            image = image.crop(row["crop_xyxy_px"])
        if list(image.size) != row["size"]:
            raise ValueError(f"Unexpected crop or image geometry: {path}")
        return np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8)


def local_image(row):
    path = (ROOT / row["path"]).resolve()
    if not path.is_relative_to(ROOT / "datasets"):
        raise ValueError(f"Unexpected source path: {row['path']}")
    return path


def materialize(arm_name, weights):
    import cv2
    import numpy as np
    import torch

    run = ROOT / "runs/handoff_phase7"
    target = run / f"{arm_name}_manifest.json"
    resume = run / arm_name / "last.pt"
    if resume.exists():
        raise FileExistsError(f"An existing continuation is present: {resume}")

    bundle = json.loads(gzip.decompress((HANDOFF / "phase7_training.json.gz").read_bytes()))
    for name, artifact in bundle["weights"].items():
        if any(weights[name][key] != artifact[key] for key in ("file", "sha256")):
            raise ValueError(f"The frozen bundle and checksum manifest disagree for {name}")
    arm = bundle["arms"][arm_name]
    manifest = arm["manifest"]
    rows = [row for key in ("train", "dev_positive", "dev_spot", "dev_clean_hardneg") for row in manifest[key]]
    missing = {row["path"] for row in rows if not local_image(row).is_file()}
    if missing:
        print(f"{len(missing)} unique required images are missing. First examples:", flush=True)
        for path in sorted(missing)[:10]:
            print(path, flush=True)
        raise FileNotFoundError("Restore the publisher datasets in the recorded relative layout")

    cv2.setNumThreads(1)
    checked = set()
    for index, row in enumerate(rows, 1):
        path = local_image(row)
        if path not in checked:
            if digest(path) != row["sha"]:
                raise ValueError(f"Dataset image differs from the frozen split: {row['path']}")
            checked.add(path)
        relative = row["cache_path"]
        cache = (run / "cache" / relative).with_suffix(".npy")
        if not cache.resolve().is_relative_to(run):
            raise ValueError("Cache path escapes the run directory")
        expected = row.pop("cache_sha256")
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".part")
            try:
                with temporary.open("wb") as stream:
                    np.save(stream, cache_array(row, path), allow_pickle=False)
                if digest(temporary) != expected:
                    raise ValueError(f"Cache does not reproduce under this dependency set: {relative}")
                temporary.replace(cache)
            finally:
                temporary.unlink(missing_ok=True)
        elif digest(cache) != expected:
            raise ValueError(f"Existing cache differs from the frozen split: {cache}")
        row["path"], row["cache_path"] = str(path), str(cache)
        if index % 1000 == 0:
            print(f"Verified {index}/{len(rows)} rows", flush=True)

    artifact = weights[f"{arm_name}/resume-source.pt"]
    state = torch.load(HANDOFF / artifact["file"], map_location="cpu", weights_only=True)
    if state["manifest_sha256"] != arm["original_manifest_sha256"] or state["base_sha256"] != manifest["base_checkpoint_sha256"]:
        raise ValueError("The saved optimizer state belongs to a different experiment")

    data = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    if target.exists() and target.read_bytes() != data:
        raise FileExistsError(f"A different manifest exists: {target}")
    state["manifest_sha256"] = hashlib.sha256(data).hexdigest()
    resume.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = target.with_suffix(".json.part")
    temporary_resume = resume.with_suffix(".pt.part")
    try:
        torch.save(state, temporary_resume)
        if not target.exists():
            temporary_manifest.write_bytes(data)
            temporary_manifest.replace(target)
        temporary_resume.replace(resume)
    finally:
        temporary_manifest.unlink(missing_ok=True)
        temporary_resume.unlink(missing_ok=True)
    print(f"Restored {arm_name} at epoch {state['epoch']}.")
    print(f"python scripts/train_phase5_pair_nano.py {arm_name} --root runs/handoff_phase7 "
          f"--initial-checkpoint runs/phase6_rolls/stain_pattern/epoch1.pt --epochs {state['epoch'] + 1}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--install-weights", action="store_true",
                       help="Install inference and C2 continuation checkpoints without rebuilding image caches")
    modes.add_argument("--materialize", action="store_true",
                       help="Install inference weights and rebuild one Phase 7 training continuation")
    parser.add_argument("--arm", choices=("control", "small_spot"), default="control")
    args = parser.parse_args()

    weights = verify_weights()
    if args.install_weights or args.materialize:
        install_weights(weights, include_classifier_state=args.install_weights)
    if args.materialize:
        materialize(args.arm, weights)


if __name__ == "__main__":
    main()
