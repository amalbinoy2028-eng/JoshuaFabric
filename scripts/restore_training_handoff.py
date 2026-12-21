"""Verify and restore repo-relative training inputs on another machine."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "artifacts/handoff"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_array(row, path):
    if row["cache_path"].startswith("datasets/derived/phase4/"):
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or list(bgr.shape[1::-1]) != row["size"]:
            raise ValueError(f"Unexpected original image geometry: {path}")
        if "crop" in row:
            x, y, side = row["crop"]
            bgr = bgr[y:y+side, x:x+side]
        return cv2.cvtColor(cv2.resize(bgr,(384,384)),cv2.COLOR_BGR2RGB)
    with Image.open(path) as opened:
        im = ImageOps.exif_transpose(opened).convert("RGB")
        if "crop_xyxy_px" in row:
            im = im.crop(row["crop_xyxy_px"])
        if list(im.size) != row["size"]:
            raise ValueError(f"Unexpected crop or image geometry: {path}")
        return np.asarray(im.resize((384,384),Image.Resampling.BILINEAR),dtype=np.uint8)


def local_image(row):
    path = (ROOT / row["path"]).resolve()
    if not path.is_relative_to(ROOT / "datasets"):
        raise ValueError(f"Unexpected source path: {row['path']}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("control","small_spot"),default="control")
    parser.add_argument("--materialize",action="store_true",
                        help="Verify source images, recreate exact caches, and install the resumable state")
    args=parser.parse_args()
    bundle=json.loads(gzip.decompress((HANDOFF/"phase7_training.json.gz").read_bytes()))
    for target, artifact in bundle["weights"].items():
        source=HANDOFF/artifact["file"]
        if digest(source)!=artifact["sha256"]:
            raise ValueError(f"Artifact SHA-256 mismatch. Run git lfs pull: {source}")
        if target.endswith("resume-source.pt"):
            continue
        dest=ROOT/target
        if dest.exists() and digest(dest)!=artifact["sha256"]:
            raise FileExistsError(f"A different checkpoint exists: {dest}")
        if args.materialize and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
    print("All published checkpoint hashes verified.",flush=True)
    if not args.materialize:
        return
    run=ROOT/"runs/handoff_phase7"
    run.mkdir(parents=True,exist_ok=True)
    target=run/f"{args.arm}_manifest.json"
    resume=run/args.arm/"last.pt"
    if target.exists() or resume.exists():
        raise FileExistsError(f"An existing continuation is present in {run}")
    manifest=bundle["arms"][args.arm]["manifest"]
    rows=[row for key in ("train","dev_positive","dev_spot","dev_clean_hardneg") for row in manifest[key]]
    missing=[r["path"] for r in rows if not local_image(r).is_file()]
    if missing:
        print(f"{len(set(missing))} unique required images are missing. First examples:",flush=True)
        for path in sorted(set(missing))[:10]:
            print(path,flush=True)
        raise FileNotFoundError("Restore the publisher datasets in the recorded relative layout")
    cv2.setNumThreads(1)
    checked=set()
    for i,row in enumerate(rows,1):
        path=local_image(row)
        if path not in checked:
            if digest(path)!=row["sha"]:
                raise ValueError(f"Dataset image differs from the frozen split: {row['path']}")
            checked.add(path)
        relative=row["cache_path"]
        cache=(run/"cache"/relative).with_suffix(".npy")
        if not cache.resolve().is_relative_to(run):
            raise ValueError("Cache path escapes the run directory")
        cache.parent.mkdir(parents=True,exist_ok=True)
        expected=row.pop("cache_sha256")
        if not cache.exists():
            np.save(cache,cache_array(row,path),allow_pickle=False)
        if digest(cache)!=expected:
            raise ValueError(f"Cache does not reproduce under this dependency set: {relative}")
        row["path"],row["cache_path"]=str(path),str(cache)
        if i%1000==0:
            print(f"Verified {i}/{len(rows)} rows",flush=True)
    arm=bundle["arms"][args.arm]
    original=bundle["weights"][f"{args.arm}/resume-source.pt"]
    state=torch.load(HANDOFF/original["file"],map_location="cpu",weights_only=True)
    if state["manifest_sha256"]!=arm["original_manifest_sha256"] or state["base_sha256"]!=manifest["base_checkpoint_sha256"]:
        raise ValueError("The saved optimizer state belongs to a different experiment")
    target.write_text(json.dumps(manifest,separators=(",",":")),encoding="utf-8")
    state["manifest_sha256"]=digest(target)
    resume.parent.mkdir(parents=True,exist_ok=True)
    torch.save(state,resume)
    print(f"Restored {args.arm} at epoch {state['epoch']}.")
    print(f"python scripts/train_phase5_pair_nano.py {args.arm} --root runs/handoff_phase7 "
          f"--initial-checkpoint runs/phase6_rolls/stain_pattern/epoch1.pt --epochs {state['epoch']+1}")


if __name__=="__main__":
    main()
