"""Export private training inputs from a verified FabricVision checkout."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from restore_training_handoff import HANDOFF, ROOT, digest

C2_MANIFESTS = ("classifier_c2_d0", "classifier_c2_d1_garment_holes")


def archive_c2(archive):
    images = set()
    for experiment in C2_MANIFESTS:
        directory = ROOT / "manifests/experiments" / experiment
        hashes = json.loads((directory / "sha256.json").read_text(encoding="utf-8"))
        for split in ("train", "val"):
            path = directory / f"{split}_manifest.csv"
            if digest(path) != hashes[path.name]:
                raise ValueError(f"Frozen C2 split has changed: {path}")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                buffer = io.StringIO(newline="")
                writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    image = (ROOT / row["path"]).resolve()
                    if not image.is_relative_to(ROOT / "datasets") or not image.is_file():
                        raise ValueError(f"Expected a publisher image under datasets/: {image}")
                    if json.loads(row["masks"]):
                        raise ValueError(f"Unexpected external mask in the frozen C2 split: {path}")
                    images.add(image)
                    row["path"] = image.relative_to(ROOT).as_posix()
                    writer.writerow(row)
            archive.writestr(path.relative_to(ROOT).as_posix(), buffer.getvalue())
    for image in sorted(images):
        archive.write(image, image.relative_to(ROOT).as_posix())
    print(f"Packaged four train/validation manifests and {len(images)} source images.", flush=True)


def archive_caches(archive, checkout):
    training = json.loads(gzip.decompress((HANDOFF / "phase7_training.json.gz").read_bytes()))
    expected = {}
    for arm in training["arms"].values():
        for split in ("train", "dev_positive", "dev_spot", "dev_clean_hardneg"):
            for row in arm["manifest"][split]:
                path = (Path("runs/handoff_phase7/cache") / row["cache_path"]).with_suffix(".npy")
                previous = expected.setdefault(path, row["cache_sha256"])
                if previous != row["cache_sha256"]:
                    raise ValueError(f"Conflicting cache hashes for {path}")
    for index, (relative, sha256) in enumerate(sorted(expected.items()), 1):
        path = checkout / relative
        if not path.is_file() or digest(path) != sha256:
            raise ValueError(f"Materialize both Phase 7 arms before exporting caches. Invalid cache: {path}")
        archive.write(path, relative.as_posix(), compress_type=ZIP_DEFLATED, compresslevel=1)
        if index % 2000 == 0:
            print(f"Packaged {index}/{len(expected)} verified caches.", flush=True)
    print(f"Packaged {len(expected)} verified Phase 7 caches.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("c2", "phase7-caches"))
    parser.add_argument("--cache-checkout", type=Path, default=ROOT,
                        help="Checkout with both Phase 7 arms already materialized")
    args = parser.parse_args()
    name = {"c2": "fabricvision-c2-training-inputs.zip",
            "phase7-caches": "fabricvision-phase7-exact-caches.zip"}[args.kind]
    destination = ROOT / "runs/transfer" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_suffix(".zip.part")
    try:
        with ZipFile(temporary, "w") as archive:
            if args.kind == "c2":
                archive_c2(archive)
            else:
                archive_caches(archive, args.cache_checkout.resolve())
        sha256 = digest(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    sidecar = destination.with_suffix(".zip.sha256")
    sidecar.write_text(f"{sha256}  {destination.name}\n", encoding="ascii")
    print(destination, flush=True)
    print(sidecar.read_text(encoding="ascii").strip())


if __name__ == "__main__":
    main()
