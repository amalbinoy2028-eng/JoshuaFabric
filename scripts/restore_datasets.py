"""Extract the original dataset releases and map the archived manifest paths."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "downloads"
DATASETS = ROOT / "datasets"
AUDIT = ROOT / "audit"
PREFIXES = {
    "AITEX": ("/content/drive/MyDrive/FabricVision/datasets/AITEX/", "AITEX"),
    "KAGGLE": (
        "/root/.cache/kagglehub/datasets/ziya07/multi-class-fabric-defect-detection-dataset/versions/3/",
        "Kaggle",
    ),
    "WFDD": ("/content/datasets/WFDD/", "WFDD"),
    "RAW_FABRID": ("/content/datasets/RAW_FABRID/extracted/", "RAW-FABRID"),
}
EXPECTED = {"AITEX": 247, "KAGGLE": 2909, "WFDD": 3942, "RAW_FABRID": 19852}
RAW_INNER_SHA256 = "f6b4f82cce2f0220bbab3968a74b5337ebf2bbfd5e33d0548d34e1ebf80f85b9"
ARCHIVES = {
    "AITEX": [(f"{name}.7z", "AITEX", name) for name in ("Defect_images", "NODefect_images", "Mask_images")],
    "KAGGLE": [("Kaggle-v3.zip", "", "Kaggle")],
    "WFDD": [("WFDD.archive", "", "WFDD")],
    "RAW_FABRID": [("RAW-FABRID.zip", "", "RAW-FABRID-package")],
}


def extract(archive: Path, parent: Path, name: str) -> None:
    if not archive.is_file():
        print(f"Waiting for {archive.name}", flush=True)
        return
    target = parent / name
    if target.exists():
        return
    staging = DATASETS / ".extracting" / archive.name
    staging.mkdir(parents=True, exist_ok=False)
    subprocess.run(["tar.exe", "-xf", str(archive), "-C", str(staging)], check=True)
    parent.mkdir(parents=True, exist_ok=True)
    if parent.name == "AITEX":
        (staging / name).rename(target)
        staging.rmdir()
    else:
        staging.rename(target)
    print(f"Extracted {archive.name} to {target}", flush=True)


def local_path(original: str) -> Path:
    for prefix, dirname in PREFIXES.values():
        if original.startswith(prefix):
            relative = PurePosixPath(original.removeprefix(prefix))
            if relative.is_absolute() or ".." in relative.parts or any(":" in part for part in relative.parts):
                break
            return DATASETS / dirname / Path(*relative.parts)
    raise ValueError(f"Unrecognized source path: {original}")


def verify_splits(rows):
    counts = Counter((row["final_split"], row["label"]) for row in rows)
    expected = {
        ("train", "0"): 13985, ("train", "1"): 879,
        ("val", "0"): 1594, ("val", "1"): 438,
        ("test", "0"): 2410, ("test", "1"): 797,
        ("reserve", "0"): 6539, ("reserve", "1"): 293,
        ("quarantine", "0"): 4, ("quarantine", "1"): 11,
    }
    if counts != expected:
        raise ValueError(f"Unexpected frozen split counts: {counts}")
    for field in ("hash", "group_id", "roll_id"):
        assignments = defaultdict(set)
        for row in rows:
            split = row["final_split"]
            if split in ("train", "val", "test") and row[field]:
                assignments[row[field]].add(split)
        if any(len(splits) > 1 for splits in assignments.values()):
            raise ValueError(f"Frozen splits share a {field}")


def image_hash_matches(check):
    original, path, expected_hash, expected_size = check
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            ImageOps.exif_transpose(image, in_place=True)
            rgb = image.convert("RGB")
            digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
            digest.update(rgb.tobytes())
            if digest.hexdigest() == expected_hash and rgb.size == expected_size:
                return None
    except OSError:
        pass
    return original


def map_manifests(verify_hash: bool) -> None:
    report = {}
    output = AUDIT / "local"
    output.mkdir(exist_ok=True)
    for source in sorted(AUDIT.glob("*.csv")):
        with source.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            path_columns = [key for key in (reader.fieldnames or []) if key in {"path", "path_a", "path_b"}]
            if not path_columns:
                continue
            rows = list(reader)
        counts = Counter()
        missing = Counter()
        checks = []
        metadata = source.name == "final_dataset_manifest.csv"
        for row in rows:
            for column in path_columns:
                original = row[column]
                if not original:
                    continue
                path = local_path(original)
                row[column] = str(path)
                dataset = row[column.replace("path", "dataset", 1)]
                counts[dataset] += 1
                if not path.is_file():
                    missing[dataset] += 1
                elif metadata and verify_hash:
                    checks.append((original, path, row["hash"], (int(row["width"]), int(row["height"]))))
        if metadata and dict(counts) != EXPECTED:
            raise ValueError(f"Unexpected benchmark counts: {counts}")
        if metadata:
            verify_splits(rows)
        mismatches = []
        if checks:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for index, mismatch in enumerate(pool.map(image_hash_matches, checks), 1):
                    if mismatch:
                        mismatches.append(mismatch)
                    if index % 5000 == 0 or index == len(checks):
                        print(f"Checked pixel hashes {index:,}/{len(checks):,}", flush=True)
        temporary = output / (source.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output / source.name)
        report[source.name] = dict(count=counts, missing=missing, hash_mismatches=mismatches)
        print(source.name, dict(counts), "missing", dict(missing), "hash mismatches", len(mismatches), flush=True)
    (output / "restore_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report or any(r["missing"] or r["hash_mismatches"] for r in report.values()):
        raise SystemExit("Restore incomplete. See audit/local/restore_report.json.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", choices=[*ARCHIVES, "all"])
    parser.add_argument("--verify-hash", action="store_true")
    args = parser.parse_args()
    if args.extract:
        for dataset, archives in ARCHIVES.items():
            if args.extract not in (dataset, "all"):
                continue
            for filename, parent, name in archives:
                extract(DOWNLOADS / filename, DATASETS / parent, name)
            if dataset == "RAW_FABRID":
                outer = DATASETS / "RAW-FABRID-package"
                if not (DATASETS / "RAW-FABRID").is_dir():
                    for inner in outer.rglob("RAW_FABRID.zip"):
                        with inner.open("rb") as file:
                            if hashlib.file_digest(file, "sha256").hexdigest() != RAW_INNER_SHA256:
                                raise ValueError("RAW_FABRID.zip differs from the Mendeley release checksum")
                        extract(inner, DATASETS, "RAW-FABRID")
    map_manifests(args.verify_hash)


if __name__ == "__main__":
    main()
