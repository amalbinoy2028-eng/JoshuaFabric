"""Inventory restored source releases and cross-check frozen benchmark coverage."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from restore_datasets import AUDIT, DATASETS, DOWNLOADS, RAW_INNER_SHA256

IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images(root):
    return sum(path.is_file() and path.suffix.lower() in IMAGE for path in root.rglob("*"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_counts(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name}: counts {actual} differ from release inventory {expected}")
    return actual


def main():
    raw = DATASETS / "RAW-FABRID/RAW_FABRID"
    wfdd = DATASETS / "WFDD/WFDD"
    kaggle = DATASETS / "Kaggle/Dataset"
    fabrid = DATASETS / "FabriD-V5/FabriDFabric Defect Detection Dataset"
    annotations = next(path for path in fabrid.iterdir() if "annotation dataset" in path.name)
    original = next(path for path in fabrid.iterdir() if "Original Data" in path.name)
    bundle = next((DATASETS / "RAW-FABRID-package").rglob("RAW_FABRID.zip"))
    inner_digest = sha(bundle)
    if inner_digest != RAW_INNER_SHA256:
        raise ValueError("RAW-FABRID inner archive differs from the published SHA-256")
    report = {
        "AITEX": {
            "drive_archive_images": require_counts("AITEX", {
                name: count_images(DATASETS / "AITEX" / name) for name in ("NODefect_images", "Defect_images", "Mask_images")
            }, {"NODefect_images": 141, "Defect_images": 106, "Mask_images": 107}),
            "publisher_page_image_counts": {"normal": 140, "defective": 105},
            "source": "https://www.aitex.es/afid/",
        },
        "RAW-FABRID": {
            "files": require_counts("RAW-FABRID", {
                name: count_images(raw / name) for name in
                ("MVTec/train/good", "MVTec/test/good", "MVTec/test/defect", "MVTec/ground_truth/defect", "images", "masks")
            }, {"MVTec/train/good": 14196, "MVTec/test/good": 4969, "MVTec/test/defect": 687,
                "MVTec/ground_truth/defect": 687, "images": 709, "masks": 204}),
            "published_inner_archive_sha256": inner_digest,
            "source": "https://data.mendeley.com/datasets/db6g85xsyg/1",
        },
        "WFDD": {
            "files": require_counts("WFDD", {
                "train_normal": sum(count_images(p / "train/good") for p in wfdd.iterdir()),
                "test_normal": sum(count_images(p / "test/good") for p in wfdd.iterdir()),
                "test_defect": sum(count_images(p / "test") - count_images(p / "test/good") for p in wfdd.iterdir()),
                "masks": sum(count_images(p / "ground_truth") for p in wfdd.iterdir()),
            }, {"train_normal": 3657, "test_normal": 203, "test_defect": 241, "masks": 241}),
            "source": "https://github.com/cqylunlun/GLASS",
        },
        "Kaggle": {
            "version": 3,
            "files": require_counts("Kaggle", {"normal": count_images(kaggle / "defect free"),
                                               "all_images": count_images(kaggle)}, {"normal": 1666, "all_images": 3067}),
            "source": "https://www.kaggle.com/datasets/ziya07/multi-class-fabric-defect-detection-dataset",
        },
    }
    splits, categories, non_polygon = {}, Counter(), []
    for split in ("train", "valid", "test"):
        images = {path.stem for path in (annotations / split / "images").iterdir() if path.suffix.lower() in IMAGE}
        labels = {path.stem: path for path in (annotations / split / "labels").glob("*.txt")}
        if images != labels.keys():
            raise ValueError(f"FabriD {split} annotation file names differ from image names")
        splits[split] = len(images)
        for path in labels.values():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                category, *points = line.split()
                if category not in {"0", "1", "2", "3"} or len(points) < 4 or len(points) % 2:
                    non_polygon.append({"split": split, "file": path.name, "reason": "invalid annotation"})
                elif len(points) == 4:
                    non_polygon.append({"split": split, "file": path.name, "reason": "four-coordinate box"})
                if not all(0 <= float(value) <= 1 for value in points):
                    non_polygon.append({"split": split, "file": path.name, "reason": "coordinate outside image"})
                categories[category] += 1
    report["FabriD V5"] = {
        "official_splits": require_counts("FabriD V5 splits", splits, {"train": 2216, "valid": 475, "test": 475}),
        "publisher_totals": require_counts("FabriD V5 original images and annotations",
                                           {"original_images": count_images(original), "annotations": sum(categories.values())},
                                           {"original_images": 3166, "annotations": 5220}),
        "non_polygon_or_invalid_annotations": non_polygon,
        "source": "https://data.mendeley.com/datasets/vncdwps24r/5",
    }
    official_checks = {}
    for name in ("Defect_images", "NODefect_images", "Mask_images"):
        official = DOWNLOADS / "aitex-source" / f"{name}.7z"
        if official.is_file():
            official_checks[name] = sha(official) == sha(DOWNLOADS / f"{name}.7z")
    report["AITEX"]["official_archive_byte_matches"] = official_checks
    audit = json.loads((AUDIT / "local/restore_report.json").read_text(encoding="utf-8"))["final_dataset_manifest.csv"]
    if audit["missing"] or audit["hash_mismatches"] or sum(audit["count"].values()) != 26950:
        raise ValueError("Frozen benchmark does not have a successful complete image-hash audit")
    report["frozen_benchmark_image_hash_audit"] = audit
    report["excluded_from_current_models"] = ["ZJU-Leaper", "OwnCamera"]
    path = AUDIT / "dataset_source_verification.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
