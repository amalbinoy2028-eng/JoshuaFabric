> [Current verification targets](INSPECTION_GOAL.md) and [repository validation](runs/jf_live_inspection_20261218/PUBLIC_CHECK.md) supersede earlier targets and status below.

# Fabric Defect Detection — Dataset Setup

**Status:** downloaded and extracted on 9 December 2026; model split indexes prepared and checked on 10 December 2026.

## What was done

1. Checked each dataset at its source website.
2. Downloaded the original archives into separate dataset folders.
3. Kept each original archive unchanged under `archives/`.
4. Extracted the files and checked archive integrity, file counts, labels, and folder paths.
5. Kept source images, masks, labels, and splits separate. Added CSV indexes for model splits; no images were resized, renamed, or relabelled.

The extracted folders were cleaned up to remove redundant same-name wrapper folders. FabriD’s extracted `data.yaml` paths were corrected to match its extracted folders. The original FabriD ZIP remains unchanged.

## 1. AITEX Fabric Image Database

Source: [AITEX AFID](https://www.aitex.es/afid/)

- **Use:** PatchCore anomaly detection; normal profiles should stay separate by fabric type.
- **Original archives:** `datasets/AITEX/archives/`
- **Extracted folders:** `Defect_images/`, `NODefect_images/`, and `Mask_images/`
- **Verified contents:** 106 defective images, 141 normal images, and 107 masks. All PNGs open correctly.
- The three source archives are 77,676,758 bytes, 98,321,827 bytes, and 88,311 bytes, respectively.
- Normal images are kept in seven fabric-ID subfolders. Defect and mask filenames retain the original fabric and defect codes.
- **PatchCore split index:** `datasets/AITEX/patchcore_splits.csv`. It has 99 clean training images, 21 clean validation images, and 127 test images (106 defects + 21 held-out clean images). Each of the seven represented fabric codes gets its own about-70/15/15 clean split, using a deterministic seed of `42 + fabric code`. Defective images go only to test.
- Train one PatchCore profile per fabric code (`00`–`06`). Fabric code `08` has one defect image but no normal training examples; the index flags it as an unseen-fabric check, outside per-profile scores.
- The CSV stores paths relative to `datasets/AITEX/`; multiple mask paths stay separate, joined with `|`.

**Source notes:** The AITEX page reports 245 images (140 normal, 105 defective). The downloaded official archives contain 247 images (141 normal, 106 defective); all downloaded files are kept. `0100_025_08.png` has no source mask. `0044_019_04` and `0097_030_03` each have two masks. `0094_027_05.png` and its mask are 3796×256; the other images and masks are 4096×256. These source differences were preserved, not “fixed” by changing or deleting data.

## 2. FabriD V5

Source: [FabriD V5 on Mendeley Data](https://data.mendeley.com/datasets/vncdwps24r/5)

- **Use:** Four labelled defect types plus defect-free fabric. The download includes a YOLO train/validation/test export and original category folders.
- **Original archive:** `datasets/FabriD-V5/archives/FabriD-V5.zip`
- **Extracted folders:** `datasets/FabriD-V5/extracted/YOLO_Segmentation/` and `Original_Data/`
- **Licence:** CC BY 4.0; credit the dataset authors and source.
- **Verified splits:** train 2,216 images, validation 475, test 475. Each image has a label file; the splits have no shared images or exact duplicate images.
- The extracted `YOLO_Segmentation/data.yaml` now points to the existing `train/images`, `valid/images`, and `test/images` folders.
- **MobileNetV3 split index:** `datasets/FabriD-V5/mobilenet_splits.csv`. It follows those official train/valid/test splits and points to the YOLO images and labels without copying them.
- Use four sigmoid outputs: `needle_mark`, `hole`, `missing_yarn`, and `stain`. The CSV marks an image as defect-free when all four labels are zero. There are 802 such images and 82 images with multiple defect labels; use a multi-label loss such as binary cross-entropy, not a single-class softmax label.
- ZIP size is 884,587,288 bytes. Its SHA-256 matches Mendeley’s published value: `fdf35ee77c7a1c47c4af267ff0beb4a363e6ba4552ab7de155ea00ce69ee0107`. All entries extracted.

**Source notes:** The YOLO export has 5,220 annotations across four classes. Two annotation rows contain bounding boxes rather than polygons; they were kept as published. The original category folders contain seven exact duplicate-image groups, including cross-category duplicates, so the MobileNetV3 index uses only the official YOLO split and keeps its labels multi-hot. `Original_Data` remains unchanged for reference. The dataset has no `Unknown` class; handle unknown defects later with a reject threshold or labeled camera data.

## 3. ZJU-Leaper

Source: [Official ZJU-Leaper page](https://nico-zck.github.io/zju-leaper/)

- **Use:** PatchCore across fabric patterns and generalization checks.
- **Original archive:** `datasets/ZJU-Leaper/archives/ZJU-Leaper.7z`
- Its downloaded archive size is 6,264,546,176 bytes.
- **Extracted folders:** `datasets/ZJU-Leaper/extracted/Images/`, `Annotations/`, and `ImageSets/`
- **Verified contents:** 94,833 images, 94,833 XML annotations, 23,706 masks, and 25 split/group JSON files. The 7z archive extracted with no errors; every image and mask opens correctly, every XML parses, and all image IDs match the annotations and official split lists.
- **PatchCore split:** use only `normal.train` to fit the profile; test with `normal.test` and `defect.test`. Use `ImageSets/Patterns/` for pattern-specific profiles. For a clean first generalization run, train on `normal.train` from Groups 1–4, validate on their `normal.test`, and test on Group 5 `normal.test` plus `defect.test`. Rotate the held-out group for a five-fold check. Keep the official JSON lists unchanged.
- The official total split contains 47,423 normal train, 23,704 normal test, 15,761 defect train, and 7,945 defect test samples. PatchCore does not train on the defect samples.

**Use terms:** The included `license.txt` says CC BY-NC-SA 4.0 and limits use to academic or research purposes, not commercial use. Cite the dataset and its paper.

## Model plan

- **PatchCore — AITEX:** primary training and defect test. Train only on clean images and keep one profile per fabric code. Use masks for pixel-level evaluation only when a source mask exists.
- **PatchCore — ZJU-Leaper:** separate fabric-pattern and held-out-group generalization checks. Keep it separate from AITEX so the results show how each source performs.
- **MobileNetV3 — FabriD V5:** defect-category classification from the four class columns in `mobilenet_splits.csv`; defect-free means no defect label is present.
- **Unknown defect:** no provided training dataset has an `Unknown` label. Add labeled phone-camera examples later or reject uncertain predictions.
- **TSFabrics:** optional OpenCV/video tracking evaluation, not a PatchCore or MobileNetV3 training set.
- **Own phone-camera data:** later real-world validation and adaptation for both models.

## Google Drive status (11 December 2026)

Drive folder: FabricVision/. Each dataset stays in its own folder.

| Dataset | Verified Drive contents | Model use |
|---|---|---|
| AITEX | Three original archives, 106 defect images, 141 normal images in 7 fabric folders, 107 masks, and patchcore_splits.csv. Names and sizes match the local files. | PatchCore; fit a separate normal profile for each fabric code. |
| FabriD V5 | All 14 numbered ZIP pieces in datasets/FabriD-V5/archives/transfer_parts_64MiB/. Total: 884,587,288 bytes. mobilenet_splits.csv is present. | MobileNetV3 defect-category classification. |
| ZJU-Leaper | All 94 numbered 7z pieces in datasets/ZJU-Leaper/archives/transfer_parts_64MiB/. Total: 6,264,546,176 bytes. Official metadata and split files are present. | PatchCore fabric-pattern and held-out-group checks. |

Each FabriD and ZJU Drive piece was checked against its local size and SHA-256. All sequence numbers are present once. The original archive checksums are also listed below for the Colab check.

Google Drive limits individual uploads to 100 MiB, so the FabriD and ZJU original archives are stored as ordered 64 MiB pieces. Do not rename, reorder, or mix them. The folders named extracted_incomplete_2026-12-11 contain earlier partial uploads; do not train from them. The Colab cell extracts complete, verified copies under /content/fabricvision_work/datasets/ for fast training. The clean extracted/ folders in Drive are empty placeholders.

## Google Colab setup

This cell reads the parts from Drive, rebuilds and verifies each original archive in temporary Colab storage, and extracts each source into its own working folder. It leaves the Drive parts untouched. Use a fresh Colab runtime if you need to run the setup again.

```python
!pip -q install py7zr

from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import hashlib
import os
import shutil
import zipfile
import py7zr

DRIVE_DATASETS = Path('/content/drive/MyDrive/FabricVision/datasets')
WORK = Path('/content/fabricvision_work/datasets')

def verify_file(path, expected_size, expected_sha256):
    if path.stat().st_size != expected_size:
        raise ValueError(f'Wrong size: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f'SHA-256 mismatch: {path}')

def reassemble(dataset, archive_name, part_count, size, sha256):
    parts_dir = DRIVE_DATASETS / dataset / 'archives' / 'transfer_parts_64MiB'
    names = [f'{archive_name}.part{i:03d}' for i in range(1, part_count + 1)]
    missing = [name for name in names if not (parts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing archive pieces: {missing[:5]}')

    archive = WORK / dataset / 'archives' / archive_name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        verify_file(archive, size, sha256)
        return archive

    temp = archive.with_name(archive.name + '.building')
    if temp.exists():
        temp.unlink()  # discard only an interrupted temporary build
    with temp.open('wb') as output:
        for name in names:
            with (parts_dir / name).open('rb') as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    verify_file(temp, size, sha256)
    temp.replace(archive)
    return archive

def extract_to_clean_folder(archive, stage, output, required_folders):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a fresh runtime; output already exists: {output}')
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    if archive.suffix == '.zip':
        with zipfile.ZipFile(archive) as z:
            bad_entry = z.testzip()
            if bad_entry:
                raise ValueError(f'ZIP CRC check failed: {bad_entry}')
            z.extractall(stage)
    else:
        with py7zr.SevenZipFile(archive, mode='r') as z:
            z.extractall(path=stage)

    source_root = None
    for current, folders, _ in os.walk(stage):
        if all(name in folders for name in required_folders):
            source_root = Path(current)
            break
    if source_root is None:
        raise FileNotFoundError(f'Expected folders not found: {required_folders}')

    output.mkdir(parents=True, exist_ok=True)
    for item in source_root.iterdir():
        shutil.move(str(item), str(output / item.name))

fabri_zip = reassemble(
    'FabriD-V5', 'FabriD-V5.zip', 14, 884587288,
    'fdf35ee77c7a1c47c4af267ff0beb4a363e6ba4552ab7de155ea00ce69ee0107'
)
zju_7z = reassemble(
    'ZJU-Leaper', 'ZJU-Leaper.7z', 94, 6264546176,
    'a7d8dc7d08ebc6fc4b2f2238eca831480a6ae73cbcc6b4795fcaf7dc8ccb84a4'
)

fabri_root = WORK / 'FabriD-V5'
extract_to_clean_folder(
    fabri_zip, fabri_root / 'archive_stage', fabri_root / 'extracted',
    ['YOLO_Segmentation', 'Original_Data']
)
shutil.copy2(
    DRIVE_DATASETS / 'FabriD-V5' / 'mobilenet_splits.csv',
    fabri_root / 'mobilenet_splits.csv'
)

zju_root = WORK / 'ZJU-Leaper'
extract_to_clean_folder(
    zju_7z, zju_root / 'archive_stage', zju_root / 'extracted',
    ['Images', 'Annotations', 'ImageSets']
)

# Count checks: stop if an image or paired YOLO label is missing.
for split, expected in {'train': 2216, 'valid': 475, 'test': 475}.items():
    folder = fabri_root / 'extracted' / 'YOLO_Segmentation' / split
    images = [p for p in (folder / 'images').iterdir() if p.is_file()]
    labels = [p for p in (folder / 'labels').iterdir() if p.is_file()]
    assert len(images) == expected and len(labels) == expected, split

assert len([p for p in (zju_root / 'extracted' / 'Images').rglob('*') if p.is_file()]) == 94833
xml_count = sum(1 for p in (zju_root / 'extracted' / 'Annotations').rglob('*') if p.is_file() and p.suffix.lower() == '.xml')
assert xml_count == 94833
print('Archive checks passed. Dataset images and split files are ready.')

# OPTIONAL: save full extracted copies in Drive after successful checks.
# This may take a long time for ZJU-Leaper because it has many small files.
# shutil.copytree(fabri_root / 'extracted', DRIVE_DATASETS / 'FabriD-V5' / 'extracted', dirs_exist_ok=True)
# shutil.copytree(zju_root / 'extracted', DRIVE_DATASETS / 'ZJU-Leaper' / 'extracted', dirs_exist_ok=True)
```

## Which dataset goes to which model

- **PatchCore + AITEX:** use DRIVE_DATASETS / AITEX. Read patchcore_splits.csv. Train on train, set thresholds on validation, and report on test. Keep one profile per fabric code.
- **PatchCore + ZJU-Leaper:** use WORK / ZJU-Leaper / extracted. Read its official ImageSets JSON splits. Keep patterns separate and test held-out groups.
- **MobileNetV3 + FabriD V5:** use WORK / FabriD-V5. Read mobilenet_splits.csv; its image and label paths are relative to the FabriD-V5 folder. Train on train, tune on valid, and report on test. Use four sigmoid outputs with binary cross-entropy; all-zero defect labels mean defect-free fabric.
- Keep sources and official splits separate. Do not train on the test split or tune thresholds on the final test set.
- FabriD has no Unknown class. Add phone-camera examples later or reject uncertain predictions.
- TSFabrics is optional for video and tracking checks. Phone-camera data is for later real-world evaluation.

## Download and integrity checks completed

- **AITEX:** official archive sizes are 77,676,758; 98,321,827; and 88,311 bytes. All archives extracted locally; PNG files open correctly. The AITEX page says 245 images, while its downloaded archives contain 247 (141 normal and 106 defective); all downloaded files were retained.
- **FabriD V5:** original local ZIP is 884,587,288 bytes and matches Mendeley’s SHA-256. All 14 Drive pieces are present once and sum to the exact ZIP size. ZIP entries pass CRC checks locally.
- **ZJU-Leaper:** original local 7z is 6,264,546,176 bytes. All 94 Drive pieces are present once and sum to the exact 7z size. Local extraction contains 94,833 images, 94,833 XML annotations, 23,706 masks, and 25 split/group JSON files.
- No images were resized, renamed, relabelled, or mixed between sources.
