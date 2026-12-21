"""Audit Phase 4 mined crops and create a review gallery before reuse."""

import csv
import hashlib
import html
import json
import os
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageOps


MANIFEST = Path("results/phase4_hard_negatives/nano/hard_negative_manifest.json")
OUTPUT = Path("runs/phase5_spot_hardneg/hard_negative_review")
COLS = 6
ROWS = 6
CELL_W = 172
CELL_H = 166
THUMB_W = 160
THUMB_H = 136


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash(image: Image.Image) -> int:
    gray = ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.uint8)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def main() -> None:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    candidates = source["candidates"]
    if len(candidates) != source["candidate_count"]:
        raise ValueError("Candidate count differs from source manifest")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    audited = []
    source_hashes = Counter()
    crop_hashes = Counter()
    source_names = Counter()
    hashes = defaultdict(list)
    for index, candidate in enumerate(candidates, 1):
        crop = Path(candidate["path"])
        original = Path(candidate["source_path"])
        if not crop.is_file() or not original.is_file():
            raise FileNotFoundError(crop if not crop.is_file() else original)
        image = Image.open(crop).convert("RGB")
        source_image = Image.open(original)
        actual_source_hash = sha256(original)
        if actual_source_hash != candidate["source_sha"]:
            raise ValueError(f"Source hash mismatch: {original}")
        crop_sha = sha256(crop)
        phash = dhash(image)
        source_hashes[actual_source_hash] += 1
        crop_hashes[crop_sha] += 1
        source_names[candidate["source"]] += 1
        hashes[phash].append(index)
        audited.append({
            "review_id": f"HN{index:04d}",
            "crop_path": str(crop.resolve()),
            "source_path": str(original.resolve()),
            "source_group": candidate["source"],
            "source_label": "good (source dataset normal split)",
            "source_sha256": actual_source_hash,
            "crop_sha256": crop_sha,
            "crop_size": image.size,
            "source_size": source_image.size,
            "dhash64": f"{phash:016x}",
            "proposal_score": candidate.get("confidence"),
            "proposal_box_px": candidate.get("box_xyxy_px"),
            "review_status": "pending_visual_review",
            "notes": "",
        })

    # Report exact duplicates and candidate near-duplicate pairs without silently dropping rows.
    near_pairs = []
    ids = list(hashes)
    for left_pos, left_hash in enumerate(ids):
        for right_hash in ids[left_pos + 1:]:
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= 4:
                for left in hashes[left_hash]:
                    for right in hashes[right_hash]:
                        near_pairs.append({"left": left, "right": right, "dhash_distance": distance})

    rows_per_sheet = COLS * ROWS
    sheet_paths = []
    for start in range(0, len(candidates), rows_per_sheet):
        page = start // rows_per_sheet + 1
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), "white")
        draw = ImageDraw.Draw(sheet)
        for offset, candidate in enumerate(candidates[start:start + rows_per_sheet]):
            index = start + offset
            x = (offset % COLS) * CELL_W
            y = (offset // COLS) * CELL_H
            image = Image.open(candidate["path"]).convert("RGB")
            image.thumbnail((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (THUMB_W - image.width) // 2, y + 2))
            draw.rectangle((x, y, x + CELL_W - 1, y + CELL_H - 1), outline="#777777")
            draw.text((x + 4, y + THUMB_H + 4),
                      f"HN{index + 1:04d}  {candidate['source_name']}", fill="black")
        path = OUTPUT / f"contact_{page:02d}.jpg"
        sheet.save(path, quality=90)
        sheet_paths.append(path.name)

    csv_path = OUTPUT / "manual_review_template.csv"
    fields = list(audited[0]) + ["verdict"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in audited:
            writer.writerow({**row, "verdict": "pending"})

    html_items = []
    for row in audited:
        relative = os.path.relpath(row["crop_path"], OUTPUT.resolve()).replace("\\", "/")
        html_items.append(
            f"<figure><img loading='lazy' src='{html.escape(relative)}' alt='{row['review_id']}'>"
            f"<figcaption>{row['review_id']} | {html.escape(row['source_group'])} | "
            f"source label: good</figcaption></figure>"
        )
    gallery = "<!doctype html><meta charset='utf-8'><title>Hard-negative crop audit</title>" \
        "<style>body{font:14px sans-serif;margin:20px} .grid{display:grid;grid-template-columns:repeat(5,minmax(180px,1fr));gap:12px} " \
        "figure{margin:0;border:1px solid #aaa;padding:6px} img{width:100%;height:180px;object-fit:contain;background:#eee} " \
        "figcaption{font-size:12px}</style><h1>642 mined crops | visual review pending</h1>" \
        "<p>Every source image is from a WFDD <code>good</code> split. Confirm the crop itself contains no defect; " \
        "mark uncertain crops as reject. No candidate is approved by this report.</p><div class='grid'>" \
        + "".join(html_items) + "</div>"
    (OUTPUT / "index.html").write_text(gallery, encoding="utf-8")

    report = {
        "candidate_count": len(audited),
        "source_split": source["source_split"],
        "trusted_source_label": "WFDD/.../good",
        "source_groups": dict(source_names),
        "missing_files": 0,
        "source_hash_mismatches": 0,
        "unique_source_hashes": len(source_hashes),
        "exact_duplicate_sources": sum(count > 1 for count in source_hashes.values()),
        "unique_crop_hashes": len(crop_hashes),
        "exact_duplicate_crops": sum(count > 1 for count in crop_hashes.values()),
        "dhash_near_duplicate_pairs_le_4": near_pairs,
        "contact_sheets": sheet_paths,
        "visual_review_complete": False,
        "manifest_sha256": sha256(MANIFEST),
    }
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "dhash_near_duplicate_pairs_le_4"}, indent=2))
    print("near_duplicate_pair_count", len(near_pairs))


if __name__ == "__main__":
    main()
