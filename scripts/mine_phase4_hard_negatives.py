"""Mine the strongest RF-DETR Nano proposals from the clean development subset."""

import csv
import html
import json
from pathlib import Path
import re

import cv2
import numpy as np


ROOT = Path("runs/phase4")
CALIBRATION_CLEAN = {"WFDD/grid_cloth", "WFDD/yellow_cloth", "WFDD/grey_cloth"}
OUTPUT = Path("results/phase4_hard_negatives/nano")
CROP_ROOT = Path("datasets/derived/hard_negatives_phase4/nano")


def crop_bounds(box, width, height, factor=2.0, minimum=96):
    x1, y1, x2, y2 = box
    box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
    pad_w = max(minimum // 2, int(round(box_w * (factor - 1) / 2)))
    pad_h = max(minimum // 2, int(round(box_h * (factor - 1) / 2)))
    left, top = max(0, int(x1) - pad_w), max(0, int(y1) - pad_h)
    right, bottom = min(width, int(x2) + pad_w), min(height, int(y2) + pad_h)
    if right - left < minimum:
        extra = minimum - (right - left)
        left = max(0, left - extra // 2)
        right = min(width, left + minimum)
        left = max(0, right - minimum)
    if bottom - top < minimum:
        extra = minimum - (bottom - top)
        top = max(0, top - extra // 2)
        bottom = min(height, top + minimum)
        top = max(0, bottom - minimum)
    return [left, top, right, bottom]


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:70] or "image"


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    predictions = json.loads((ROOT / "nano/clean.json").read_text(encoding="utf-8"))
    if len(manifest["clean"]) != len(predictions):
        raise ValueError("Clean manifest/prediction lengths differ")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CROP_ROOT.mkdir(parents=True, exist_ok=True)
    mined = []
    for truth, result in zip(manifest["clean"], predictions, strict=True):
        if truth["sha"] != result["sha"]:
            raise ValueError("Clean manifest/prediction order mismatch")
        if truth["source"] not in CALIBRATION_CLEAN:
            continue
        ranked = sorted(result["pred"], key=lambda item: item[4], reverse=True)
        if not ranked:
            continue
        x1, y1, x2, y2, confidence = ranked[0]
        if confidence < 0.05:
            continue
        width, height = truth["size"]
        box_px = [int(round(x1 * width)), int(round(y1 * height)),
                  int(round(x2 * width)), int(round(y2 * height))]
        box_px = [max(0, min(width, box_px[0])), max(0, min(height, box_px[1])),
                  max(0, min(width, box_px[2])), max(0, min(height, box_px[3]))]
        if box_px[2] <= box_px[0] or box_px[3] <= box_px[1]:
            continue
        crop_box = crop_bounds(box_px, width, height)
        image = cv2.imread(truth["path"], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or list(image.shape[1::-1]) != truth["size"]:
            raise IOError(f"Could not reload clean image with expected geometry: {truth['path']}")
        crop = image[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]
        base_name = safe_name(Path(truth["path"]).stem)
        crop_path = CROP_ROOT / f"{truth['sha'][:12]}_top1.jpg"
        visual_path = OUTPUT / f"{truth['sha'][:12]}_annotated.jpg"
        if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise IOError(f"Could not write crop: {crop_path}")
        annotated = image.copy()
        cv2.rectangle(annotated, tuple(box_px[:2]), tuple(box_px[2:]), (0, 0, 255), 3)
        cv2.putText(annotated, f"hard negative {confidence:.3f}",
                    (max(0, box_px[0]), max(22, box_px[1] - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2, cv2.LINE_AA)
        if not cv2.imwrite(str(visual_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 84]):
            raise IOError(f"Could not write review image: {visual_path}")
        mined.append({"path": str(crop_path.resolve()), "source_path": truth["path"],
                      "source_name": base_name, "source": truth["source"], "source_sha": truth["sha"],
                      "image_size": truth["size"], "box_xyxy_norm": [x1, y1, x2, y2],
                      "box_xyxy_px": box_px, "crop_xyxy_px": crop_box,
                      "confidence": float(confidence), "rank": 1,
                      "boxes": [], "label": "known-clean hard negative",
                      "use": "development training only; never an evaluation negative after training",
                      "crop_image": str(crop_path.resolve()),
                      "visual_image": str(visual_path.resolve())})

    report = {"model": "RF-DETR Nano Phase 4 epoch 7", "source_split": "643 calibration clean images",
              "clean_source_groups": sorted(CALIBRATION_CLEAN), "candidate_count": len(mined),
              "selection": "top-scoring NMS proposal >=0.05 per known-clean source image; padded 2x crop",
              "crop_dir": str(CROP_ROOT), "review_gallery": str(OUTPUT / "index.html"),
              "candidates": mined,
              "limits": ["Mined crops are for the next training run only.",
                         "The mined source images cannot serve as a clean test set after training.",
                         "The separate 87-image clean challenge subset is kept out of these mined crops."]}
    (OUTPUT / "hard_negative_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUTPUT / "hard_negative_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "source_path", "source", "source_sha",
            "confidence", "box_xyxy_norm", "box_xyxy_px", "crop_xyxy_px", "boxes"])
        writer.writeheader()
        for row in mined:
            writer.writerow({key: json.dumps(row[key]) if key in {"box_xyxy_norm", "box_xyxy_px", "crop_xyxy_px", "boxes"} else row[key]
                             for key in writer.fieldnames})
    cards = []
    for row in mined:
        visual_rel = Path(row["visual_image"]).relative_to(OUTPUT.resolve()).as_posix()
        crop_rel = Path(row["crop_image"]).relative_to(CROP_ROOT.resolve()).as_posix()
        cards.append(f'<article><div><b>{html.escape(row["source"])}</b> · {row["confidence"]:.3f}</div>'
                     f'<img src="{html.escape(visual_rel)}" alt="clean image with mined box">'
                     f'<div>Training crop</div><img src="../../../datasets/derived/hard_negatives_phase4/nano/{html.escape(crop_rel)}"></article>')
    page = "<!doctype html><meta charset='utf-8'><title>Nano hard-negative candidates</title>" \
        "<style>body{font:14px Segoe UI,Arial;margin:20px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}article{border:1px solid #bbb;padding:8px;border-radius:6px}img{width:100%;margin:4px 0}</style>" \
        f"<h1>RF-DETR Nano hard-negative candidates</h1><p>{len(mined)} crops from known-clean development images. Red boxes are top false proposals. Green image groups were excluded from training so they remain a challenge check.</p><div class='grid'>{''.join(cards)}</div>"
    (OUTPUT / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({"candidate_count": len(mined), "mean_confidence": float(np.mean([row["confidence"] for row in mined])) if mined else 0,
                      "p95_confidence": float(np.percentile([row["confidence"] for row in mined], 95)) if mined else 0,
                      "manifest": str(OUTPUT / "hard_negative_manifest.json"),
                      "gallery": str(OUTPUT / "index.html")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
