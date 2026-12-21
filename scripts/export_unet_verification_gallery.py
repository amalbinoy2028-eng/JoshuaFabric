"""Export U-Net probability heatmaps for every row in a held-out mask manifest."""

import argparse
import csv
import html
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_supervised import Fabric, make_model, normalized


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:80] or "fabric"


def overlay(image_rgb, probability, truth, threshold):
    base = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    heat = cv2.applyColorMap(np.clip(probability * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(base, 0.58, heat, 0.42, 0)
    truth_u8 = (truth.astype(np.uint8) * 255)
    prediction_u8 = ((probability >= threshold).astype(np.uint8) * 255)
    truth_contours, _ = cv2.findContours(truth_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pred_contours, _ = cv2.findContours(prediction_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, truth_contours, -1, (0, 255, 0), 1)
    cv2.drawContours(blended, pred_contours, -1, (255, 255, 255), 1)
    return blended


@torch.inference_mode()
def export_model(model_name, checkpoint_path, records, out_root, batch_size, workers):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    threshold = float(state["threshold"])
    model = make_model(True, False).cuda().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"], strict=True)
    dataset = Fabric(records, True, False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=True, persistent_workers=workers > 0)
    output_root = out_root / model_name
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    next_index = 0
    for images, targets, indexes in loader:
        with torch.autocast("cuda"):
            predictions = model(normalized(images, "cuda")).sigmoid().float().cpu().numpy()[:, 0]
        rgb_images = images.permute(0, 2, 3, 1).numpy()
        truth_masks = targets.numpy()[:, 0].astype(bool)
        for local in range(len(indexes)):
            index = int(indexes[local])
            record = records[index]
            probability = predictions[local]
            truth = truth_masks[local]
            observed = probability >= threshold
            tp = int(np.logical_and(truth, observed).sum())
            fp = int(np.logical_and(~truth, observed).sum())
            fn = int(np.logical_and(truth, ~observed).sum())
            dice = 2 * tp / max(1, 2 * tp + fp + fn)
            iou = tp / max(1, tp + fp + fn)
            image = overlay(rgb_images[local], probability, truth, threshold)
            dataset_name = safe_name(record[4])
            relative = Path(model_name) / dataset_name / f"{index:05d}.jpg"
            destination = out_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, 84]):
                raise IOError(f"Could not write {destination}")
            rows.append({"index": index, "dataset": record[4], "path": record[0],
                         "heatmap": relative.as_posix(), "threshold": threshold,
                         "truth_pixels": int(truth.sum()), "prediction_pixels": int(observed.sum()),
                         "dice": dice, "iou": iou})
        next_index += len(indexes)
        if next_index % 512 == 0 or next_index == len(records):
            print(f"{model_name}: exported {next_index}/{len(records)}", flush=True)
    model_report = {"model": model_name, "checkpoint": str(checkpoint_path),
                    "checkpoint_epoch": int(state.get("epoch", -1)), "threshold": threshold,
                    "manifest_rows": len(records), "exported_images": len(rows),
                    "seconds": time.perf_counter() - started,
                    "mean_per_image_dice": float(np.mean([row["dice"] for row in rows])) if rows else 0,
                    "mean_per_image_iou": float(np.mean([row["iou"] for row in rows])) if rows else 0,
                    "visual_key": "JET probability heatmap; green = annotated mask boundary; white = thresholded predicted-mask boundary"}
    (output_root / "report.json").write_text(json.dumps(model_report, indent=2), encoding="utf-8")
    return rows, model_report


def write_gallery(rows, reports, out_root, title):
    with (out_root / "verification_heatmaps.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["index", "dataset", "heatmap"])
        writer.writeheader()
        writer.writerows(rows)
    options = sorted({row["dataset"] for row in rows})
    cards = []
    for row in rows:
        cards.append(
            '<article class="card" data-model="{model}" data-dataset="{dataset}">'
            '<a href="{image}" target="_blank"><img loading="lazy" src="{image}" alt="{alt}"></a>'
            '<div><b>{model}</b> · {dataset} · row {index}</div>'
            '<div>Dice {dice:.3f} · IoU {iou:.3f} · GT px {truth} · pred px {pred}</div>'
            '</article>'.format(
                model=html.escape(Path(row["heatmap"]).parts[0]),
                dataset=html.escape(row["dataset"]),
                index=row["index"], image=html.escape(row["heatmap"]),
                alt=html.escape(f"{row['dataset']} mask heatmap"),
                dice=row["dice"], iou=row["iou"], truth=row["truth_pixels"], pred=row["prediction_pixels"],
            )
        )
    option_html = "".join(f'<option value="{html.escape(value)}">{html.escape(value)}</option>' for value in options)
    report_html = "".join(
        f"<li>{html.escape(row['model'])}: {row['exported_images']} images, saved threshold {row['threshold']:.3f}, "
        f"mean image Dice {row['mean_per_image_dice']:.3f}, mean image IoU {row['mean_per_image_iou']:.3f}</li>"
        for row in reports
    )
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px Segoe UI,Arial,sans-serif;margin:20px;color:#18202b}}.controls{{position:sticky;top:0;background:white;padding:12px;z-index:2;border-bottom:1px solid #ccd}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px}}.card{{border:1px solid #ccd;border-radius:8px;padding:8px;background:#fafbfc}}img{{width:100%;image-rendering:auto}}select{{margin-right:12px;padding:5px}}</style>
</head><body><h1>{html.escape(title)}</h1>
<p>All images below come from the selected held-out manifest. Heatmap colors show U-Net pixel probabilities. Green outlines are labeled masks; white outlines are thresholded predictions.</p>
<ul>{report_html}</ul><div class="controls"><label>Model <select id="model"><option value="">All</option>{''.join(f'<option>{html.escape(r["model"])}</option>' for r in reports)}</select></label>
<label>Dataset <select id="dataset"><option value="">All</option>{option_html}</select></label><span id="count"></span></div>
<div class="grid">{''.join(cards)}</div>
<script>function filter(){{let m=document.getElementById('model').value,d=document.getElementById('dataset').value,n=0;document.querySelectorAll('.card').forEach(c=>{{let show=(!m||c.dataset.model===m)&&(!d||c.dataset.dataset===d);c.style.display=show?'':'none';if(show)n++}});document.getElementById('count').textContent=n+' images'}}document.querySelectorAll('select').forEach(x=>x.onchange=filter);filter();</script>
</body></html>"""
    (out_root / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifests/unet_expanded"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--baseline", type=Path, default=Path("models/unet_final/best.pt"))
    parser.add_argument("--expanded", type=Path, default=Path("models/unet_fabrid_expanded/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/verification_gallery/unet"))
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.manifest_dir / f"{args.split}_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = [(row["path"], json.loads(row["crop"]), json.loads(row["masks"]),
                    int(row["label"]), row["dataset"]) for row in csv.DictReader(stream)]
    if not records:
        raise ValueError(f"Empty manifest split: {args.split}")
    all_rows, reports = [], []
    for name, checkpoint in (("baseline", args.baseline), ("expanded", args.expanded)):
        rows, report = export_model(name, checkpoint, records, args.output, args.batch, args.workers)
        all_rows.extend(rows)
        reports.append(report)
    (args.output / "export_report.json").write_text(json.dumps({"split": args.split,
        "manifest": str(args.manifest_dir / f"{args.split}_manifest.csv"), "models": reports}, indent=2), encoding="utf-8")
    write_gallery(all_rows, reports, args.output, f"FabricVision U-Net {args.split} heatmaps")
    print(f"Saved {len(all_rows)} heatmaps and {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
