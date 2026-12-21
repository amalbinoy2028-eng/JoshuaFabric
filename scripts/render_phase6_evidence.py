"""Render labeled development examples for a saved Nano challenger."""

import argparse
import json

from PIL import Image, ImageDraw, ImageOps

from localization_geometry import box_iou, maximum_cardinality_iou_assignment
from score_phase6_grouped import ROOT, aligned, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("epoch")
    args = parser.parse_args()
    epoch = args.epoch
    manifest = read(ROOT / "control_manifest.json")
    threshold = read(ROOT / "matched_roll_alerts.json")[f"stain_pattern {epoch}"]["0.05"]["threshold"]
    pred_dir = ROOT / "stain_pattern" / "predictions"
    examples = {}
    for split in ("dev_spot", "dev_clean_hardneg"):
        for row, preds in aligned(manifest[split], read(pred_dir / f"{epoch}_{split}.json")):
            boxes = [p for p in preds if p[4] >= threshold]
            truth = row["boxes"]
            matches = maximum_cardinality_iou_assignment(
                [[box_iou(p[:4], t) for t in truth] for p in boxes], .50)
            if matches:
                examples.setdefault("Matched spot", (row, boxes))
            if truth and not matches:
                examples.setdefault("Missed spots", (row, boxes))
            if split == "dev_clean_hardneg" and boxes:
                examples.setdefault("Clean roll alert", (row, boxes))
            if len(truth) >= 2 and any(
                abs((a[0]+a[2]) - (b[0]+b[2])) < .24 and abs((a[1]+a[3]) - (b[1]+b[3])) < .24
                for i, a in enumerate(truth) for b in truth[i + 1:]
            ):
                examples.setdefault("Nearby annotations", (row, boxes))
    canvas = Image.new("RGB", (1200, 910), "#151a22")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), f"{epoch}   |   Blue: annotation   |   Orange: model proposal   |   "
              f"Threshold {threshold:.6f}", fill="white")
    evidence = {}
    for i, (label, (row, boxes)) in enumerate(examples.items()):
        x = (i % 2) * 600 + 16
        y = (i // 2) * 432 + 42
        with Image.open(row["path"]) as original:
            im = ImageOps.exif_transpose(original).convert("RGB")
        im.thumbnail((568, 395))
        w, h = im.size
        frame = ImageDraw.Draw(im)
        for group, color in ((row["boxes"], "#41bfff"), (boxes, "#ff8d2b")):
            for box in group:
                frame.rectangle(tuple(round(t * dim) for t, dim in zip(box[:4], (w, h, w, h))),
                                outline=color, width=2)
        draw.text((x, y), label, fill="white")
        canvas.paste(im, (x, y + 19))
        evidence[label] = {"image_sha256": row["sha"], "path": row["path"]}
    canvas.save(ROOT / f"evidence_{epoch}.jpg", quality=92)
    (ROOT / f"evidence_{epoch}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
