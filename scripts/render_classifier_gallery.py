"""Render a review gallery from evaluate_onnx_manifest.py prediction rows."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-bucket", type=int, default=3)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    buckets = {
        "Stain: correctly named": [r for r in rows if int(r["true_label"]) >= 0 and r["optimized_correct"] == "True"],
        "Stain: missed / wrong name": [r for r in rows if int(r["true_label"]) >= 0 and r["optimized_correct"] == "False"],
        "Out-of-scope: wrongly accepted": [r for r in rows if int(r["true_label"]) < 0 and r["optimized_decision"] != "Needs Review"],
        "Out-of-scope: sent to review": [r for r in rows if int(r["true_label"]) < 0 and r["optimized_decision"] == "Needs Review"],
    }
    selected = []
    for name, candidates in buckets.items():
        if "wrongly accepted" in name or "correctly named" in name:
            candidates = sorted(candidates, key=lambda row: float(row["optimized_confidence"]), reverse=True)
        elif "missed" in name:
            candidates = sorted(candidates, key=lambda row: float(row["optimized_confidence"]))
        else:
            candidates = sorted(candidates,
                                key=lambda row: abs(float(row["optimized_confidence"]) - .9))
        for row in candidates[:args.per_bucket]:
            selected.append((name, row))

    tile_w, tile_h, columns = 500, 360, 3
    margin, title_h = 24, 62
    canvas = Image.new("RGB", (margin * 2 + columns * tile_w,
                                title_h + margin + ((len(selected) + columns - 1) // columns) * tile_h),
                       "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title_font = ImageFont.load_default()
    draw.text((margin, 18), "BDFD9 official test: MobileNetV3-Large C1 + Gemm INT8", fill="#17202a", font=title_font)
    draw.text((margin, 38), "Crops only; green = correct mapped stain, red = miss / confident out-of-scope label, amber = review", fill="#46515c", font=font)
    colors = {
        "Stain: correctly named": "#25834b",
        "Stain: missed / wrong name": "#c0392b",
        "Out-of-scope: wrongly accepted": "#c0392b",
        "Out-of-scope: sent to review": "#c07b00",
    }
    for i, (bucket, row) in enumerate(selected):
        x = margin + (i % columns) * tile_w
        y = title_h + margin + (i // columns) * tile_h
        color = colors[bucket]
        draw.rounded_rectangle((x, y, x + tile_w - 12, y + tile_h - 12), radius=10,
                               fill="white", outline=color, width=3)
        image_path = Path(row["path"])
        crop = json.loads(row["crop"])
        with Image.open(image_path) as source:
            image = source.convert("RGB").crop(tuple(crop))
        image = ImageOps.contain(image, (tile_w - 36, 246))
        image_x = x + (tile_w - image.width) // 2
        canvas.paste(image, (image_x, y + 10))
        source_label = row["dataset"].replace("BDFD9_TEST_", "").replace("_", " ")
        confidence = float(row["optimized_confidence"])
        draw.text((x + 14, y + 266), f"{bucket} | source: {source_label}", fill=color, font=font)
        draw.text((x + 14, y + 285),
                  f"prediction: {row['optimized_predicted_class']} ({confidence:.1%}) -> {row['optimized_decision']}",
                  fill="#17202a", font=font)
        draw.text((x + 14, y + 304),
                  f"FP32: {row['fp32_predicted_class']} ({float(row['fp32_confidence']):.1%}) -> {row['fp32_decision']}",
                  fill="#46515c", font=font)
        draw.text((x + 14, y + 323),
                  "Ground truth: stain" if int(row["true_label"]) == 1 else "Ground truth: out of product classes",
                  fill="#17202a", font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"Saved {len(selected)} review crops to {args.output}")


if __name__ == "__main__":
    main()
