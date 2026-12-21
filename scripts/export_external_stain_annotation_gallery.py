"""Render a small annotation-only QA gallery for the locked stain test set."""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MANIFEST = Path("manifests/external_test/fabric_stain_test_manifest.csv")
OUTPUT = Path("runs/phase5_stain/external_stain_annotation_gallery.jpg")
SELECT = {
    "stain": {1, 10, 20, 50, 100, 150, 200, 250, 300, 350, 380, 398},
    "defect_free": {1, 10, 20, 30},
}


def main() -> None:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for row in rows:
        path = Path(row["image_path"])
        label = row["truth"]
        if path.stem.isdigit() and int(path.stem) in SELECT[label]:
            selected.append(row)
    selected.sort(key=lambda row: (row["truth"] != "stain", int(Path(row["image_path"]).stem)))
    cell_w, cell_h, thumb_w, thumb_h, cols = 280, 248, 264, 214, 4
    sheet = Image.new("RGB", (cols * cell_w, ((len(selected) + cols - 1) // cols) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(selected):
        x, y = (index % cols) * cell_w, (index // cols) * cell_h
        image = Image.open(row["image_path"]).convert("RGB")
        overlay = ImageDraw.Draw(image)
        for box in json.loads(row["boxes_xyxy_px"]):
            overlay.rectangle(tuple(box), outline="#00ff30", width=max(3, image.width // 600))
        image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(image, (x + (thumb_w - image.width) // 2, y + 2))
        draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline="#777777")
        label = f"{row['truth']} {Path(row['image_path']).stem}: {row['box_count']} boxes"
        draw.text((x + 6, y + thumb_h + 7), label, fill="black")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUTPUT, quality=92)
    print(f"saved {OUTPUT} with {len(selected)} annotation samples")


if __name__ == "__main__":
    main()
