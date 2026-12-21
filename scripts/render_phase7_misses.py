"""Render 100 stratified inspection cards from the baseline spot misses."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps

from localization_geometry import box_iou


def main():
    out = Path("runs/phase7/inference_experiments/diagnosis")
    cases = json.loads((out/"misses.json").read_bytes())
    groups = defaultdict(list)
    for case in cases:
        groups[case["category"]].append(case)
    rng = random.Random(431)
    for rows in groups.values():
        rng.shuffle(rows)
    chosen = []
    while len(chosen) < min(100,len(cases)):
        for label in sorted(groups):
            if groups[label] and len(chosen) < 100:
                chosen.append(groups[label].pop())
    for offset in range(0,len(chosen),20):
        page = Image.new("RGB",(1200,1140),"#171d26")
        draw = ImageDraw.Draw(page)
        for i, case in enumerate(chosen[offset:offset+20]):
            x,y = i%4*300,i//4*228
            with Image.open(case["path"]) as source:
                im = ImageOps.exif_transpose(source).convert("RGB")
                im.thumbnail((290,196))
            w,h=im.size
            canvas=ImageDraw.Draw(im)
            truth=case["truth"]
            candidate=max(case["pred"],key=lambda p: box_iou(p[:4],truth),default=None)
            for box,color in ((truth,"#31caff"),(candidate,"#ff8b25")):
                if box:
                    canvas.rectangle(tuple(round(v*s) for v,s in zip(box,(w,h,w,h))),outline=color,width=2)
            page.paste(im,(x+5,y+21))
            draw.text((x+5,y+3),f"{offset+i+1} {case['category'][:38]}",fill="white")
            if candidate:
                draw.text((x+5,y+214),f"IoU {box_iou(candidate[:4],truth):.2f} | score {candidate[4]:.2f}",
                          fill="white")
        page.save(out/f"misses_{offset//20+1}.jpg",quality=90)
    print(dict(Counter(case["category"] for case in chosen)))


if __name__ == "__main__":
    main()
