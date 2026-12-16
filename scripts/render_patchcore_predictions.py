"""Render actual scored examples using the same heatmap and thresholds as PatchCore evaluation."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from localization import mask_paths, stitch_heat
from patchcore import load_model, score_rows, sha256

OUTCOMES = {
    (1, 1): ("detected-defect", "Detected defect"),
    (1, 0): ("missed-defect", "Missed defect"),
    (0, 0): ("correct-normal", "Correctly cleared"),
    (0, 1): ("false-alarm", "False alarm"),
}


class Heatmaps:
    def __init__(self):
        self.images = {}

    def collect(self, row, tiles):
        shape = (int(row["height"]), int(row["width"]))
        self.images[row["hash"]] = stitch_heat(shape, tiles)


def select_examples(predictions, threshold):
    with predictions.open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["dataset"] == "RAW_FABRID"]
    examples = []
    for (label, prediction), (key, description) in OUTCOMES.items():
        matching = [row for row in rows if (int(row["label"]), int(row["calibrated_prediction"])) == (label, prediction)
                    and (not label or mask_paths(row))]
        if matching:
            row = max(matching, key=lambda entry: abs(float(entry["score"]) - threshold))
            row["outcome"] = key
            row["description"] = description
            row["benchmark_score"] = float(row["score"])
            examples.append(row)
    return examples


def draw_example(axes, row, heat, scale, image_threshold, pixel_threshold):
    with Image.open(row["path"]) as source:
        fabric = source.convert("RGB")
    original, heat_panel, overlay, reference = axes
    original.imshow(fabric)
    heat_artist = heat_panel.imshow(heat, cmap="inferno", vmin=0, vmax=scale)
    overlay.imshow(fabric)
    overlay.imshow(heat, cmap="inferno", vmin=0, vmax=scale, alpha=0.45 * np.clip(heat / scale, 0, 1))
    if np.min(heat) < pixel_threshold < np.max(heat):
        overlay.contour(heat, levels=[pixel_threshold], colors=["#44ffdf"], linewidths=1.2)
    mask = np.zeros(heat.shape, dtype=bool)
    for path in mask_paths(row) if int(row["label"]) else ():
        with Image.open(path) as image:
            mask |= np.asarray(image.convert("L")) > 0
    reference.imshow(mask, cmap="gray", vmin=0, vmax=1)
    titles = [f"{row['description']}\nOriginal fabric", "Model heatmap",
              "Heatmap on fabric", "Marked defect" if int(row["label"]) else "Source label: normal"]
    for axis, title in zip(axes, titles, strict=True):
        axis.set_title(title, fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
    original.set_xlabel(f"Score {row['benchmark_score']:.2f}  |  cutoff {image_threshold:.2f}", fontsize=9)
    return heat_artist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("Report and model checkpoint do not match")
    threshold = report["thresholds"]["by_dataset"]["RAW_FABRID"]
    pixel_threshold = report["localization"]["threshold"]
    examples = select_examples(args.report.with_name("predictions.csv"), threshold)
    if not examples or pixel_threshold is None:
        raise ValueError("The report contains no eligible RAW-FABRID examples or pixel threshold")
    torch.set_num_threads(2)
    device = torch.device("cpu")
    model, config = load_model(args.checkpoint, device)
    maps = Heatmaps()
    score_rows(model, config, examples, device, 1, maps)
    for row in examples:
        if (row["score"] > threshold) != bool(int(row["calibrated_prediction"])):
            raise ValueError(f"Rendered inference changed the predicted outcome for {row['filename']}")
    args.output.mkdir(parents=True, exist_ok=True)
    scale = max(pixel_threshold, *(float(np.max(heat)) for heat in maps.images.values()))
    figure, axes = plt.subplots(len(examples), 4, figsize=(11.5, 2.9 * len(examples) + 0.7),
                                squeeze=False, layout="constrained")
    figure.get_layout_engine().set(h_pad=0.11, hspace=0.06)
    figure.suptitle(args.title, fontsize=19, fontweight="bold")
    for row_axes, row in zip(axes, examples, strict=True):
        heat_artist = draw_example(row_axes, row, maps.images[row["hash"]], scale, threshold, pixel_threshold)
        single, panels = plt.subplots(1, 4, figsize=(11.5, 3.25), layout="constrained")
        artist = draw_example(panels, row, maps.images[row["hash"]], scale, threshold, pixel_threshold)
        single.colorbar(artist, ax=panels, shrink=0.72, label="Anomaly score")
        single.savefig(args.output / f"{row['outcome']}.png", dpi=125)
        plt.close(single)
    figure.colorbar(heat_artist, ax=axes, shrink=0.58, label="Anomaly score")
    figure.savefig(args.output / "prediction-gallery.png", dpi=125)
    plt.close(figure)
    evidence = [{
        "filename": row["filename"], "outcome": row["outcome"], "benchmark_score": row["benchmark_score"],
        "rendered_cpu_score": row["score"], "image_threshold": threshold, "pixel_threshold": pixel_threshold,
        "hash": row["hash"],
    } for row in examples]
    (args.output / "examples.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Saved {len(examples)} examples and prediction-gallery.png to {args.output}", flush=True)


if __name__ == "__main__":
    main()
