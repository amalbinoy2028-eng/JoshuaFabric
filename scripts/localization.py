"""Measure pixel overlap on defects with verified source masks."""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from restore_datasets import DATASETS


def mask_paths(row):
    path = Path(row["path"])
    if row["dataset"] == "AITEX":
        masks = DATASETS / "AITEX/Mask_images"
    elif row["dataset"] in {"WFDD", "RAW_FABRID"}:
        masks = path.parents[2] / "ground_truth" / path.parent.name
    else:
        return []
    paths = set(masks.glob(f"{path.stem}_mask*.png"))
    if (masks / path.name).is_file():
        paths.add(masks / path.name)
    return sorted(paths)


def stitch_heat(size, tiles):
    heat = np.full(size, -np.inf, dtype=np.float32)
    for (x0, y0, x1, y1), score_map in tiles:
        resized = interpolate(
            torch.as_tensor(score_map).reshape(1, 1, *score_map.shape[-2:]),
            (y1 - y0, x1 - x0), mode="bilinear", align_corners=False,
        )[0, 0].numpy()
        region = heat[y0:y1, x0:x1]
        np.maximum(region, resized, out=region)
    if not np.isfinite(heat).all():
        raise ValueError("Incomplete or nonfinite anomaly map")
    return heat


class PixelMetrics:
    def __init__(self, thresholds=None):
        self.thresholds = np.asarray(thresholds if thresholds is not None else [
            0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 25, 30, 40, 50, 75, 100,
        ])
        self.counts = {}
        self.missing = Counter()
        self.invalid = Counter()
        self.histograms = {}

    def collect(self, row, tiles):
        if int(row["label"]) == 0:
            return
        dataset = row["dataset"]
        if dataset == "KAGGLE":
            return
        paths = mask_paths(row)
        if not paths:
            self.missing[dataset] += 1
            return
        size = (int(row["height"]), int(row["width"]))
        mask = np.zeros(size, dtype=bool)
        for path in paths:
            try:
                with Image.open(path) as image:
                    layer = np.asarray(image.convert("L")) > 0
            except OSError:
                self.invalid[dataset] += 1
                return
            if layer.shape != size:
                self.invalid[dataset] += 1
                return
            mask |= layer
        if not mask.any():
            self.invalid[dataset] += 1
            return
        heat = stitch_heat(size, tiles)
        positive = np.sort(heat[mask])
        negative = np.sort(heat[~mask])
        tp = positive.size - np.searchsorted(positive, self.thresholds, side="right")
        fp = negative.size - np.searchsorted(negative, self.thresholds, side="right")
        confusion = np.stack([tp, fp, positive.size - tp])
        bins = np.linspace(0, 256, 4097)
        histogram = np.stack([np.histogram(np.clip(values, 0, 256), bins=bins)[0]
                              for values in (positive, negative)])
        if dataset in self.histograms:
            self.histograms[dataset] += histogram
        else:
            self.histograms[dataset] = histogram
        images, totals = self.counts.get(dataset, (0, np.zeros_like(confusion)))
        self.counts[dataset] = images + 1, totals + confusion

    def report(self):
        if not self.counts:
            return {"images": 0, "missing_masks": dict(self.missing),
                    "invalid_masks": dict(self.invalid), "threshold": None}
        merged = sum(totals for _, totals in self.counts.values())
        peak = int(np.argmax(merged[0] / merged.sum(axis=0)))

        def overlap(images, counts):
            tp, fp, fn = (int(value) for value in counts[:, peak])
            return {
                "images": images, "pixel_iou": tp / (tp + fp + fn), "pixel_dice": 2 * tp / (2 * tp + fp + fn),
                "pixel_recall": tp / (tp + fn), "TP": tp, "FP": fp, "FN": fn,
            }

        def ranking(histogram):
            tp, fp = np.cumsum(histogram[:, ::-1], axis=1)
            if not tp[-1] or not fp[-1]:
                return {"pixel_auroc": None, "pixel_average_precision": None}
            recall = tp / tp[-1]
            fpr = fp / fp[-1]
            precision = np.divide(tp, tp + fp, out=np.zeros_like(recall), where=(tp + fp) > 0)
            return {"pixel_auroc": float(np.trapezoid(np.r_[0, recall], np.r_[0, fpr])),
                    "pixel_average_precision": float(np.dot(np.diff(np.r_[0, recall]), precision))}

        return {
            **overlap(sum(images for images, _ in self.counts.values()), merged),
            **ranking(sum(self.histograms.values())),
            "pixel_ranking_scope": "Approximate from 4,096 score bins on valid masked defect images only",
            "threshold": float(self.thresholds[peak]), "missing_masks": dict(self.missing),
            "invalid_masks": dict(self.invalid),
            "per_dataset": {name: {**overlap(images, counts), **ranking(self.histograms[name])}
                            for name, (images, counts) in self.counts.items()},
        }
