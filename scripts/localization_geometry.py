"""Coordinate transforms shared by tiled localization and its evaluator.

Boxes use half-open ``(x0, y0, x1, y1)`` coordinates. Image and model sizes
use ``(width, height)``. Padding is ``(left, top, right, bottom)``.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _validate_size(size, name):
    if len(size) != 2 or any(float(value) <= 0 for value in size):
        raise ValueError(f"{name} must contain positive width and height")


def resize_box(box, source_size, destination_size):
    """Map a box between image sizes, preserving fractional coordinates."""
    _validate_size(source_size, "source_size")
    _validate_size(destination_size, "destination_size")
    x0, y0, x1, y1 = map(float, box)
    sx = float(destination_size[0]) / float(source_size[0])
    sy = float(destination_size[1]) / float(source_size[1])
    return x0 * sx, y0 * sy, x1 * sx, y1 * sy


def offset_box(box, dx, dy):
    """Translate a box by ``(dx, dy)``."""
    x0, y0, x1, y1 = map(float, box)
    return x0 + dx, y0 + dy, x1 + dx, y1 + dy


def tile_windows(width, height, side, step):
    """Return square, overlapping tile boxes covering the full image."""
    if min(width, height, side, step) <= 0:
        raise ValueError("image size, tile side, and step must be positive")
    side = min(side, width, height)
    step = max(1, int(step))
    xs = sorted(set(range(0, width - side + 1, step)) | {width - side})
    ys = sorted(set(range(0, height - side + 1, step)) | {height - side})
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def image_box_to_model(box, tile_box, model_size, padding=(0, 0, 0, 0)):
    """Map a full-image box into a resized, padded tile's model coordinates."""
    x0, y0, x1, y1 = map(float, tile_box)
    left, top, right, bottom = map(float, padding)
    tile_width, tile_height = x1 - x0, y1 - y0
    padded_size = (tile_width + left + right, tile_height + top + bottom)
    local = offset_box(box, -x0 + left, -y0 + top)
    return resize_box(local, padded_size, model_size)


def model_box_to_image(box, model_size, tile_box, padding=(0, 0, 0, 0)):
    """Invert :func:`image_box_to_model` for a predicted model-space box."""
    x0, y0, x1, y1 = map(float, tile_box)
    left, top, right, bottom = map(float, padding)
    padded_size = (x1 - x0 + left + right, y1 - y0 + top + bottom)
    local = resize_box(box, model_size, padded_size)
    local = offset_box(local, -left, -top)
    return offset_box(local, x0, y0)


def clip_box(box, image_size):
    """Clip a half-open box to image bounds."""
    width, height = image_size
    x0, y0, x1, y1 = map(float, box)
    return (max(0.0, min(float(width), x0)),
            max(0.0, min(float(height), y0)),
            max(0.0, min(float(width), x1)),
            max(0.0, min(float(height), y1)))


def box_iou(box_a, box_b):
    """IoU for half-open xyxy boxes."""
    ax0, ay0, ax1, ay1 = map(float, box_a)
    bx0, by0, bx1, by1 = map(float, box_b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return intersection / max(1e-12, area_a + area_b - intersection)


def maximum_cardinality_iou_assignment(iou_matrix, cutoff):
    """Return valid one-to-one pairs, prioritizing pair count then total IoU.

    Hungarian assignment on raw IoU can prefer one high-overlap pair over two
    lower-overlap valid pairs. A cardinality bonus larger than the maximum
    possible total-IoU difference makes the objective lexicographic.
    """
    matrix = np.asarray(iou_matrix, dtype=np.float64)
    if not matrix.size:
        return []
    if matrix.ndim != 2:
        raise ValueError("iou_matrix must be two-dimensional")
    if not 0.0 <= float(cutoff) <= 1.0:
        raise ValueError("cutoff must be in [0, 1]")
    valid = matrix >= float(cutoff)
    cardinality_bonus = min(matrix.shape) + 1.0
    weights = np.where(valid, cardinality_bonus + matrix, 0.0)
    pred_ids, target_ids = linear_sum_assignment(-weights)
    return [(int(pred), int(target), float(matrix[pred, target]))
            for pred, target in zip(pred_ids, target_ids, strict=True)
            if valid[pred, target]]
