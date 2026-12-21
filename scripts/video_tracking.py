"""Small motion-aware one-to-one tracker for saved and live video proposals."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from localization_geometry import box_iou


def _center(box):
    x0, y0, x1, y1 = map(float, box)
    return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)


def _area(box):
    x0, y0, x1, y1 = map(float, box)
    return max(1.0, x1 - x0) * max(1.0, y1 - y0)


def _diagonal(box):
    x0, y0, x1, y1 = map(float, box)
    return math.hypot(max(1.0, x1 - x0), max(1.0, y1 - y0))


def _translate(box, dx, dy):
    x0, y0, x1, y1 = map(float, box)
    return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)


@dataclass
class Track:
    track_id: int
    box: tuple
    first_frame: int
    last_frame: int
    hits: int = 1
    misses: int = 0
    velocity_x: float = 0.0
    velocity_y: float = 0.0

    def predict(self, frame_index):
        dt = max(0, frame_index - self.last_frame)
        return _translate(self.box, self.velocity_x * dt, self.velocity_y * dt)

    def confirmed(self, min_hits):
        return self.hits >= min_hits


class TemporalTracker:
    """Associate jittering boxes one-to-one while keeping close defects apart.

    Matching uses predicted location, IoU, and a box-size guard. A new ID is
    created for every unmatched proposal; an event should be surfaced only
    after ``min_hits`` observations. These defaults are software starting
    values and need validation on labeled, real video before reliability claims.
    """

    def __init__(self, max_gap_frames=5, min_hits=2, minimum_iou=0.10,
                 center_gate_fraction=0.35, max_area_ratio=4.0):
        if max_gap_frames < 0 or min_hits < 1:
            raise ValueError("max_gap_frames must be non-negative and min_hits positive")
        self.max_gap_frames = int(max_gap_frames)
        self.min_hits = int(min_hits)
        self.minimum_iou = float(minimum_iou)
        self.center_gate_fraction = float(center_gate_fraction)
        self.max_area_ratio = float(max_area_ratio)
        self.next_id = 1
        self.active = {}
        self.history = {}

    def _similarity(self, predicted, detection):
        ratio = max(_area(predicted), _area(detection)) / min(_area(predicted), _area(detection))
        if ratio > self.max_area_ratio:
            return None
        overlap = box_iou(predicted, detection)
        pcx, pcy = _center(predicted)
        dcx, dcy = _center(detection)
        distance = math.hypot(pcx - dcx, pcy - dcy)
        gate = max(6.0, self.center_gate_fraction * max(_diagonal(predicted), _diagonal(detection)))
        if overlap < self.minimum_iou and distance > gate:
            return None
        return overlap + 0.10 * max(0.0, 1.0 - distance / gate)

    def update(self, boxes, frame_index):
        """Return detection-index -> stable track ID for one decoded frame."""
        frame_index = int(frame_index)
        detections = [tuple(map(float, box)) for box in boxes]
        tracks = [track for track in self.active.values()
                  if 0 <= frame_index - track.last_frame <= self.max_gap_frames]
        scores = np.zeros((len(tracks), len(detections)), dtype=np.float64)
        valid = np.zeros_like(scores, dtype=bool)
        for i, track in enumerate(tracks):
            predicted = track.predict(frame_index)
            for j, detection in enumerate(detections):
                score = self._similarity(predicted, detection)
                if score is not None:
                    scores[i, j] = score
                    valid[i, j] = True

        matched_tracks, matched_detections = set(), set()
        assignments = {}
        if scores.size:
            bonus = min(scores.shape) + 1.0
            weights = np.where(valid, bonus + scores, 0.0)
            rows, cols = linear_sum_assignment(-weights)
            for row, col in zip(rows, cols, strict=True):
                if not valid[row, col]:
                    continue
                track, detection = tracks[int(row)], detections[int(col)]
                dt = max(1, frame_index - track.last_frame)
                old_cx, old_cy = _center(track.box)
                new_cx, new_cy = _center(detection)
                vx, vy = (new_cx - old_cx) / dt, (new_cy - old_cy) / dt
                track.velocity_x = 0.5 * track.velocity_x + 0.5 * vx
                track.velocity_y = 0.5 * track.velocity_y + 0.5 * vy
                track.box = detection
                track.last_frame = frame_index
                track.hits += 1
                track.misses = 0
                assignments[int(col)] = track.track_id
                matched_tracks.add(track.track_id)
                matched_detections.add(int(col))

        for track in tracks:
            if track.track_id not in matched_tracks:
                track.misses = frame_index - track.last_frame
        for track_id, track in list(self.active.items()):
            if frame_index - track.last_frame > self.max_gap_frames:
                del self.active[track_id]

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            track = Track(self.next_id, detection, frame_index, frame_index)
            self.next_id += 1
            self.active[track.track_id] = track
            self.history[track.track_id] = track
            assignments[index] = track.track_id
        return assignments
