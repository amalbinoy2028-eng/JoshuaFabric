import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from live_inspection import draw_overlay  # noqa: E402
from video_tracking import TemporalTracker  # noqa: E402


class LiveOverlayGeometryTests(unittest.TestCase):
    def test_restored_source_box_is_drawn_at_the_same_pixel_coordinates(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        tracker = TemporalTracker(min_hits=1)
        assignments = tracker.update([(23, 17, 47, 39)], 0)

        overlay = draw_overlay(
            frame,
            [(23, 17, 47, 39)],
            assignments,
            tracker,
            {1: {"category": "stain/discolouration", "category_confidence": 0.96}},
            [],
        )

        np.testing.assert_array_equal(overlay[17, 23], (50, 220, 80))
        # OpenCV draws the two-pixel stroke slightly outside the requested box.
        # This point is clearly outside and away from the candidate label.
        np.testing.assert_array_equal(overlay[17, 20], (0, 0, 0))
        np.testing.assert_array_equal(overlay[39, 47], (50, 220, 80))


if __name__ == "__main__":
    unittest.main()
