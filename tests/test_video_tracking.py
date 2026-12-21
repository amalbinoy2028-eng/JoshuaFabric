import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from video_tracking import TemporalTracker  # noqa: E402


class TemporalTrackerTests(unittest.TestCase):
    def test_jittering_box_keeps_one_confirmed_event_id(self):
        tracker = TemporalTracker(min_hits=2)
        boxes = [(100, 100, 120, 120), (102, 101, 122, 121), (105, 102, 125, 122)]
        ids = [tracker.update([box], frame)[0] for frame, box in enumerate(boxes)]
        self.assertEqual(ids, [1, 1, 1])
        self.assertEqual(tracker.history[1].hits, 3)
        self.assertTrue(tracker.history[1].confirmed(tracker.min_hits))

    def test_nearby_defects_remain_separate_tracks(self):
        tracker = TemporalTracker(min_hits=2)
        first = tracker.update([(100, 100, 112, 112), (124, 100, 136, 112)], 0)
        second = tracker.update([(102, 100, 114, 112), (122, 100, 134, 112)], 1)
        self.assertEqual(first, {0: 1, 1: 2})
        self.assertEqual(second, {0: 1, 1: 2})

    def test_full_frame_component_does_not_merge_into_small_defect_track(self):
        tracker = TemporalTracker(min_hits=2)
        first_id = tracker.update([(208, 418, 243, 455)], 0)[0]
        second_id = tracker.update([(0, 0, 478, 850)], 1)[0]
        self.assertNotEqual(first_id, second_id)

    def test_track_expires_after_configured_gap(self):
        tracker = TemporalTracker(max_gap_frames=2, min_hits=1)
        first_id = tracker.update([(10, 10, 30, 30)], 0)[0]
        tracker.update([], 1)
        tracker.update([], 2)
        tracker.update([], 3)
        next_id = tracker.update([(10, 10, 30, 30)], 4)[0]
        self.assertNotEqual(first_id, next_id)


if __name__ == "__main__":
    unittest.main()
