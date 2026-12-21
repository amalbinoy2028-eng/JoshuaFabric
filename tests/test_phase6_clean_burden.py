import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_phase6_grouped import clean_threshold, score


def prediction(confidence):
    return [.1, .1, .4, .4, float(np.float32(confidence))]


class CleanBurdenTests(unittest.TestCase):
    def test_tied_alert_scores_use_a_threshold_representable_in_live_float32(self):
        clean = [({"roll_id": "a"}, [prediction(.2)]),
                 ({"roll_id": "b"}, [prediction(.2)])]
        cutoff = clean_threshold(clean, 1)
        self.assertGreater(np.float32(cutoff), np.float32(.2))
        self.assertEqual(score(clean, [], 1)["clean_alerts"], 0)

    def test_multiple_predictions_on_one_clean_image_count_once(self):
        clean = [({"roll_id": "a"}, [prediction(.4), prediction(.3)]),
                 ({"roll_id": "b"}, [prediction(.2)])]
        result = score(clean, [], 1)
        self.assertEqual(result["clean_alerts"], 1)
        self.assertEqual(result["per_roll"]["a"]["flagged"], 1)
        self.assertEqual(result["per_roll"]["b"]["flagged"], 0)

    def test_one_prediction_cannot_match_two_overlapping_spots(self):
        clean = [({"roll_id": "a"}, [])]
        spots = [({"boxes": [[.1, .1, .4, .4], [.15, .15, .4, .4]], "size": [512, 512]},
                  [prediction(.4)])]
        result = score(clean, spots, 0)
        self.assertEqual(result["spot_targets"], 2)
        self.assertEqual(result["iou50"], 1)
