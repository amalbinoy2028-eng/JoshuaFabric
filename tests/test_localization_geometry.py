import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from localization_geometry import (  # noqa: E402
    box_iou,
    clip_box,
    image_box_to_model,
    maximum_cardinality_iou_assignment,
    model_box_to_image,
    tile_windows,
)


class LocalizationGeometryTests(unittest.TestCase):
    def test_resize_padding_and_tile_offset_round_trip(self):
        tile = (192, 64, 448, 320)
        gold = (237.25, 91.5, 301.75, 146.125)
        padding = (13, 7, 19, 11)
        model_box = image_box_to_model(gold, tile, (320, 320), padding)
        restored = model_box_to_image(model_box, (320, 320), tile, padding)
        for expected, actual in zip(gold, restored, strict=True):
            self.assertAlmostEqual(expected, actual, places=9)

    def test_overlapping_tiles_cover_right_and_bottom_edges(self):
        tiles = tile_windows(683, 517, 256, 192)
        self.assertEqual(tiles[0], (0, 0, 256, 256))
        self.assertEqual(tiles[-1], (427, 261, 683, 517))
        covered = set()
        for x0, y0, x1, y1 in tiles:
            covered.update(((x0, y0), (x1 - 1, y1 - 1)))
        self.assertIn((682, 516), covered)

    def test_clipping_keeps_edge_boxes_inside_original_image(self):
        self.assertEqual(clip_box((-4, 8, 17, 205), (100, 200)),
                         (0.0, 8.0, 17.0, 200.0))

    def test_tiny_truth_is_scored_against_original_box_not_context_crop(self):
        tiny_truth = (10.0, 10.0, 12.0, 12.0)
        padded_classifier_crop = (0.0, 0.0, 224.0, 224.0)
        exact_proposal = tiny_truth
        self.assertEqual(box_iou(exact_proposal, tiny_truth), 1.0)
        self.assertLess(box_iou(exact_proposal, padded_classifier_crop), 0.01)
        self.assertEqual(len(maximum_cardinality_iou_assignment(
            [[box_iou(exact_proposal, tiny_truth)]], 0.25)), 1)

    def test_two_nearby_defects_can_match_two_distinct_proposals(self):
        pairs = maximum_cardinality_iou_assignment(
            [[0.82, 0.31], [0.29, 0.76]], 0.25)
        self.assertEqual([(pred, target) for pred, target, _ in pairs], [(0, 0), (1, 1)])

    def test_matching_maximizes_valid_pair_count_before_iou(self):
        # Raw-IoU Hungarian picks (0,0)=.90 and loses the second valid pair.
        pairs = maximum_cardinality_iou_assignment(
            [[0.90, 0.80], [0.85, 0.10]], 0.50)
        self.assertEqual({(pred, target) for pred, target, _ in pairs},
                         {(0, 1), (1, 0)})

    def test_tile_edge_duplicate_only_counts_once_for_one_truth(self):
        # A flaw at the overlap maps to the same source box from each tile.
        truth = (220.0, 80.0, 240.0, 100.0)
        tile_a = (0, 0, 256, 256)
        tile_b = (192, 0, 448, 256)
        prediction_a = model_box_to_image(
            image_box_to_model(truth, tile_a, (256, 256)), (256, 256), tile_a)
        prediction_b = model_box_to_image(
            image_box_to_model(truth, tile_b, (256, 256)), (256, 256), tile_b)
        duplicate_proposals = [[box_iou(prediction_a, truth)],
                               [box_iou(prediction_b, truth)]]
        pairs = maximum_cardinality_iou_assignment(duplicate_proposals, 0.25)
        self.assertEqual(len(pairs), 1)

    def test_clean_frame_with_no_truth_has_no_matches(self):
        self.assertEqual(maximum_cardinality_iou_assignment([], 0.25), [])
        self.assertEqual(maximum_cardinality_iou_assignment([[]], 0.25), [])


if __name__ == "__main__":
    unittest.main()
