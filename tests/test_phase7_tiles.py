import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from phase7_tiles import windows
from localization_geometry import image_box_to_model, model_box_to_image


class Phase7TileTests(unittest.TestCase):
    def test_odd_dimensions_cover_all_image_edges_and_center(self):
        tiles=windows(477,851)
        self.assertEqual(len(tiles),4)
        for x,y in ((0,0),(476,850),(0,850),(476,0),(238,425)):
            self.assertTrue(any(a<=x<c and b<=y<d for a,b,c,d in tiles))

    def test_box_crossing_the_center_can_be_restored_from_an_overlap(self):
        box=(225,406,250,444)
        for tile in windows(477,851):
            mapped=image_box_to_model(box,tile,(384,384))
            for restored, expected in zip(model_box_to_image(mapped,(384,384),tile),box):
                self.assertAlmostEqual(restored,expected)

    def test_one_pixel_image_does_not_duplicate_windows(self):
        self.assertEqual(windows(1,1),[(0,0,1,1)])
