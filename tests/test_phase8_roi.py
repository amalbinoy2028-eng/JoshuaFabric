import argparse
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from live_inspection import batch_first_evidence,parse_roi,roi_pixels,roi_propose


class FixedRegionTests(unittest.TestCase):
    def test_odd_frame_bounds_round_outwards(self):
        self.assertEqual(roi_pixels(477,851,(.1,.1,.9,.9)),(47,85,430,766))

    def test_roi_detection_returns_original_frame_coordinates(self):
        class Detector:
            last_detection_scores=[.8]

            def propose(self,image):
                self.size=image.size
                return [(0,0,13,17)],None

        model=Detector()
        boxes,_=roi_propose(model,Image.new("RGB",(100,80)),(.1,.25,.9,.75))
        self.assertEqual(model.size,(80,40))
        self.assertEqual(boxes,[(10,20,23,37)])
        self.assertEqual(model.last_detection_scores,[.8])

    def test_reject_nonfinite_or_outside_region(self):
        for value in ("0,0,nan,1","0.8,0,0.2,1","0,0,1.1,1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_roi(value)

    def test_shared_frame_evidence_keeps_separate_crops_and_ids(self):
        class Classifier:
            def classifier_crop(self,image,box):
                return image.crop(box)

            def classify_crops(self,crops):
                return [(1,.9,"stain/discolouration") for crop in crops]

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"defects").mkdir()
            frame=np.zeros((60,80,3),dtype=np.uint8)
            rows=batch_first_evidence(Classifier(),root,frame,Image.fromarray(frame),8,"utc",
                                     [(1,(5,8,20,30)),(2,(25,8,40,30))])
            self.assertEqual(rows[1]["best_frame_image"],rows[2]["best_frame_image"])
            self.assertNotEqual(rows[1]["best_crop"],rows[2]["best_crop"])
            for row in rows.values():
                for key in ("best_crop","best_frame_image","best_overlay"):
                    self.assertTrue((root/row[key]).is_file())
