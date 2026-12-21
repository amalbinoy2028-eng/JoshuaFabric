import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_phone_events import score


class PhoneEventScoreTests(unittest.TestCase):
    def test_duplicate_alert_and_clean_alert_both_count_as_false(self):
        events=[{"event_id":i,"alert_frame":f,"category":"stain"} for i,f in [(1,0),(2,1),(3,3)]]
        obs=[{"frame":f,"tracks":[{"event_id":i,"box":[1,1,4,4]}]} for i,f in [(1,0),(2,1),(3,3)]]
        labels={"exhaustive":True,"clean_intervals":[[3,10]],"clean_seconds":2,
                "defects":[{"id":"one","category":"stain",
                            "boxes":{"0":[1,1,4,4],"1":[1,1,4,4]}}]}
        result=score(events,obs,labels)
        self.assertEqual(result["matched_events"],1)
        self.assertEqual(result["false_events"],2)
        self.assertEqual(result["duplicate_events"],1)
        self.assertEqual(result["false_events_started_in_clean"],1)

    def test_nonexhaustive_clip_is_rejected(self):
        with self.assertRaises(ValueError):
            score([],[],{"exhaustive":False})
