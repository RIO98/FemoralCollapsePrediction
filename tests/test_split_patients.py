import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.split_patients import build_patient_folds, extract_patient_id


class TestSplitPatients(unittest.TestCase):
    def test_extract_patient_id_strips_only_side_suffix(self):
        self.assertEqual(extract_patient_id("M_1_L"), "M_1")
        self.assertEqual(extract_patient_id("M_1_R"), "M_1")
        self.assertEqual(extract_patient_id("M_10_L"), "M_10")
        self.assertEqual(extract_patient_id("M_100_right"), "M_100")
        self.assertEqual(extract_patient_id("P0042"), "P0042")

    def test_no_prefix_collision_or_bilateral_leakage(self):
        # Deliberately include IDs that collide under naive str.startswith matching.
        samples = [
            "M_1_L", "M_1_R",
            "M_10_L", "M_10_R",
            "M_100_L", "M_100_R",
            "M_2_L", "M_20_L",
            "M_3_L", "M_3_R",
            "M_4_L", "M_5_L",
            "M_6_L", "M_7_L",
            "M_8_L", "M_9_L",
        ]
        folds = build_patient_folds(samples, n_folds=5, val_ratio=0.2, seed=42)
        self.assertEqual(len(folds), 5)

        seen_test_samples = []
        for train_ids, val_ids, test_ids in folds:
            tr_s, va_s, te_s = set(train_ids), set(val_ids), set(test_ids)
            self.assertTrue(tr_s.isdisjoint(va_s))
            self.assertTrue(tr_s.isdisjoint(te_s))
            self.assertTrue(va_s.isdisjoint(te_s))

            tr_p = {extract_patient_id(x) for x in train_ids}
            va_p = {extract_patient_id(x) for x in val_ids}
            te_p = {extract_patient_id(x) for x in test_ids}
            self.assertTrue(tr_p.isdisjoint(va_p))
            self.assertTrue(tr_p.isdisjoint(te_p))
            self.assertTrue(va_p.isdisjoint(te_p))

            # Bilateral hips of the same patient must stay in the same split.
            self.assertEqual(tr_s | va_s | te_s, set(samples))
            seen_test_samples.extend(test_ids)

        self.assertEqual(sorted(seen_test_samples), sorted(samples))


if __name__ == "__main__":
    unittest.main()
