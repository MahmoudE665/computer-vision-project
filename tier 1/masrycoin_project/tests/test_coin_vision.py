import unittest

from coin_vision import classify_coin, summarize_detections, CoinDetection


class ClassificationTests(unittest.TestCase):
    def test_bimetallic_coin_is_classified_as_one_pound(self):
        label, confidence, _ = classify_coin(25.0, True, 40.0)
        self.assertEqual(label, "1 Egyptian Pound")
        self.assertGreater(confidence, 0.5)

    def test_small_coin_matches_25_piastres(self):
        label, _, _ = classify_coin(21.0, False, 4.0)
        self.assertEqual(label, "25 Piastres")

    def test_large_single_metal_coin_matches_50_piastres(self):
        label, _, _ = classify_coin(25.0, False, 4.0)
        self.assertEqual(label, "50 Piastres")

    def test_out_of_range_coin_needs_review(self):
        label, _, _ = classify_coin(31.0, False, 4.0)
        self.assertEqual(label, "Needs Review")

    def test_summary_calculates_total(self):
        sample = [
            CoinDetection(1, 10, 10, 40, 21.0, "25 Piastres", 0.8, "test"),
            CoinDetection(2, 80, 10, 50, 25.0, "50 Piastres", 0.8, "test"),
            CoinDetection(3, 150, 10, 50, 25.0, "1 Egyptian Pound", 0.8, "test"),
        ]
        result = summarize_detections(sample)
        self.assertEqual(result["coin_count"], 3)
        self.assertAlmostEqual(result["total"], 1.75)


if __name__ == "__main__":
    unittest.main()
