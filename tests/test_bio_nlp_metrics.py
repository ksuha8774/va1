"""Оценка требует совпадения и типа сущности, и границ фрагмента."""
import unittest
from scripts.evaluate_bio_nlp import score


class BioMetricTests(unittest.TestCase):
    def test_wrong_type_and_wrong_boundary_are_both_errors(self):
        rows = [
            {"expected": [("A", 0, 3)], "predicted": [("B", 0, 3)], "needs_review": False, "suggestions": []},
            {"expected": [("A", 0, 3)], "predicted": [("A", 0, 4)], "needs_review": False, "suggestions": []},
            {"expected": [("A", 0, 3)], "predicted": [("A", 0, 3)], "needs_review": True, "suggestions": [1]},
        ]
        result = score(rows)
        self.assertEqual((result["true_positive"], result["false_positive"], result["false_negative"]), (1, 2, 2))
        self.assertEqual(result["fully_correct"], 1)
        self.assertAlmostEqual(result["f1"], 1 / 3, places=6)
        self.assertEqual(result["review_phrases"], 1)

    def test_suggestion_does_not_count_as_a_detected_entity(self):
        result = score([{"expected": [("PART", 0, 6)], "predicted": [], "needs_review": True, "suggestions": [1]}])
        self.assertEqual(result["false_negative"], 1)
        self.assertEqual(result["true_positive"], 0)
        self.assertEqual(result["f1"], 0)


if __name__ == "__main__":
    unittest.main()
