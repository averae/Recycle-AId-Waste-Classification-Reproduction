import unittest

from src.evaluate import calculate_metrics


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix(self):
        metrics = calculate_metrics(
            [0, 0, 1, 1, 2, 2, 3, 3],
            [0, 1, 1, 1, 2, 0, 3, 3],
        )
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion_matrix"], [
            [1, 1, 0, 0],
            [0, 2, 0, 0],
            [1, 0, 1, 0],
            [0, 0, 0, 2],
        ])
        self.assertAlmostEqual(metrics["per_class"]["cardboard"]["precision"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["cardboard"]["recall"], 0.5)
        self.assertGreaterEqual(metrics["macro_f1"], 0)
        self.assertGreaterEqual(metrics["weighted_f1"], 0)


if __name__ == "__main__":
    unittest.main()
