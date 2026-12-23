import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.results = self.root / "results"
        self.output = self.root / "output"
        self.results.mkdir()
        (self.results / "published_results.json").write_text(
            json.dumps({"reported_precision_percent": {"metal": 87.1}}),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_model_results(self, second_manifest):
        for architecture, manifest in (
            ("resnet50", "same-manifest"),
            ("resnet152", second_manifest),
        ):
            result = {
                "evaluation_set": "validation",
                "evaluation_manifest_sha256": manifest,
                "accuracy": 0.8,
                "macro_f1": 0.7,
                "weighted_f1": 0.75,
                "per_class": {},
            }
            (self.results / f"metrics_{architecture}_validation.json").write_text(
                json.dumps(result),
                encoding="utf-8",
            )

    def run_comparison(self):
        return subprocess.run(
            [
                sys.executable,
                "scripts/compare_results.py",
                "--results-dir",
                str(self.results),
                "--output-dir",
                str(self.output),
            ],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

    def test_comparison_requires_matching_holdout_and_exports_paper_values(self):
        self.write_model_results("different-manifest")
        self.output.mkdir()
        stale_chart = self.output / "model_comparison.png"
        stale_chart.write_bytes(b"old chart")
        self.run_comparison()

        comparison = json.loads((self.output / "comparison.json").read_text())
        self.assertFalse(comparison["models_comparable_on_same_holdout"])
        self.assertFalse(stale_chart.exists())
        with (self.output / "comparison.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["published_precision_percent_metal"], "87.1")
        self.assertIn("held-out set does not match", rows[1]["status"])

    def test_comparison_chart_is_created_for_identical_manifests(self):
        self.write_model_results("same-manifest")
        self.run_comparison()

        comparison = json.loads((self.output / "comparison.json").read_text())
        self.assertTrue(comparison["models_comparable_on_same_holdout"])
        self.assertTrue((self.output / "model_comparison.png").is_file())


if __name__ == "__main__":
    unittest.main()
