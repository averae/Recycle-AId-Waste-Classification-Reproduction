import unittest

import numpy as np

from src.dataset import CLASS_NAMES
from src.utils import load_config, set_random_seeds


class ReproducibilityTests(unittest.TestCase):
    def test_config_preserves_paper_hyperparameters_and_class_order(self):
        config = load_config("config.yaml")
        self.assertEqual(config["dataset"]["classes"], list(CLASS_NAMES))
        self.assertEqual(config["dataset"]["image_size"], [768, 1024])
        self.assertEqual(config["training"]["batch_size"], 32)
        self.assertEqual(config["training"]["learning_rate"], 0.001)
        self.assertEqual(config["training"]["epochs"], 50)
        self.assertEqual(config["training"]["seed"], config["project"]["seed"])

    def test_numpy_seed_repeats(self):
        set_random_seeds(7)
        first = np.random.random(4)
        set_random_seeds(7)
        np.testing.assert_array_equal(first, np.random.random(4))


if __name__ == "__main__":
    unittest.main()
