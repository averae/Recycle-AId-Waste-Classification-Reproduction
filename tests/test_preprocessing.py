import unittest

import numpy as np

from src.preprocessing import preprocess_image


class PreprocessingTests(unittest.TestCase):
    def test_resizes_rgb_image_and_applies_resnet_preprocessing(self):
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        processed = preprocess_image(image, image_size=(16, 20), architecture="resnet50")
        self.assertEqual(processed.shape, (16, 20, 3))
        self.assertEqual(processed.dtype, np.float32)
        np.testing.assert_allclose(processed[0, 0], [-103.939, -116.779, -123.68])

    def test_rejects_unknown_architecture(self):
        with self.assertRaisesRegex(ValueError, "Unsupported architecture"):
            preprocess_image(np.zeros((2, 2, 3), dtype=np.uint8), architecture="other")

    def test_rejects_invalid_image_dimensions(self):
        with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
            preprocess_image(np.zeros((2, 2, 3), dtype=np.uint8), image_size=(0, 2))


if __name__ == "__main__":
    unittest.main()
