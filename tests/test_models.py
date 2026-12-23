import unittest

try:
    import tensorflow as tf
except ImportError:
    tf = None

from src.models import build_model


@unittest.skipIf(tf is None, "TensorFlow is not installed in this test environment")
class ModelTests(unittest.TestCase):
    def test_resnet_output_shape(self):
        model = build_model(
            architecture="resnet50",
            image_size=(32, 32),
            weights=None,
            freeze_backbone=True,
        )
        self.assertEqual(model.output_shape, (None, 4))


if __name__ == "__main__":
    unittest.main()
