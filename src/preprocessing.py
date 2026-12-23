"""Image decoding and memory-efficient tf.data input pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _resnet_preprocess_numpy(image: np.ndarray) -> np.ndarray:
    """Keras ResNet Caffe preprocessing, available without importing TensorFlow."""
    image = image.astype(np.float32, copy=False)
    image = image[..., ::-1]
    return image - np.array([103.939, 116.779, 123.68], dtype=np.float32)


def preprocess_image(
    image: np.ndarray,
    image_size: tuple[int, int] = (768, 1024),
    architecture: str = "resnet50",
) -> np.ndarray:
    """Resize an RGB uint8 image to (height, width) and apply ResNet preprocessing."""
    from PIL import Image

    if architecture.lower() not in {"resnet50", "resnet152"}:
        raise ValueError(f"Unsupported architecture: {architecture}")
    height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError("Expected an H×W×3 RGB or H×W×4 image.")
    rgb = np.asarray(
        Image.fromarray(image.astype(np.uint8)).convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    return _resnet_preprocess_numpy(rgb)


def make_tf_dataset(
    paths: Sequence[str | Path],
    labels: Sequence[int],
    image_size: tuple[int, int],
    batch_size: int,
    architecture: str,
    shuffle: bool = False,
    seed: int = 42,
):
    """Decode and preprocess images lazily, without loading the dataset into RAM."""
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for model training. Install requirements.txt first."
        ) from error
    if not paths or len(paths) != len(labels):
        raise ValueError("paths and labels must have the same nonzero length.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    preprocess = tf.keras.applications.resnet.preprocess_input
    path_values = [str(Path(path)) for path in paths]
    dataset = tf.data.Dataset.from_tensor_slices((path_values, labels))
    if shuffle:
        dataset = dataset.shuffle(len(path_values), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size, antialias=True)
        image = preprocess(image)
        return image, tf.cast(label, tf.int32)

    options = tf.data.Options()
    options.experimental_deterministic = True
    return (
        dataset.with_options(options)
        .map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
