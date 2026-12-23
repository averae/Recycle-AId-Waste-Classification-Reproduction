"""ImageNet transfer-learning classifiers for four waste categories."""

from __future__ import annotations


def build_model(
    architecture: str = "resnet50",
    image_size: tuple[int, int] = (768, 1024),
    num_classes: int = 4,
    weights: str | None = "imagenet",
    freeze_backbone: bool = False,
    fine_tune_at: int | None = None,
):
    """Build ResNet-50 or ResNet-152 with the paper's replacement classifier."""
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required to build models. Install requirements.txt first."
        ) from error
    constructors = {
        "resnet50": tf.keras.applications.ResNet50,
        "resnet152": tf.keras.applications.ResNet152,
    }
    key = architecture.lower()
    if key not in constructors:
        raise ValueError(f"architecture must be one of {', '.join(constructors)}")
    if num_classes != 4:
        raise ValueError("This reproduction uses exactly four classes.")
    height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")

    backbone = constructors[key](
        include_top=False,
        weights=weights,
        input_shape=(height, width, 3),
    )
    if fine_tune_at is not None and not 0 <= fine_tune_at < len(backbone.layers):
        raise ValueError("fine_tune_at must be a valid backbone layer index.")
    backbone.trainable = not freeze_backbone
    if fine_tune_at is not None and not freeze_backbone:
        for layer in backbone.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=(height, width, 3), name="image")
    features = backbone(inputs, training=not freeze_backbone)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.Dense(512, activation="relu", name="dense_512")(features)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(
        features
    )
    return tf.keras.Model(inputs, outputs, name=f"{key}_waste_classifier")
