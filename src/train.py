"""Reproducible, command-line training for the paper's two ResNet models."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

from src.dataset import CLASS_NAMES, discover_images, stratified_split, validate_dataset
from src.models import build_model
from src.preprocessing import make_tf_dataset
from src.utils import load_config, runtime_metadata, set_random_seeds, write_json
from src.visualization import plot_training_curves


def train_experiment(
    dataset_dir: str | Path,
    architecture: str,
    config: dict[str, Any],
    output_dir: str | Path,
    *,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    epochs: int | None = None,
    image_size: tuple[int, int] | None = None,
    seed: int | None = None,
    max_samples_per_class: int | None = None,
):
    """Train one model and save its best checkpoint, full model, history, and split."""
    if not Path(dataset_dir).expanduser().is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}. See data/README.md for setup."
        )
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required for training. Install dependencies from requirements.txt."
        ) from error

    training = config["training"]
    dataset_config = config["dataset"]
    model_config = config["model"]
    selected_seed = int(seed if seed is not None else training["seed"])
    selected_batch_size = int(
        batch_size if batch_size is not None else training["batch_size"]
    )
    selected_learning_rate = float(
        learning_rate if learning_rate is not None else training["learning_rate"]
    )
    selected_epochs = int(epochs if epochs is not None else training["epochs"])
    selected_image_size = tuple(
        image_size if image_size is not None else dataset_config["image_size"]
    )
    if selected_epochs <= 0 or selected_learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive.")
    if selected_batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    set_random_seeds(selected_seed)
    dataset_report = validate_dataset(
        dataset_dir,
        verify_images=bool(dataset_config.get("verify_images", True)),
    )
    corrupt_images = {Path(path).resolve() for path in dataset_report["corrupt_images"]}
    images_by_class = discover_images(dataset_dir)
    images_by_class = {
        class_name: [path for path in paths if path.resolve() not in corrupt_images]
        for class_name, paths in images_by_class.items()
    }
    if max_samples_per_class is not None:
        if max_samples_per_class < 2:
            raise ValueError("max_samples_per_class must be at least two.")
        sampler = random.Random(selected_seed)
        images_by_class = {
            class_name: sorted(
                sampler.sample(paths, max_samples_per_class)
                if len(paths) > max_samples_per_class
                else paths
            )
            for class_name, paths in images_by_class.items()
        }
    train_paths, train_labels, validation_paths, validation_labels = stratified_split(
        images_by_class,
        validation_fraction=float(dataset_config["validation_fraction"]),
        seed=selected_seed,
    )
    train_data = make_tf_dataset(
        train_paths,
        train_labels,
        selected_image_size,
        selected_batch_size,
        architecture,
        shuffle=True,
        seed=selected_seed,
    )
    validation_data = make_tf_dataset(
        validation_paths,
        validation_labels,
        selected_image_size,
        selected_batch_size,
        architecture,
    )

    freeze_backbone = bool(model_config.get("freeze_backbone", False))
    model = build_model(
        architecture=architecture,
        image_size=selected_image_size,
        num_classes=len(CLASS_NAMES),
        weights=model_config.get("weights", "imagenet"),
        freeze_backbone=freeze_backbone,
        fine_tune_at=model_config.get("fine_tune_at"),
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=selected_learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(output / "history.csv"),
    ]
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=selected_epochs,
        callbacks=callbacks,
    )
    model.save(output / "final_model.keras")
    plot_training_curves(history.history, output / "training_curves.png")

    split_path = output / "split.csv"
    with split_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "label", "split"))
        writer.writerows(
            (str(path), label, "train") for path, label in zip(train_paths, train_labels)
        )
        writer.writerows(
            (str(path), label, "validation")
            for path, label in zip(validation_paths, validation_labels)
        )
    experiment = {
        "architecture": architecture,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "corrupt_images_excluded": len(corrupt_images),
        "class_names": list(CLASS_NAMES),
        "batch_size": selected_batch_size,
        "learning_rate": selected_learning_rate,
        "epochs": selected_epochs,
        "image_size_height_width": list(selected_image_size),
        "seed": selected_seed,
        "validation_fraction": float(dataset_config["validation_fraction"]),
        "weights": model_config.get("weights", "imagenet"),
        "freeze_backbone": freeze_backbone,
        "fine_tune_at": model_config.get("fine_tune_at"),
        "backbone_trainability_note": (
            "Backbone is trainable by default; this is an implementation assumption "
            "because the paper does not specify frozen layers or a fine-tuning schedule."
        ),
        "runtime": runtime_metadata(),
        "best_checkpoint": str(checkpoint_path),
        "final_model": str(output / "final_model.keras"),
        "history_csv": str(output / "history.csv"),
        "split_csv": str(split_path),
        "training_rows": len(train_paths),
        "validation_rows": len(validation_paths),
        "max_samples_per_class": max_samples_per_class,
        "final_epoch_metrics": {
            key: values[-1] for key, values in history.history.items() if values
        },
    }
    write_json(output / "experiment.json", experiment)
    return model, history, experiment


def _arguments(default_architecture: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration.")
    parser.add_argument("--dataset-dir", help="Directory containing the four class folders.")
    parser.add_argument(
        "--architecture",
        choices=("resnet50", "resnet152"),
        default=default_architecture,
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        help="Target image dimensions (default: 768 1024).",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        help="Optional deterministic subset for smoke tests; do not use for paper runs.",
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.architecture is None:
        parser.error("--architecture is required.")
    return args


def main(default_architecture: str | None = None) -> None:
    args = _arguments(default_architecture)
    config = load_config(args.config)
    dataset_dir = args.dataset_dir or config["dataset"]["directory"]
    output_dir = args.output_dir or str(Path(config["results"]["directory"]) / args.architecture)
    try:
        train_experiment(
            dataset_dir=dataset_dir,
            architecture=args.architecture,
            config=config,
            output_dir=output_dir,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            image_size=tuple(args.image_size) if args.image_size else None,
            seed=args.seed,
            max_samples_per_class=args.max_samples_per_class,
        )
    except FileNotFoundError as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"Training finished. Outputs: {Path(output_dir).resolve()}")


if __name__ == "__main__":
    main()
