"""Evaluation metrics and held-out dataset evaluation utilities."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    assert_independent_test,
    class_distribution,
    discover_images,
    stratified_split,
    validate_dataset,
)
from src.preprocessing import make_tf_dataset
from src.utils import load_config, runtime_metadata, write_json
from src.visualization import plot_confusion_matrix


def calculate_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: tuple[str, ...] | list[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Calculate overall, per-class, macro, and weighted classification metrics."""
    labels = list(range(len(class_names)))
    per_precision, per_recall, per_f1, supports = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(per_precision[index]),
            "recall": float(per_recall[index]),
            "f1_score": float(per_f1[index]),
            "support": int(supports[index]),
            "accuracy": (
                float(matrix[index, index] / matrix[index].sum())
                if matrix[index].sum()
                else 0.0
            ),
        }
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "class_names": list(class_names),
    }


def save_metrics(metrics: dict[str, Any], json_path: str | Path, csv_path: str | Path) -> None:
    write_json(json_path, metrics)
    output = Path(csv_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        fields = ("class", "precision", "recall", "f1_score", "support", "accuracy")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for class_name, values in metrics["per_class"].items():
            writer.writerow({"class": class_name, **values})
        writer.writerow(
            {
                "class": "overall",
                "precision": "",
                "recall": "",
                "f1_score": metrics["macro_f1"],
                "support": sum(v["support"] for v in metrics["per_class"].values()),
                "accuracy": metrics["accuracy"],
            }
        )
        writer.writerow(
            {
                "class": "weighted_average",
                "precision": "",
                "recall": "",
                "f1_score": metrics["weighted_f1"],
                "support": sum(v["support"] for v in metrics["per_class"].values()),
                "accuracy": "",
            }
        )


def evaluate_experiment(
    model_path: str | Path,
    dataset_dir: str | Path,
    architecture: str,
    config: dict[str, Any],
    output_dir: str | Path,
    evaluation_set: str = "validation",
    seed: int | None = None,
    require_100_per_class: bool = False,
    batch_size: int | None = None,
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate an existing model on validation data or an external test directory."""
    if not Path(dataset_dir).expanduser().is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}. See data/README.md for setup."
        )
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required to load a model. Install requirements.txt first."
        ) from error
    if evaluation_set not in {"validation", "independent"}:
        raise ValueError("evaluation_set must be 'validation' or 'independent'.")
    selected_seed = int(seed if seed is not None else config["training"]["seed"])
    dataset_config = config["dataset"]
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
    saved_split = Path(model_path).resolve().parent / "split.csv"
    train_paths: list[Path] = []
    validation_paths: list[Path] = []
    validation_labels: list[int] = []
    if saved_split.is_file():
        with saved_split.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["split"] == "train":
                    train_paths.append(Path(row["path"]))
                elif row["split"] == "validation":
                    validation_paths.append(Path(row["path"]))
                    validation_labels.append(int(row["label"]))
    if evaluation_set == "validation":
        if validation_paths:
            paths, labels = validation_paths, validation_labels
        else:
            _, _, paths, labels = stratified_split(
                images_by_class,
                validation_fraction=float(dataset_config["validation_fraction"]),
                seed=selected_seed,
            )
    else:
        paths = []
        labels = []
        for class_name in CLASS_NAMES:
            class_paths = images_by_class[class_name]
            paths.extend(class_paths)
            labels.extend([CLASS_TO_INDEX[class_name]] * len(class_paths))
    if evaluation_set == "independent":
        training_dir = config["dataset"].get("directory")
        training_images = discover_images(training_dir) if training_dir else {}
        if not train_paths and training_images:
            train_paths = [path for group in training_images.values() for path in group]
        if not validation_paths and training_images:
            _, _, validation_paths, _ = stratified_split(
                training_images,
                validation_fraction=float(dataset_config["validation_fraction"]),
                seed=selected_seed,
            )
        if train_paths:
            assert_independent_test(train_paths, validation_paths, paths)
        distribution = class_distribution(labels)
        if require_100_per_class and any(distribution[name] != 100 for name in CLASS_NAMES):
            raise ValueError(
                "Independent test mode requires exactly 100 images per class; "
                f"found {distribution}."
            )

    selected_batch_size = int(batch_size or config["training"]["batch_size"])
    selected_image_size = tuple(image_size or dataset_config["image_size"])
    model = tf.keras.models.load_model(model_path, compile=False)
    if tuple(model.input_shape[1:3]) != selected_image_size:
        raise ValueError(
            f"Model expects image size {tuple(model.input_shape[1:3])}, "
            f"but evaluation requested {selected_image_size}."
        )
    dataset = make_tf_dataset(
        paths,
        labels,
        selected_image_size,
        selected_batch_size,
        architecture,
    )
    predictions: list[int] = []
    actual: list[int] = []
    for images, batch_labels in dataset:
        probabilities = model(images, training=False)
        predictions.extend(np.argmax(probabilities.numpy(), axis=1).tolist())
        actual.extend(batch_labels.numpy().tolist())
    metrics = calculate_metrics(actual, predictions)
    metrics.update(
        {
            "architecture": architecture,
            "evaluation_set": evaluation_set,
            "dataset_dir": str(Path(dataset_dir).resolve()),
            "model_path": str(Path(model_path).resolve()),
            "seed": selected_seed,
            "runtime": runtime_metadata(),
            "test_class_distribution": class_distribution(actual),
            "evaluated_examples": len(actual),
            "evaluation_manifest_sha256": hashlib.sha256(
                "\n".join(
                    f"{Path(path).resolve()}\t{label}" for path, label in zip(paths, labels)
                ).encode("utf-8")
            ).hexdigest(),
            "independent_test_images_per_class": 100
            if evaluation_set == "independent"
            and all(class_distribution(actual)[name] == 100 for name in CLASS_NAMES)
            else None,
        }
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    basename = f"metrics_{architecture}_{evaluation_set}"
    save_metrics(metrics, output / f"{basename}.json", output / f"{basename}.csv")
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        CLASS_NAMES,
        output / f"confusion_{architecture}_{evaluation_set}.png",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--architecture", choices=("resnet50", "resnet152"), required=True)
    parser.add_argument("--model-path", required=True, help="Path to a saved .keras model.")
    parser.add_argument("--dataset-dir", help="Validation or external test dataset directory.")
    parser.add_argument(
        "--evaluation-set",
        choices=("validation", "independent"),
        default="validation",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        help="Target image dimensions (defaults to the model's training configuration).",
    )
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--require-100-per-class",
        action="store_true",
        help="Reject independent test datasets unless each class has exactly 100 images.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    training_record = Path(args.model_path).resolve().parent / "experiment.json"
    if training_record.is_file():
        import json

        with training_record.open(encoding="utf-8") as file:
            experiment = json.load(file)
        config["dataset"]["directory"] = experiment.get(
            "dataset_dir", config["dataset"]["directory"]
        )
        config["training"]["batch_size"] = experiment.get(
            "batch_size", config["training"]["batch_size"]
        )
        config["dataset"]["image_size"] = experiment.get(
            "image_size_height_width", config["dataset"]["image_size"]
        )
        config["training"]["seed"] = experiment.get("seed", config["training"]["seed"])
    dataset_dir = args.dataset_dir or config["dataset"]["directory"]
    try:
        evaluate_experiment(
            model_path=args.model_path,
            dataset_dir=dataset_dir,
            architecture=args.architecture,
            config=config,
            output_dir=args.output_dir or config["results"]["directory"],
            evaluation_set=args.evaluation_set,
            seed=args.seed,
            require_100_per_class=args.require_100_per_class,
            batch_size=args.batch_size,
            image_size=tuple(args.image_size) if args.image_size else None,
        )
    except FileNotFoundError as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"Evaluation complete. Results: {Path(args.output_dir or config['results']['directory']).resolve()}")


if __name__ == "__main__":
    main()
