"""Publication-oriented plots for experiment histories and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence


def plot_training_curves(history: Mapping[str, Sequence[float]], output_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for metric, axis, title in (
        ("accuracy", axes[0], "Accuracy"),
        ("loss", axes[1], "Loss"),
    ):
        for key, label in ((metric, "Training"), (f"val_{metric}", "Validation")):
            if key in history:
                axis.plot(history[key], label=label)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(title)
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_confusion_matrix(
    matrix, class_names: Sequence[str], output_path: str | Path
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        ax=axis,
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Confusion matrix")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_model_comparison(
    results: Mapping[str, Mapping[str, float]], output_path: str | Path
) -> None:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = ("accuracy", "macro_f1", "weighted_f1")
    names = list(results)
    figure, axis = plt.subplots(figsize=(8, 5))
    width = 0.8 / len(metrics)
    x = list(range(len(names)))
    for index, metric in enumerate(metrics):
        values = [results[name].get(metric) for name in names]
        bars_x = [value + (index - (len(metrics) - 1) / 2) * width for value in x]
        axis.bar(bars_x, [value or 0 for value in values], width, label=metric)
    axis.set_xticks(x, names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Model comparison")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
