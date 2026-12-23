"""TrashNet discovery, validation, stratified splitting, and leakage checks."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import train_test_split


CLASS_NAMES = ("cardboard", "metal", "paper", "plastic")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_images(dataset_dir: str | Path) -> dict[str, list[Path]]:
    """Find the four supported class folders in a TrashNet-style directory."""
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {root}. See data/README.md for setup."
        )

    folders: dict[str, Path] = {}
    for class_name in CLASS_NAMES:
        direct = root / class_name
        candidates = [direct] if direct.is_dir() else [
            path for path in root.rglob(class_name) if path.is_dir()
        ]
        if len(candidates) != 1:
            if not candidates:
                raise ValueError(
                    f"Missing class directory '{class_name}' under {root}; "
                    f"expected classes: {', '.join(CLASS_NAMES)}"
                )
            raise ValueError(
                f"Found multiple '{class_name}' directories under {root}; "
                "pass the directory containing the intended dataset."
            )
        folders[class_name] = candidates[0]

    return {
        class_name: sorted(
            path
            for path in folders[class_name].rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for class_name in CLASS_NAMES
    }


def validate_dataset(dataset_dir: str | Path, verify_images: bool = True) -> dict:
    """Return class counts and invalid-file details, raising on unusable data."""
    images = discover_images(dataset_dir)
    corrupt: list[str] = []
    counts: dict[str, int] = {}
    for class_name, paths in images.items():
        valid = []
        for path in paths:
            if verify_images:
                try:
                    from PIL import Image

                    with Image.open(path) as image:
                        image.verify()
                except (OSError, ValueError):
                    corrupt.append(str(path))
                    continue
            valid.append(path)
        counts[class_name] = len(valid)
    if any(count == 0 for count in counts.values()):
        raise ValueError(f"Every class must contain at least one readable image: {counts}")
    return {
        "dataset_dir": str(Path(dataset_dir).expanduser().resolve()),
        "classes": list(CLASS_NAMES),
        "class_to_index": CLASS_TO_INDEX,
        "counts": counts,
        "total": sum(counts.values()),
        "corrupt_images": corrupt,
    }


def stratified_split(
    images_by_class: dict[str, Iterable[Path]],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[int], list[Path], list[int]]:
    """Create one reproducible, stratified training/validation split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")
    paths: list[Path] = []
    labels: list[int] = []
    for class_name in CLASS_NAMES:
        class_paths = list(images_by_class.get(class_name, ()))
        if len(class_paths) < 2:
            raise ValueError(f"Class '{class_name}' needs at least two images to split.")
        paths.extend(class_paths)
        labels.extend([CLASS_TO_INDEX[class_name]] * len(class_paths))
    if set(images_by_class) - set(CLASS_NAMES):
        raise ValueError(f"Only these classes are supported: {', '.join(CLASS_NAMES)}")
    train_paths, validation_paths, train_labels, validation_labels = train_test_split(
        paths,
        labels,
        test_size=validation_fraction,
        random_state=seed,
        stratify=labels,
    )
    return (
        list(train_paths),
        [int(label) for label in train_labels],
        list(validation_paths),
        [int(label) for label in validation_labels],
    )


def class_distribution(labels: Iterable[int]) -> dict[str, int]:
    counts = Counter(int(label) for label in labels)
    return {name: counts.get(index, 0) for index, name in enumerate(CLASS_NAMES)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_independent_test(
    training_paths: Iterable[Path],
    validation_paths: Iterable[Path],
    test_paths: Iterable[Path],
) -> None:
    """Reject path overlap and exact-content duplicates across data partitions."""
    protected = {Path(path).resolve() for path in (*training_paths, *validation_paths)}
    test = {Path(path).resolve() for path in test_paths}
    overlap = protected & test
    if overlap:
        raise ValueError(f"Independent test data overlaps training/validation paths: {overlap}")

    protected_hashes: dict[str, Path] = {}
    for path in protected:
        digest = _sha256(path)
        protected_hashes.setdefault(digest, path)
    duplicates: list[tuple[Path, Path]] = []
    for test_path in test:
        source = protected_hashes.get(_sha256(test_path))
        if source is not None:
            duplicates.append((source, test_path))
    if duplicates:
        example = duplicates[0]
        raise ValueError(
            "Independent test data contains exact duplicates of training/validation images; "
            f"example: {example[0]} == {example[1]}"
        )


def duplicate_groups(images_by_class: dict[str, Iterable[Path]]) -> list[list[str]]:
    """Find exact duplicate files using streaming SHA-256 hashes."""
    seen: dict[str, list[str]] = defaultdict(list)
    for paths in images_by_class.values():
        for path in paths:
            seen[_sha256(Path(path))].append(str(path))
    return [paths for paths in seen.values() if len(paths) > 1]
