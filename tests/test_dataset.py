import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    assert_independent_test,
    discover_images,
    duplicate_groups,
    stratified_split,
    validate_dataset,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        for class_index, class_name in enumerate(CLASS_NAMES):
            folder = self.root / class_name
            folder.mkdir()
            for image_index in range(10):
                Image.new(
                    "RGB",
                    (12, 8),
                    color=(class_index * 40, image_index * 10, 0),
                ).save(folder / f"{image_index}.jpg")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_class_mapping_is_stable(self):
        self.assertEqual(CLASS_TO_INDEX, dict(zip(CLASS_NAMES, range(4))))

    def test_validate_reports_supported_classes_and_counts(self):
        report = validate_dataset(self.root)
        self.assertEqual(report["classes"], list(CLASS_NAMES))
        self.assertEqual(report["total"], 40)
        self.assertEqual(report["counts"], {name: 10 for name in CLASS_NAMES})

    def test_split_is_reproducible_and_stratified(self):
        images = discover_images(self.root)
        first = stratified_split(images, validation_fraction=0.2, seed=13)
        second = stratified_split(images, validation_fraction=0.2, seed=13)
        self.assertEqual(first, second)
        train_paths, train_labels, validation_paths, validation_labels = first
        self.assertEqual(len(train_paths), 32)
        self.assertEqual(len(validation_paths), 8)
        self.assertEqual(set(train_labels), set(range(4)))
        self.assertEqual(set(validation_labels), set(range(4)))
        self.assertFalse(set(train_paths) & set(validation_paths))

    def test_missing_dataset_is_reported_clearly(self):
        with self.assertRaisesRegex(FileNotFoundError, "Dataset directory does not exist"):
            discover_images(self.root / "missing")

    def test_missing_class_is_reported(self):
        (self.root / "plastic").rename(self.root / "plastic-missing")
        with self.assertRaisesRegex(ValueError, "Missing class directory 'plastic'"):
            discover_images(self.root)

    def test_exact_duplicates_are_reported(self):
        paths = discover_images(self.root)
        self.assertEqual(duplicate_groups(paths), [])
        duplicate = self.root / "plastic" / "copy.jpg"
        duplicate.write_bytes((self.root / "plastic" / "0.jpg").read_bytes())
        self.assertTrue(any(len(group) == 2 for group in duplicate_groups(discover_images(self.root))))

    def test_independent_test_rejects_same_file_content(self):
        source = self.root / "paper" / "0.jpg"
        copy = self.root / "cardboard" / "duplicate.jpg"
        copy.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "exact duplicates"):
            assert_independent_test(
                [source],
                [],
                [copy],
            )


if __name__ == "__main__":
    unittest.main()
