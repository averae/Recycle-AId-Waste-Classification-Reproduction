"""Validate a local TrashNet directory and report its class distribution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import discover_images, duplicate_groups, validate_dataset
from src.utils import load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="results/dataset_report.json")
    parser.add_argument("--skip-image-verification", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_dir = args.dataset_dir or config["dataset"]["directory"]
    try:
        report = validate_dataset(
            dataset_dir,
            verify_images=not args.skip_image_verification,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    report["exact_duplicate_groups"] = duplicate_groups(discover_images(dataset_dir))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
