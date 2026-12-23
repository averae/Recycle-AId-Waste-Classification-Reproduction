"""Compare verified paper results with locally produced experiment metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import write_json


def read_json(path: Path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    paper = read_json(results_dir / "published_results.json") or {}
    rows = []
    for architecture in ("resnet50", "resnet152"):
        external = read_json(results_dir / f"metrics_{architecture}_independent.json")
        validation = read_json(results_dir / f"metrics_{architecture}_validation.json")
        measured = external or validation
        rows.append(
            {
                "model": architecture,
                "status": "Measured" if measured else "Not yet run",
                "evaluation_set": (
                    measured["evaluation_set"] if measured else "Not yet run"
                ),
                "accuracy": measured["accuracy"] if measured else None,
                "macro_f1": measured["macro_f1"] if measured else None,
                "weighted_f1": measured["weighted_f1"] if measured else None,
                "per_class": measured["per_class"] if measured else None,
            }
        )
    comparison = {
        "paper": paper,
        "reproductions": rows,
        "interpretation": (
            "Validation results are not directly comparable to the paper's independent test "
            "results. An independently measured row is populated only when its metrics file exists."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "comparison.json", comparison)
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        fields = (
            "model",
            "status",
            "evaluation_set",
            "accuracy",
            "macro_f1",
            "weighted_f1",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    for row in rows:
        print(
            f"{row['model']}: {row['status']}"
            + (f" ({row['evaluation_set']})" if row["status"] == "Measured" else "")
        )


if __name__ == "__main__":
    main()
