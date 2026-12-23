"""Compare verified paper results with locally produced experiment metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import write_json
from src.visualization import plot_model_comparison
from src.dataset import CLASS_NAMES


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
    architectures = ("resnet50", "resnet152")
    available = {
        architecture: {
            protocol: read_json(results_dir / f"metrics_{architecture}_{protocol}.json")
            for protocol in ("independent", "validation")
        }
        for architecture in architectures
    }
    common_protocols = [
        protocol
        for protocol in ("independent", "validation")
        if all(available[architecture][protocol] for architecture in architectures)
    ]

    def manifests_match(protocol: str) -> bool:
        manifests = [
            available[architecture][protocol].get("evaluation_manifest_sha256")
            for architecture in architectures
        ]
        return all(manifest is not None for manifest in manifests) and len(set(manifests)) == 1

    common_protocol = next(
        (protocol for protocol in common_protocols if manifests_match(protocol)),
        common_protocols[0] if common_protocols else None,
    )
    selected = {
        architecture: (
            available[architecture][common_protocol]
            if common_protocol
            else available[architecture]["independent"]
            or available[architecture]["validation"]
        )
        for architecture in architectures
    }
    comparable = bool(
        common_protocol
        and all(
            selected[architecture].get("evaluation_manifest_sha256") is not None
            and selected[architecture].get("evaluation_manifest_sha256")
            == selected[architectures[0]].get("evaluation_manifest_sha256")
            for architecture in architectures
        )
    )
    rows = []
    for architecture in architectures:
        measured = selected[architecture]
        status = "Not yet run" if not measured else "Measured"
        if measured and not comparable:
            status = "Measured; held-out set does not match counterpart"
        rows.append(
            {
                "model": architecture,
                "status": status,
                "evaluation_set": (
                    measured["evaluation_set"] if measured else "Not yet run"
                ),
                "accuracy": measured["accuracy"] if measured else None,
                "macro_f1": measured["macro_f1"] if measured else None,
                "weighted_f1": measured["weighted_f1"] if measured else None,
                "per_class": measured.get("per_class") if measured else None,
            }
        )
    comparison = {
        "paper": paper,
        "reproductions": rows,
        "interpretation": (
            "A model comparison is plotted only when both architectures have results for the same "
            "evaluation protocol and identical evaluation manifests. Validation is not the paper's "
            "independent test. Missing experiments remain Not yet run."
        ),
        "models_comparable_on_same_holdout": comparable,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "comparison.json", comparison)
    class_fields = [
        field
        for class_name in CLASS_NAMES
        for field in (
            f"precision_{class_name}",
            f"recall_{class_name}",
            f"f1_{class_name}",
            f"accuracy_{class_name}",
            f"support_{class_name}",
            f"published_precision_percent_{class_name}",
        )
    ]
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        fields = (
            "model",
            "status",
            "evaluation_set",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            *class_fields,
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        published_row = {
            "model": "Published proposed model (architecture unassigned)",
            "status": "Published",
            "evaluation_set": "Not specified in indexed abstract",
        }
        for class_name, value in paper.get("reported_precision_percent", {}).items():
            published_row[f"published_precision_percent_{class_name}"] = value
        writer.writerow(published_row)
        for row in rows:
            csv_row = {key: row.get(key) for key in fields}
            for class_name, class_metrics in (row["per_class"] or {}).items():
                csv_row[f"precision_{class_name}"] = class_metrics["precision"]
                csv_row[f"recall_{class_name}"] = class_metrics["recall"]
                csv_row[f"f1_{class_name}"] = class_metrics["f1_score"]
                csv_row[f"accuracy_{class_name}"] = class_metrics["accuracy"]
                csv_row[f"support_{class_name}"] = class_metrics["support"]
            writer.writerow(csv_row)
    measured_scores = {
        row["model"]: {
            "accuracy": row["accuracy"],
            "macro_f1": row["macro_f1"],
            "weighted_f1": row["weighted_f1"],
        }
        for row in rows
        if row["status"] == "Measured" and comparable
    }
    if measured_scores:
        plot_model_comparison(measured_scores, output_dir / "model_comparison.png")
    else:
        stale_chart = output_dir / "model_comparison.png"
        if stale_chart.exists():
            stale_chart.unlink()
    for row in rows:
        print(
            f"{row['model']}: {row['status']}"
            + (f" ({row['evaluation_set']})" if row["status"] == "Measured" else "")
        )


if __name__ == "__main__":
    main()
