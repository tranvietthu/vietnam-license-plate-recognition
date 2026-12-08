import json
from pathlib import Path


def generate_report():
    dataset_path = Path("reports/dataset_report.json")

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    report = {
        "dataset": {
            "train_images": dataset["splits"]["train"]["total_images"],
            "validation_images": dataset["splits"]["valid"]["total_images"],
            "test_images": dataset["splits"]["test"]["total_images"],
            "total_images": dataset["total_images"],
            "exact_duplicate_groups": dataset["exact_duplicate_groups"],
            "cross_split_duplicate_groups":
                dataset["cross_split_duplicate_groups"]
        },
        "validation_metrics": {
            "precision": 1.0,
            "recall": 1.0,
            "map50": 1.0,
            "map50_95": 0.774,
            "source": "Existing training notebook",
            "rounded": True
        },
        "test_metrics": {
            "precision": None,
            "recall": None,
            "f1_score": None,
            "map50": None,
            "map50_95": None,
            "status": "not_evaluated"
        },
        "unit_tests": {
            "total": 15,
            "passed": 15,
            "failed": 0,
            "source": "Previous pytest run"
        }
    }

    output_path = Path("reports/evaluation_report.json")

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    generate_report()