
import json
from pathlib import Path
from datetime import datetime, timezone


REPORT_DIR = Path("reports")


def load_report(filename):
    path = REPORT_DIR / filename

    if not path.exists():
        return {"status": "not_evaluated"}

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def generate_report():
    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "environment": load_report(
            "environment.json"
        ),

        "dataset": load_report(
            "dataset_report.json"
        ),

        "validation_metrics": load_report(
            "validation_metrics.json"
        ),

        "test_metrics": load_report(
            "test_metrics.json"
        ),

        "ocr_metrics": load_report(
            "ocr_metrics.json"
        ),

        "end_to_end_metrics": load_report(
            "end_to_end_metrics.json"
        ),

        "benchmark": load_report(
            "benchmark_report.json"
        )
    }

    output = REPORT_DIR / "evaluation_report.json"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print(f"\nReport saved to: {output}")

    return report


if __name__ == "__main__":
    generate_report()
