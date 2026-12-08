
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict, Counter

from PIL import Image


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def calculate_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


def validate_label(path, num_classes):
    errors = []
    classes = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            errors.append(f"Line {line_number}: Invalid format")
            continue

        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            if not 0 <= class_id < num_classes:
                raise ValueError("Invalid class ID")

            if not all(
                math.isfinite(v) for v in (x, y, w, h)
            ):
                raise ValueError("Non-finite coordinates")

            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Invalid center")

            if not (0 < w <= 1 and 0 < h <= 1):
                raise ValueError("Invalid box size")

            classes.append(class_id)

        except ValueError as error:
            errors.append(f"Line {line_number}: {error}")

    return errors, classes


def validate_dataset(root, num_classes):
    report = {}
    image_hashes = defaultdict(list)

    for split in ["train", "valid", "val", "test"]:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"

        if not image_dir.is_dir():
            continue

        images = sorted(
            path for path in image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
            and path.is_file()
        )

        labels = list(label_dir.glob("*.txt"))

        result = {
            "total_images": len(images),
            "total_labels": len(labels),
            "missing_labels": 0,
            "orphan_labels": 0,
            "empty_labels": 0,
            "invalid_labels": 0,
            "corrupted_images": 0,
        }

        class_counts = Counter()
        image_stems = {image.stem for image in images}

        for image in images:
            if not validate_image(image):
                result["corrupted_images"] += 1
                continue

            image_hashes[calculate_hash(image)].append(split)

            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                result["missing_labels"] += 1
                continue

            if not label.read_text(encoding="utf-8").strip():
                result["empty_labels"] += 1
                continue

            errors, classes = validate_label(
                label, num_classes
            )

            if errors:
                result["invalid_labels"] += 1

            class_counts.update(classes)

        for label in labels:
            if label.stem not in image_stems:
                result["orphan_labels"] += 1

        result["class_distribution"] = dict(class_counts)
        report[split] = result

    duplicate_groups = [
        splits for splits in image_hashes.values()
        if len(splits) > 1
    ]

    leakage_groups = [
        splits for splits in duplicate_groups
        if len(set(splits)) > 1
    ]

    return {
        "splits": report,
        "exact_duplicate_groups": len(duplicate_groups),
        "cross_split_duplicate_groups": len(leakage_groups),
        "total_images": sum(
            item["total_images"]
            for item in report.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate YOLO dataset"
    )

    parser.add_argument(
        "--dataset", default="datasets"
    )

    parser.add_argument(
        "--num-classes", type=int, default=1
    )

    args = parser.parse_args()
    root = Path(args.dataset)

    report = validate_dataset(root, args.num_classes)

    if not report["splits"]:
        raise SystemExit("No dataset splits found.")

    output = Path("reports/dataset_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
