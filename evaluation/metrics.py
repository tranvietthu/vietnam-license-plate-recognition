def calculate_metrics(tp: int, fp: int, fn: int) -> dict:
    if min(tp, fp, fn) < 0:
        raise ValueError("Counts must be non-negative")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


if __name__ == "__main__":
    result = calculate_metrics(
        tp=90,
        fp=5,
        fn=10
    )

    for name, value in result.items():
        print(f"{name}: {value:.4f}")