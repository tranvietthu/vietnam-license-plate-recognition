def edit_distance(reference: str, prediction: str) -> int:
    m = len(reference)
    n = len(prediction)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = int(reference[i - 1] != prediction[j - 1])

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]


def evaluate_text(references, predictions):
    if len(references) != len(predictions):
        raise ValueError("Input lengths must match")

    total = len(references)
    correct = 0
    total_errors = 0
    total_characters = 0

    for reference, prediction in zip(references, predictions):
        correct += int(reference == prediction)
        total_errors += edit_distance(reference, prediction)
        total_characters += len(reference)

    return {
        "total_samples": total,
        "correct_samples": correct,
        "exact_match_accuracy": correct / total if total else None,
        "cer": (
            total_errors / total_characters
            if total_characters else None
        )
    }


if __name__ == "__main__":
    references = ["ABC123", "HELLO", "TEST456"]
    predictions = ["ABC123", "HELL0", "TEST456"]

    print(evaluate_text(references, predictions))