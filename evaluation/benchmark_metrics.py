import math
import statistics


def calculate_benchmark_metrics(latencies_ms):
    values = list(latencies_ms)

    if not values:
        raise ValueError("Latency list cannot be empty")

    if any(
        not math.isfinite(value) or value <= 0
        for value in values
    ):
        raise ValueError("Invalid latency value")

    values.sort()

    mean = statistics.mean(values)
    p95_index = math.ceil(0.95 * len(values)) - 1

    return {
        "samples": len(values),
        "mean_ms": round(mean, 4),
        "median_ms": round(statistics.median(values), 4),
        "p95_ms": round(values[p95_index], 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "std_ms": round(statistics.pstdev(values), 4),
        "fps": round(1000 / mean, 4)
    }


if __name__ == "__main__":
    # Synthetic latency samples for testing
    latencies = [90, 95, 100, 105, 110]

    result = calculate_benchmark_metrics(latencies)

    for key, value in result.items():
        print(f"{key}: {value}")