import pytest

from evaluation.benchmark_metrics import (
    calculate_benchmark_metrics
)


def test_normal_latencies():
    result = calculate_benchmark_metrics(
        [90, 95, 100, 105, 110]
    )

    assert result["samples"] == 5
    assert result["mean_ms"] == 100
    assert result["median_ms"] == 100
    assert result["p95_ms"] == 110
    assert result["fps"] == 10


def test_single_sample():
    result = calculate_benchmark_metrics([100])

    assert result["mean_ms"] == 100
    assert result["std_ms"] == 0


def test_empty_latencies():
    with pytest.raises(ValueError):
        calculate_benchmark_metrics([])


@pytest.mark.parametrize(
    "values",
    [
        [0, 100],
        [-10, 100],
        [float("nan")],
        [float("inf")]
    ]
)
def test_invalid_latencies(values):
    with pytest.raises(ValueError):
        calculate_benchmark_metrics(values)