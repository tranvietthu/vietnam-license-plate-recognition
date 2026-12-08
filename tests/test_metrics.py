import pytest

from evaluation.metrics import calculate_metrics


def test_normal_case():
    result = calculate_metrics(90, 5, 10)

    assert result["precision"] == pytest.approx(90 / 95)
    assert result["recall"] == pytest.approx(0.9)
    assert result["f1_score"] == pytest.approx(0.9230769)


def test_perfect_prediction():
    result = calculate_metrics(100, 0, 0)

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0


def test_zero_predictions():
    result = calculate_metrics(0, 0, 100)

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0


def test_empty_data():
    result = calculate_metrics(0, 0, 0)

    assert result["f1_score"] == 0.0


def test_invalid_input():
    with pytest.raises(ValueError):
        calculate_metrics(-1, 0, 0)
