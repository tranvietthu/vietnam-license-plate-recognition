import pytest

from evaluation.text_metrics import (
    edit_distance,
    evaluate_text
)


def test_identical_strings():
    assert edit_distance("ABC", "ABC") == 0


def test_substitution():
    assert edit_distance("ABC", "ADC") == 1


def test_insertion():
    assert edit_distance("ABC", "ABCD") == 1


def test_deletion():
    assert edit_distance("ABC", "AC") == 1


def test_empty_prediction():
    assert edit_distance("ABC", "") == 3


def test_text_metrics():
    result = evaluate_text(
        ["ABC", "DEF"],
        ["ABC", "DEG"]
    )

    assert result["exact_match_accuracy"] == 0.5
    assert result["cer"] == pytest.approx(1 / 6)


def test_invalid_lengths():
    with pytest.raises(ValueError):
        evaluate_text(["ABC"], [])