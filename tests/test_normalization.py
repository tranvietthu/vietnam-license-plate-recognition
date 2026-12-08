import pytest

from src.normalization import normalize_text


@pytest.mark.parametrize(
    "raw_text, expected",
    [
        ("abc123", "ABC123"),
        ("ABC-123", "ABC123"),
        (" ABC 123 ", "ABC123"),
        ("abc.123", "ABC123"),
        ("ABC@123", "ABC123"),
        ("ABC123", "ABC123"),
        ("", ""),
        (None, ""),
        ("---", ""),
        (123, ""),
    ],
)
def test_normalize_text(raw_text, expected):
    assert normalize_text(raw_text) == expected
