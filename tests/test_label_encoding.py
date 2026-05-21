"""Tests for label schema helpers."""

from __future__ import annotations

import pytest

from feedback_intelligence.preprocessing.labels import (
    ASPECT_LABELS,
    SENTIMENT_LABELS,
    aspect_columns,
    validate_known_label,
)


def test_aspect_columns_adds_prefix() -> None:
    """Aspect columns should be generated from the known labels."""
    columns = aspect_columns()
    assert columns[0] == f"aspect_{ASPECT_LABELS[0]}"
    assert "aspect_packaging" in columns


def test_validate_known_label_accepts_valid_label() -> None:
    """Known labels should pass validation."""
    validate_known_label("positive", SENTIMENT_LABELS, "sentiment")


def test_validate_known_label_rejects_unknown_label() -> None:
    """Unknown labels should raise a ValueError."""
    with pytest.raises(ValueError):
        validate_known_label("very_positive", SENTIMENT_LABELS, "sentiment")
