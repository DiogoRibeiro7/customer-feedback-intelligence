"""Tests for text cleaning utilities."""

from __future__ import annotations

import pytest

from feedback_intelligence.preprocessing.clean_text import clean_review_text


def test_clean_review_text_lowercases_and_strips_spaces() -> None:
    """The cleaner should lowercase text and normalise whitespace."""
    assert clean_review_text("  Great   Product!  ") == "great product!"


def test_clean_review_text_removes_urls() -> None:
    """The cleaner should remove URLs."""
    assert clean_review_text("Bad package. See https://example.com") == "bad package. see"


def test_clean_review_text_rejects_non_string_input() -> None:
    """The cleaner should reject non-string values."""
    with pytest.raises(TypeError):
        clean_review_text(123)  # type: ignore[arg-type]
