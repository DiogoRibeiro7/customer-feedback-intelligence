"""Tests for the weak-supervision pipeline."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from feedback_intelligence.preprocessing.labels import ASPECT_LABELS
from feedback_intelligence.preprocessing.weak_labels import (
    _escape_keyword,
    action_from_row,
    apply_keyword_aspect_labels,
    apply_priority_labels,
    apply_sentiment_labels,
    apply_weak_labels,
    priority_from_row,
    sentiment_from_rating_and_text,
)


def _frame_with_text(*texts: str, ratings: list[int] | None = None) -> pd.DataFrame:
    data = {"review_text": list(texts)}
    if ratings is not None:
        data["rating"] = ratings
    return pd.DataFrame(data)


def test_keyword_aspect_labels_match_expected_aspects() -> None:
    data = _frame_with_text(
        "The package arrived damaged and looked crushed.",
        "Delivery was three weeks late and tracking never updated.",
        "The price is high but the product quality is excellent.",
    )

    labelled = apply_keyword_aspect_labels(data)

    assert labelled.loc[0, "aspect_packaging"] == 1
    assert labelled.loc[0, "aspect_delivery"] == 0
    assert labelled.loc[1, "aspect_delivery"] == 1
    assert labelled.loc[2, "aspect_price"] == 1
    assert labelled.loc[2, "aspect_product_quality"] == 1


def test_keyword_aspect_labels_assign_other_when_no_match() -> None:
    data = _frame_with_text("Just a generic comment with nothing actionable.")

    labelled = apply_keyword_aspect_labels(data)

    assert labelled.loc[0, "aspect_other"] == 1
    aspect_only = [f"aspect_{name}" for name in ASPECT_LABELS if name != "other"]
    assert labelled.loc[0, aspect_only].sum() == 0


def test_keyword_aspect_labels_requires_text_column() -> None:
    with pytest.raises(ValueError):
        apply_keyword_aspect_labels(pd.DataFrame({"other": ["x"]}))


def test_sentiment_from_rating_and_text_rules() -> None:
    assert sentiment_from_rating_and_text(5, "loved it") == "positive"
    assert sentiment_from_rating_and_text(1, "awful experience") == "negative"
    assert sentiment_from_rating_and_text(3, "it was fine") == "neutral"
    assert sentiment_from_rating_and_text(3, "it was fine but disappointing") == "negative"
    assert sentiment_from_rating_and_text(4, "great but the box was crushed") == "mixed"
    assert sentiment_from_rating_and_text(None, "terrible service") == "negative"


def test_apply_sentiment_labels_adds_column() -> None:
    data = _frame_with_text(
        "great product, loved it",
        "broken on arrival, awful",
        ratings=[5, 1],
    )

    labelled = apply_sentiment_labels(data)

    assert labelled.loc[0, "sentiment"] == "positive"
    assert labelled.loc[1, "sentiment"] == "negative"


def test_priority_from_row_escalates_for_severe_complaints() -> None:
    assert priority_from_row("positive", negative_aspect_count=0, rating=5) == "low"
    assert priority_from_row("negative", negative_aspect_count=0, rating=2) == "medium"
    assert priority_from_row("negative", negative_aspect_count=2, rating=2) == "high"
    assert priority_from_row("negative", negative_aspect_count=0, rating=1) == "high"
    assert priority_from_row("negative", negative_aspect_count=3, rating=1) == "critical"
    assert priority_from_row("mixed", negative_aspect_count=1, rating=4) == "medium"


def test_apply_priority_labels_uses_aspect_counts() -> None:
    data = pd.DataFrame(
        {
            "review_text": ["x", "y"],
            "rating": [1, 5],
            "sentiment": ["negative", "positive"],
            "aspect_packaging": [1, 0],
            "aspect_delivery": [1, 0],
            "aspect_other": [0, 1],
        }
    )

    labelled = apply_priority_labels(data)

    assert labelled.loc[0, "priority"] == "critical"
    assert labelled.loc[1, "priority"] == "low"


def test_action_from_row_picks_first_negative_aspect() -> None:
    flags = {"packaging": 0, "delivery": 1, "product_quality": 1}
    assert action_from_row("negative", flags) == "fix_delivery_process"


def test_action_from_row_no_action_for_positive() -> None:
    flags = {"product_quality": 1}
    assert action_from_row("positive", flags) == "no_action_needed"


def test_apply_weak_labels_produces_full_schema() -> None:
    data = _frame_with_text(
        "The package arrived crushed and the product was broken.",
        "Loved the service, the staff was very helpful.",
        ratings=[1, 5],
    )

    labelled = apply_weak_labels(data)

    expected_aspect_columns = {f"aspect_{name}" for name in ASPECT_LABELS}
    assert expected_aspect_columns.issubset(labelled.columns)
    assert {"sentiment", "priority", "recommended_action"}.issubset(labelled.columns)

    assert labelled.loc[0, "sentiment"] == "negative"
    assert labelled.loc[0, "priority"] in {"high", "critical"}
    assert labelled.loc[0, "recommended_action"] != "no_action_needed"
    assert labelled.loc[1, "sentiment"] == "positive"
    assert labelled.loc[1, "recommended_action"] == "no_action_needed"


def test_escape_keyword_handles_regex_metacharacters() -> None:
    """Future keywords containing +, (, ), [ etc. must be matched as literals,
    not interpreted as regex operators or character classes."""
    cases: list[tuple[str, str, bool]] = [
        # (keyword, text, expected_match)
        ("c++", "love c++ programming", True),
        ("c++", "love c programming", False),  # `+` must not repeat the prior char
        ("(beta)", "this is (beta) software", True),
        ("(beta)", "this is beta software", False),  # parens are literal
        ("[fixed]", "review [fixed] item", True),
        ("[fixed]", "review f only", False),  # not a character class
        ("3.5mm", "3.5mm jack", True),
        ("3.5mm", "3a5mm jack", False),  # dot is literal
        ("plain", "this is plain text", True),
        ("plain", "this is plainly broken", False),  # word boundary still works
        ("damaged box", "the damaged box arrived", True),
    ]
    for keyword, text, expected in cases:
        pattern = _escape_keyword(keyword)
        compiled = re.compile(pattern)  # must not raise re.error
        actual = bool(compiled.search(text))
        assert actual is expected, (
            f"keyword={keyword!r} pattern={pattern!r} text={text!r}: "
            f"expected {expected}, got {actual}"
        )


def test_escape_keyword_handles_empty_string() -> None:
    assert _escape_keyword("") == ""
