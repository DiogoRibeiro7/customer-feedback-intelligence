"""Tests for dashboard-data helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.preprocessing.labels import ACTION_LABELS, PRIORITY_LABELS
from feedback_intelligence.visualization.dashboard_data import (
    _most_common,
    product_improvement_summary,
    representative_reviews_per_aspect,
    summarize_action_distribution,
    summarize_negative_feedback_by_aspect,
    summarize_priority_distribution,
    top_aspects_by_priority,
    top_categories_by_aspect,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_text": "package crushed",
                "sentiment": "negative",
                "priority": "high",
                "recommended_action": "improve_packaging",
                "product_category": "home",
                "aspect_packaging": 1,
                "aspect_delivery": 0,
                "aspect_price": 0,
            },
            {
                "review_text": "broken on arrival, refund please",
                "sentiment": "negative",
                "priority": "critical",
                "recommended_action": "investigate_defect",
                "product_category": "electronics",
                "aspect_packaging": 1,
                "aspect_delivery": 1,
                "aspect_price": 0,
            },
            {
                "review_text": "fast shipping, loved it",
                "sentiment": "positive",
                "priority": "low",
                "recommended_action": "no_action_needed",
                "product_category": "electronics",
                "aspect_packaging": 0,
                "aspect_delivery": 1,
                "aspect_price": 0,
            },
            {
                "review_text": "too expensive",
                "sentiment": "negative",
                "priority": "medium",
                "recommended_action": "adjust_pricing",
                "product_category": "home",
                "aspect_packaging": 0,
                "aspect_delivery": 0,
                "aspect_price": 1,
            },
        ]
    )


def test_summarize_negative_feedback_by_aspect_orders_descending() -> None:
    data = _sample_frame()

    summary = summarize_negative_feedback_by_aspect(data)

    packaging_row = summary.loc[summary["aspect"] == "packaging"].iloc[0]
    delivery_row = summary.loc[summary["aspect"] == "delivery"].iloc[0]
    price_row = summary.loc[summary["aspect"] == "price"].iloc[0]

    assert packaging_row["negative_count"] == 2
    assert delivery_row["negative_count"] == 1
    assert price_row["negative_count"] == 1
    assert list(summary["negative_count"]) == sorted(
        summary["negative_count"], reverse=True
    )


def test_summarize_priority_distribution_emits_all_schema_labels() -> None:
    data = _sample_frame()

    summary = summarize_priority_distribution(data)

    assert list(summary["priority"]) == list(PRIORITY_LABELS)
    counts = dict(zip(summary["priority"], summary["count"], strict=True))
    assert counts["low"] == 1
    assert counts["medium"] == 1
    assert counts["high"] == 1
    assert counts["critical"] == 1


def test_summarize_action_distribution_lists_known_actions_first() -> None:
    data = _sample_frame()

    summary = summarize_action_distribution(data)

    leading = list(summary["recommended_action"])[: len(ACTION_LABELS)]
    assert leading == list(ACTION_LABELS)
    counts = dict(zip(summary["recommended_action"], summary["count"], strict=True))
    assert counts["improve_packaging"] == 1
    assert counts["adjust_pricing"] == 1
    assert counts["no_action_needed"] == 1


def test_top_aspects_by_priority_focuses_on_high_and_critical() -> None:
    data = _sample_frame()

    top = top_aspects_by_priority(data)

    counts = dict(zip(top["aspect"], top["count"], strict=True))
    assert counts.get("packaging", 0) == 2
    assert counts.get("delivery", 0) == 1
    assert counts.get("price", 0) == 0


def test_top_categories_by_aspect_filters_to_aspect_rows() -> None:
    data = _sample_frame()

    top = top_categories_by_aspect(data, aspect="packaging")

    assert set(top["product_category"]) == {"home", "electronics"}
    assert int(top.loc[top["product_category"] == "home", "count"].iloc[0]) == 1
    assert int(top.loc[top["product_category"] == "electronics", "count"].iloc[0]) == 1


def test_top_categories_by_aspect_requires_category_column() -> None:
    data = _sample_frame().drop(columns=["product_category"])
    with pytest.raises(ValueError):
        top_categories_by_aspect(data, aspect="packaging")


def test_representative_reviews_per_aspect_filters_to_negative_by_default() -> None:
    data = _sample_frame()

    sample = representative_reviews_per_aspect(data, n_examples=5)

    aspects = set(sample["aspect"])
    assert {"packaging", "price"}.issubset(aspects)
    assert "delivery" in aspects  # delivery has a negative row in the sample frame
    positive_text = "fast shipping, loved it"
    assert positive_text not in set(sample["review_text"])


def test_product_improvement_summary_links_aspect_to_priority_and_action() -> None:
    data = _sample_frame()

    summary = product_improvement_summary(data)

    packaging = summary.loc[summary["aspect"] == "packaging"].iloc[0]
    assert packaging["mentions"] == 2
    assert packaging["negative_mentions"] == 2
    assert packaging["share_negative"] == 1.0
    assert packaging["top_priority"] in {"high", "critical"}
    assert packaging["top_action"] in {"improve_packaging", "investigate_defect"}

    price = summary.loc[summary["aspect"] == "price"].iloc[0]
    assert price["mentions"] == 1
    assert price["top_action"] == "adjust_pricing"


def test_product_improvement_summary_includes_zero_mention_aspects() -> None:
    data = _sample_frame()
    data["aspect_documentation"] = 0  # column present, never fires

    summary = product_improvement_summary(data)

    docs_row = summary.loc[summary["aspect"] == "documentation"]
    assert not docs_row.empty
    assert int(docs_row["mentions"].iloc[0]) == 0
    assert float(docs_row["share_negative"].iloc[0]) == 0.0


def _frame_without_aspect_columns() -> pd.DataFrame:
    """A predictions-style frame with no aspect_* columns at all.

    Reflects the schema produced when a downstream consumer drops the
    binary aspect columns and only keeps the four scalar labels.
    """
    return pd.DataFrame(
        [
            {
                "review_text": "a",
                "sentiment": "negative",
                "priority": "high",
                "recommended_action": "improve_packaging",
            },
            {
                "review_text": "b",
                "sentiment": "positive",
                "priority": "low",
                "recommended_action": "no_action_needed",
            },
        ]
    )


def test_summarize_negative_feedback_by_aspect_handles_no_aspect_columns() -> None:
    summary = summarize_negative_feedback_by_aspect(_frame_without_aspect_columns())
    assert summary.empty
    assert list(summary.columns) == ["aspect", "negative_count"]


def test_top_aspects_by_priority_handles_no_aspect_columns() -> None:
    top = top_aspects_by_priority(_frame_without_aspect_columns())
    assert top.empty
    assert list(top.columns) == ["aspect", "count"]


def test_product_improvement_summary_handles_no_aspect_columns() -> None:
    summary = product_improvement_summary(_frame_without_aspect_columns())
    assert summary.empty
    assert list(summary.columns) == [
        "aspect",
        "mentions",
        "negative_mentions",
        "share_negative",
        "top_priority",
        "top_action",
    ]


def test_most_common_returns_empty_when_only_nan_and_empty_strings() -> None:
    """NaN survives astype(str) (becomes 'nan'), so the original code
    crashed when value_counts(dropna=True) saw nothing to count."""
    assert _most_common(pd.Series([float("nan"), "", ""])) == ""


def test_most_common_returns_empty_when_all_nan() -> None:
    assert _most_common(pd.Series([float("nan"), float("nan")])) == ""


def test_most_common_returns_empty_when_all_empty_strings() -> None:
    assert _most_common(pd.Series(["", "", ""])) == ""


def test_most_common_picks_real_value_when_one_exists() -> None:
    assert (
        _most_common(pd.Series(["", "high", "high", float("nan"), "low"])) == "high"
    )


def test_representative_reviews_per_aspect_returns_documented_columns_when_empty() -> None:
    """Regression: when no aspect_* columns are present the helper used
    to return ``pd.DataFrame([])`` (0 columns), so any downstream
    ``df["aspect"]`` access raised KeyError."""
    data = pd.DataFrame(
        [
            {"review_text": "a", "sentiment": "negative"},
            {"review_text": "b", "sentiment": "positive"},
        ]
    )
    out = representative_reviews_per_aspect(data)
    assert out.empty
    assert list(out.columns) == ["aspect", "review_text"]


def test_product_improvement_summary_drops_nan_from_top_priority() -> None:
    """Regression: priority column with all-NaN rows under an aspect
    used to surface as the literal string ``'nan'`` because of an
    upstream astype(str)."""
    data = pd.DataFrame(
        [
            {
                "review_text": "x",
                "sentiment": "negative",
                "priority": float("nan"),
                "recommended_action": "improve_packaging",
                "aspect_packaging": 1,
            },
            {
                "review_text": "y",
                "sentiment": "negative",
                "priority": float("nan"),
                "recommended_action": "improve_packaging",
                "aspect_packaging": 1,
            },
        ]
    )
    summary = product_improvement_summary(data)
    packaging = summary.loc[summary["aspect"] == "packaging"].iloc[0]
    assert int(packaging["mentions"]) == 2
    assert packaging["top_priority"] == ""
    assert packaging["top_action"] == "improve_packaging"
