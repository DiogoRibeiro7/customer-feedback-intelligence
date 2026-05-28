"""Weak-supervision labelling for public review datasets.

The public datasets used in this project only ship with the review text
and a rating. We need four supervised labels:

- aspects (multi-label, binary columns)
- sentiment
- priority
- recommended action

Until a human-labelled dataset exists, we generate these labels with
simple, transparent rules:

- aspects come from a curated keyword dictionary;
- sentiment comes from the rating, with neutral assigned for 3-star
  reviews that mention no negative aspects;
- priority combines rating severity with the number of negative aspects;
- recommended action is mapped from the most salient negative aspect.

These rules are intentionally explicit so a reader can audit them, swap
in better rules later, or replace them entirely with human labels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import pandas as pd

from feedback_intelligence.preprocessing.labels import (
    ASPECT_LABELS,
    aspect_columns,
)

ASPECT_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "packaging": (
        "packaging",
        "package",
        "packaged",
        "box",
        "wrap",
        "wrapping",
        "envelope",
        "seal",
        "damaged box",
        "crushed",
        "torn",
    ),
    "delivery": (
        "delivery",
        "deliver",
        "delivered",
        "shipping",
        "shipped",
        "courier",
        "tracking",
        "arrived late",
        "took too long",
        "never arrived",
        "lost",
    ),
    "price": (
        "price",
        "priced",
        "expensive",
        "cheap",
        "overpriced",
        "value",
        "worth",
        "cost",
        "money",
        "refund",
    ),
    "product_quality": (
        "quality",
        "defect",
        "defective",
        "broken",
        "damaged product",
        "not working",
        "doesn't work",
        "stopped working",
        "poor quality",
        "low quality",
        "high quality",
    ),
    "customer_support": (
        "support",
        "customer service",
        "service",
        "staff",
        "representative",
        "rep",
        "agent",
        "helpline",
        "rude",
        "helpful",
        "unhelpful",
    ),
    "usability": (
        "easy to use",
        "hard to use",
        "difficult to use",
        "confusing",
        "user friendly",
        "setup",
        "set up",
        "interface",
        "intuitive",
    ),
    "durability": (
        "durable",
        "durability",
        "broke after",
        "fell apart",
        "lasted",
        "lasts",
        "long lasting",
        "wore out",
        "stopped working after",
    ),
    "size_fit": (
        "size",
        "fit",
        "too small",
        "too big",
        "too tight",
        "too loose",
        "sizing",
        "dimensions",
    ),
    "availability": (
        "out of stock",
        "in stock",
        "sold out",
        "unavailable",
        "availability",
        "back order",
        "backorder",
    ),
    "returns_refunds": (
        "return",
        "returned",
        "returning",
        "refund",
        "refunded",
        "exchange",
        "exchanged",
    ),
    "documentation": (
        "manual",
        "instructions",
        "documentation",
        "guide",
        "directions",
        "faq",
        "readme",
    ),
}


NEGATIVE_HINT_KEYWORDS: tuple[str, ...] = (
    "but",
    "however",
    "unfortunately",
    "disappointed",
    "disappointing",
    "terrible",
    "awful",
    "worst",
    "horrible",
    "bad",
    "broken",
    "never again",
    "waste",
)


ASPECT_TO_ACTION: Mapping[str, str] = {
    "packaging": "improve_packaging",
    "delivery": "fix_delivery_process",
    "product_quality": "improve_quality_control",
    "price": "adjust_pricing",
    "customer_support": "improve_support_response",
    "usability": "update_documentation",
    "documentation": "update_documentation",
    "durability": "investigate_defect",
    "returns_refunds": "improve_support_response",
    "size_fit": "improve_quality_control",
    "availability": "fix_delivery_process",
    "other": "no_action_needed",
}


def apply_keyword_aspect_labels(
    data: pd.DataFrame,
    *,
    text_column: str = "review_text",
    aspect_prefix: str = "aspect_",
) -> pd.DataFrame:
    """Add binary aspect columns derived from keyword matches.

    Args:
        data: Input DataFrame containing the text column.
        text_column: Name of the text column.
        aspect_prefix: Prefix used for the produced aspect columns.

    Returns:
        A copy of the DataFrame with one binary column per aspect. Rows
        that match no aspect get a 1 in ``aspect_other``.

    Raises:
        ValueError: If the text column is missing.
    """
    if text_column not in data.columns:
        raise ValueError(f"Missing text column: {text_column}")

    result = data.copy()
    lowered = result[text_column].fillna("").astype(str).str.lower()

    for aspect, keywords in ASPECT_KEYWORDS.items():
        pattern = "|".join(_escape_keyword(keyword) for keyword in keywords)
        result[f"{aspect_prefix}{aspect}"] = lowered.str.contains(pattern, regex=True).astype(int)

    aspect_only_columns = [
        f"{aspect_prefix}{aspect}" for aspect in ASPECT_LABELS if aspect != "other"
    ]
    other_column = f"{aspect_prefix}other"
    matched_any = result[aspect_only_columns].sum(axis=1) > 0
    result[other_column] = (~matched_any).astype(int)

    return result[
        [column for column in result.columns if column != other_column] + [other_column]
    ]


_WORD_CHAR_RE = re.compile(r"\w")


def _escape_keyword(keyword: str) -> str:
    """Escape regex metacharacters and add word boundaries where useful.

    The whole keyword is escaped with :func:`re.escape` so every regex
    metacharacter (``\\``, ``.``, ``?``, ``+``, ``(``, ``)``, ``[``,
    ``*``, etc.) is treated as a literal.

    Word boundaries (``\\b``) are added only when both the first and
    last characters of the keyword are word characters. This preserves
    the original "match whole words only" intent for the existing
    alphanumeric keyword list and degrades correctly for future
    keywords that start or end with a non-word character (where
    ``\\b`` would not actually match the position adjacent to the
    non-word edge).
    """
    if not keyword:
        return ""
    safe = re.escape(keyword)
    has_word_edges = (
        _WORD_CHAR_RE.match(keyword[0]) is not None
        and _WORD_CHAR_RE.match(keyword[-1]) is not None
    )
    if has_word_edges:
        return rf"\b{safe}\b"
    return safe


def sentiment_from_rating_and_text(rating: float | int | None, text: str) -> str:
    """Map a numeric rating and review text to a sentiment label.

    Args:
        rating: Numeric rating on a 1-5 scale. ``None`` falls back to a
            text-only inference.
        text: Review text used to detect mixed sentiment.

    Returns:
        One of ``positive``, ``neutral``, ``negative``, ``mixed``.
    """
    lowered = (text or "").lower()
    has_negative_hint = any(hint in lowered for hint in NEGATIVE_HINT_KEYWORDS)

    if rating is None or pd.isna(rating):
        return "negative" if has_negative_hint else "neutral"

    rating_value = int(rating)

    if rating_value <= 2:
        return "negative"
    if rating_value == 3:
        return "negative" if has_negative_hint else "neutral"
    if rating_value == 4:
        return "mixed" if has_negative_hint else "positive"
    return "positive"


def apply_sentiment_labels(
    data: pd.DataFrame,
    *,
    rating_column: str = "rating",
    text_column: str = "review_text",
    output_column: str = "sentiment",
) -> pd.DataFrame:
    """Add a sentiment column derived from rating and text.

    Args:
        data: Input DataFrame.
        rating_column: Column containing the numeric rating.
        text_column: Column containing the review text.
        output_column: Name of the produced sentiment column.

    Returns:
        A copy of the DataFrame with a sentiment column.

    Raises:
        ValueError: If required columns are missing.
    """
    if text_column not in data.columns:
        raise ValueError(f"Missing text column: {text_column}")

    result = data.copy()
    ratings = result[rating_column] if rating_column in result.columns else [None] * len(result)
    texts = result[text_column].fillna("").astype(str)

    result[output_column] = [
        sentiment_from_rating_and_text(rating, text)
        for rating, text in zip(ratings, texts, strict=True)
    ]

    return result


def priority_from_row(
    sentiment: str,
    negative_aspect_count: int,
    rating: float | int | None,
) -> str:
    """Derive a priority label from sentiment, aspect count, and rating.

    The rules are intentionally simple and transparent:

    - Positive or neutral sentiment with no rating signal is ``low``.
    - Negative sentiment with rating ``1`` and 2+ aspects is ``critical``.
    - Negative sentiment with rating ``1`` or 2+ negative aspects is ``high``.
    - Any other negative sentiment is ``medium``.
    - Mixed sentiment defaults to ``medium`` so it is not ignored.
    """
    if sentiment == "positive":
        return "low"
    if sentiment == "neutral":
        return "low"

    rating_value = None if rating is None or pd.isna(rating) else int(rating)

    if sentiment == "negative":
        if rating_value == 1 and negative_aspect_count >= 2:
            return "critical"
        if rating_value == 1 or negative_aspect_count >= 2:
            return "high"
        return "medium"

    return "medium"


def apply_priority_labels(
    data: pd.DataFrame,
    *,
    sentiment_column: str = "sentiment",
    rating_column: str = "rating",
    aspect_prefix: str = "aspect_",
    output_column: str = "priority",
) -> pd.DataFrame:
    """Add a priority column derived from sentiment, rating, and aspects."""
    if sentiment_column not in data.columns:
        raise ValueError(f"Missing sentiment column: {sentiment_column}")

    result = data.copy()
    aspect_only = [
        f"{aspect_prefix}{aspect}" for aspect in ASPECT_LABELS if aspect != "other"
    ]
    present_aspect_columns = [column for column in aspect_only if column in result.columns]
    aspect_counts = (
        result[present_aspect_columns].sum(axis=1)
        if present_aspect_columns
        else pd.Series([0] * len(result))
    )

    ratings = result[rating_column] if rating_column in result.columns else [None] * len(result)
    sentiments = result[sentiment_column].astype(str)

    result[output_column] = [
        priority_from_row(sentiment, int(count), rating)
        for sentiment, count, rating in zip(sentiments, aspect_counts, ratings, strict=True)
    ]

    return result


def action_from_row(sentiment: str, aspect_flags: Mapping[str, int]) -> str:
    """Map sentiment plus the active aspects to a recommended action.

    The first non-``other`` aspect mentioned in :data:`ASPECT_TO_ACTION`
    that is active wins. Positive sentiment always maps to
    ``no_action_needed``.
    """
    if sentiment in {"positive", "neutral"}:
        return "no_action_needed"

    for aspect in ASPECT_LABELS:
        if aspect == "other":
            continue
        if aspect_flags.get(aspect, 0) == 1:
            return ASPECT_TO_ACTION.get(aspect, "no_action_needed")

    return "no_action_needed"


def apply_action_labels(
    data: pd.DataFrame,
    *,
    sentiment_column: str = "sentiment",
    aspect_prefix: str = "aspect_",
    output_column: str = "recommended_action",
) -> pd.DataFrame:
    """Add a recommended action column derived from sentiment and aspects."""
    if sentiment_column not in data.columns:
        raise ValueError(f"Missing sentiment column: {sentiment_column}")

    result = data.copy()
    aspect_only = [aspect for aspect in ASPECT_LABELS if aspect != "other"]
    actions = []

    for _, row in result.iterrows():
        flags = {aspect: int(row.get(f"{aspect_prefix}{aspect}", 0)) for aspect in aspect_only}
        actions.append(action_from_row(str(row[sentiment_column]), flags))

    result[output_column] = actions
    return result


def apply_weak_labels(
    data: pd.DataFrame,
    *,
    text_column: str = "review_text",
    rating_column: str = "rating",
    aspect_prefix: str = "aspect_",
) -> pd.DataFrame:
    """Apply the full weak-labelling pipeline.

    Args:
        data: Input DataFrame with at least the text column.
        text_column: Column containing the review text.
        rating_column: Column containing the numeric rating.
        aspect_prefix: Prefix used for the produced aspect columns.

    Returns:
        A copy of the DataFrame with aspect_* columns, sentiment,
        priority, and recommended_action columns added.
    """
    with_aspects = apply_keyword_aspect_labels(
        data, text_column=text_column, aspect_prefix=aspect_prefix
    )
    with_sentiment = apply_sentiment_labels(
        with_aspects, rating_column=rating_column, text_column=text_column
    )
    with_priority = apply_priority_labels(
        with_sentiment, rating_column=rating_column, aspect_prefix=aspect_prefix
    )
    with_action = apply_action_labels(with_priority, aspect_prefix=aspect_prefix)

    expected_aspect_columns = aspect_columns(prefix=aspect_prefix)
    for column in expected_aspect_columns:
        if column not in with_action.columns:
            with_action[column] = 0

    return with_action
