"""Helpers for creating dashboard-ready tables.

The functions here read a labelled feedback DataFrame and return
DataFrames suitable for product/operations dashboards. They are
deliberately stateless and depend only on column conventions used
elsewhere in the project (``sentiment``, ``priority``,
``recommended_action``, ``aspect_*`` binary columns).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from feedback_intelligence.preprocessing.labels import (
    ACTION_LABELS,
    ASPECT_LABELS,
    PRIORITY_LABELS,
)


def _present_aspect_columns(data: pd.DataFrame, aspect_prefix: str) -> list[str]:
    return [
        column
        for column in (f"{aspect_prefix}{aspect}" for aspect in ASPECT_LABELS)
        if column in data.columns
    ]


def summarize_negative_feedback_by_aspect(
    data: pd.DataFrame,
    *,
    sentiment_column: str = "sentiment",
    aspect_prefix: str = "aspect_",
) -> pd.DataFrame:
    """Summarise negative feedback counts by aspect.

    Args:
        data: Labelled or predicted feedback dataset.
        sentiment_column: Column containing sentiment labels.
        aspect_prefix: Prefix used by binary aspect columns.

    Returns:
        A DataFrame with aspect names and negative feedback counts.

    Raises:
        ValueError: If the sentiment column is missing.
    """
    if sentiment_column not in data.columns:
        raise ValueError(f"Missing sentiment column: {sentiment_column}")

    aspect_columns = _present_aspect_columns(data, aspect_prefix)
    negative = data.loc[data[sentiment_column].astype(str).eq("negative")]

    columns = ["aspect", "negative_count"]
    rows = []
    for column in aspect_columns:
        rows.append(
            {
                "aspect": column.removeprefix(aspect_prefix),
                "negative_count": int(negative[column].fillna(0).astype(int).sum()),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(rows, columns=columns).sort_values(
        "negative_count", ascending=False
    ).reset_index(drop=True)


def summarize_priority_distribution(
    data: pd.DataFrame,
    *,
    priority_column: str = "priority",
) -> pd.DataFrame:
    """Count reviews per priority bucket.

    Returns a DataFrame with one row per known priority label and the
    matching count, in the schema order (low, medium, high, critical).
    Priority labels not present in the data appear with a count of 0.
    """
    if priority_column not in data.columns:
        raise ValueError(f"Missing priority column: {priority_column}")

    counts = data[priority_column].astype(str).value_counts().to_dict()
    rows = [
        {"priority": label, "count": int(counts.get(label, 0))}
        for label in PRIORITY_LABELS
    ]
    return pd.DataFrame(rows)


def summarize_action_distribution(
    data: pd.DataFrame,
    *,
    action_column: str = "recommended_action",
) -> pd.DataFrame:
    """Count reviews per recommended action.

    Unknown actions (present in the data but not in the schema) are
    appended at the bottom with the same count format.
    """
    if action_column not in data.columns:
        raise ValueError(f"Missing action column: {action_column}")

    counts = data[action_column].astype(str).value_counts().to_dict()
    rows = [
        {"recommended_action": label, "count": int(counts.get(label, 0))}
        for label in ACTION_LABELS
    ]
    known = set(ACTION_LABELS)
    for label, value in counts.items():
        if label not in known:
            rows.append({"recommended_action": label, "count": int(value)})
    return pd.DataFrame(rows)


def top_aspects_by_priority(
    data: pd.DataFrame,
    *,
    priority_levels: tuple[str, ...] = ("high", "critical"),
    priority_column: str = "priority",
    aspect_prefix: str = "aspect_",
    top_k: int = 10,
) -> pd.DataFrame:
    """Aspects that appear most often in high-priority feedback.

    Args:
        data: Labelled feedback dataset.
        priority_levels: Priority labels considered "high priority".
        priority_column: Column containing priority labels.
        aspect_prefix: Prefix used by binary aspect columns.
        top_k: Maximum rows to return.

    Returns:
        A DataFrame sorted by ``count`` descending.
    """
    if priority_column not in data.columns:
        raise ValueError(f"Missing priority column: {priority_column}")

    aspect_columns = _present_aspect_columns(data, aspect_prefix)
    mask = data[priority_column].astype(str).isin(priority_levels)
    subset = data.loc[mask]

    columns = ["aspect", "count"]
    rows = [
        {
            "aspect": column.removeprefix(aspect_prefix),
            "count": int(subset[column].fillna(0).astype(int).sum()),
        }
        for column in aspect_columns
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("count", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def top_categories_by_aspect(
    data: pd.DataFrame,
    *,
    aspect: str,
    category_column: str = "product_category",
    aspect_prefix: str = "aspect_",
    top_k: int = 10,
) -> pd.DataFrame:
    """Product categories most affected by a given aspect.

    Useful for questions like "which categories see the most packaging
    complaints?". Skips rows with a missing category.
    """
    if category_column not in data.columns:
        raise ValueError(f"Missing category column: {category_column}")

    aspect_column = f"{aspect_prefix}{aspect}"
    if aspect_column not in data.columns:
        raise ValueError(f"Missing aspect column: {aspect_column}")

    relevant = data.loc[
        data[aspect_column].fillna(0).astype(int).eq(1)
        & data[category_column].notna()
    ]
    counts = relevant[category_column].astype(str).value_counts().head(top_k)
    return pd.DataFrame(
        {
            "product_category": counts.index.tolist(),
            "count": [int(value) for value in counts.values],
        }
    )


def representative_reviews_per_aspect(
    data: pd.DataFrame,
    *,
    text_column: str = "review_text",
    sentiment_column: str | None = "sentiment",
    aspect_prefix: str = "aspect_",
    n_examples: int = 3,
    sentiment_filter: str | None = "negative",
) -> pd.DataFrame:
    """Sample a handful of reviews per aspect for qualitative review.

    Args:
        data: Labelled feedback dataset.
        text_column: Column containing the review text.
        sentiment_column: Column containing sentiment labels. If
            ``None``, no sentiment filter is applied.
        aspect_prefix: Prefix used by binary aspect columns.
        n_examples: Number of examples per aspect.
        sentiment_filter: When set, only rows with this sentiment are
            considered. Pass ``None`` to keep all sentiments.

    Returns:
        A DataFrame with columns ``aspect`` and ``review_text``.
    """
    if text_column not in data.columns:
        raise ValueError(f"Missing text column: {text_column}")

    pool = data
    if sentiment_filter is not None and sentiment_column is not None:
        if sentiment_column in data.columns:
            pool = data.loc[data[sentiment_column].astype(str).eq(sentiment_filter)]

    aspect_columns = _present_aspect_columns(pool, aspect_prefix)
    columns = ["aspect", "review_text"]
    rows = []
    for column in aspect_columns:
        aspect = column.removeprefix(aspect_prefix)
        matches = pool.loc[pool[column].fillna(0).astype(int).eq(1), text_column]
        for text in matches.head(n_examples).astype(str):
            rows.append({"aspect": aspect, "review_text": text})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def product_improvement_summary(
    data: pd.DataFrame,
    *,
    sentiment_column: str = "sentiment",
    priority_column: str = "priority",
    action_column: str = "recommended_action",
    aspect_prefix: str = "aspect_",
) -> pd.DataFrame:
    """Headline dashboard table linking aspect, sentiment, priority, and action.

    For every aspect column present in the data, the row reports:

    - total mentions,
    - negative mentions,
    - share of mentions that are negative,
    - most common priority among mentions,
    - most common recommended action among mentions.

    Aspects with zero mentions are still listed so a stakeholder sees a
    consistent table even when an aspect is absent from the data.
    """
    aspect_columns = _present_aspect_columns(data, aspect_prefix)

    # Pass the raw columns through (don't astype(str) here) so NaN
    # survives intact to _most_common, which drops it correctly.
    # astype(str) would turn NaN into the literal string "nan", which
    # then leaks into the top_priority / top_action output.
    sentiment_series = (
        data[sentiment_column]
        if sentiment_column in data.columns
        else pd.Series([""] * len(data), index=data.index)
    )
    priority_series = (
        data[priority_column]
        if priority_column in data.columns
        else pd.Series([""] * len(data), index=data.index)
    )
    action_series = (
        data[action_column]
        if action_column in data.columns
        else pd.Series([""] * len(data), index=data.index)
    )

    rows = []
    for column in aspect_columns:
        present_mask = data[column].fillna(0).astype(int).eq(1)
        total = int(present_mask.sum())
        negative_count = int((present_mask & sentiment_series.eq("negative")).sum())
        share_negative = float(negative_count / total) if total else 0.0

        top_priority = _most_common(priority_series[present_mask])
        top_action = _most_common(action_series[present_mask])

        rows.append(
            {
                "aspect": column.removeprefix(aspect_prefix),
                "mentions": total,
                "negative_mentions": negative_count,
                "share_negative": round(share_negative, 3),
                "top_priority": top_priority,
                "top_action": top_action,
            }
        )

    columns = [
        "aspect",
        "mentions",
        "negative_mentions",
        "share_negative",
        "top_priority",
        "top_action",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["negative_mentions", "mentions"], ascending=[False, False]
    ).reset_index(drop=True)


def _most_common(series: pd.Series[Any]) -> str:
    """Return the most frequent non-empty value, or empty string when none."""
    cleaned = series.dropna()
    cleaned = cleaned[cleaned.astype(str) != ""]
    if cleaned.empty:
        return ""
    return str(cleaned.value_counts().idxmax())
