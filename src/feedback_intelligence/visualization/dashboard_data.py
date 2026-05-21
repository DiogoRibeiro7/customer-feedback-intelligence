"""Helpers for creating dashboard-ready tables."""

from __future__ import annotations

import pandas as pd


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

    aspect_columns = [column for column in data.columns if column.startswith(aspect_prefix)]
    negative = data.loc[data[sentiment_column].astype(str).eq("negative")]

    rows = []
    for column in aspect_columns:
        rows.append(
            {
                "aspect": column.removeprefix(aspect_prefix),
                "negative_count": int(negative[column].fillna(0).astype(int).sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("negative_count", ascending=False)
