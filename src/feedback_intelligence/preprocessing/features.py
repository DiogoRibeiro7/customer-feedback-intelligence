"""Feature engineering helpers."""

from __future__ import annotations

import pandas as pd


def add_text_length_features(data: pd.DataFrame, text_column: str = "review_text") -> pd.DataFrame:
    """Add simple text length features.

    Args:
        data: Input DataFrame.
        text_column: Name of the column containing review text.

    Returns:
        A copy of the input DataFrame with length features.

    Raises:
        ValueError: If the text column is missing.
    """
    if text_column not in data.columns:
        raise ValueError(f"Missing text column: {text_column}")

    result = data.copy()
    text = result[text_column].fillna("").astype(str)

    result["review_char_count"] = text.str.len()
    result["review_word_count"] = text.str.split().str.len()

    return result
