"""Dataset validation helpers."""

from __future__ import annotations

import pandas as pd


def validate_non_empty_text_column(data: pd.DataFrame, text_column: str) -> None:
    """Validate that a text column exists and contains at least one non-empty value.

    Args:
        data: Input dataset.
        text_column: Name of the text column.

    Raises:
        ValueError: If the column is missing or contains no non-empty text.
    """
    if text_column not in data.columns:
        raise ValueError(f"Missing text column: {text_column}")

    non_empty_count = data[text_column].fillna("").astype(str).str.strip().ne("").sum()

    if non_empty_count == 0:
        raise ValueError(f"Column '{text_column}' does not contain any non-empty text.")
