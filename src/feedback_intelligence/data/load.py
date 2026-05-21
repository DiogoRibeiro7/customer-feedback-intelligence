"""Utilities for loading customer feedback datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_REVIEW_COLUMNS = {"review_id", "review_text"}


def load_reviews_csv(path: str | Path) -> pd.DataFrame:
    """Load a customer reviews CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        A pandas DataFrame with the loaded reviews.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    csv_path = Path(path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find reviews CSV: {csv_path}")

    reviews = pd.read_csv(csv_path)
    missing_columns = REQUIRED_REVIEW_COLUMNS.difference(reviews.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Reviews CSV is missing required columns: {missing}")

    return reviews
