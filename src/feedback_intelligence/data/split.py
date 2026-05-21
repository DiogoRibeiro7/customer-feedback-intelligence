"""Train/test split helpers."""

from __future__ import annotations

from typing import TypeVar

import pandas as pd
from sklearn.model_selection import train_test_split

TDataFrame = TypeVar("TDataFrame", bound=pd.DataFrame)


def split_feedback_data(
    data: TDataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_column: str | None = None,
) -> tuple[TDataFrame, TDataFrame]:
    """Split feedback data into train and test sets.

    Args:
        data: Input DataFrame.
        test_size: Fraction of rows to use as test data.
        random_state: Random seed for reproducibility.
        stratify_column: Optional column used for stratified splitting.

    Returns:
        A tuple with train and test DataFrames.

    Raises:
        ValueError: If test_size is outside the open interval (0, 1).
        ValueError: If stratify_column is provided but not present.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    stratify = None

    if stratify_column is not None:
        if stratify_column not in data.columns:
            raise ValueError(f"Missing stratify column: {stratify_column}")
        stratify = data[stratify_column]

    train, test = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return train.copy(), test.copy()
