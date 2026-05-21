"""Error analysis helpers."""

from __future__ import annotations

import pandas as pd


def collect_misclassified_examples(
    data: pd.DataFrame,
    *,
    text_column: str,
    true_column: str,
    predicted_column: str,
) -> pd.DataFrame:
    """Collect rows where the prediction differs from the true label.

    Args:
        data: Dataset containing texts, true labels, and predicted labels.
        text_column: Name of the review text column.
        true_column: Name of the true label column.
        predicted_column: Name of the predicted label column.

    Returns:
        A DataFrame with misclassified examples.

    Raises:
        ValueError: If required columns are missing.
    """
    required_columns = {text_column, true_column, predicted_column}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    columns = [text_column, true_column, predicted_column]
    errors = data.loc[data[true_column] != data[predicted_column], columns]

    return errors.copy()
