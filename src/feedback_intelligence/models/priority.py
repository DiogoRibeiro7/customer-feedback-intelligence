"""Priority classification helpers."""

from __future__ import annotations

import pandas as pd

from feedback_intelligence.preprocessing.labels import PRIORITY_LABELS, validate_known_label


def validate_priority_labels(data: pd.DataFrame, priority_column: str = "priority") -> None:
    """Validate priority labels in a DataFrame.

    Args:
        data: Input labelled dataset.
        priority_column: Column containing priority labels.

    Raises:
        ValueError: If the column is missing or contains an unknown label.
    """
    if priority_column not in data.columns:
        raise ValueError(f"Missing priority column: {priority_column}")

    for label in data[priority_column].dropna().astype(str).unique():
        validate_known_label(label, PRIORITY_LABELS, "priority")
