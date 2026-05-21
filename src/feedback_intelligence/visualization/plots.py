"""Plotting helpers for notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_label_distribution(
    data: pd.DataFrame,
    label_column: str,
    *,
    title: str = "Label distribution",
) -> None:
    """Plot a label distribution bar chart.

    Args:
        data: Input DataFrame.
        label_column: Name of the label column.
        title: Chart title.

    Raises:
        ValueError: If the label column is missing.
    """
    if label_column not in data.columns:
        raise ValueError(f"Missing label column: {label_column}")

    counts = data[label_column].value_counts(dropna=False)

    ax = counts.plot(kind="bar")
    ax.set_title(title)
    ax.set_xlabel(label_column)
    ax.set_ylabel("count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
