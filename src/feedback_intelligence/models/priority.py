"""Priority classifier.

Priority is one of the four supervised labels (low / medium / high /
critical) the project tracks. The weak-supervision rule in
``preprocessing.weak_labels.priority_from_row`` derives a priority from
the rating, the sentiment, and the number of negative aspects. That rule
is transparent but rigid: it cannot use the wording of the review at
all.

This module trains a TF-IDF + logistic-regression text classifier on
those weak labels, so a downstream consumer can compare the model's
text-based predictions against the rule and, eventually, against human
labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.pipeline import Pipeline

from feedback_intelligence.models.baseline import (
    TextClassificationConfig,
    train_text_classifier,
)
from feedback_intelligence.preprocessing.labels import (
    PRIORITY_LABELS,
    validate_known_label,
)


@dataclass(frozen=True)
class PriorityClassificationConfig:
    """Configuration for a priority text classifier."""

    text_column: str = "review_text"
    label_column: str = "priority"
    max_features: int = 20_000
    ngram_range: tuple[int, int] = (1, 2)
    random_state: int = 42


def train_priority_classifier(
    data: pd.DataFrame,
    config: PriorityClassificationConfig | None = None,
) -> Pipeline:
    """Train a TF-IDF + logistic regression priority classifier.

    Args:
        data: Labelled training data with text and priority columns.
        config: Training configuration. Defaults to text=``review_text``
            and label=``priority``.

    Returns:
        Fitted scikit-learn Pipeline.
    """
    config = config or PriorityClassificationConfig()
    validate_priority_labels(data, priority_column=config.label_column)
    baseline_config = TextClassificationConfig(
        text_column=config.text_column,
        label_column=config.label_column,
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        random_state=config.random_state,
    )
    return train_text_classifier(data, baseline_config)


def validate_priority_labels(
    data: pd.DataFrame, priority_column: str = "priority"
) -> None:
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
