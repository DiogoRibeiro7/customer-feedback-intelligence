"""Recommended-action classifier.

Recommended action is one of the four supervised labels the project
tracks. The weak-supervision rule in
``preprocessing.weak_labels.action_from_row`` maps the predicted
sentiment plus the active aspect flags to an action via a fixed table
(``ASPECT_TO_ACTION``). That rule is transparent but rigid: positive or
neutral sentiment always returns ``no_action_needed``, and tied aspects
are resolved by the iteration order of ``ASPECT_LABELS``.

This module trains a TF-IDF + logistic-regression text classifier on
those weak labels so a downstream consumer can compare the model's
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
    ACTION_LABELS,
    validate_known_label,
)


@dataclass(frozen=True)
class ActionClassificationConfig:
    """Configuration for a recommended-action text classifier."""

    text_column: str = "review_text"
    label_column: str = "recommended_action"
    max_features: int = 20_000
    ngram_range: tuple[int, int] = (1, 2)
    random_state: int = 42


def train_action_classifier(
    data: pd.DataFrame,
    config: ActionClassificationConfig | None = None,
) -> Pipeline:
    """Train a TF-IDF + logistic regression recommended-action classifier.

    Args:
        data: Labelled training data with text and action columns.
        config: Training configuration. Defaults to text=``review_text``
            and label=``recommended_action``.

    Returns:
        Fitted scikit-learn Pipeline.
    """
    config = config or ActionClassificationConfig()
    validate_action_labels(data, action_column=config.label_column)
    baseline_config = TextClassificationConfig(
        text_column=config.text_column,
        label_column=config.label_column,
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        random_state=config.random_state,
    )
    return train_text_classifier(data, baseline_config)


def validate_action_labels(
    data: pd.DataFrame, action_column: str = "recommended_action"
) -> None:
    """Validate recommended-action labels in a DataFrame.

    Args:
        data: Input labelled dataset.
        action_column: Column containing action labels.

    Raises:
        ValueError: If the column is missing or contains an unknown label.
    """
    if action_column not in data.columns:
        raise ValueError(f"Missing action column: {action_column}")

    for label in data[action_column].dropna().astype(str).unique():
        validate_known_label(label, ACTION_LABELS, "recommended action")
