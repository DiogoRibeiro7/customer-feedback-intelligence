"""Model evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


@dataclass(frozen=True)
class ClassificationMetrics:
    """Basic classification metrics."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def evaluate_single_label_classification(y_true: pd.Series, y_pred: list[str]) -> ClassificationMetrics:
    """Evaluate a single-label classifier.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.

    Returns:
        ClassificationMetrics.
    """
    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )
