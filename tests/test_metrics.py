"""Tests for evaluation metrics."""

from __future__ import annotations

import pandas as pd

from feedback_intelligence.evaluation.metrics import evaluate_single_label_classification


def test_evaluate_single_label_classification_perfect_predictions() -> None:
    """Perfect predictions should produce perfect accuracy and F1."""
    y_true = pd.Series(["positive", "negative", "positive"])
    y_pred = ["positive", "negative", "positive"]

    metrics = evaluate_single_label_classification(y_true, y_pred)

    assert metrics.accuracy == 1.0
    assert metrics.f1_macro == 1.0
