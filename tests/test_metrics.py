"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from feedback_intelligence.evaluation.metrics import (
    evaluate_multilabel_classification,
    evaluate_single_label_classification,
    per_label_classification_report,
    per_label_multilabel_report,
)


def test_evaluate_single_label_classification_perfect_predictions() -> None:
    """Perfect predictions should produce perfect accuracy and F1."""
    y_true = pd.Series(["positive", "negative", "positive"])
    y_pred = ["positive", "negative", "positive"]

    metrics = evaluate_single_label_classification(y_true, y_pred)

    assert metrics.accuracy == 1.0
    assert metrics.f1_macro == 1.0


def test_per_label_classification_report_includes_each_label() -> None:
    y_true = pd.Series(["a", "a", "b", "b"])
    y_pred = ["a", "b", "b", "b"]

    report = per_label_classification_report(y_true, y_pred)

    labels = set(report["label"])
    assert {"a", "b"}.issubset(labels)
    assert (report["support"] >= 0).all()


def test_evaluate_multilabel_classification_perfect() -> None:
    y_true = np.array([[1, 0, 1], [0, 1, 0]])
    y_pred = np.array([[1, 0, 1], [0, 1, 0]])

    metrics = evaluate_multilabel_classification(y_true, y_pred)

    assert metrics.subset_accuracy == 1.0
    assert metrics.hamming_loss == 0.0
    assert metrics.f1_micro == 1.0
    assert metrics.f1_macro == 1.0


def test_evaluate_multilabel_classification_partial() -> None:
    y_true = np.array([[1, 0, 1], [0, 1, 0]])
    y_pred = np.array([[1, 0, 0], [0, 1, 0]])  # one wrong cell

    metrics = evaluate_multilabel_classification(y_true, y_pred)

    assert metrics.subset_accuracy == 0.5
    assert metrics.hamming_loss == pytest_approx_one_sixth()
    assert 0.0 < metrics.f1_micro < 1.0


def pytest_approx_one_sixth() -> float:
    return 1.0 / 6.0


def test_per_label_multilabel_report_rows_match_labels() -> None:
    y_true = np.array([[1, 0], [0, 1], [1, 1]])
    y_pred = np.array([[1, 0], [0, 0], [1, 1]])
    labels = ["packaging", "delivery"]

    report = per_label_multilabel_report(y_true, y_pred, label_names=labels)

    assert list(report["label"]) == labels
    assert report.loc[report["label"] == "packaging", "f1"].iloc[0] == 1.0
