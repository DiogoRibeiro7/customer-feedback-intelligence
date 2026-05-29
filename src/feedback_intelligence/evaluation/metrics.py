"""Model evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Basic classification metrics."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


@dataclass(frozen=True)
class MultiLabelMetrics:
    """Aggregate metrics for a multi-label classifier."""

    subset_accuracy: float
    hamming_loss: float
    precision_micro: float
    recall_micro: float
    f1_micro: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def evaluate_single_label_classification(
    y_true: pd.Series[Any],
    y_pred: list[str],
) -> ClassificationMetrics:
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


def per_label_classification_report(
    y_true: pd.Series[Any],
    y_pred: Sequence[str],
) -> pd.DataFrame:
    """Build a per-label precision / recall / F1 table for a single-label task."""
    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label, scores in report.items():
        if not isinstance(scores, dict):
            continue
        rows.append(
            {
                "label": label,
                "precision": float(scores["precision"]),
                "recall": float(scores["recall"]),
                "f1": float(scores["f1-score"]),
                "support": int(scores["support"]),
            }
        )
    return pd.DataFrame(rows)


def evaluate_multilabel_classification(
    y_true: pd.DataFrame | npt.NDArray[Any],
    y_pred: pd.DataFrame | npt.NDArray[Any],
) -> MultiLabelMetrics:
    """Evaluate a multi-label classifier on aggregate metrics.

    Args:
        y_true: Ground-truth binary matrix of shape ``(n_samples, n_labels)``.
        y_pred: Predicted binary matrix of shape ``(n_samples, n_labels)``.

    Returns:
        MultiLabelMetrics with subset accuracy, Hamming loss, and
        micro/macro precision, recall, and F1.
    """
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)

    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        true_array, pred_array, average="micro", zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        true_array, pred_array, average="macro", zero_division=0
    )

    return MultiLabelMetrics(
        subset_accuracy=float(accuracy_score(true_array, pred_array)),
        hamming_loss=float(hamming_loss(true_array, pred_array)),
        precision_micro=float(precision_micro),
        recall_micro=float(recall_micro),
        f1_micro=float(f1_micro),
        precision_macro=float(precision_macro),
        recall_macro=float(recall_macro),
        f1_macro=float(f1_macro),
    )


def per_label_multilabel_report(
    y_true: pd.DataFrame | npt.NDArray[Any],
    y_pred: pd.DataFrame | npt.NDArray[Any],
    label_names: Sequence[str],
) -> pd.DataFrame:
    """Build a per-label precision / recall / F1 table for multi-label tasks.

    Args:
        y_true: Ground-truth binary matrix of shape ``(n_samples, n_labels)``.
        y_pred: Predicted binary matrix of shape ``(n_samples, n_labels)``.
        label_names: Names for each label column, in column order.

    Returns:
        A DataFrame with one row per label.
    """
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        true_array,
        pred_array,
        average=None,
        zero_division=0,
        labels=list(range(true_array.shape[1])),
    )

    return pd.DataFrame(
        {
            "label": list(label_names),
            "precision": [float(value) for value in precision],
            "recall": [float(value) for value in recall],
            "f1": [float(value) for value in f1],
            "support": [int(value) for value in support],
        }
    )
