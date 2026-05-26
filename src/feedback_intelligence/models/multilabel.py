"""Multi-label aspect classification models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from feedback_intelligence.preprocessing.labels import aspect_columns


@dataclass(frozen=True)
class MultiLabelAspectConfig:
    """Configuration for multi-label aspect classification."""

    text_column: str = "review_text"
    aspect_prefix: str = "aspect_"
    max_features: int = 30_000
    random_state: int = 42


def build_multilabel_aspect_pipeline(
    *,
    max_features: int = 30_000,
    random_state: int = 42,
) -> Pipeline:
    """Build a multi-label aspect classifier.

    Args:
        max_features: Maximum number of TF-IDF features.
        random_state: Random seed for the classifier.

    Returns:
        A scikit-learn Pipeline.
    """
    base_classifier = LogisticRegression(
        max_iter=1_000,
        random_state=random_state,
        class_weight="balanced",
    )

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            ("classifier", OneVsRestClassifier(base_classifier)),
        ]
    )


def train_aspect_classifier(
    data: pd.DataFrame,
    config: MultiLabelAspectConfig | None = None,
) -> Pipeline:
    """Train a multi-label aspect classifier.

    Args:
        data: Labelled training data with binary aspect columns.
        config: Optional training configuration.

    Returns:
        Fitted scikit-learn Pipeline.

    Raises:
        ValueError: If required columns are missing.
    """
    cfg = config or MultiLabelAspectConfig()
    target_columns = aspect_columns(prefix=cfg.aspect_prefix)
    required_columns = {cfg.text_column, *target_columns}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    model = build_multilabel_aspect_pipeline(
        max_features=cfg.max_features,
        random_state=cfg.random_state,
    )

    model.fit(data[cfg.text_column].astype(str), data[target_columns].astype(int))

    return model


def predict_label_probabilities(
    model: Pipeline,
    texts: pd.Series | Sequence[str],
) -> npt.NDArray[Any]:
    """Run ``predict_proba`` on a multilabel pipeline and return a 2-D matrix.

    ``OneVsRestClassifier.predict_proba`` already returns a
    ``(n_samples, n_labels)`` array, so this is mostly a typed wrapper
    that also accepts pandas Series and plain sequences.
    """
    classifier: Any = model
    probabilities = classifier.predict_proba(list(texts))
    return np.asarray(probabilities)


def apply_thresholds(
    probabilities: npt.NDArray[Any],
    thresholds: Sequence[float] | npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Convert a probability matrix into binary predictions per label.

    Args:
        probabilities: Array of shape ``(n_samples, n_labels)``.
        thresholds: One probability threshold per label, in column order.

    Returns:
        Binary integer array of the same shape as ``probabilities``.

    Raises:
        ValueError: If the number of thresholds does not match the
            number of label columns.
    """
    probability_array = np.asarray(probabilities)
    threshold_array = np.asarray(thresholds, dtype=float)

    if threshold_array.shape[0] != probability_array.shape[1]:
        raise ValueError(
            "Number of thresholds must match the number of label columns: "
            f"got {threshold_array.shape[0]} thresholds for "
            f"{probability_array.shape[1]} columns."
        )

    return (probability_array >= threshold_array).astype(int)


def tune_label_thresholds(
    y_true: npt.NDArray[Any] | pd.DataFrame,
    probabilities: npt.NDArray[Any],
    *,
    threshold_grid: Sequence[float] | None = None,
    minimum_positive_support: int = 5,
    fallback_threshold: float = 0.5,
) -> npt.NDArray[Any]:
    """Choose one decision threshold per label that maximises F1 on the input.

    Args:
        y_true: Ground-truth binary matrix of shape ``(n_samples, n_labels)``.
        probabilities: Predicted probability matrix of the same shape.
        threshold_grid: Candidate thresholds to evaluate. Defaults to
            ``np.linspace(0.05, 0.95, 19)``.
        minimum_positive_support: Labels with fewer than this many
            positive examples keep ``fallback_threshold`` rather than
            being tuned on near-empty signal.
        fallback_threshold: Threshold returned for labels that cannot be
            tuned.

    Returns:
        Array of per-label thresholds.
    """
    truth_array = np.asarray(y_true)
    probability_array = np.asarray(probabilities)

    if truth_array.shape != probability_array.shape:
        raise ValueError(
            "y_true and probabilities must have the same shape."
        )

    grid: Sequence[float] | npt.NDArray[Any]
    grid = np.linspace(0.05, 0.95, 19) if threshold_grid is None else threshold_grid

    candidate_thresholds = np.asarray(list(grid), dtype=float)
    n_labels = truth_array.shape[1]
    chosen = np.full(n_labels, fill_value=fallback_threshold, dtype=float)

    for label_index in range(n_labels):
        column_truth = truth_array[:, label_index]
        column_probabilities = probability_array[:, label_index]

        if column_truth.sum() < minimum_positive_support:
            continue

        best_f1 = -1.0
        best_threshold = fallback_threshold
        for candidate in candidate_thresholds:
            predicted = (column_probabilities >= candidate).astype(int)
            score = float(
                f1_score(column_truth, predicted, zero_division=0)
            )
            if score > best_f1:
                best_f1 = score
                best_threshold = float(candidate)

        chosen[label_index] = best_threshold

    return chosen
