"""Tests for multilabel threshold helpers."""

from __future__ import annotations

import numpy as np
import pytest

from feedback_intelligence.models.multilabel import (
    apply_thresholds,
    tune_label_thresholds,
)


def test_apply_thresholds_uses_per_label_cutoffs() -> None:
    probabilities = np.array(
        [
            [0.6, 0.2, 0.9],
            [0.4, 0.8, 0.3],
        ]
    )
    thresholds = [0.5, 0.7, 0.5]

    binary = apply_thresholds(probabilities, thresholds)

    assert binary.tolist() == [
        [1, 0, 1],
        [0, 1, 0],
    ]


def test_apply_thresholds_rejects_shape_mismatch() -> None:
    probabilities = np.zeros((3, 2))
    with pytest.raises(ValueError):
        apply_thresholds(probabilities, [0.5])


def test_tune_label_thresholds_picks_best_f1_per_label() -> None:
    y_true = np.array(
        [
            [1, 1],
            [1, 0],
            [0, 1],
            [0, 0],
            [1, 1],
            [0, 0],
        ]
    )
    # Column 0: well separated, almost any threshold above ~0.3 perfect.
    # Column 1: needs a high threshold to avoid the false positive at row 3.
    probabilities = np.array(
        [
            [0.9, 0.9],
            [0.8, 0.4],
            [0.2, 0.8],
            [0.1, 0.55],
            [0.95, 0.95],
            [0.05, 0.2],
        ]
    )

    thresholds = tune_label_thresholds(
        y_true, probabilities, minimum_positive_support=1
    )

    assert thresholds.shape == (2,)
    assert thresholds[1] > 0.55


def test_tune_label_thresholds_falls_back_for_empty_columns() -> None:
    y_true = np.zeros((4, 2), dtype=int)
    probabilities = np.array([[0.1, 0.5], [0.2, 0.7], [0.3, 0.8], [0.4, 0.2]])

    thresholds = tune_label_thresholds(
        y_true, probabilities, fallback_threshold=0.42
    )

    assert thresholds.tolist() == [0.42, 0.42]


def test_tune_label_thresholds_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        tune_label_thresholds(np.zeros((3, 2)), np.zeros((3, 3)))
