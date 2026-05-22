"""Tests for error-analysis helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from feedback_intelligence.evaluation.error_analysis import (
    collect_misclassified_examples,
    confusion_matrix_table,
    label_error_examples,
    multilabel_error_examples,
    top_misclassified_pairs,
)


def test_collect_misclassified_examples_returns_errors_only() -> None:
    data = pd.DataFrame(
        {
            "review_text": ["a", "b", "c", "d"],
            "y_true": ["positive", "negative", "neutral", "positive"],
            "y_pred": ["positive", "positive", "neutral", "negative"],
        }
    )

    errors = collect_misclassified_examples(
        data,
        text_column="review_text",
        true_column="y_true",
        predicted_column="y_pred",
    )

    assert len(errors) == 2
    assert list(errors["review_text"]) == ["b", "d"]


def test_confusion_matrix_table_is_labelled() -> None:
    y_true = ["positive", "negative", "positive", "neutral"]
    y_pred = ["positive", "positive", "negative", "neutral"]

    matrix = confusion_matrix_table(y_true, y_pred)

    assert matrix.loc["positive", "positive"] == 1
    assert matrix.loc["positive", "negative"] == 1
    assert matrix.loc["negative", "positive"] == 1
    assert matrix.loc["neutral", "neutral"] == 1


def test_top_misclassified_pairs_skips_diagonal() -> None:
    matrix = pd.DataFrame(
        [[5, 1, 0], [2, 4, 0], [0, 3, 1]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )

    top = top_misclassified_pairs(matrix, top_k=10)

    assert (top["true_label"] != top["predicted_label"]).all()
    assert list(top["count"]) == sorted(list(top["count"]), reverse=True)
    assert top.iloc[0]["count"] == 3


def test_label_error_examples_returns_fp_and_fn() -> None:
    data = pd.DataFrame(
        {
            "review_text": ["a", "b", "c", "d"],
            "y_true": ["pos", "neg", "pos", "neg"],
            "y_pred": ["pos", "pos", "neg", "neg"],
        }
    )

    examples = label_error_examples(
        data,
        text_column="review_text",
        true_column="y_true",
        predicted_column="y_pred",
        label="pos",
    )

    assert list(examples["false_positives"]["review_text"]) == ["b"]
    assert list(examples["false_negatives"]["review_text"]) == ["c"]


def test_label_error_examples_requires_columns() -> None:
    data = pd.DataFrame({"review_text": ["a"]})
    with pytest.raises(ValueError):
        label_error_examples(
            data,
            text_column="review_text",
            true_column="missing",
            predicted_column="also_missing",
            label="x",
        )


def test_multilabel_error_examples_finds_fp_and_fn() -> None:
    data = pd.DataFrame(
        {
            "review_text": ["a", "b", "c"],
            "aspect_packaging": [1, 0, 1],
        }
    )
    y_pred = np.array([[0], [1], [1]])

    examples = multilabel_error_examples(
        data,
        text_column="review_text",
        aspect_column="aspect_packaging",
        y_pred=y_pred,
        column_index=0,
    )

    assert list(examples["false_negatives"]["review_text"]) == ["a"]
    assert list(examples["false_positives"]["review_text"]) == ["b"]
