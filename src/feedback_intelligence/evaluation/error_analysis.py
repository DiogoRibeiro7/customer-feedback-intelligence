"""Error analysis helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import confusion_matrix


def collect_misclassified_examples(
    data: pd.DataFrame,
    *,
    text_column: str,
    true_column: str,
    predicted_column: str,
) -> pd.DataFrame:
    """Collect rows where the prediction differs from the true label.

    Args:
        data: Dataset containing texts, true labels, and predicted labels.
        text_column: Name of the review text column.
        true_column: Name of the true label column.
        predicted_column: Name of the predicted label column.

    Returns:
        A DataFrame with misclassified examples.

    Raises:
        ValueError: If required columns are missing.
    """
    required_columns = {text_column, true_column, predicted_column}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    columns = [text_column, true_column, predicted_column]
    errors = data.loc[data[true_column] != data[predicted_column], columns]

    return errors.copy()


def confusion_matrix_table(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build a labelled confusion-matrix DataFrame.

    Rows are true labels, columns are predicted labels.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Optional ordering of labels. Defaults to the sorted union
            of values found in ``y_true`` and ``y_pred``.

    Returns:
        A DataFrame with labelled rows and columns.
    """
    if labels is None:
        labels = sorted(set(y_true).union(y_pred))

    matrix = confusion_matrix(list(y_true), list(y_pred), labels=list(labels))
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))


def top_misclassified_pairs(
    matrix: pd.DataFrame,
    *,
    top_k: int = 10,
) -> pd.DataFrame:
    """Return the off-diagonal cells of a confusion matrix with the most errors.

    Args:
        matrix: Labelled confusion matrix as produced by
            :func:`confusion_matrix_table`.
        top_k: Maximum number of rows to return.

    Returns:
        A DataFrame with columns ``true_label``, ``predicted_label``, and
        ``count``, sorted by ``count`` descending.
    """
    rows = []
    for true_label in matrix.index:
        for predicted_label in matrix.columns:
            if true_label == predicted_label:
                continue
            count = int(matrix.loc[true_label, predicted_label])
            if count == 0:
                continue
            rows.append(
                {
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": count,
                }
            )

    columns = ["true_label", "predicted_label", "count"]
    if not rows:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("count", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def label_error_examples(
    data: pd.DataFrame,
    *,
    text_column: str,
    true_column: str,
    predicted_column: str,
    label: str,
    n_examples: int = 5,
) -> dict[str, pd.DataFrame]:
    """Pull false-positive and false-negative examples for a single label.

    Args:
        data: Dataset containing texts and label columns.
        text_column: Name of the review text column.
        true_column: Name of the true label column.
        predicted_column: Name of the predicted label column.
        label: Label of interest.
        n_examples: Maximum number of examples per error type.

    Returns:
        A dict with two DataFrames keyed by ``"false_positives"`` and
        ``"false_negatives"``.

    Raises:
        ValueError: If required columns are missing.
    """
    required = {text_column, true_column, predicted_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    columns = [text_column, true_column, predicted_column]
    false_positives = data.loc[
        (data[predicted_column] == label) & (data[true_column] != label),
        columns,
    ].head(n_examples)
    false_negatives = data.loc[
        (data[true_column] == label) & (data[predicted_column] != label),
        columns,
    ].head(n_examples)

    return {
        "false_positives": false_positives.copy(),
        "false_negatives": false_negatives.copy(),
    }


def multilabel_error_examples(
    data: pd.DataFrame,
    *,
    text_column: str,
    aspect_column: str,
    y_pred: npt.NDArray[Any],
    column_index: int,
    n_examples: int = 5,
) -> dict[str, pd.DataFrame]:
    """Pull FP / FN examples for a single aspect label in a multilabel task.

    Args:
        data: Original dataset including the binary aspect column.
        text_column: Name of the review text column.
        aspect_column: Name of the binary ground-truth column (for
            example ``aspect_packaging``).
        y_pred: Predicted binary matrix of shape ``(n_samples, n_labels)``.
        column_index: Index in ``y_pred`` matching the aspect column.
        n_examples: Maximum number of examples per error type.

    Returns:
        A dict with ``"false_positives"`` and ``"false_negatives"`` DataFrames.
    """
    if text_column not in data.columns or aspect_column not in data.columns:
        raise ValueError(
            f"Missing required columns: {text_column!r} and/or {aspect_column!r}"
        )

    truth = data[aspect_column].astype(int).to_numpy()
    predicted = np.asarray(y_pred)[:, column_index].astype(int)

    fp_mask = (predicted == 1) & (truth == 0)
    fn_mask = (truth == 1) & (predicted == 0)

    base = data[[text_column, aspect_column]].copy()
    base["predicted"] = predicted

    return {
        "false_positives": base.loc[fp_mask].head(n_examples).copy(),
        "false_negatives": base.loc[fn_mask].head(n_examples).copy(),
    }
