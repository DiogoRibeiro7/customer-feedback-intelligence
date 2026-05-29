"""Batch inference helpers.

Combines a trained sentiment classifier and a trained multi-label
aspect classifier into a single end-to-end prediction step that returns
all four supervised label types (aspects, sentiment, priority,
recommended action).

Priority and recommended action are each produced either by a trained
classifier (when ``priority_model`` / ``action_model`` is provided) or
by the weak-supervision rule used to generate training labels.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.pipeline import Pipeline

from feedback_intelligence.models.multilabel import (
    apply_thresholds,
    predict_label_probabilities,
)
from feedback_intelligence.preprocessing.labels import aspect_columns
from feedback_intelligence.preprocessing.weak_labels import (
    apply_action_labels,
    apply_priority_labels,
)


@dataclass(frozen=True)
class PredictionBundle:
    """Container for a batch-prediction run.

    Attributes:
        predictions: A DataFrame with ``review_text``, ``sentiment``,
            ``priority``, ``recommended_action``, and one ``aspect_*``
            column per known aspect.
        aspect_probabilities: Optional probability matrix
            ``(n_samples, n_aspects)`` when the aspect model was
            queried with ``return_probabilities=True``.
    """

    predictions: pd.DataFrame
    aspect_probabilities: npt.NDArray[Any] | None = None


def load_thresholds_json(path: Path) -> npt.NDArray[Any]:
    """Load per-aspect thresholds written by ``scripts/tune_thresholds.py``."""
    payload = json.loads(Path(path).read_text())
    return np.asarray(payload["thresholds"], dtype=float)


def predict_feedback(
    texts: Sequence[str] | pd.Series[Any],
    *,
    sentiment_model: Pipeline,
    aspect_model: Pipeline,
    aspect_thresholds: npt.NDArray[Any] | None = None,
    ratings: Sequence[int | None] | pd.Series[Any] | None = None,
    priority_model: Pipeline | None = None,
    action_model: Pipeline | None = None,
    return_probabilities: bool = False,
) -> PredictionBundle:
    """Run sentiment and aspect prediction, then derive priority and action.

    Args:
        texts: Review texts to score.
        sentiment_model: Fitted single-label sentiment pipeline.
        aspect_model: Fitted multi-label aspect pipeline.
        aspect_thresholds: Optional per-aspect decision thresholds. When
            provided, the aspect model is queried via ``predict_proba``
            and thresholds are applied. When omitted, the model's own
            ``predict`` output is used.
        ratings: Optional 1-5 ratings used by the priority rule. When
            omitted, priority is derived from sentiment plus aspect
            count without rating signal.
        priority_model: Optional fitted priority classifier. When
            provided, priority is taken from the model. When omitted,
            priority is derived from the weak rule on
            ``(sentiment, rating, aspect_count)``.
        action_model: Optional fitted recommended-action classifier.
            When provided, action is taken from the model. When
            omitted, action is derived from the weak rule on
            ``(sentiment, aspects)``.
        return_probabilities: When ``True``, also returns the raw
            aspect probability matrix in the bundle.

    Returns:
        PredictionBundle.
    """
    text_list = [str(item) for item in texts]
    aspect_cols = aspect_columns()
    label_names = [column.removeprefix("aspect_") for column in aspect_cols]

    sentiment_predictions = list(sentiment_model.predict(text_list))

    probabilities: npt.NDArray[Any] | None = None
    if aspect_thresholds is None:
        aspect_binary = np.asarray(aspect_model.predict(text_list))
        if return_probabilities:
            probabilities = predict_label_probabilities(aspect_model, text_list)
    else:
        probabilities = predict_label_probabilities(aspect_model, text_list)
        aspect_binary = apply_thresholds(probabilities, aspect_thresholds)

    if aspect_binary.shape[1] != len(aspect_cols):
        raise ValueError(
            f"Aspect model produced {aspect_binary.shape[1]} columns but "
            f"the schema expects {len(aspect_cols)} ({', '.join(label_names)})."
        )

    frame = pd.DataFrame({"review_text": text_list})
    for column, values in zip(aspect_cols, aspect_binary.T, strict=True):
        frame[column] = values.astype(int)
    frame["sentiment"] = sentiment_predictions

    if ratings is not None:
        frame["rating"] = list(ratings)
    elif "rating" not in frame.columns:
        frame["rating"] = pd.NA

    if priority_model is None:
        with_priority = apply_priority_labels(frame)
    else:
        priority_predictions = [str(label) for label in priority_model.predict(text_list)]
        with_priority = frame.assign(priority=priority_predictions)

    if action_model is None:
        with_action = apply_action_labels(with_priority)
    else:
        action_predictions = [str(label) for label in action_model.predict(text_list)]
        with_action = with_priority.assign(recommended_action=action_predictions)

    return PredictionBundle(
        predictions=with_action,
        aspect_probabilities=probabilities if return_probabilities else None,
    )
