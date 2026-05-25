"""Tests for the multi-task feedback model."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.models.multitask import (
    MultiTaskFeedbackModel,
    train_multitask_model,
)
from feedback_intelligence.preprocessing.labels import (
    ACTION_LABELS,
    ASPECT_LABELS,
    PRIORITY_LABELS,
    SENTIMENT_LABELS,
)


def _training_frame() -> pd.DataFrame:
    rows = [
        {
            "review_text": "loved every minute, fantastic product, top quality",
            "sentiment": "positive",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_product_quality": 1,
        },
        {
            "review_text": "great product, no issues, would recommend",
            "sentiment": "positive",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_product_quality": 1,
        },
        {
            "review_text": "the package was crushed and torn, terrible packaging",
            "sentiment": "negative",
            "priority": "high",
            "recommended_action": "improve_packaging",
            "aspect_packaging": 1,
        },
        {
            "review_text": "box arrived damaged and wrapping was awful",
            "sentiment": "negative",
            "priority": "high",
            "recommended_action": "improve_packaging",
            "aspect_packaging": 1,
        },
        {
            "review_text": "delivery was slow and tracking never updated",
            "sentiment": "negative",
            "priority": "medium",
            "recommended_action": "fix_delivery_process",
            "aspect_delivery": 1,
        },
        {
            "review_text": "courier lost the package, it never arrived",
            "sentiment": "negative",
            "priority": "critical",
            "recommended_action": "fix_delivery_process",
            "aspect_delivery": 1,
        },
        {
            "review_text": "average experience, nothing special",
            "sentiment": "neutral",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_other": 1,
        },
        {
            "review_text": "good product but slow delivery, mixed feelings",
            "sentiment": "mixed",
            "priority": "medium",
            "recommended_action": "fix_delivery_process",
            "aspect_delivery": 1,
        },
    ]
    frame = pd.DataFrame(rows)
    aspect_columns_ = [f"aspect_{aspect}" for aspect in ASPECT_LABELS]
    for column in aspect_columns_:
        if column not in frame.columns:
            frame[column] = 0
    frame[aspect_columns_] = frame[aspect_columns_].fillna(0).astype(int)
    return frame


def test_train_multitask_model_returns_all_four_label_types() -> None:
    model = train_multitask_model(_training_frame())
    predictions = model.predict(
        ["the package was crushed", "loved it, fantastic"]
    )

    assert len(predictions) == 2
    assert set(predictions["sentiment"]).issubset(set(SENTIMENT_LABELS))
    assert set(predictions["priority"]).issubset(set(PRIORITY_LABELS))
    assert set(predictions["recommended_action"]).issubset(set(ACTION_LABELS))
    expected_aspect_columns = {f"aspect_{aspect}" for aspect in ASPECT_LABELS}
    assert expected_aspect_columns.issubset(predictions.columns)


def test_predict_aspect_probabilities_shape() -> None:
    model = train_multitask_model(_training_frame())
    probabilities = model.predict_aspect_probabilities(
        ["the package was crushed", "loved it"]
    )
    assert probabilities.shape == (2, len(ASPECT_LABELS))


def test_predict_before_fit_raises() -> None:
    model = MultiTaskFeedbackModel()
    with pytest.raises(RuntimeError, match="has not been fitted"):
        model.predict(["whatever"])


def test_train_multitask_model_rejects_unknown_priority() -> None:
    bad = _training_frame()
    bad.loc[0, "priority"] = "urgent"
    with pytest.raises(ValueError, match="Unknown priority label"):
        train_multitask_model(bad)


def test_train_multitask_model_missing_aspect_column_raises() -> None:
    bad = _training_frame().drop(columns=["aspect_packaging"])
    with pytest.raises(ValueError, match="Missing required columns"):
        train_multitask_model(bad)
