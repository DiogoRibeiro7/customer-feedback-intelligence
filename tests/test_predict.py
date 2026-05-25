"""Tests for the batch-inference module."""

from __future__ import annotations

import pandas as pd

from feedback_intelligence.models.action import train_action_classifier
from feedback_intelligence.models.baseline import (
    TextClassificationConfig,
    train_text_classifier,
)
from feedback_intelligence.models.multilabel import (
    MultiLabelAspectConfig,
    train_aspect_classifier,
)
from feedback_intelligence.models.predict import predict_feedback
from feedback_intelligence.models.priority import train_priority_classifier
from feedback_intelligence.preprocessing.labels import (
    ACTION_LABELS,
    ASPECT_LABELS,
    PRIORITY_LABELS,
    SENTIMENT_LABELS,
)


def _training_frame() -> pd.DataFrame:
    rows = [
        {
            "review_text": "the package arrived crushed and broken",
            "rating": 1,
            "sentiment": "negative",
            "aspect_packaging": 1,
            "aspect_delivery": 0,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "delivery was so slow and tracking never worked",
            "rating": 2,
            "sentiment": "negative",
            "aspect_packaging": 0,
            "aspect_delivery": 1,
            "aspect_product_quality": 0,
        },
        {
            "review_text": "fantastic product, amazing quality, loved it",
            "rating": 5,
            "sentiment": "positive",
            "aspect_packaging": 0,
            "aspect_delivery": 0,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "loved the fast delivery, great box too",
            "rating": 5,
            "sentiment": "positive",
            "aspect_packaging": 1,
            "aspect_delivery": 1,
            "aspect_product_quality": 0,
        },
    ]
    frame = pd.DataFrame(rows)
    for aspect in ASPECT_LABELS:
        column = f"aspect_{aspect}"
        if column not in frame.columns:
            frame[column] = 0
    return frame


def test_predict_feedback_returns_full_schema() -> None:
    train = _training_frame()
    sentiment_model = train_text_classifier(
        train,
        TextClassificationConfig(text_column="review_text", label_column="sentiment"),
    )
    aspect_model = train_aspect_classifier(
        train, MultiLabelAspectConfig(text_column="review_text")
    )

    texts = [
        "the package was crushed and broken on arrival",
        "fantastic quality, loved it",
    ]
    bundle = predict_feedback(
        texts,
        sentiment_model=sentiment_model,
        aspect_model=aspect_model,
        ratings=[1, 5],
    )

    predictions = bundle.predictions
    assert len(predictions) == 2

    expected_aspect_columns = {f"aspect_{aspect}" for aspect in ASPECT_LABELS}
    assert expected_aspect_columns.issubset(predictions.columns)
    assert {"sentiment", "priority", "recommended_action"}.issubset(predictions.columns)

    assert set(predictions["sentiment"]).issubset(set(SENTIMENT_LABELS))
    assert set(predictions["priority"]).issubset(set(PRIORITY_LABELS))
    assert set(predictions["recommended_action"]).issubset(set(ACTION_LABELS))


def test_predict_feedback_uses_action_model_when_provided() -> None:
    train = _training_frame()
    sentiment_model = train_text_classifier(
        train,
        TextClassificationConfig(text_column="review_text", label_column="sentiment"),
    )
    aspect_model = train_aspect_classifier(
        train, MultiLabelAspectConfig(text_column="review_text")
    )

    none = "no_action_needed"
    pack = "improve_packaging"
    action_train = pd.DataFrame(
        [
            {"review_text": "loved it, fantastic", "recommended_action": none},
            {"review_text": "great product, no issues", "recommended_action": none},
            {"review_text": "package was crushed and torn", "recommended_action": pack},
            {"review_text": "box arrived damaged, wrapping awful", "recommended_action": pack},
        ]
    )
    action_model = train_action_classifier(action_train)

    bundle = predict_feedback(
        ["the package was crushed and torn", "loved every minute of it"],
        sentiment_model=sentiment_model,
        aspect_model=aspect_model,
        action_model=action_model,
        ratings=[1, 5],
    )

    predictions = bundle.predictions
    assert set(predictions["recommended_action"]).issubset(set(ACTION_LABELS))


def test_predict_feedback_uses_priority_model_when_provided() -> None:
    train = _training_frame()
    sentiment_model = train_text_classifier(
        train,
        TextClassificationConfig(text_column="review_text", label_column="sentiment"),
    )
    aspect_model = train_aspect_classifier(
        train, MultiLabelAspectConfig(text_column="review_text")
    )

    priority_train = pd.DataFrame(
        [
            {"review_text": "loved it, amazing", "priority": "low"},
            {"review_text": "great product, no issues", "priority": "low"},
            {"review_text": "package was crushed and broken", "priority": "high"},
            {"review_text": "delivery slow, box damaged", "priority": "high"},
        ]
    )
    priority_model = train_priority_classifier(priority_train)

    bundle = predict_feedback(
        ["the package was crushed and broken", "loved every minute of it"],
        sentiment_model=sentiment_model,
        aspect_model=aspect_model,
        priority_model=priority_model,
        ratings=[1, 5],
    )

    predictions = bundle.predictions
    assert set(predictions["priority"]).issubset(set(PRIORITY_LABELS))


def test_predict_feedback_returns_probabilities_when_requested() -> None:
    train = _training_frame()
    sentiment_model = train_text_classifier(
        train,
        TextClassificationConfig(text_column="review_text", label_column="sentiment"),
    )
    aspect_model = train_aspect_classifier(
        train, MultiLabelAspectConfig(text_column="review_text")
    )

    bundle = predict_feedback(
        ["the package was crushed"],
        sentiment_model=sentiment_model,
        aspect_model=aspect_model,
        return_probabilities=True,
    )

    assert bundle.aspect_probabilities is not None
    assert bundle.aspect_probabilities.shape == (1, len(ASPECT_LABELS))
