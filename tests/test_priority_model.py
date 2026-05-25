"""Tests for the priority classifier."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.models.priority import (
    PriorityClassificationConfig,
    train_priority_classifier,
    validate_priority_labels,
)
from feedback_intelligence.preprocessing.labels import PRIORITY_LABELS


def _training_frame() -> pd.DataFrame:
    rows = [
        {"review_text": "loved this, fantastic product", "priority": "low"},
        {"review_text": "everything was fine, nothing to report", "priority": "low"},
        {"review_text": "average experience, not great", "priority": "medium"},
        {"review_text": "okay but slow delivery, a bit annoying", "priority": "medium"},
        {
            "review_text": "the package was crushed and broken, terrible quality",
            "priority": "high",
        },
        {
            "review_text": "delivery was slow and the box came damaged",
            "priority": "high",
        },
        {
            "review_text": "absolutely awful, broken, never arrived, worst experience ever",
            "priority": "critical",
        },
        {
            "review_text": "horrible product, broke immediately, refund refused, disgusting",
            "priority": "critical",
        },
    ]
    return pd.DataFrame(rows)


def test_train_priority_classifier_predicts_known_labels() -> None:
    model = train_priority_classifier(_training_frame())
    predictions = list(model.predict(["the package was crushed", "loved it"]))
    assert all(label in PRIORITY_LABELS for label in predictions)


def test_train_priority_classifier_rejects_unknown_label() -> None:
    bad = _training_frame()
    bad.loc[0, "priority"] = "urgent"
    with pytest.raises(ValueError, match="Unknown priority label"):
        train_priority_classifier(bad)


def test_train_priority_classifier_custom_label_column() -> None:
    frame = _training_frame().rename(columns={"priority": "prio"})
    config = PriorityClassificationConfig(label_column="prio")
    model = train_priority_classifier(frame, config)
    assert list(model.predict(["loved it"]))


def test_validate_priority_labels_missing_column() -> None:
    with pytest.raises(ValueError, match="Missing priority column"):
        validate_priority_labels(pd.DataFrame({"text": ["x"]}))
