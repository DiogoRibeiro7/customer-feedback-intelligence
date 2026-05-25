"""Tests for the recommended-action classifier."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.models.action import (
    ActionClassificationConfig,
    train_action_classifier,
    validate_action_labels,
)
from feedback_intelligence.preprocessing.labels import ACTION_LABELS


def _row(text: str, action: str) -> dict[str, str]:
    return {"review_text": text, "recommended_action": action}


def _training_frame() -> pd.DataFrame:
    rows = [
        _row("loved every minute, fantastic experience", "no_action_needed"),
        _row("great product, would buy again", "no_action_needed"),
        _row("the package was crushed and torn", "improve_packaging"),
        _row("box arrived damaged, wrapping was awful", "improve_packaging"),
        _row("delivery was slow, tracking never updated", "fix_delivery_process"),
        _row("courier lost the package, never arrived", "fix_delivery_process"),
        _row("broken on first use, defective unit", "improve_quality_control"),
        _row("poor quality, fell apart after a week", "improve_quality_control"),
    ]
    return pd.DataFrame(rows)


def test_train_action_classifier_predicts_known_labels() -> None:
    model = train_action_classifier(_training_frame())
    predictions = list(model.predict(["package was crushed", "loved it"]))
    assert all(label in ACTION_LABELS for label in predictions)


def test_train_action_classifier_rejects_unknown_label() -> None:
    bad = _training_frame()
    bad.loc[0, "recommended_action"] = "do_something"
    with pytest.raises(ValueError, match="Unknown recommended action label"):
        train_action_classifier(bad)


def test_train_action_classifier_custom_label_column() -> None:
    frame = _training_frame().rename(columns={"recommended_action": "action"})
    config = ActionClassificationConfig(label_column="action")
    model = train_action_classifier(frame, config)
    assert list(model.predict(["loved it"]))


def test_validate_action_labels_missing_column() -> None:
    with pytest.raises(ValueError, match="Missing action column"):
        validate_action_labels(pd.DataFrame({"text": ["x"]}))
