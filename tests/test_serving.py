"""Tests for the FastAPI service.

A tiny multi-task model is trained inline and persisted with joblib,
then loaded into a fresh FastAPI app via the dependency-injection point
on ``create_app``. The full request/response cycle runs through the
standard ``TestClient``.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from feedback_intelligence.models.multitask import (  # noqa: E402
    train_multitask_model,
)
from feedback_intelligence.preprocessing.labels import (  # noqa: E402
    ACTION_LABELS,
    ASPECT_LABELS,
    PRIORITY_LABELS,
    SENTIMENT_LABELS,
)
from feedback_intelligence.serving.app import create_app  # noqa: E402


def _training_frame() -> pd.DataFrame:
    rows = [
        {
            "review_text": "loved every minute, fantastic top quality",
            "sentiment": "positive",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_product_quality": 1,
        },
        {
            "review_text": "great product no issues",
            "sentiment": "positive",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_product_quality": 1,
        },
        {
            "review_text": "the package was crushed and torn",
            "sentiment": "negative",
            "priority": "high",
            "recommended_action": "improve_packaging",
            "aspect_packaging": 1,
        },
        {
            "review_text": "box arrived damaged wrapping was awful",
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
            "review_text": "courier lost the package never arrived",
            "sentiment": "negative",
            "priority": "critical",
            "recommended_action": "fix_delivery_process",
            "aspect_delivery": 1,
        },
        {
            "review_text": "average experience nothing special",
            "sentiment": "neutral",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_other": 1,
        },
        {
            "review_text": "good but slow delivery mixed feelings",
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


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    """Train a tiny multitask model and persist it to a tmp path."""
    model = train_multitask_model(_training_frame())
    path = tmp_path / "multitask.joblib"
    joblib.dump(model, path)
    return path


def test_health_endpoint_reports_loaded_model(model_path: Path) -> None:
    app = create_app(model_path=model_path)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_path"] == str(model_path)


def test_predict_endpoint_returns_four_label_types(model_path: Path) -> None:
    app = create_app(model_path=model_path)
    payload = {
        "reviews": [
            {"review_text": "the package was crushed", "rating": 1},
            {"review_text": "loved it, fantastic"},
        ]
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200, response.text
    body = response.json()
    predictions = body["predictions"]
    assert len(predictions) == 2

    first = predictions[0]
    assert first["review_text"] == "the package was crushed"
    assert first["rating"] == 1
    assert isinstance(first["aspects"], list)
    assert first["sentiment"] in SENTIMENT_LABELS
    assert first["priority"] in PRIORITY_LABELS
    assert first["recommended_action"] in ACTION_LABELS
    assert all(aspect in ASPECT_LABELS for aspect in first["aspects"])

    second = predictions[1]
    assert second["rating"] is None


def test_predict_rejects_empty_batch(model_path: Path) -> None:
    app = create_app(model_path=model_path)
    with TestClient(app) as client:
        response = client.post("/predict", json={"reviews": []})
    assert response.status_code == 422


def test_predict_rejects_empty_review_text(model_path: Path) -> None:
    app = create_app(model_path=model_path)
    with TestClient(app) as client:
        response = client.post(
            "/predict", json={"reviews": [{"review_text": ""}]}
        )
    assert response.status_code == 422


def test_app_startup_fails_loudly_when_model_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.joblib"
    app = create_app(model_path=missing)
    with pytest.raises(RuntimeError, match="Multi-task model not found"):
        with TestClient(app):
            pass
