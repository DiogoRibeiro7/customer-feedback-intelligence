"""Tests for the transformer sentiment classifier.

The HuggingFace backend is replaced by a deterministic in-memory
backend so the test suite runs without ``transformers`` or ``torch``
installed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from feedback_intelligence.models.transformer_sentiment import (
    LABEL_MAP_FILENAME,
    TransformerBackend,
    TransformerSentimentClassifier,
    TransformerSentimentConfig,
    train_transformer_sentiment_model,
)
from feedback_intelligence.preprocessing.labels import SENTIMENT_LABELS

BACKEND_STATE_FILENAME = "backend_state.json"


class _MajorityClassBackend:
    """In-memory backend that returns the most common training label.

    Mimics the public surface of :class:`HuggingFaceTransformerBackend`
    but stores its state as a tiny JSON file, so save/load is trivial.
    """

    def __init__(self, model_name: str, num_labels: int) -> None:
        self.model_name = model_name
        self.num_labels = num_labels
        self._majority_id: int | None = None

    def fit(
        self,
        texts: Sequence[str],
        label_ids: Sequence[int],
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        max_length: int,
    ) -> None:
        if not label_ids:
            raise ValueError("Cannot fit on empty label set.")
        counts: dict[int, int] = {}
        for label_id in label_ids:
            counts[label_id] = counts.get(label_id, 0) + 1
        self._majority_id = max(counts.items(), key=lambda item: item[1])[0]

    def predict(self, texts: Sequence[str]) -> list[int]:
        if self._majority_id is None:
            raise RuntimeError("Backend has not been fitted.")
        return [self._majority_id for _ in texts]

    def save(self, directory: Path) -> None:
        if self._majority_id is None:
            raise RuntimeError("Backend has not been fitted.")
        payload = {"majority_id": self._majority_id, "num_labels": self.num_labels}
        (directory / BACKEND_STATE_FILENAME).write_text(json.dumps(payload))

    def load(self, directory: Path) -> None:
        payload = json.loads((directory / BACKEND_STATE_FILENAME).read_text())
        self._majority_id = int(payload["majority_id"])
        self.num_labels = int(payload["num_labels"])


def _backend_factory(model_name: str, num_labels: int) -> TransformerBackend:
    return _MajorityClassBackend(model_name=model_name, num_labels=num_labels)


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"review_text": "loved every minute, fantastic", "sentiment": "positive"},
            {"review_text": "great product, no issues", "sentiment": "positive"},
            {"review_text": "amazing experience, top quality", "sentiment": "positive"},
            {"review_text": "the package was crushed and torn", "sentiment": "negative"},
            {"review_text": "delivery was slow and terrible", "sentiment": "negative"},
            {"review_text": "average experience, nothing special", "sentiment": "neutral"},
            {"review_text": "good but slow delivery, mixed feelings", "sentiment": "mixed"},
        ]
    )


def test_fit_predict_returns_known_sentiment_labels() -> None:
    model = train_transformer_sentiment_model(
        _training_frame(),
        TransformerSentimentConfig(epochs=1),
        backend_factory=_backend_factory,
    )
    predictions = model.predict(["loved it", "the package was crushed"])
    assert len(predictions) == 2
    assert all(label in SENTIMENT_LABELS for label in predictions)


def test_predict_before_fit_raises() -> None:
    model = TransformerSentimentClassifier(backend_factory=_backend_factory)
    with pytest.raises(RuntimeError, match="has not been fitted"):
        model.predict(["whatever"])


def test_fit_rejects_unknown_sentiment_label() -> None:
    bad = _training_frame()
    bad.loc[0, "sentiment"] = "very_positive"
    with pytest.raises(ValueError, match="Unknown sentiment label"):
        train_transformer_sentiment_model(
            bad,
            TransformerSentimentConfig(epochs=1),
            backend_factory=_backend_factory,
        )


def test_fit_validates_required_columns() -> None:
    bad = _training_frame().drop(columns=["sentiment"])
    with pytest.raises(ValueError, match="Missing required columns"):
        train_transformer_sentiment_model(
            bad,
            TransformerSentimentConfig(epochs=1),
            backend_factory=_backend_factory,
        )


def test_save_load_round_trip_preserves_predictions(tmp_path: Path) -> None:
    model = train_transformer_sentiment_model(
        _training_frame(),
        TransformerSentimentConfig(epochs=1),
        backend_factory=_backend_factory,
    )
    save_dir = tmp_path / "xfmr"
    model.save(save_dir)

    assert (save_dir / LABEL_MAP_FILENAME).exists()
    assert (save_dir / BACKEND_STATE_FILENAME).exists()

    loaded = TransformerSentimentClassifier.load(
        save_dir, backend_factory=_backend_factory
    )
    texts = ["the package was crushed", "loved it"]
    assert loaded.predict(texts) == model.predict(texts)


def test_load_fails_without_label_map(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing label map"):
        TransformerSentimentClassifier.load(
            tmp_path, backend_factory=_backend_factory
        )
