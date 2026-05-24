"""Tests for the sentence-embedding transformer and embedding classifiers.

The tests inject a deterministic fake encoder so the suite can run in CI
without pulling the heavy ``sentence-transformers`` dependency.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from feedback_intelligence.models.embedding_classifier import (
    EmbeddingAspectConfig,
    EmbeddingSentimentConfig,
    train_embedding_aspect_model,
    train_embedding_sentiment_model,
)
from feedback_intelligence.models.embeddings import SentenceEmbeddingTransformer
from feedback_intelligence.preprocessing.labels import (
    ACTION_LABELS,
    ASPECT_LABELS,
    PRIORITY_LABELS,
    SENTIMENT_LABELS,
)

EMBEDDING_DIM = 32


class FakeEncoder:
    """Deterministic encoder that hashes each text into a fixed-size vector.

    The vector is informative enough that a logistic regression can
    separate the small fixtures used in tests, but it requires no
    external model download.
    """

    def encode(self, sentences: Sequence[str], **_: object) -> np.ndarray:
        vectors = []
        for sentence in sentences:
            digest = hashlib.sha256(sentence.encode("utf-8")).digest()
            base = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            base = base / 255.0
            tiled = np.tile(base, EMBEDDING_DIM // base.size + 1)[:EMBEDDING_DIM]
            length = float(len(sentence)) / 200.0
            vectors.append(np.concatenate([tiled, [length, length * 2.0]]))
        return np.asarray(vectors, dtype=np.float32)


def _training_frame() -> pd.DataFrame:
    rows = [
        {
            "review_text": "the package arrived crushed and broken",
            "sentiment": "negative",
            "aspect_packaging": 1,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "fantastic product, amazing quality, loved it",
            "sentiment": "positive",
            "aspect_packaging": 0,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "delivery was very slow and tracking never worked",
            "sentiment": "negative",
            "aspect_packaging": 0,
            "aspect_product_quality": 0,
        },
        {
            "review_text": "lovely staff, great place, will return",
            "sentiment": "positive",
            "aspect_packaging": 0,
            "aspect_product_quality": 0,
        },
    ]
    frame = pd.DataFrame(rows)
    for aspect in ASPECT_LABELS:
        column = f"aspect_{aspect}"
        if column not in frame.columns:
            frame[column] = 0
    return frame


def test_sentence_embedding_transformer_uses_injected_encoder() -> None:
    transformer = SentenceEmbeddingTransformer(encoder=FakeEncoder())
    embeddings = transformer.transform(["a", "b", "c"])
    assert embeddings.shape == (3, EMBEDDING_DIM + 2)
    assert embeddings.dtype == np.float32


def test_sentence_embedding_transformer_drops_encoder_on_pickle(
    tmp_path: Path,
) -> None:
    transformer = SentenceEmbeddingTransformer(encoder=FakeEncoder())
    transformer.transform(["warmup"])  # exercise the encoder
    path = tmp_path / "transformer.joblib"
    joblib.dump(transformer, path)
    loaded = joblib.load(path)
    assert loaded._encoder is None
    assert loaded.model_name == transformer.model_name


def test_train_embedding_sentiment_model_predicts_known_classes() -> None:
    train = _training_frame()
    model = train_embedding_sentiment_model(
        train,
        EmbeddingSentimentConfig(),
        encoder=FakeEncoder(),
    )

    predictions = list(model.predict(train["review_text"].astype(str)))
    assert set(predictions).issubset(set(SENTIMENT_LABELS))


def test_train_embedding_aspect_model_returns_full_label_matrix() -> None:
    train = _training_frame()
    model = train_embedding_aspect_model(
        train,
        EmbeddingAspectConfig(),
        encoder=FakeEncoder(),
    )

    predictions = np.asarray(model.predict(train["review_text"].astype(str)))
    assert predictions.shape == (len(train), len(ASPECT_LABELS))


def test_embedding_classifier_outputs_use_schema_labels() -> None:
    train = _training_frame()
    model = train_embedding_sentiment_model(
        train,
        EmbeddingSentimentConfig(label_column="sentiment"),
        encoder=FakeEncoder(),
    )
    predictions = list(model.predict(["any new text", "more text"]))
    assert all(value in SENTIMENT_LABELS for value in predictions)
    # Smoke check that priority and action label sets remain importable
    # alongside this module (avoids accidental schema drift).
    assert PRIORITY_LABELS
    assert ACTION_LABELS


def test_train_embedding_sentiment_model_validates_columns() -> None:
    with pytest.raises(ValueError):
        train_embedding_sentiment_model(
            pd.DataFrame({"text": ["a"]}),
            EmbeddingSentimentConfig(),
            encoder=FakeEncoder(),
        )
