"""Embedding-based supervised classifiers.

Combines :class:`SentenceEmbeddingTransformer` with logistic regression
to provide a stronger Version-2 alternative to the TF-IDF baselines.

- ``train_embedding_sentiment_model`` — single-label text classifier.
- ``train_embedding_aspect_model`` — multi-label one-vs-rest classifier.

Both return sklearn ``Pipeline`` objects that joblib can persist (the
embedding model itself is not pickled — see
:meth:`SentenceEmbeddingTransformer.__getstate__`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from feedback_intelligence.models.embeddings import (
    EncoderProtocol,
    SentenceEmbeddingTransformer,
)
from feedback_intelligence.preprocessing.labels import aspect_columns


@dataclass(frozen=True)
class EmbeddingSentimentConfig:
    """Configuration for an embedding-based sentiment classifier."""

    text_column: str = "review_text"
    label_column: str = "sentiment"
    model_name: str = "all-MiniLM-L6-v2"
    random_state: int = 42


@dataclass(frozen=True)
class EmbeddingAspectConfig:
    """Configuration for an embedding-based aspect classifier."""

    text_column: str = "review_text"
    aspect_prefix: str = "aspect_"
    model_name: str = "all-MiniLM-L6-v2"
    random_state: int = 42


def build_embedding_sentiment_pipeline(
    *,
    model_name: str = "all-MiniLM-L6-v2",
    random_state: int = 42,
    encoder: EncoderProtocol | None = None,
) -> Pipeline:
    """Build an embedding-backed sentiment pipeline."""
    return Pipeline(
        steps=[
            (
                "embed",
                SentenceEmbeddingTransformer(model_name, encoder=encoder),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1_000,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def build_embedding_aspect_pipeline(
    *,
    model_name: str = "all-MiniLM-L6-v2",
    random_state: int = 42,
    encoder: EncoderProtocol | None = None,
) -> Pipeline:
    """Build an embedding-backed multi-label aspect pipeline."""
    base_classifier = LogisticRegression(
        max_iter=1_000,
        random_state=random_state,
        class_weight="balanced",
    )
    return Pipeline(
        steps=[
            (
                "embed",
                SentenceEmbeddingTransformer(model_name, encoder=encoder),
            ),
            ("classifier", OneVsRestClassifier(base_classifier)),
        ]
    )


def train_embedding_sentiment_model(
    data: pd.DataFrame,
    config: EmbeddingSentimentConfig | None = None,
    *,
    encoder: EncoderProtocol | None = None,
) -> Pipeline:
    """Fit an embedding-based single-label classifier.

    Args:
        data: Labelled training data.
        config: Optional training configuration.
        encoder: Optional pre-instantiated encoder. Useful for tests.

    Returns:
        Fitted scikit-learn Pipeline.

    Raises:
        ValueError: If required columns are missing.
    """
    cfg = config or EmbeddingSentimentConfig()
    required_columns = {cfg.text_column, cfg.label_column}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    pipeline = build_embedding_sentiment_pipeline(
        model_name=cfg.model_name,
        random_state=cfg.random_state,
        encoder=encoder,
    )
    pipeline.fit(
        data[cfg.text_column].astype(str),
        data[cfg.label_column].astype(str),
    )
    return pipeline


def train_embedding_aspect_model(
    data: pd.DataFrame,
    config: EmbeddingAspectConfig | None = None,
    *,
    encoder: EncoderProtocol | None = None,
) -> Pipeline:
    """Fit an embedding-based multi-label aspect classifier."""
    cfg = config or EmbeddingAspectConfig()
    target_columns = aspect_columns(prefix=cfg.aspect_prefix)
    required_columns = {cfg.text_column, *target_columns}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    pipeline = build_embedding_aspect_pipeline(
        model_name=cfg.model_name,
        random_state=cfg.random_state,
        encoder=encoder,
    )
    pipeline.fit(
        data[cfg.text_column].astype(str),
        data[target_columns].astype(int),
    )
    return pipeline


def predict_with_embeddings(
    pipeline: Pipeline,
    texts: Sequence[str] | pd.Series[Any],
) -> list[str]:
    """Convenience wrapper that returns single-label predictions as strings."""
    return [str(value) for value in pipeline.predict([str(text) for text in texts])]
