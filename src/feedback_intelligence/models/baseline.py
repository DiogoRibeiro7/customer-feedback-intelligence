"""Baseline supervised models for customer feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class TextClassificationConfig:
    """Configuration for a baseline text classifier."""

    text_column: str = "review_text"
    label_column: str = "sentiment"
    max_features: int = 20_000
    ngram_range: tuple[int, int] = (1, 2)
    random_state: int = 42


def build_tfidf_logistic_regression_pipeline(
    *,
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
    random_state: int = 42,
) -> Pipeline:
    """Build a TF-IDF + Logistic Regression pipeline.

    Args:
        max_features: Maximum number of TF-IDF features.
        ngram_range: Minimum and maximum n-gram size.
        random_state: Random seed for the classifier.

    Returns:
        A scikit-learn Pipeline.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    strip_accents="unicode",
                    lowercase=True,
                ),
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


def train_text_classifier(
    data: pd.DataFrame,
    config: TextClassificationConfig,
) -> Pipeline:
    """Train a baseline text classifier.

    Args:
        data: Labelled training data.
        config: Training configuration.

    Returns:
        Fitted scikit-learn Pipeline.

    Raises:
        ValueError: If required columns are missing.
    """
    required_columns = {config.text_column, config.label_column}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    model = build_tfidf_logistic_regression_pipeline(
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        random_state=config.random_state,
    )

    model.fit(data[config.text_column].astype(str), data[config.label_column].astype(str))

    return model


def predict_text_labels(model: Pipeline, texts: pd.Series[Any] | list[str]) -> list[str]:
    """Predict labels for a collection of review texts.

    Args:
        model: Fitted scikit-learn compatible model.
        texts: Texts to classify.

    Returns:
        Predicted labels as strings.
    """
    predictions = model.predict(texts)
    return [str(prediction) for prediction in predictions]
