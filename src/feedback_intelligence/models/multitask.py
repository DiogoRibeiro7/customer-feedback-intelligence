"""Multi-task feedback classifier.

A single model that jointly produces all four supervised labels —
sentiment, priority, recommended action, and the 12 binary aspect
columns — from a shared TF-IDF text representation.

Compared with the four separate pipelines, this version:

- transforms each review with TF-IDF once instead of four times at
  inference;
- ships as a single joblib artifact;
- still trains an independent classifier per task on top of the shared
  features, so per-task numbers should match the single-task baselines
  give-or-take the random seed.

The classifier heads use the same ``class_weight="balanced"`` logistic
regression base as the single-task models, so behaviour stays
consistent with the rest of the project.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from feedback_intelligence.models.action import validate_action_labels
from feedback_intelligence.models.priority import validate_priority_labels
from feedback_intelligence.preprocessing.labels import (
    SENTIMENT_LABELS,
    aspect_columns,
    require_binary_aspect_columns,
    validate_known_label,
)


@dataclass(frozen=True)
class MultiTaskConfig:
    """Configuration for the multi-task feedback model."""

    text_column: str = "review_text"
    sentiment_column: str = "sentiment"
    priority_column: str = "priority"
    action_column: str = "recommended_action"
    aspect_prefix: str = "aspect_"
    max_features: int = 30_000
    ngram_range: tuple[int, int] = (1, 2)
    random_state: int = 42


@dataclass
class MultiTaskFeedbackModel:
    """Shared-encoder model with one head per supervised task."""

    config: MultiTaskConfig = field(default_factory=MultiTaskConfig)
    vectorizer: TfidfVectorizer | None = None
    sentiment_head: LogisticRegression | None = None
    priority_head: LogisticRegression | None = None
    action_head: LogisticRegression | None = None
    aspect_head: OneVsRestClassifier | None = None
    aspect_columns_: list[str] | None = None

    def fit(self, data: pd.DataFrame) -> MultiTaskFeedbackModel:
        """Fit the shared encoder and all four task heads.

        Args:
            data: Labelled training data containing the text column, the
                three single-label columns, and the 12 ``aspect_*``
                binary columns.

        Returns:
            ``self``, fitted in place.

        Raises:
            ValueError: If any required column is missing or contains an
                unknown label.
        """
        self._validate_columns(data)
        self._validate_labels(data)

        texts = data[self.config.text_column].astype(str)
        features = self._build_vectorizer().fit_transform(texts)

        self.sentiment_head = self._build_logistic_head().fit(
            features, data[self.config.sentiment_column].astype(str)
        )
        self.priority_head = self._build_logistic_head().fit(
            features, data[self.config.priority_column].astype(str)
        )
        self.action_head = self._build_logistic_head().fit(
            features, data[self.config.action_column].astype(str)
        )

        aspect_cols = aspect_columns(prefix=self.config.aspect_prefix)
        self.aspect_columns_ = aspect_cols
        self.aspect_head = OneVsRestClassifier(self._build_logistic_head()).fit(
            features, data[aspect_cols].astype(int).to_numpy()
        )
        return self

    def predict(self, texts: Sequence[str] | pd.Series[Any]) -> pd.DataFrame:
        """Predict all four label types for a batch of texts.

        Args:
            texts: Review texts to score.

        Returns:
            DataFrame with ``review_text``, ``sentiment``, ``priority``,
            ``recommended_action``, and one ``aspect_*`` binary column
            per known aspect.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._require_fitted()
        assert self.vectorizer is not None
        assert self.sentiment_head is not None
        assert self.priority_head is not None
        assert self.action_head is not None
        assert self.aspect_head is not None
        assert self.aspect_columns_ is not None

        text_list = [str(item) for item in texts]
        features = self.vectorizer.transform(text_list)

        aspect_predictions = np.asarray(self.aspect_head.predict(features))
        frame = pd.DataFrame({"review_text": text_list})
        for column, values in zip(
            self.aspect_columns_, aspect_predictions.T, strict=True
        ):
            frame[column] = values.astype(int)
        frame["sentiment"] = [str(label) for label in self.sentiment_head.predict(features)]
        frame["priority"] = [str(label) for label in self.priority_head.predict(features)]
        frame["recommended_action"] = [
            str(label) for label in self.action_head.predict(features)
        ]
        return frame

    def predict_aspect_probabilities(
        self, texts: Sequence[str] | pd.Series[Any]
    ) -> npt.NDArray[Any]:
        """Return the raw per-aspect probability matrix.

        Args:
            texts: Review texts to score.

        Returns:
            Array of shape ``(n_samples, n_aspects)``.
        """
        self._require_fitted()
        assert self.vectorizer is not None
        assert self.aspect_head is not None

        features = self.vectorizer.transform([str(item) for item in texts])
        return np.asarray(self.aspect_head.predict_proba(features))

    def _build_vectorizer(self) -> TfidfVectorizer:
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.max_features,
            ngram_range=self.config.ngram_range,
            strip_accents="unicode",
            lowercase=True,
        )
        return self.vectorizer

    def _build_logistic_head(self) -> LogisticRegression:
        return LogisticRegression(
            max_iter=1_000,
            random_state=self.config.random_state,
            class_weight="balanced",
        )

    def _validate_columns(self, data: pd.DataFrame) -> None:
        aspect_cols = aspect_columns(prefix=self.config.aspect_prefix)
        scalar_required = {
            self.config.text_column,
            self.config.sentiment_column,
            self.config.priority_column,
            self.config.action_column,
        }
        missing = scalar_required.difference(data.columns)
        if missing:
            raise ValueError(
                f"Missing required columns: {', '.join(sorted(missing))}"
            )
        require_binary_aspect_columns(data, aspect_cols)

    def _validate_labels(self, data: pd.DataFrame) -> None:
        for label in (
            data[self.config.sentiment_column].dropna().astype(str).unique()
        ):
            validate_known_label(label, SENTIMENT_LABELS, "sentiment")
        validate_priority_labels(data, priority_column=self.config.priority_column)
        validate_action_labels(data, action_column=self.config.action_column)

    def _require_fitted(self) -> None:
        if (
            self.vectorizer is None
            or self.sentiment_head is None
            or self.priority_head is None
            or self.action_head is None
            or self.aspect_head is None
        ):
            raise RuntimeError(
                "MultiTaskFeedbackModel has not been fitted. Call .fit() first."
            )


def train_multitask_model(
    data: pd.DataFrame,
    config: MultiTaskConfig | None = None,
) -> MultiTaskFeedbackModel:
    """Convenience wrapper that constructs and fits a multi-task model."""
    model = MultiTaskFeedbackModel(config=config or MultiTaskConfig())
    return model.fit(data)
