"""Sentence-embedding transformer for scikit-learn pipelines.

Wraps a :mod:`sentence_transformers` encoder behind the sklearn
``fit``/``transform`` API so it can drop into an
``sklearn.pipeline.Pipeline`` and be persisted with ``joblib``.

The heavy encoder model is loaded lazily on the first ``transform``
call and is deliberately excluded from the pickle payload via
``__getstate__``, so the joblib artefact stays small and the encoder
is re-instantiated (from the local ``sentence-transformers`` cache or
the Hub) on each load.

The ``sentence-transformers`` package is an optional dependency of
this project. Install it via:

    poetry install --with embeddings

A custom encoder can be injected for testing by passing the
``encoder`` argument to :class:`SentenceEmbeddingTransformer` — the
class will then skip the lazy import entirely.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np


class EncoderProtocol(Protocol):
    """Minimal interface expected of a sentence encoder."""

    def encode(self, sentences: Sequence[str]) -> np.ndarray: ...


class SentenceEmbeddingTransformer:
    """scikit-learn transformer that converts texts into dense embeddings.

    Attributes:
        model_name: Identifier of the underlying ``sentence-transformers``
            model. Defaults to ``all-MiniLM-L6-v2`` (~80MB, 384-dim).
        normalize: When ``True``, returned embeddings are L2-normalised so
            cosine similarity becomes a dot product.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        normalize: bool = True,
        encoder: EncoderProtocol | None = None,
    ) -> None:
        self.model_name = model_name
        self.normalize = normalize
        self._encoder: EncoderProtocol | None = encoder

    def _ensure_encoder(self) -> EncoderProtocol:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import (  # type: ignore[import-not-found]
                SentenceTransformer,
            )
        except ImportError as exc:  # pragma: no cover - exercised without the dep
            raise ImportError(
                "The 'sentence-transformers' package is required for embedding "
                "models. Install it with `poetry install --with embeddings`."
            ) from exc
        self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def fit(
        self,
        X: Sequence[str],  # noqa: N803 - sklearn signature
        y: object = None,
    ) -> SentenceEmbeddingTransformer:
        """No-op fit kept for sklearn compatibility."""
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:  # noqa: N803
        """Encode a batch of texts as a dense matrix.

        Args:
            X: Texts to encode.

        Returns:
            A ``(n_samples, embedding_dim)`` float matrix.
        """
        encoder = self._ensure_encoder()
        embeddings = encoder.encode(
            [str(text) for text in X],
            convert_to_numpy=True,  # type: ignore[call-arg]
            show_progress_bar=False,  # type: ignore[call-arg]
            normalize_embeddings=self.normalize,  # type: ignore[call-arg]
        )
        return np.asarray(embeddings, dtype=np.float32)

    def fit_transform(
        self,
        X: Sequence[str],  # noqa: N803
        y: object = None,
    ) -> np.ndarray:
        """Convenience for sklearn pipeline contracts."""
        return self.transform(X)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_encoder"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._encoder = None
