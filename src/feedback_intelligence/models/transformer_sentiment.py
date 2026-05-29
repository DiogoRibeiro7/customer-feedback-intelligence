"""Fine-tuned transformer sentiment classifier (Version 3).

Wraps a HuggingFace ``AutoModelForSequenceClassification`` behind a
small, scikit-learn-shaped interface so the rest of the project can
treat it like the other classifiers — `.predict(texts)` returns the
same string labels, and the model persists to / loads from a single
directory.

The heavy ``transformers`` + ``torch`` dependencies are isolated
behind a ``TransformerBackend`` Protocol, so:

- the training code lives in :class:`HuggingFaceTransformerBackend`,
  which lazy-imports ``transformers`` and ``torch`` only at fit /
  predict time;
- unit tests inject a deterministic fake backend (no torch needed);
- swapping in a different transformer (e.g. RoBERTa, smaller distilled
  variants) is just changing ``model_name``.

Install the optional group with ``poetry install --with transformer``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from feedback_intelligence.preprocessing.labels import (
    SENTIMENT_LABELS,
    validate_known_label,
)

LABEL_MAP_FILENAME = "label_map.json"


class TransformerBackend(Protocol):
    """Minimal interface a transformer backend must satisfy."""

    model_name: str
    num_labels: int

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
        """Fine-tune the model on ``(texts, label_ids)``."""

    def predict(self, texts: Sequence[str]) -> list[int]:
        """Return a predicted class id per input text."""

    def save(self, directory: Path) -> None:
        """Persist model + tokenizer to ``directory``."""

    def load(self, directory: Path) -> None:
        """Mutate ``self`` to wrap the model + tokenizer at ``directory``."""


BackendFactory = Callable[[str, int], TransformerBackend]


@dataclass(frozen=True)
class TransformerSentimentConfig:
    """Configuration for a transformer sentiment classifier."""

    text_column: str = "review_text"
    label_column: str = "sentiment"
    model_name: str = "distilbert-base-uncased"
    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 5e-5
    max_length: int = 256
    random_state: int = 42


@dataclass
class TransformerSentimentClassifier:
    """Fine-tuned transformer for single-label sentiment classification."""

    config: TransformerSentimentConfig = field(
        default_factory=TransformerSentimentConfig
    )
    backend_factory: BackendFactory | None = None
    label_to_id: dict[str, int] = field(default_factory=dict)
    id_to_label: dict[int, str] = field(default_factory=dict)
    _backend: TransformerBackend | None = field(default=None, repr=False)

    def fit(self, data: pd.DataFrame) -> TransformerSentimentClassifier:
        """Fine-tune the model on a labelled DataFrame."""
        text_column = self.config.text_column
        label_column = self.config.label_column
        missing = {text_column, label_column}.difference(data.columns)
        if missing:
            raise ValueError(
                f"Missing required columns: {', '.join(sorted(missing))}"
            )

        labels = data[label_column].dropna().astype(str).tolist()
        for label in set(labels):
            validate_known_label(label, SENTIMENT_LABELS, "sentiment")

        ordered_labels = [label for label in SENTIMENT_LABELS if label in set(labels)]
        self.label_to_id = {label: index for index, label in enumerate(ordered_labels)}
        self.id_to_label = {index: label for label, index in self.label_to_id.items()}

        texts = data[text_column].astype(str).tolist()
        label_ids = [self.label_to_id[label] for label in labels]

        factory = self.backend_factory or _default_backend_factory
        self._backend = factory(self.config.model_name, len(ordered_labels))
        self._backend.fit(
            texts,
            label_ids,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            max_length=self.config.max_length,
        )
        return self

    def predict(self, texts: Sequence[str] | pd.Series[Any]) -> list[str]:
        """Predict a sentiment label per input text."""
        self._require_fitted()
        assert self._backend is not None
        predicted_ids = self._backend.predict([str(item) for item in texts])
        return [self.id_to_label[index] for index in predicted_ids]

    def save(self, directory: Path | str) -> None:
        """Persist the model and label map to ``directory``."""
        self._require_fitted()
        assert self._backend is not None
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._backend.save(directory)
        payload = {
            "model_name": self.config.model_name,
            "id_to_label": {
                str(index): label for index, label in self.id_to_label.items()
            },
        }
        (directory / LABEL_MAP_FILENAME).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(
        cls,
        directory: Path | str,
        *,
        backend_factory: BackendFactory | None = None,
    ) -> TransformerSentimentClassifier:
        """Load a previously saved classifier from a directory."""
        directory = Path(directory)
        label_map_path = directory / LABEL_MAP_FILENAME
        if not label_map_path.exists():
            raise FileNotFoundError(
                f"Missing label map at {label_map_path}. "
                "Was the model trained with TransformerSentimentClassifier.save?"
            )
        payload = json.loads(label_map_path.read_text())
        id_to_label = {int(index): label for index, label in payload["id_to_label"].items()}

        instance = cls(
            config=TransformerSentimentConfig(model_name=payload["model_name"]),
            backend_factory=backend_factory,
        )
        instance.id_to_label = id_to_label
        instance.label_to_id = {label: index for index, label in id_to_label.items()}

        factory = backend_factory or _default_backend_factory
        instance._backend = factory(payload["model_name"], len(id_to_label))
        instance._backend.load(directory)
        return instance

    def _require_fitted(self) -> None:
        if self._backend is None:
            raise RuntimeError(
                "TransformerSentimentClassifier has not been fitted. "
                "Call .fit(data) first."
            )


def _default_backend_factory(model_name: str, num_labels: int) -> TransformerBackend:
    """Return the real HuggingFace backend with lazy imports."""
    return HuggingFaceTransformerBackend(model_name=model_name, num_labels=num_labels)


@dataclass
class HuggingFaceTransformerBackend:
    """Real backend that uses HuggingFace ``transformers`` and PyTorch."""

    model_name: str
    num_labels: int
    _model: Any = field(default=None, repr=False)
    _tokenizer: Any = field(default=None, repr=False)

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
        """Fine-tune the underlying transformer."""
        torch, hf = self._ensure_imports()
        self._tokenizer = hf["AutoTokenizer"].from_pretrained(self.model_name)
        self._model = hf["AutoModelForSequenceClassification"].from_pretrained(
            self.model_name, num_labels=self.num_labels
        )

        encodings = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        dataset = _TorchClassificationDataset(encodings, list(label_ids), torch)

        training_args = hf["TrainingArguments"](
            output_dir="./_xfmr_tmp",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            report_to=[],
            save_strategy="no",
            logging_strategy="no",
            disable_tqdm=True,
        )
        trainer = hf["Trainer"](
            model=self._model, args=training_args, train_dataset=dataset
        )
        trainer.train()

    def predict(self, texts: Sequence[str]) -> list[int]:
        """Run a forward pass and return argmax class ids."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("HuggingFaceTransformerBackend has not been fitted.")
        torch, _ = self._ensure_imports()
        self._model.eval()
        encodings = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**encodings).logits
        return [int(value) for value in logits.argmax(dim=-1).tolist()]

    def save(self, directory: Path) -> None:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("HuggingFaceTransformerBackend has not been fitted.")
        self._model.save_pretrained(directory)
        self._tokenizer.save_pretrained(directory)

    def load(self, directory: Path) -> None:
        _, hf = self._ensure_imports()
        self._tokenizer = hf["AutoTokenizer"].from_pretrained(directory)
        self._model = hf["AutoModelForSequenceClassification"].from_pretrained(directory)

    @staticmethod
    def _ensure_imports() -> tuple[Any, dict[str, Any]]:
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:  # pragma: no cover - exercised without the dep
            raise ImportError(
                "The 'transformers' and 'torch' packages are required. "
                "Install them with `poetry install --with transformer`."
            ) from exc
        return torch, {
            "AutoTokenizer": AutoTokenizer,
            "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
            "Trainer": Trainer,
            "TrainingArguments": TrainingArguments,
        }


class _TorchClassificationDataset:
    """Thin torch ``Dataset`` wrapper kept inline to avoid leaking torch types."""

    def __init__(
        self,
        encodings: Any,  # noqa: ANN401 — HF BatchEncoding, untyped externally
        label_ids: list[int],
        torch_module: Any,  # noqa: ANN401 — runtime torch module reference
    ) -> None:
        self._encodings = encodings
        self._label_ids = label_ids
        self._torch = torch_module

    def __len__(self) -> int:
        return len(self._label_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "input_ids": self._encodings["input_ids"][index],
            "attention_mask": self._encodings["attention_mask"][index],
            "labels": self._torch.tensor(self._label_ids[index], dtype=self._torch.long),
        }


def train_transformer_sentiment_model(
    data: pd.DataFrame,
    config: TransformerSentimentConfig | None = None,
    *,
    backend_factory: BackendFactory | None = None,
) -> TransformerSentimentClassifier:
    """Convenience wrapper that constructs and fits a transformer classifier."""
    classifier = TransformerSentimentClassifier(
        config=config or TransformerSentimentConfig(),
        backend_factory=backend_factory,
    )
    return classifier.fit(data)
