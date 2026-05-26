"""Loaders for publicly available customer review datasets.

These loaders fetch a slice of a public dataset from the Hugging Face
``datasets`` hub and normalise the columns to the schema used throughout
this project:

```
review_id, review_text, rating, product_category, created_at, source
```

Not every public dataset exposes all of those fields. Missing fields are
filled with ``None`` so downstream code can assume the columns exist.

The Hugging Face ``datasets`` package is imported lazily so that the rest
of the project remains usable in environments where it is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - import guard for type checkers only
    pass


STANDARD_COLUMNS: tuple[str, ...] = (
    "review_id",
    "review_text",
    "rating",
    "product_category",
    "created_at",
    "source",
)


@dataclass(frozen=True)
class PublicDatasetSpec:
    """Specification for fetching a public reviews dataset.

    Attributes:
        name: Human-friendly identifier (``yelp`` or ``amazon``).
        hf_path: Dataset path on the Hugging Face hub.
        hf_split: Split to read from (e.g. ``train`` or ``test``).
        text_field: Column on the source dataset that contains review text.
        rating_field: Column on the source dataset that contains the rating
            or polarity label. May be ``None`` if no rating exists.
        rating_offset: Value added to the source rating to obtain a 1-5
            star scale. Yelp encodes 1-5 as 0-4 in ``label``, so the
            offset is 1. Ignored when ``rating_mapping`` is set.
        rating_mapping: Optional explicit map from source label to star
            rating. Used when the offset model does not fit — e.g.
            Amazon Polarity's ``{0, 1}`` is mapped to ``{1, 5}`` so the
            weak-supervision sentiment rule has something to work with.
    """

    name: str
    hf_path: str
    hf_split: str
    text_field: str
    rating_field: str | None
    rating_offset: int = 0
    rating_mapping: dict[int, int] | None = None


YELP_REVIEW_FULL = PublicDatasetSpec(
    name="yelp",
    hf_path="yelp_review_full",
    hf_split="train",
    text_field="text",
    rating_field="label",
    rating_offset=1,
)

AMAZON_POLARITY = PublicDatasetSpec(
    name="amazon",
    hf_path="amazon_polarity",
    hf_split="train",
    text_field="content",
    rating_field="label",
    rating_mapping={0: 1, 1: 5},
)

KNOWN_DATASETS: dict[str, PublicDatasetSpec] = {
    "yelp": YELP_REVIEW_FULL,
    "amazon": AMAZON_POLARITY,
}


def _import_load_dataset() -> object:
    """Import ``datasets.load_dataset`` with a friendly error message."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "The 'datasets' package is required to download public review datasets. "
            "Install it with `poetry install` or `pip install datasets`."
        ) from exc

    return load_dataset


def fetch_public_reviews(
    source: str,
    *,
    n_samples: int | None = 5_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fetch a slice of a public reviews dataset and normalise its columns.

    Args:
        source: Dataset identifier. One of ``yelp`` or ``amazon``.
        n_samples: Maximum number of rows to keep. ``None`` keeps the full
            split — usually too large for local experimentation.
        random_state: Seed used for the random sample.

    Returns:
        A DataFrame with the standard column schema.

    Raises:
        ValueError: If ``source`` is not a known dataset.
    """
    if source not in KNOWN_DATASETS:
        known = ", ".join(sorted(KNOWN_DATASETS))
        raise ValueError(f"Unknown source '{source}'. Known sources: {known}")

    spec = KNOWN_DATASETS[source]
    load_dataset = _import_load_dataset()

    raw = load_dataset(spec.hf_path, split=spec.hf_split)  # type: ignore[operator]
    frame = raw.to_pandas()

    if n_samples is not None and len(frame) > n_samples:
        frame = frame.sample(n=n_samples, random_state=random_state).reset_index(drop=True)

    return _normalise_frame(frame, spec)


def _normalise_frame(frame: pd.DataFrame, spec: PublicDatasetSpec) -> pd.DataFrame:
    """Normalise a source DataFrame to the project's standard columns."""
    if spec.text_field not in frame.columns:
        raise ValueError(
            f"Dataset '{spec.name}' is missing expected text field '{spec.text_field}'."
        )

    review_text = frame[spec.text_field].astype(str)

    if spec.rating_field is not None and spec.rating_field in frame.columns:
        raw_rating = frame[spec.rating_field].astype(int)
        if spec.rating_mapping is not None:
            rating = raw_rating.map(spec.rating_mapping).astype(int)
        else:
            rating = raw_rating + spec.rating_offset
    else:
        rating = pd.Series([pd.NA] * len(frame), dtype="Int64")

    normalised = pd.DataFrame(
        {
            "review_id": [f"{spec.name}_{index:06d}" for index in range(len(frame))],
            "review_text": review_text,
            "rating": rating,
            "product_category": pd.Series([pd.NA] * len(frame), dtype="string"),
            "created_at": pd.Series([pd.NaT] * len(frame), dtype="datetime64[ns]"),
            "source": spec.name,
        }
    )

    return normalised[list(STANDARD_COLUMNS)]
