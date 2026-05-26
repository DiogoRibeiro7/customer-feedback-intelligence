"""Tests for the public-dataset spec helpers.

These tests exercise the rating-normalisation logic without touching the
network — a synthetic source frame is fed through ``_normalise_frame``
directly.
"""

from __future__ import annotations

import pandas as pd

from feedback_intelligence.data.public_datasets import (
    AMAZON_POLARITY,
    YELP_REVIEW_FULL,
    PublicDatasetSpec,
    _normalise_frame,
)


def _amazon_source_frame() -> pd.DataFrame:
    """Mimic the schema HuggingFace returns for amazon_polarity."""
    return pd.DataFrame(
        {
            "label": [0, 1, 0, 1],
            "title": ["bad", "great", "ok-ish", "loved"],
            "content": [
                "terrible product, fell apart",
                "fantastic quality, love it",
                "average and uninspiring",
                "amazing, top notch",
            ],
        }
    )


def _yelp_source_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label": [0, 1, 2, 3, 4],
            "text": ["one", "two", "three", "four", "five"],
        }
    )


def test_amazon_polarity_maps_labels_to_extreme_stars() -> None:
    normalised = _normalise_frame(_amazon_source_frame(), AMAZON_POLARITY)
    assert normalised["rating"].tolist() == [1, 5, 1, 5]
    assert normalised["source"].iloc[0] == "amazon"


def test_yelp_offset_shifts_labels_to_one_indexed_stars() -> None:
    normalised = _normalise_frame(_yelp_source_frame(), YELP_REVIEW_FULL)
    assert normalised["rating"].tolist() == [1, 2, 3, 4, 5]


def test_rating_mapping_takes_precedence_over_offset() -> None:
    spec = PublicDatasetSpec(
        name="custom",
        hf_path="ignored",
        hf_split="train",
        text_field="content",
        rating_field="label",
        rating_offset=10,
        rating_mapping={0: 2, 1: 4},
    )
    source = pd.DataFrame({"label": [0, 1, 1, 0], "content": ["a", "b", "c", "d"]})
    normalised = _normalise_frame(source, spec)
    assert normalised["rating"].tolist() == [2, 4, 4, 2]
