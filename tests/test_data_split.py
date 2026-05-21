"""Tests for data splitting helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.data.split import split_feedback_data


def test_split_feedback_data_returns_train_and_test() -> None:
    """The split helper should return non-empty train and test datasets."""
    data = pd.DataFrame(
        {
            "review_text": [f"review {index}" for index in range(20)],
            "sentiment": ["positive", "negative"] * 10,
        }
    )

    train, test = split_feedback_data(data, test_size=0.25, random_state=42)

    assert len(train) == 15
    assert len(test) == 5


def test_split_feedback_data_rejects_invalid_test_size() -> None:
    """Invalid test sizes should raise a ValueError."""
    data = pd.DataFrame({"review_text": ["a", "b"]})

    with pytest.raises(ValueError):
        split_feedback_data(data, test_size=1.2)
