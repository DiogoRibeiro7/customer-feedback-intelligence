"""Tests for label-validation helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from feedback_intelligence.models.multilabel import (
    MultiLabelAspectConfig,
    train_aspect_classifier,
)
from feedback_intelligence.preprocessing.labels import (
    aspect_columns,
    require_binary_aspect_columns,
)


def _binary_frame() -> pd.DataFrame:
    rows = [
        {"review_text": "a", "aspect_packaging": 1, "aspect_delivery": 0},
        {"review_text": "b", "aspect_packaging": 0, "aspect_delivery": 1},
    ]
    frame = pd.DataFrame(rows)
    for column in aspect_columns():
        if column not in frame.columns:
            frame[column] = 0
    return frame


def test_require_binary_aspect_columns_passes_on_clean_frame() -> None:
    require_binary_aspect_columns(_binary_frame(), aspect_columns())


def test_require_binary_aspect_columns_reports_missing() -> None:
    data = _binary_frame().drop(columns=["aspect_packaging"])
    with pytest.raises(ValueError, match="Missing aspect columns: aspect_packaging"):
        require_binary_aspect_columns(data, aspect_columns())


def test_require_binary_aspect_columns_reports_nan() -> None:
    """Regression: cryptic ``TypeError: int() argument ... not 'NAType'``
    used to leak from pandas when ``astype(int)`` ran on a NaN cell."""
    data = _binary_frame()
    data.loc[0, "aspect_packaging"] = pd.NA
    with pytest.raises(
        ValueError, match="Aspect columns contain NaN values.*aspect_packaging"
    ):
        require_binary_aspect_columns(data, aspect_columns())


def test_train_aspect_classifier_surfaces_clear_error_on_nan() -> None:
    """Validation flows through to library entrypoints that previously
    crashed deep inside pandas ``astype(int)``."""
    data = _binary_frame()
    data.loc[0, "aspect_delivery"] = pd.NA
    with pytest.raises(ValueError, match="Aspect columns contain NaN values"):
        train_aspect_classifier(data, MultiLabelAspectConfig())
