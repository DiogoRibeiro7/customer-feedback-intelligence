"""Label definitions and encoding helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

ASPECT_LABELS: tuple[str, ...] = (
    "packaging",
    "delivery",
    "price",
    "product_quality",
    "customer_support",
    "usability",
    "durability",
    "size_fit",
    "availability",
    "returns_refunds",
    "documentation",
    "other",
)

SENTIMENT_LABELS: tuple[str, ...] = ("positive", "neutral", "negative", "mixed")
PRIORITY_LABELS: tuple[str, ...] = ("low", "medium", "high", "critical")

ACTION_LABELS: tuple[str, ...] = (
    "improve_packaging",
    "fix_delivery_process",
    "improve_quality_control",
    "adjust_pricing",
    "improve_support_response",
    "update_documentation",
    "investigate_defect",
    "no_action_needed",
)


@dataclass(frozen=True)
class FeedbackLabelSchema:
    """Container for the supervised feedback labels."""

    aspects: tuple[str, ...] = ASPECT_LABELS
    sentiments: tuple[str, ...] = SENTIMENT_LABELS
    priorities: tuple[str, ...] = PRIORITY_LABELS
    actions: tuple[str, ...] = ACTION_LABELS


def aspect_columns(prefix: str = "aspect_") -> list[str]:
    """Return binary aspect column names.

    Args:
        prefix: Prefix used in the labelled dataset.

    Returns:
        List of aspect column names.
    """
    return [f"{prefix}{label}" for label in ASPECT_LABELS]


def require_binary_aspect_columns(
    data: pd.DataFrame, aspect_column_names: Sequence[str]
) -> None:
    """Validate that aspect columns exist and contain no NaN values.

    Aspect columns are documented as binary 0/1 indicators. Without
    this check, a missing column raises a confusing KeyError on the
    column access and a NaN cell raises a cryptic
    ``TypeError: int() argument must be ... not 'NAType'`` deep
    inside pandas when ``astype(int)`` runs.

    Args:
        data: Labelled dataset.
        aspect_column_names: Column names expected to be binary.

    Raises:
        ValueError: When a column is missing or contains NaN.
    """
    missing = [
        column for column in aspect_column_names if column not in data.columns
    ]
    if missing:
        raise ValueError(f"Missing aspect columns: {', '.join(missing)}")

    nan_columns = [
        column for column in aspect_column_names if data[column].isna().any()
    ]
    if nan_columns:
        raise ValueError(
            "Aspect columns contain NaN values (expected 0/1 only): "
            f"{', '.join(nan_columns)}"
        )


def validate_known_label(label: str, valid_labels: tuple[str, ...], label_type: str) -> None:
    """Validate that a label belongs to a known set.

    Args:
        label: Label to validate.
        valid_labels: Allowed labels.
        label_type: Human-readable label type used in the error message.

    Raises:
        ValueError: If label is not valid.
    """
    if label not in valid_labels:
        valid = ", ".join(valid_labels)
        raise ValueError(f"Unknown {label_type} label '{label}'. Expected one of: {valid}")
