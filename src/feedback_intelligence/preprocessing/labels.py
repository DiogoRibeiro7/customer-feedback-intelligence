"""Label definitions and encoding helpers."""

from __future__ import annotations

from dataclasses import dataclass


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
