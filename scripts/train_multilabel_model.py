"""Train a baseline multi-label aspect classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.models.multilabel import (
    MultiLabelAspectConfig,
    train_aspect_classifier,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/example_feedback.csv"),
        help="Path to the labelled CSV used for training.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/baseline_aspect_classifier.joblib"),
        help="Where to save the trained model.",
    )
    return parser


def main() -> None:
    """Train and save a multi-label aspect model."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Missing input dataset: {args.input}. "
            "Run scripts/prepare_data.py or scripts/apply_weak_labels.py first."
        )

    data = pd.read_csv(args.input)
    config = MultiLabelAspectConfig(text_column="review_text")

    model = train_aspect_classifier(data, config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)

    print(f"Saved baseline aspect classifier to {args.output}")


if __name__ == "__main__":
    main()
