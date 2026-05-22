"""Train a baseline sentiment classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.models.baseline import TextClassificationConfig, train_text_classifier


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
        default=Path("models/baseline_sentiment.joblib"),
        help="Where to save the trained model.",
    )
    parser.add_argument(
        "--label-column",
        default="sentiment",
        help="Name of the column containing the target label.",
    )
    return parser


def main() -> None:
    """Train and save a baseline sentiment model."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Missing input dataset: {args.input}. "
            "Run scripts/prepare_data.py or scripts/apply_weak_labels.py first."
        )

    data = pd.read_csv(args.input)
    config = TextClassificationConfig(text_column="review_text", label_column=args.label_column)

    model = train_text_classifier(data, config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)

    print(f"Saved baseline sentiment model to {args.output}")


if __name__ == "__main__":
    main()
