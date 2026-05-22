"""Tune per-label decision thresholds for a multilabel aspect classifier.

Splits the input dataset into train/validation, fits per-label thresholds
on the validation predictions, and writes a JSON file that
``scripts/evaluate_model.py`` can consume via ``--thresholds``.

Example:

    python scripts/tune_thresholds.py \
        --input data/processed/yelp_train.csv \
        --model models/yelp_aspects.joblib \
        --output models/yelp_aspects_thresholds.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.data.split import split_feedback_data
from feedback_intelligence.models.multilabel import (
    predict_label_probabilities,
    tune_label_thresholds,
)
from feedback_intelligence.preprocessing.labels import aspect_columns


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Labelled CSV (typically the train split).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the trained multilabel joblib model.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON file for the tuned thresholds.",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Fraction of the input used as a tuning set (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for the validation split (default: 42).",
    )
    return parser


def main() -> None:
    """Run the threshold-tuning command line interface."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input dataset: {args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"Missing model: {args.model}")

    data = pd.read_csv(args.input)
    aspect_cols = aspect_columns()
    missing = [column for column in aspect_cols if column not in data.columns]
    if missing:
        raise ValueError(f"Missing aspect columns: {', '.join(missing)}")

    _, validation = split_feedback_data(
        data,
        test_size=args.validation_size,
        random_state=args.random_state,
    )
    print(f"Tuning thresholds on {len(validation):,} validation rows...")

    model = joblib.load(args.model)
    probabilities = predict_label_probabilities(
        model,
        validation["review_text"].astype(str),
    )
    y_validation = validation[aspect_cols].astype(int).to_numpy()

    thresholds = tune_label_thresholds(y_validation, probabilities)

    payload = {
        "labels": [column.removeprefix("aspect_") for column in aspect_cols],
        "thresholds": [float(value) for value in thresholds],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))

    print(f"Wrote thresholds to {args.output}")
    for label, threshold in zip(payload["labels"], payload["thresholds"], strict=True):
        print(f"  {label:>18s}: {threshold:.2f}")


if __name__ == "__main__":
    main()
