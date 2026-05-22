"""Split a labelled CSV into train and test files.

Example:

    poetry run python scripts/split_dataset.py \\
        --input data/labels/yelp_weakly_labeled.csv \\
        --train-output data/processed/yelp_train.csv \\
        --test-output data/processed/yelp_test.csv \\
        --test-size 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from feedback_intelligence.data.split import split_feedback_data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input labelled CSV.")
    parser.add_argument(
        "--train-output",
        type=Path,
        required=True,
        help="Destination path for the train split.",
    )
    parser.add_argument(
        "--test-output",
        type=Path,
        required=True,
        help="Destination path for the test split.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows used as the test set (default: 0.2).",
    )
    parser.add_argument(
        "--stratify-column",
        default=None,
        help="Optional column used for stratified splitting (e.g. sentiment).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser


def main() -> None:
    """Run the split command line interface."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input dataset: {args.input}")

    data = pd.read_csv(args.input)
    train, test = split_feedback_data(
        data,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify_column=args.stratify_column,
    )

    args.train_output.parent.mkdir(parents=True, exist_ok=True)
    args.test_output.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(args.train_output, index=False)
    test.to_csv(args.test_output, index=False)

    print(f"Train rows: {len(train):,} -> {args.train_output}")
    print(f"Test rows:  {len(test):,} -> {args.test_output}")


if __name__ == "__main__":
    main()
