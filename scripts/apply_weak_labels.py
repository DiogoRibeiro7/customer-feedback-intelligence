"""Apply the weak-supervision pipeline to a raw reviews CSV.

Examples:

    poetry run python scripts/apply_weak_labels.py --source yelp
    poetry run python scripts/apply_weak_labels.py --source amazon

Reads ``data/raw/<source>_reviews.csv`` and writes
``data/labels/<source>_weakly_labeled.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from feedback_intelligence.preprocessing.weak_labels import apply_weak_labels


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="yelp",
        help="Dataset identifier used to locate the input file (default: yelp).",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Explicit input CSV path. Overrides --source if provided.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Explicit output CSV path. Defaults to data/labels/<source>_weakly_labeled.csv.",
    )
    return parser


def main() -> None:
    """Run the weak-labelling command line interface."""
    parser = _build_parser()
    args = parser.parse_args()

    input_path = args.input_path or Path(f"data/raw/{args.source}_reviews.csv")
    output_path = args.output_path or Path(f"data/labels/{args.source}_weakly_labeled.csv")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing input CSV: {input_path}. Run scripts/download_dataset.py first."
        )

    print(f"Loading {input_path}...")
    reviews = pd.read_csv(input_path)

    print(f"Applying weak labels to {len(reviews)} rows...")
    labelled = apply_weak_labels(reviews)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output_path, index=False)
    print(f"Wrote {len(labelled)} labelled rows to {output_path}")

    summary = labelled["sentiment"].value_counts()
    print("\nSentiment distribution:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
