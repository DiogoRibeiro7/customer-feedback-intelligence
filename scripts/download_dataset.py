"""Download a slice of a public reviews dataset.

Examples:

    poetry run python scripts/download_dataset.py --source yelp --n-samples 5000
    poetry run python scripts/download_dataset.py --source amazon --n-samples 5000

The script writes a CSV to ``data/raw/<source>_reviews.csv`` with the
standard schema used throughout the project.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from feedback_intelligence.data.public_datasets import KNOWN_DATASETS, fetch_public_reviews


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=sorted(KNOWN_DATASETS),
        default="yelp",
        help="Public dataset to download (default: yelp).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5_000,
        help="Number of rows to sample (default: 5000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for the sample (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory where the CSV will be written (default: data/raw).",
    )
    return parser


def main() -> None:
    """Run the download command line interface."""
    parser = _build_parser()
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.source}_reviews.csv"

    print(f"Fetching {args.n_samples} rows from '{args.source}'...")
    reviews = fetch_public_reviews(
        args.source,
        n_samples=args.n_samples,
        random_state=args.random_state,
    )
    reviews.to_csv(output_path, index=False)
    print(f"Wrote {len(reviews)} rows to {output_path}")


if __name__ == "__main__":
    main()
