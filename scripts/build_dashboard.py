"""Build dashboard-ready CSV tables from a labelled feedback dataset.

Reads a labelled CSV (typically the output of
``scripts/apply_weak_labels.py`` or any human-labelled dataset with the
same schema) and writes one CSV per business question:

- ``product_improvement_summary.csv`` — headline aspect table.
- ``negative_by_aspect.csv`` — negative mentions per aspect.
- ``priority_distribution.csv`` — review counts per priority bucket.
- ``action_distribution.csv`` — review counts per recommended action.
- ``top_aspects_high_priority.csv`` — aspects appearing most often in
  high or critical feedback.
- ``representative_negative_reviews.csv`` — sample negative reviews per
  aspect for qualitative review.

Example:

    python scripts/build_dashboard.py \
        --input data/labels/yelp_weakly_labeled.csv \
        --output-dir reports/dashboard
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from feedback_intelligence.visualization.dashboard_data import (
    product_improvement_summary,
    representative_reviews_per_aspect,
    summarize_action_distribution,
    summarize_negative_feedback_by_aspect,
    summarize_priority_distribution,
    top_aspects_by_priority,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Labelled CSV with aspect / sentiment / priority / action columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/dashboard"),
        help="Directory where dashboard CSVs are written.",
    )
    parser.add_argument(
        "--examples-per-aspect",
        type=int,
        default=3,
        help="Sample reviews per aspect in the qualitative export.",
    )
    return parser


def main() -> None:
    """Run the dashboard-build command line interface."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input dataset: {args.input}")

    data = pd.read_csv(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, pd.DataFrame] = {
        "product_improvement_summary.csv": product_improvement_summary(data),
        "negative_by_aspect.csv": summarize_negative_feedback_by_aspect(data),
        "priority_distribution.csv": summarize_priority_distribution(data),
        "action_distribution.csv": summarize_action_distribution(data),
        "top_aspects_high_priority.csv": top_aspects_by_priority(data),
        "representative_negative_reviews.csv": representative_reviews_per_aspect(
            data, n_examples=args.examples_per_aspect
        ),
    }

    for filename, table in outputs.items():
        path = args.output_dir / filename
        table.to_csv(path, index=False)
        print(f"Wrote {path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
