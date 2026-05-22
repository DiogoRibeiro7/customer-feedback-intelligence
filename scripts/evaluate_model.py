"""Evaluate a trained model and write metrics tables to disk.

Two tasks are supported:

- ``sentiment`` (or any single-label task): the script expects the model
  to predict a string label per row, compares against a single label
  column, and writes aggregate + per-label metrics + a confusion matrix
  + per-class error examples.
- ``aspects``: the script expects a multi-label classifier and binary
  ``aspect_*`` columns in the dataset. Pass ``--thresholds`` to apply
  per-label decision thresholds tuned via
  ``scripts/tune_thresholds.py``.

Examples:

    python scripts/evaluate_model.py \
        --task sentiment \
        --input data/processed/yelp_test.csv \
        --model models/yelp_sentiment.joblib \
        --name yelp_sentiment

    python scripts/evaluate_model.py \
        --task aspects \
        --input data/processed/yelp_test.csv \
        --model models/yelp_aspects.joblib \
        --thresholds models/yelp_aspects_thresholds.json \
        --name yelp_aspects_tuned
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feedback_intelligence.evaluation.error_analysis import (
    confusion_matrix_table,
    label_error_examples,
    multilabel_error_examples,
    top_misclassified_pairs,
)
from feedback_intelligence.evaluation.metrics import (
    evaluate_multilabel_classification,
    evaluate_single_label_classification,
    per_label_classification_report,
    per_label_multilabel_report,
)
from feedback_intelligence.models.multilabel import (
    apply_thresholds,
    predict_label_probabilities,
)
from feedback_intelligence.preprocessing.labels import aspect_columns


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["sentiment", "aspects"],
        default="sentiment",
        help="Evaluation task (default: sentiment).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/example_feedback.csv"),
        help="Labelled CSV with ground-truth columns.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the trained joblib model.",
    )
    parser.add_argument(
        "--label-column",
        default="sentiment",
        help="Ground-truth column for single-label tasks (default: sentiment).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory where metric CSVs are written (default: reports/).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Optional run name used as a prefix for the output files.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="Optional per-label thresholds JSON (aspects task only).",
    )
    parser.add_argument(
        "--error-examples",
        type=int,
        default=5,
        help="Number of FP/FN examples per class to save (default: 5).",
    )
    return parser


def _evaluate_single_label(
    data: pd.DataFrame,
    model: object,
    *,
    label_column: str,
    reports_dir: Path,
    name_prefix: str,
    error_examples: int,
) -> None:
    if label_column not in data.columns:
        raise ValueError(f"Missing label column: {label_column}")

    predictions = list(
        model.predict(data["review_text"].astype(str))  # type: ignore[attr-defined]
    )
    metrics = evaluate_single_label_classification(data[label_column], predictions)
    per_label = per_label_classification_report(data[label_column], predictions)
    confusion = confusion_matrix_table(data[label_column].tolist(), predictions)
    top_errors = top_misclassified_pairs(confusion)

    print(f"Aggregate metrics for '{label_column}':")
    print(
        f"  accuracy={metrics.accuracy:.3f}  "
        f"precision_macro={metrics.precision_macro:.3f}  "
        f"recall_macro={metrics.recall_macro:.3f}  "
        f"f1_macro={metrics.f1_macro:.3f}"
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = reports_dir / f"{name_prefix}aggregate.csv"
    per_label_path = reports_dir / f"{name_prefix}per_label.csv"
    confusion_path = reports_dir / f"{name_prefix}confusion_matrix.csv"
    top_errors_path = reports_dir / f"{name_prefix}top_confused_pairs.csv"

    pd.DataFrame(
        [
            {"metric": "accuracy", "value": metrics.accuracy},
            {"metric": "precision_macro", "value": metrics.precision_macro},
            {"metric": "recall_macro", "value": metrics.recall_macro},
            {"metric": "f1_macro", "value": metrics.f1_macro},
        ]
    ).to_csv(aggregate_path, index=False)
    per_label.to_csv(per_label_path, index=False)
    confusion.to_csv(confusion_path)
    top_errors.to_csv(top_errors_path, index=False)

    print(f"Wrote {aggregate_path}")
    print(f"Wrote {per_label_path}")
    print(f"Wrote {confusion_path}")
    print(f"Wrote {top_errors_path}")

    annotated = data.assign(_predicted=predictions)
    error_dir = reports_dir / f"{name_prefix}errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    for label in sorted(set(data[label_column])):
        examples = label_error_examples(
            annotated,
            text_column="review_text",
            true_column=label_column,
            predicted_column="_predicted",
            label=label,
            n_examples=error_examples,
        )
        examples["false_positives"].to_csv(error_dir / f"{label}_fp.csv", index=False)
        examples["false_negatives"].to_csv(error_dir / f"{label}_fn.csv", index=False)
    print(f"Wrote FP/FN examples per class to {error_dir}")


def _load_thresholds(path: Path | None, n_labels: int) -> np.ndarray | None:
    if path is None:
        return None
    payload = json.loads(path.read_text())
    thresholds = np.asarray(payload["thresholds"], dtype=float)
    if thresholds.shape[0] != n_labels:
        raise ValueError(
            f"Thresholds file has {thresholds.shape[0]} entries but the model "
            f"produces {n_labels} labels."
        )
    return thresholds


def _evaluate_aspects(
    data: pd.DataFrame,
    model: object,
    *,
    reports_dir: Path,
    name_prefix: str,
    thresholds_path: Path | None,
    error_examples: int,
) -> None:
    aspect_cols = aspect_columns()
    missing = [column for column in aspect_cols if column not in data.columns]
    if missing:
        raise ValueError(f"Missing aspect columns: {', '.join(missing)}")

    y_true = data[aspect_cols].astype(int).to_numpy()

    thresholds = _load_thresholds(thresholds_path, n_labels=len(aspect_cols))
    if thresholds is None:
        y_pred = np.asarray(
            model.predict(data["review_text"].astype(str))  # type: ignore[attr-defined]
        )
    else:
        probabilities = predict_label_probabilities(
            model,  # type: ignore[arg-type]
            data["review_text"].astype(str),
        )
        y_pred = apply_thresholds(probabilities, thresholds)

    label_names = [column.removeprefix("aspect_") for column in aspect_cols]
    metrics = evaluate_multilabel_classification(y_true, y_pred)
    per_label = per_label_multilabel_report(y_true, y_pred, label_names=label_names)

    if thresholds is not None:
        per_label["threshold"] = thresholds

    print("Aggregate multilabel metrics:")
    print(
        f"  subset_accuracy={metrics.subset_accuracy:.3f}  "
        f"hamming_loss={metrics.hamming_loss:.3f}\n"
        f"  micro: P={metrics.precision_micro:.3f}  "
        f"R={metrics.recall_micro:.3f}  F1={metrics.f1_micro:.3f}\n"
        f"  macro: P={metrics.precision_macro:.3f}  "
        f"R={metrics.recall_macro:.3f}  F1={metrics.f1_macro:.3f}"
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = reports_dir / f"{name_prefix}aspects_aggregate.csv"
    per_label_path = reports_dir / f"{name_prefix}aspects_per_label.csv"

    pd.DataFrame(
        [
            {"metric": "subset_accuracy", "value": metrics.subset_accuracy},
            {"metric": "hamming_loss", "value": metrics.hamming_loss},
            {"metric": "precision_micro", "value": metrics.precision_micro},
            {"metric": "recall_micro", "value": metrics.recall_micro},
            {"metric": "f1_micro", "value": metrics.f1_micro},
            {"metric": "precision_macro", "value": metrics.precision_macro},
            {"metric": "recall_macro", "value": metrics.recall_macro},
            {"metric": "f1_macro", "value": metrics.f1_macro},
        ]
    ).to_csv(aggregate_path, index=False)
    per_label.to_csv(per_label_path, index=False)

    print(f"Wrote {aggregate_path}")
    print(f"Wrote {per_label_path}")

    error_dir = reports_dir / f"{name_prefix}aspects_errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    for column_index, aspect_column in enumerate(aspect_cols):
        examples = multilabel_error_examples(
            data,
            text_column="review_text",
            aspect_column=aspect_column,
            y_pred=y_pred,
            column_index=column_index,
            n_examples=error_examples,
        )
        suffix = aspect_column.removeprefix("aspect_")
        examples["false_positives"].to_csv(error_dir / f"{suffix}_fp.csv", index=False)
        examples["false_negatives"].to_csv(error_dir / f"{suffix}_fn.csv", index=False)
    print(f"Wrote FP/FN examples per aspect to {error_dir}")


def main() -> None:
    """Run the evaluation command line interface."""
    args = _build_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input dataset: {args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"Missing model: {args.model}")

    data = pd.read_csv(args.input)
    model = joblib.load(args.model)

    name_prefix = f"{args.name}_" if args.name else ""

    if args.task == "sentiment":
        _evaluate_single_label(
            data,
            model,
            label_column=args.label_column,
            reports_dir=args.reports_dir,
            name_prefix=name_prefix,
            error_examples=args.error_examples,
        )
    elif args.task == "aspects":
        _evaluate_aspects(
            data,
            model,
            reports_dir=args.reports_dir,
            name_prefix=name_prefix,
            thresholds_path=args.thresholds,
            error_examples=args.error_examples,
        )


if __name__ == "__main__":
    main()
