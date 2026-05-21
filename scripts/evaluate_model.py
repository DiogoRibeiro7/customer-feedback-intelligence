"""Evaluate the example sentiment model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.evaluation.metrics import evaluate_single_label_classification


def main() -> None:
    """Load the example model and print simple metrics on the example data."""
    data_path = Path("data/processed/example_feedback.csv")
    model_path = Path("models/baseline_sentiment.joblib")

    if not data_path.exists():
        raise FileNotFoundError(
            "Missing example dataset. Run `poetry run python scripts/prepare_data.py` first."
        )

    if not model_path.exists():
        raise FileNotFoundError(
            "Missing model. Run `poetry run python scripts/train_baseline.py` first."
        )

    data = pd.read_csv(data_path)
    model = joblib.load(model_path)

    predictions = model.predict(data["review_text"].astype(str))
    metrics = evaluate_single_label_classification(data["sentiment"], list(predictions))

    print(metrics)


if __name__ == "__main__":
    main()
