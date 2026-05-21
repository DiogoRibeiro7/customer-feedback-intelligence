"""Train a baseline sentiment classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.models.baseline import TextClassificationConfig, train_text_classifier


def main() -> None:
    """Train and save a baseline sentiment model."""
    input_path = Path("data/processed/example_feedback.csv")
    output_path = Path("models/baseline_sentiment.joblib")

    if not input_path.exists():
        raise FileNotFoundError(
            "Missing example dataset. Run `poetry run python scripts/prepare_data.py` first."
        )

    data = pd.read_csv(input_path)
    config = TextClassificationConfig(text_column="review_text", label_column="sentiment")

    model = train_text_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    print(f"Saved baseline sentiment model to {output_path}")


if __name__ == "__main__":
    main()
