"""Train a baseline multi-label aspect classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from feedback_intelligence.models.multilabel import MultiLabelAspectConfig, train_aspect_classifier


def main() -> None:
    """Train and save a multi-label aspect model."""
    input_path = Path("data/processed/example_feedback.csv")
    output_path = Path("models/baseline_aspect_classifier.joblib")

    if not input_path.exists():
        raise FileNotFoundError(
            "Missing example dataset. Run `poetry run python scripts/prepare_data.py` first."
        )

    data = pd.read_csv(input_path)
    config = MultiLabelAspectConfig(text_column="review_text")

    model = train_aspect_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    print(f"Saved baseline aspect classifier to {output_path}")


if __name__ == "__main__":
    main()
