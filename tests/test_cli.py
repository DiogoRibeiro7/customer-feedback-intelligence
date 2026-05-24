"""Smoke tests for the Typer CLI."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from typer.testing import CliRunner

from feedback_intelligence.cli import app
from feedback_intelligence.models.baseline import (
    TextClassificationConfig,
    train_text_classifier,
)
from feedback_intelligence.models.multilabel import (
    MultiLabelAspectConfig,
    train_aspect_classifier,
)
from feedback_intelligence.preprocessing.labels import ASPECT_LABELS


def _training_frame() -> pd.DataFrame:
    rows = [
        {
            "review_text": "the package arrived crushed and broken",
            "rating": 1,
            "sentiment": "negative",
            "aspect_packaging": 1,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "fantastic product, amazing quality, loved it",
            "rating": 5,
            "sentiment": "positive",
            "aspect_packaging": 0,
            "aspect_product_quality": 1,
        },
        {
            "review_text": "delivery was slow and tracking never worked",
            "rating": 2,
            "sentiment": "negative",
            "aspect_packaging": 0,
            "aspect_product_quality": 0,
        },
        {
            "review_text": "lovely staff, great place",
            "rating": 5,
            "sentiment": "positive",
            "aspect_packaging": 0,
            "aspect_product_quality": 0,
        },
    ]
    frame = pd.DataFrame(rows)
    for aspect in ASPECT_LABELS:
        column = f"aspect_{aspect}"
        if column not in frame.columns:
            frame[column] = 0
    return frame


def test_cli_help_lists_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    output = result.stdout
    for command in ("download", "label", "split", "train", "evaluate", "predict", "dashboard"):
        assert command in output


def test_cli_predict_round_trip(tmp_path: Path) -> None:
    train = _training_frame()
    train_path = tmp_path / "train.csv"
    train.to_csv(train_path, index=False)

    sentiment_model = train_text_classifier(
        train,
        TextClassificationConfig(text_column="review_text", label_column="sentiment"),
    )
    aspect_model = train_aspect_classifier(
        train, MultiLabelAspectConfig(text_column="review_text")
    )

    sentiment_path = tmp_path / "sentiment.joblib"
    aspect_path = tmp_path / "aspects.joblib"
    joblib.dump(sentiment_model, sentiment_path)
    joblib.dump(aspect_model, aspect_path)

    input_csv = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "review_text": [
                "the package was crushed on arrival",
                "loved every minute of it",
            ],
            "rating": [1, 5],
        }
    ).to_csv(input_csv, index=False)

    output_csv = tmp_path / "predictions.csv"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "predict",
            str(input_csv),
            "--sentiment-model",
            str(sentiment_path),
            "--aspect-model",
            str(aspect_path),
            "--output",
            str(output_csv),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert output_csv.exists()

    predictions = pd.read_csv(output_csv)
    assert len(predictions) == 2
    assert {"sentiment", "priority", "recommended_action"}.issubset(predictions.columns)
