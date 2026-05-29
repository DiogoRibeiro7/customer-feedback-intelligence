"""Unified command-line interface for the feedback-intelligence pipeline.

Once the package is installed (``poetry install`` or ``pip install -e .``)
the ``feedback-intelligence`` console script exposes the full workflow:

    feedback-intelligence download yelp --n-samples 2000
    feedback-intelligence label yelp
    feedback-intelligence split data/labels/yelp_weakly_labeled.csv \\
        data/processed/yelp_train.csv data/processed/yelp_test.csv
    feedback-intelligence train sentiment data/processed/yelp_train.csv \\
        models/yelp_sentiment.joblib
    feedback-intelligence train aspects data/processed/yelp_train.csv \\
        models/yelp_aspects.joblib
    feedback-intelligence evaluate sentiment data/processed/yelp_test.csv \\
        --model models/yelp_sentiment.joblib --name yelp_sentiment
    feedback-intelligence evaluate aspects data/processed/yelp_test.csv \\
        --model models/yelp_aspects.joblib --name yelp_aspects
    feedback-intelligence tune-thresholds data/processed/yelp_train.csv \\
        --model models/yelp_aspects.joblib \\
        --output models/yelp_aspects_thresholds.json
    feedback-intelligence dashboard data/labels/yelp_weakly_labeled.csv
    feedback-intelligence predict data/processed/yelp_test.csv \\
        --sentiment-model models/yelp_sentiment.joblib \\
        --aspect-model models/yelp_aspects.joblib \\
        --output data/processed/yelp_predictions.csv
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import typer
from rich.console import Console

from feedback_intelligence.data.public_datasets import (
    KNOWN_DATASETS,
    fetch_public_reviews,
)
from feedback_intelligence.data.split import split_feedback_data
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
from feedback_intelligence.models.action import (
    ActionClassificationConfig,
    train_action_classifier,
)
from feedback_intelligence.models.baseline import (
    TextClassificationConfig,
    train_text_classifier,
)
from feedback_intelligence.models.embedding_classifier import (
    EmbeddingAspectConfig,
    EmbeddingSentimentConfig,
    train_embedding_aspect_model,
    train_embedding_sentiment_model,
)
from feedback_intelligence.models.multilabel import (
    MultiLabelAspectConfig,
    apply_thresholds,
    predict_label_probabilities,
    train_aspect_classifier,
    tune_label_thresholds,
)
from feedback_intelligence.models.multitask import (
    MultiTaskConfig,
    MultiTaskFeedbackModel,
    train_multitask_model,
)
from feedback_intelligence.models.predict import (
    load_thresholds_json,
    predict_feedback,
)
from feedback_intelligence.models.priority import (
    PriorityClassificationConfig,
    train_priority_classifier,
)
from feedback_intelligence.models.transformer_sentiment import (
    TransformerSentimentClassifier,
    TransformerSentimentConfig,
    train_transformer_sentiment_model,
)
from feedback_intelligence.preprocessing.labels import (
    aspect_columns,
    require_binary_aspect_columns,
)
from feedback_intelligence.preprocessing.weak_labels import apply_weak_labels
from feedback_intelligence.visualization.dashboard_data import (
    product_improvement_summary,
    representative_reviews_per_aspect,
    summarize_action_distribution,
    summarize_negative_feedback_by_aspect,
    summarize_priority_distribution,
    top_aspects_by_priority,
)

app = typer.Typer(
    help="Customer feedback intelligence pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
train_app = typer.Typer(help="Train baseline classifiers.", no_args_is_help=True)
evaluate_app = typer.Typer(
    help="Evaluate a trained classifier.", no_args_is_help=True
)
app.add_typer(train_app, name="train")
app.add_typer(evaluate_app, name="evaluate")
console = Console()


@app.command()
def download(
    source: str = typer.Argument(..., help="Dataset id (yelp or amazon)."),
    n_samples: int = typer.Option(5000, help="Number of rows to sample."),
    random_state: int = typer.Option(42, help="Random seed."),
    output_dir: Path = typer.Option(
        Path("data/raw"), help="Destination directory."
    ),
) -> None:
    """Download a slice of a public reviews dataset."""
    if source not in KNOWN_DATASETS:
        raise typer.BadParameter(
            f"Unknown source '{source}'. Known: {', '.join(sorted(KNOWN_DATASETS))}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{source}_reviews.csv"
    console.print(f"Fetching [bold]{n_samples}[/bold] rows from '{source}'...")
    reviews = fetch_public_reviews(
        source, n_samples=n_samples, random_state=random_state
    )
    reviews.to_csv(output_path, index=False)
    console.print(f"Wrote {len(reviews):,} rows to [green]{output_path}[/green]")


@app.command()
def label(
    source: str = typer.Argument("yelp", help="Source id to locate the input."),
    input_path: Path | None = typer.Option(
        None, "--input", help="Override the default raw CSV path."
    ),
    output_path: Path | None = typer.Option(
        None, "--output", help="Override the default labels CSV path."
    ),
) -> None:
    """Apply the weak-supervision pipeline to a raw reviews CSV."""
    input_csv = input_path or Path(f"data/raw/{source}_reviews.csv")
    output_csv = output_path or Path(f"data/labels/{source}_weakly_labeled.csv")
    if not input_csv.exists():
        raise typer.BadParameter(
            f"Missing input CSV: {input_csv}. Run `download` first."
        )

    reviews = pd.read_csv(input_csv)
    console.print(f"Applying weak labels to {len(reviews):,} rows...")
    labelled = apply_weak_labels(reviews)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output_csv, index=False)
    console.print(f"Wrote {len(labelled):,} rows to [green]{output_csv}[/green]")


@app.command()
def split(
    input_path: Path = typer.Argument(..., help="Labelled CSV to split."),
    train_output: Path = typer.Argument(..., help="Train split CSV."),
    test_output: Path = typer.Argument(..., help="Test split CSV."),
    test_size: float = typer.Option(0.2, help="Fraction held out as test."),
    stratify_column: str | None = typer.Option(
        None, help="Optional column for stratified splitting."
    ),
    random_state: int = typer.Option(42, help="Random seed."),
) -> None:
    """Split a labelled CSV into train and test files."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    train, test = split_feedback_data(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify_column=stratify_column,
    )
    train_output.parent.mkdir(parents=True, exist_ok=True)
    test_output.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_output, index=False)
    test.to_csv(test_output, index=False)
    console.print(f"Train: {len(train):,} -> [green]{train_output}[/green]")
    console.print(f"Test:  {len(test):,} -> [green]{test_output}[/green]")


@train_app.command("sentiment")
def train_sentiment(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
    label_column: str = typer.Option("sentiment", help="Target column name."),
) -> None:
    """Train a TF-IDF + logistic regression sentiment classifier."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = TextClassificationConfig(
        text_column="review_text", label_column=label_column
    )
    model = train_text_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved sentiment model to [green]{output_path}[/green]")


@train_app.command("action")
def train_action(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
    label_column: str = typer.Option(
        "recommended_action", help="Target column name."
    ),
) -> None:
    """Train a TF-IDF + logistic regression recommended-action classifier."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = ActionClassificationConfig(
        text_column="review_text", label_column=label_column
    )
    model = train_action_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved action model to [green]{output_path}[/green]")


@train_app.command("priority")
def train_priority(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
    label_column: str = typer.Option("priority", help="Target column name."),
) -> None:
    """Train a TF-IDF + logistic regression priority classifier."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = PriorityClassificationConfig(
        text_column="review_text", label_column=label_column
    )
    model = train_priority_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved priority model to [green]{output_path}[/green]")


@train_app.command("multitask")
def train_multitask(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
) -> None:
    """Train one TF-IDF + four heads model (sentiment, priority, action, aspects)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = MultiTaskConfig()
    console.print(f"Training multi-task model on {len(data):,} rows...")
    model = train_multitask_model(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved multi-task model to [green]{output_path}[/green]")


@train_app.command("aspects")
def train_aspects(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
) -> None:
    """Train a TF-IDF + one-vs-rest aspect classifier."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = MultiLabelAspectConfig(text_column="review_text")
    model = train_aspect_classifier(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved aspect classifier to [green]{output_path}[/green]")


@train_app.command("transformer-sentiment")
def train_transformer_sentiment(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_dir: Path = typer.Argument(
        ..., help="Directory to save the fine-tuned model + tokenizer."
    ),
    model_name: str = typer.Option(
        "distilbert-base-uncased", help="HuggingFace model id."
    ),
    epochs: int = typer.Option(2, help="Training epochs."),
    batch_size: int = typer.Option(16, help="Per-device train batch size."),
    learning_rate: float = typer.Option(5e-5, help="AdamW learning rate."),
    max_length: int = typer.Option(256, help="Tokenizer max length."),
    label_column: str = typer.Option("sentiment", help="Target column name."),
) -> None:
    """Fine-tune a transformer sentiment classifier (Version 3)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = TransformerSentimentConfig(
        text_column="review_text",
        label_column=label_column,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_length=max_length,
    )
    console.print(
        f"Fine-tuning [bold]{model_name}[/bold] on {len(data):,} rows "
        f"for {epochs} epoch(s)..."
    )
    model = train_transformer_sentiment_model(data, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir)
    console.print(f"Saved transformer model to [green]{output_dir}[/green]")


@train_app.command("embed-sentiment")
def train_embed_sentiment(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
    label_column: str = typer.Option("sentiment", help="Target column name."),
    model_name: str = typer.Option(
        "all-MiniLM-L6-v2",
        help="sentence-transformers model id.",
    ),
) -> None:
    """Train an embedding-backed single-label classifier (Version 2)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = EmbeddingSentimentConfig(
        text_column="review_text",
        label_column=label_column,
        model_name=model_name,
    )
    console.print(f"Encoding {len(data):,} reviews with [bold]{model_name}[/bold]...")
    model = train_embedding_sentiment_model(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved embedding sentiment model to [green]{output_path}[/green]")


@train_app.command("embed-aspects")
def train_embed_aspects(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_path: Path = typer.Argument(..., help="Where to save the model."),
    model_name: str = typer.Option(
        "all-MiniLM-L6-v2",
        help="sentence-transformers model id.",
    ),
) -> None:
    """Train an embedding-backed multi-label aspect classifier (Version 2)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    config = EmbeddingAspectConfig(
        text_column="review_text",
        model_name=model_name,
    )
    console.print(f"Encoding {len(data):,} reviews with [bold]{model_name}[/bold]...")
    model = train_embedding_aspect_model(data, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    console.print(f"Saved embedding aspect classifier to [green]{output_path}[/green]")


def _run_single_label_evaluation(
    *,
    input_path: Path,
    model: Path,
    label_column: str,
    reports_dir: Path,
    name: str | None,
    error_examples: int,
    model_loader: Callable[[Path], Any] = joblib.load,
) -> None:
    """Shared body for single-label evaluation commands (sentiment, priority)."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")
    if not model.exists():
        raise typer.BadParameter(f"Missing model: {model}")

    data = pd.read_csv(input_path)
    if label_column not in data.columns:
        raise typer.BadParameter(f"Missing label column: {label_column}")
    fitted = model_loader(model)
    predictions = list(fitted.predict(data["review_text"].astype(str)))

    metrics = evaluate_single_label_classification(data[label_column], predictions)
    per_label = per_label_classification_report(data[label_column], predictions)
    confusion = confusion_matrix_table(data[label_column].tolist(), predictions)
    top_errors = top_misclassified_pairs(confusion)

    console.print(
        f"accuracy={metrics.accuracy:.3f}  "
        f"f1_macro={metrics.f1_macro:.3f}  "
        f"precision_macro={metrics.precision_macro:.3f}  "
        f"recall_macro={metrics.recall_macro:.3f}"
    )

    prefix = f"{name}_" if name else ""
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"metric": "accuracy", "value": metrics.accuracy},
            {"metric": "precision_macro", "value": metrics.precision_macro},
            {"metric": "recall_macro", "value": metrics.recall_macro},
            {"metric": "f1_macro", "value": metrics.f1_macro},
        ]
    ).to_csv(reports_dir / f"{prefix}aggregate.csv", index=False)
    per_label.to_csv(reports_dir / f"{prefix}per_label.csv", index=False)
    confusion.to_csv(reports_dir / f"{prefix}confusion_matrix.csv")
    top_errors.to_csv(reports_dir / f"{prefix}top_confused_pairs.csv", index=False)

    annotated = data.assign(_predicted=predictions)
    error_dir = reports_dir / f"{prefix}errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    for class_label in sorted(set(data[label_column])):
        examples = label_error_examples(
            annotated,
            text_column="review_text",
            true_column=label_column,
            predicted_column="_predicted",
            label=class_label,
            n_examples=error_examples,
        )
        examples["false_positives"].to_csv(
            error_dir / f"{class_label}_fp.csv", index=False
        )
        examples["false_negatives"].to_csv(
            error_dir / f"{class_label}_fn.csv", index=False
        )
    console.print(f"Wrote metrics to [green]{reports_dir}[/green]")


@evaluate_app.command("sentiment")
def evaluate_sentiment(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(..., "--model", help="Trained joblib model."),
    label_column: str = typer.Option(
        "sentiment", help="Ground-truth column name."
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
    error_examples: int = typer.Option(
        5, help="FP/FN examples per class to save."
    ),
) -> None:
    """Evaluate a single-label classifier and save metric tables."""
    _run_single_label_evaluation(
        input_path=input_path,
        model=model,
        label_column=label_column,
        reports_dir=reports_dir,
        name=name,
        error_examples=error_examples,
    )


@evaluate_app.command("action")
def evaluate_action(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(..., "--model", help="Trained joblib model."),
    label_column: str = typer.Option(
        "recommended_action", help="Ground-truth column name."
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
    error_examples: int = typer.Option(
        5, help="FP/FN examples per class to save."
    ),
) -> None:
    """Evaluate a recommended-action classifier and save metric tables."""
    _run_single_label_evaluation(
        input_path=input_path,
        model=model,
        label_column=label_column,
        reports_dir=reports_dir,
        name=name,
        error_examples=error_examples,
    )


@evaluate_app.command("priority")
def evaluate_priority(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(..., "--model", help="Trained joblib model."),
    label_column: str = typer.Option(
        "priority", help="Ground-truth column name."
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
    error_examples: int = typer.Option(
        5, help="FP/FN examples per class to save."
    ),
) -> None:
    """Evaluate a priority classifier and save metric tables."""
    _run_single_label_evaluation(
        input_path=input_path,
        model=model,
        label_column=label_column,
        reports_dir=reports_dir,
        name=name,
        error_examples=error_examples,
    )


@evaluate_app.command("transformer-sentiment")
def evaluate_transformer_sentiment(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(
        ..., "--model", help="Directory of a saved transformer model."
    ),
    label_column: str = typer.Option(
        "sentiment", help="Ground-truth column name."
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
    error_examples: int = typer.Option(
        5, help="FP/FN examples per class to save."
    ),
) -> None:
    """Evaluate a fine-tuned transformer sentiment classifier."""
    _run_single_label_evaluation(
        input_path=input_path,
        model=model,
        label_column=label_column,
        reports_dir=reports_dir,
        name=name,
        error_examples=error_examples,
        model_loader=TransformerSentimentClassifier.load,
    )


@evaluate_app.command("multitask")
def evaluate_multitask(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(..., "--model", help="Multi-task joblib model."),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
) -> None:
    """Evaluate a multi-task model and write per-task metric tables."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")
    if not model.exists():
        raise typer.BadParameter(f"Missing model: {model}")

    data = pd.read_csv(input_path)
    fitted: MultiTaskFeedbackModel = joblib.load(model)
    predictions = fitted.predict(data["review_text"].astype(str))

    prefix = f"{name}_" if name else ""
    reports_dir.mkdir(parents=True, exist_ok=True)

    for task_column in ("sentiment", "priority", "recommended_action"):
        if task_column not in data.columns:
            console.print(
                f"[yellow]skip {task_column}: missing ground truth column[/yellow]"
            )
            continue
        task_predictions = predictions[task_column].tolist()
        metrics = evaluate_single_label_classification(
            data[task_column], task_predictions
        )
        per_label = per_label_classification_report(
            data[task_column], task_predictions
        )
        console.print(
            f"{task_column}: accuracy={metrics.accuracy:.3f}  "
            f"f1_macro={metrics.f1_macro:.3f}"
        )
        pd.DataFrame(
            [
                {"metric": "accuracy", "value": metrics.accuracy},
                {"metric": "precision_macro", "value": metrics.precision_macro},
                {"metric": "recall_macro", "value": metrics.recall_macro},
                {"metric": "f1_macro", "value": metrics.f1_macro},
            ]
        ).to_csv(reports_dir / f"{prefix}{task_column}_aggregate.csv", index=False)
        per_label.to_csv(
            reports_dir / f"{prefix}{task_column}_per_label.csv", index=False
        )

    aspect_cols = aspect_columns()
    if all(column in data.columns for column in aspect_cols):
        try:
            require_binary_aspect_columns(data, aspect_cols)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        y_true = data[aspect_cols].astype(int).to_numpy()
        y_pred = predictions[aspect_cols].astype(int).to_numpy()
        label_names = [column.removeprefix("aspect_") for column in aspect_cols]
        aspect_metrics = evaluate_multilabel_classification(y_true, y_pred)
        aspect_per_label = per_label_multilabel_report(
            y_true, y_pred, label_names=label_names
        )
        console.print(
            f"aspects: subset_accuracy={aspect_metrics.subset_accuracy:.3f}  "
            f"f1_micro={aspect_metrics.f1_micro:.3f}  "
            f"f1_macro={aspect_metrics.f1_macro:.3f}"
        )
        pd.DataFrame(
            [
                {"metric": "subset_accuracy", "value": aspect_metrics.subset_accuracy},
                {"metric": "hamming_loss", "value": aspect_metrics.hamming_loss},
                {"metric": "precision_micro", "value": aspect_metrics.precision_micro},
                {"metric": "recall_micro", "value": aspect_metrics.recall_micro},
                {"metric": "f1_micro", "value": aspect_metrics.f1_micro},
                {"metric": "precision_macro", "value": aspect_metrics.precision_macro},
                {"metric": "recall_macro", "value": aspect_metrics.recall_macro},
                {"metric": "f1_macro", "value": aspect_metrics.f1_macro},
            ]
        ).to_csv(reports_dir / f"{prefix}aspects_aggregate.csv", index=False)
        aspect_per_label.to_csv(
            reports_dir / f"{prefix}aspects_per_label.csv", index=False
        )
    else:
        console.print("[yellow]skip aspects: missing aspect_* columns[/yellow]")

    console.print(f"Wrote metrics to [green]{reports_dir}[/green]")


@evaluate_app.command("aspects")
def evaluate_aspects(
    input_path: Path = typer.Argument(..., help="Labelled test CSV."),
    model: Path = typer.Option(..., "--model", help="Trained joblib model."),
    thresholds: Path | None = typer.Option(
        None, "--thresholds", help="Per-aspect thresholds JSON."
    ),
    reports_dir: Path = typer.Option(
        Path("reports"), help="Where metric CSVs go."
    ),
    name: str | None = typer.Option(None, help="Run name prefix."),
    error_examples: int = typer.Option(
        5, help="FP/FN examples per aspect to save."
    ),
) -> None:
    """Evaluate a multi-label aspect classifier and save metric tables."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")
    if not model.exists():
        raise typer.BadParameter(f"Missing model: {model}")

    data = pd.read_csv(input_path)
    fitted = joblib.load(model)
    aspect_cols = aspect_columns()
    try:
        require_binary_aspect_columns(data, aspect_cols)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    y_true = data[aspect_cols].astype(int).to_numpy()
    threshold_array = (
        load_thresholds_json(thresholds) if thresholds is not None else None
    )
    if threshold_array is None:
        y_pred = pd.DataFrame(fitted.predict(data["review_text"].astype(str))).to_numpy()
    else:
        probabilities = predict_label_probabilities(
            fitted, data["review_text"].astype(str)
        )
        y_pred = apply_thresholds(probabilities, threshold_array)

    label_names = [column.removeprefix("aspect_") for column in aspect_cols]
    metrics = evaluate_multilabel_classification(y_true, y_pred)
    per_label = per_label_multilabel_report(y_true, y_pred, label_names=label_names)
    if threshold_array is not None:
        per_label["threshold"] = threshold_array

    console.print(
        f"subset_accuracy={metrics.subset_accuracy:.3f}  "
        f"f1_micro={metrics.f1_micro:.3f}  "
        f"f1_macro={metrics.f1_macro:.3f}"
    )

    prefix = f"{name}_" if name else ""
    reports_dir.mkdir(parents=True, exist_ok=True)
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
    ).to_csv(reports_dir / f"{prefix}aspects_aggregate.csv", index=False)
    per_label.to_csv(reports_dir / f"{prefix}aspects_per_label.csv", index=False)

    error_dir = reports_dir / f"{prefix}aspects_errors"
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
        examples["false_positives"].to_csv(
            error_dir / f"{suffix}_fp.csv", index=False
        )
        examples["false_negatives"].to_csv(
            error_dir / f"{suffix}_fn.csv", index=False
        )
    console.print(f"Wrote metrics to [green]{reports_dir}[/green]")


@app.command("tune-thresholds")
def tune_thresholds_command(
    input_path: Path = typer.Argument(..., help="Train CSV with aspect cols."),
    model: Path = typer.Option(..., "--model", help="Aspect joblib model."),
    output: Path = typer.Option(..., "--output", help="Threshold JSON path."),
    validation_size: float = typer.Option(
        0.2, help="Fraction held out for tuning."
    ),
    random_state: int = typer.Option(42, help="Random seed."),
) -> None:
    """Tune per-aspect decision thresholds against a validation split."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")
    if not model.exists():
        raise typer.BadParameter(f"Missing model: {model}")

    data = pd.read_csv(input_path)
    aspect_cols = aspect_columns()
    try:
        require_binary_aspect_columns(data, aspect_cols)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    _, validation = split_feedback_data(
        data, test_size=validation_size, random_state=random_state
    )
    fitted = joblib.load(model)
    probabilities = predict_label_probabilities(
        fitted, validation["review_text"].astype(str)
    )
    y_validation = validation[aspect_cols].astype(int).to_numpy()
    thresholds = tune_label_thresholds(y_validation, probabilities)

    payload = {
        "labels": [column.removeprefix("aspect_") for column in aspect_cols],
        "thresholds": [float(value) for value in thresholds],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    console.print(f"Wrote thresholds to [green]{output}[/green]")


@app.command()
def dashboard(
    input_path: Path = typer.Argument(..., help="Labelled CSV."),
    output_dir: Path = typer.Option(
        Path("reports/dashboard"), help="Where dashboard CSVs go."
    ),
    examples_per_aspect: int = typer.Option(
        3, help="Sample reviews per aspect in the qualitative export."
    ),
) -> None:
    """Build dashboard-ready CSV tables from a labelled dataset."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")

    data = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "product_improvement_summary.csv": product_improvement_summary(data),
        "negative_by_aspect.csv": summarize_negative_feedback_by_aspect(data),
        "priority_distribution.csv": summarize_priority_distribution(data),
        "action_distribution.csv": summarize_action_distribution(data),
        "top_aspects_high_priority.csv": top_aspects_by_priority(data),
        "representative_negative_reviews.csv": representative_reviews_per_aspect(
            data, n_examples=examples_per_aspect
        ),
    }
    for filename, table in outputs.items():
        path = output_dir / filename
        table.to_csv(path, index=False)
        console.print(f"Wrote [green]{path}[/green] ({len(table)} rows)")


@app.command()
def predict(
    input_path: Path = typer.Argument(..., help="Input CSV with review_text."),
    sentiment_model: Path = typer.Option(
        ..., "--sentiment-model", help="Joblib sentiment model."
    ),
    aspect_model: Path = typer.Option(
        ..., "--aspect-model", help="Joblib aspect model."
    ),
    output: Path = typer.Option(..., "--output", help="Predictions CSV path."),
    thresholds: Path | None = typer.Option(
        None, "--thresholds", help="Optional per-aspect thresholds JSON."
    ),
    priority_model: Path | None = typer.Option(
        None,
        "--priority-model",
        help="Optional joblib priority model. Falls back to the weak rule when omitted.",
    ),
    action_model: Path | None = typer.Option(
        None,
        "--action-model",
        help="Optional joblib recommended-action model. Falls back to the weak rule when omitted.",
    ),
    text_column: str = typer.Option(
        "review_text", help="Input column containing the text."
    ),
    rating_column: str = typer.Option(
        "rating", help="Optional rating column used by the priority rule."
    ),
) -> None:
    """Run batch inference: aspects + sentiment + priority + action."""
    if not input_path.exists():
        raise typer.BadParameter(f"Missing input dataset: {input_path}")
    if not sentiment_model.exists():
        raise typer.BadParameter(f"Missing sentiment model: {sentiment_model}")
    if not aspect_model.exists():
        raise typer.BadParameter(f"Missing aspect model: {aspect_model}")
    if priority_model is not None and not priority_model.exists():
        raise typer.BadParameter(f"Missing priority model: {priority_model}")
    if action_model is not None and not action_model.exists():
        raise typer.BadParameter(f"Missing action model: {action_model}")

    data = pd.read_csv(input_path)
    if text_column not in data.columns:
        raise typer.BadParameter(f"Missing text column: {text_column}")

    sentiment_pipeline = joblib.load(sentiment_model)
    aspect_pipeline = joblib.load(aspect_model)
    priority_pipeline = joblib.load(priority_model) if priority_model is not None else None
    action_pipeline = joblib.load(action_model) if action_model is not None else None
    threshold_array = (
        load_thresholds_json(thresholds) if thresholds is not None else None
    )

    ratings = data[rating_column] if rating_column in data.columns else None
    bundle = predict_feedback(
        data[text_column].astype(str),
        sentiment_model=sentiment_pipeline,
        aspect_model=aspect_pipeline,
        aspect_thresholds=threshold_array,
        ratings=ratings,
        priority_model=priority_pipeline,
        action_model=action_pipeline,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    bundle.predictions.to_csv(output, index=False)
    console.print(
        f"Wrote {len(bundle.predictions):,} predictions to [green]{output}[/green]"
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Interface to bind to."),
    port: int = typer.Option(8000, help="Port to listen on."),
    model: Path | None = typer.Option(
        None,
        "--model",
        help="Multi-task joblib model path. Defaults to FEEDBACK_MULTITASK_MODEL "
        "or models/yelp_multitask.joblib.",
    ),
    reload: bool = typer.Option(False, help="Enable uvicorn auto-reload."),
) -> None:
    """Run the FastAPI service that wraps the multi-task model."""
    try:
        import uvicorn

        from feedback_intelligence.serving.app import (
            MODEL_PATH_ENV,
        )
    except ImportError as exc:  # pragma: no cover - exercised without the dep
        raise typer.BadParameter(
            "The 'serving' optional group is required. "
            "Install it with `poetry install --with serving`."
        ) from exc

    if model is not None:
        import os

        os.environ[MODEL_PATH_ENV] = str(model)

    uvicorn.run(
        "feedback_intelligence.serving.app:app",
        host=host,
        port=port,
        reload=reload,
    )


def main() -> None:
    """Entry point used by the console-script declaration in pyproject."""
    app()


if __name__ == "__main__":
    main()
