"""FastAPI app that serves a trained multi-task feedback model over HTTP.

The model is loaded once at startup via the standard FastAPI lifespan
hook. Configuration is environment-driven so a deployment can point at
a different artifact without code changes:

- ``FEEDBACK_MULTITASK_MODEL`` — path to the joblib file produced by
  ``feedback-intelligence train multitask`` (default
  ``models/yelp_multitask.joblib``).

The single ``POST /predict`` endpoint takes a batch of reviews and
returns the four supervised label types per row. ``GET /health`` is a
lightweight readiness probe.

Run it with::

    feedback-intelligence serve
    # or directly:
    uvicorn feedback_intelligence.serving.app:app
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from feedback_intelligence.preprocessing.labels import aspect_columns

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from feedback_intelligence.models.multitask import MultiTaskFeedbackModel

DEFAULT_MODEL_PATH = "models/yelp_multitask.joblib"
MODEL_PATH_ENV = "FEEDBACK_MULTITASK_MODEL"


class ReviewInput(BaseModel):
    """A single review payload for the prediction endpoint."""

    review_text: str = Field(..., min_length=1)
    rating: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Optional 1-5 star rating; currently unused by the model "
        "but echoed back for downstream consumers.",
    )


class BatchRequest(BaseModel):
    """Batch of reviews to score in a single call."""

    reviews: list[ReviewInput] = Field(..., min_length=1)


class Prediction(BaseModel):
    """One prediction result, the four-label schema as a flat object."""

    review_text: str
    rating: int | None
    aspects: list[str]
    sentiment: str
    priority: str
    recommended_action: str


class BatchResponse(BaseModel):
    """Wrapper around the predictions list."""

    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """Readiness probe response."""

    status: str
    model_loaded: bool
    model_path: str


def _resolve_model_path() -> Path:
    return Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))


def create_app(model_path: Path | str | None = None) -> FastAPI:
    """Build the FastAPI app.

    Args:
        model_path: Optional override for the multi-task model path.
            When omitted, falls back to ``FEEDBACK_MULTITASK_MODEL`` and
            then to ``models/yelp_multitask.joblib``.

    Returns:
        A configured FastAPI application instance.
    """
    resolved_path = Path(model_path) if model_path is not None else _resolve_model_path()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not resolved_path.exists():
            raise RuntimeError(
                f"Multi-task model not found at {resolved_path}. "
                f"Train one with `feedback-intelligence train multitask` "
                f"or set the {MODEL_PATH_ENV} environment variable."
            )
        app.state.model = joblib.load(resolved_path)
        app.state.model_path = str(resolved_path)
        try:
            yield
        finally:
            app.state.model = None

    app = FastAPI(
        title="Customer Feedback Intelligence",
        description=(
            "Predicts aspects, sentiment, priority, and recommended action "
            "for customer reviews using the trained multi-task model."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Lightweight readiness probe."""
        return HealthResponse(
            status="ok",
            model_loaded=getattr(app.state, "model", None) is not None,
            model_path=str(resolved_path),
        )

    @app.post("/predict", response_model=BatchResponse)
    def predict(payload: BatchRequest) -> BatchResponse:
        """Score a batch of reviews and return the four-label schema per row."""
        model = cast("MultiTaskFeedbackModel | None", getattr(app.state, "model", None))
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        texts = [review.review_text for review in payload.reviews]
        frame = model.predict(texts)

        aspect_cols = aspect_columns()
        aspect_names = [column.removeprefix("aspect_") for column in aspect_cols]

        predictions: list[Prediction] = []
        for index, review in enumerate(payload.reviews):
            row = frame.iloc[index]
            active_aspects = [
                aspect_names[position]
                for position, column in enumerate(aspect_cols)
                if int(row[column]) == 1
            ]
            predictions.append(
                Prediction(
                    review_text=review.review_text,
                    rating=review.rating,
                    aspects=active_aspects,
                    sentiment=str(row["sentiment"]),
                    priority=str(row["priority"]),
                    recommended_action=str(row["recommended_action"]),
                )
            )

        return BatchResponse(predictions=predictions)

    return app


app = create_app()
