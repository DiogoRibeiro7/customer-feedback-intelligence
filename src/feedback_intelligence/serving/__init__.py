"""FastAPI service that wraps a trained multi-task feedback model."""

from feedback_intelligence.serving.app import create_app

__all__ = ["create_app"]
