# syntax=docker/dockerfile:1.6
#
# Hugging Face Spaces image for the multi-task feedback model.
#
# Strategy: install the published source from the GitHub repo at HEAD,
# COPY the bundled multi-task joblib into the image, and run uvicorn
# against the existing FastAPI app at feedback_intelligence.serving.app.
#
# Hugging Face expects the container to listen on port 7860.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps. git is needed to pip-install from GitHub.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Pull the source package from GitHub HEAD on main. Pinning here keeps
# the image in lockstep with the public repo; swap @main for a specific
# commit SHA when you need a reproducible image.
RUN pip install \
        "feedback-intelligence @ git+https://github.com/DiogoRibeiro7/customer-feedback-intelligence.git@main"

# Poetry's `serving` group is not exposed as a pip extra, so install
# the FastAPI runtime stack explicitly here.
RUN pip install "fastapi>=0.110,<1.0" "uvicorn[standard]>=0.30,<1.0"

# Drop in the trained multi-task model. The app expects it at the path
# pointed to by FEEDBACK_MULTITASK_MODEL.
RUN mkdir -p /app/models
COPY yelp_multitask.joblib /app/models/yelp_multitask.joblib
ENV FEEDBACK_MULTITASK_MODEL=/app/models/yelp_multitask.joblib

# HF Spaces convention: expose 7860 and bind to all interfaces.
EXPOSE 7860

CMD ["uvicorn", "feedback_intelligence.serving.app:app", "--host", "0.0.0.0", "--port", "7860"]
