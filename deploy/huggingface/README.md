---
title: Customer Feedback Intelligence
emoji: 💬
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Customer Feedback Intelligence — Live demo

This Space serves the multi-task feedback model from the
[main GitHub repo](https://github.com/DiogoRibeiro7/customer-feedback-intelligence).
One `POST /predict` call per batch of reviews returns the four
supervised labels (aspects, sentiment, priority, recommended action)
for every row.

## Endpoints

- `GET /health` — readiness probe, returns `{status, model_loaded, model_path}`.
- `POST /predict` — batch inference, see request / response schemas at `/docs`.

The OpenAPI schema is auto-served at `/docs`; the raw spec is at `/openapi.json`.

## Request format

```json
{
  "reviews": [
    {"review_text": "the package was crushed", "rating": 1},
    {"review_text": "loved every minute of it"}
  ]
}
```

## Response format

```json
{
  "predictions": [
    {
      "review_text": "the package was crushed",
      "rating": 1,
      "aspects": ["packaging"],
      "sentiment": "negative",
      "priority": "high",
      "recommended_action": "improve_packaging"
    },
    ...
  ]
}
```

## What's running

- **Model:** TF-IDF (unigrams + bigrams) shared across four logistic
  regression heads — the Version 4 multi-task model from the main
  repo. Trained on 1600 weakly-labelled Yelp reviews; same artifact
  as `models/yelp_multitask.joblib` in the source repo.
- **Server:** FastAPI + Uvicorn, loaded once at startup via the
  FastAPI lifespan hook.
- **Build:** Docker image pinned to the GitHub `main` branch; bump
  the commit SHA in the `Dockerfile` to control updates.

## Source

The full repo (code, tests, docs, results) lives at
[github.com/DiogoRibeiro7/customer-feedback-intelligence](https://github.com/DiogoRibeiro7/customer-feedback-intelligence).
