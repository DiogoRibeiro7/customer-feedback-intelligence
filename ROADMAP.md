# Roadmap

## Stage 1 — Repository foundation

- [x] Create repository structure.
- [x] Add Poetry configuration.
- [x] Add source package.
- [x] Add notebooks.
- [x] Add basic tests.
- [x] Add scripts for data preparation, training, and evaluation.

## Stage 2 — Data exploration

- [x] Add first public review dataset (Yelp / Amazon via HuggingFace).
- [x] Explore missing values (notebook 01).
- [x] Explore review length (notebook 01).
- [x] Explore rating distribution (notebook 01).
- [x] Identify frequent product issues (aspect coverage + negative-by-aspect).
- [x] Build first keyword-based aspect analysis (`preprocessing/weak_labels.py`).

## Stage 3 — Label schema

- [x] Define aspect taxonomy (`docs/LABEL_SCHEMA.md`).
- [x] Define sentiment taxonomy (`docs/LABEL_SCHEMA.md`).
- [x] Define priority rules (`weak_labels.priority_from_row`).
- [x] Define recommended action labels (`weak_labels.ASPECT_TO_ACTION`).
- [x] Create manual labelling guidelines (`docs/LABELING_GUIDELINES.md`).
- [x] Build a small labelled seed dataset (weak-supervision pipeline).

## Stage 4 — Baseline supervised models

- [x] Train TF-IDF sentiment classifier (`scripts/train_baseline.py`).
- [x] Train TF-IDF multi-label aspect classifier (`scripts/train_multilabel_model.py`).
- [x] Train priority classifier (`feedback-intelligence train priority`).
- [x] Train recommended-action classifier (`feedback-intelligence train action`).
- [x] Save model metrics (CSVs in `reports/`).
- [x] Add reproducible training scripts (with `--input` / `--output` flags).

## Stage 5 — Evaluation

- [x] Add classification reports (per-label CSV in `reports/`).
- [x] Add per-label precision and recall.
- [x] Add micro-F1 and macro-F1 metrics.
- [x] Add confusion analysis (matrix + top confused pairs).
- [x] Add false positive and false negative examples (per class / per aspect).
- [x] Add threshold tuning for multi-label classification (`scripts/tune_thresholds.py`).

## Stage 6 — Business insights

- [x] Build product-improvement summary tables (`product_improvement_summary`).
- [x] Track negative feedback by aspect (`summarize_negative_feedback_by_aspect`).
- [x] Track issue priority distribution (`summarize_priority_distribution`).
- [x] Identify top product categories with packaging complaints (`top_categories_by_aspect`, runnable once category data exists).
- [x] Identify reviews that explain the most frequent issues (`representative_reviews_per_aspect`).
- [x] Export dashboard-ready CSV files (`scripts/build_dashboard.py`).

## Stage 7 — Advanced models

- [x] Add sentence embeddings (`models/embeddings.py` + optional `embeddings` poetry group).
- [x] Add transformer-based classifier (`feedback-intelligence train transformer-sentiment`).
- [x] Add multi-task model (`feedback-intelligence train multitask`).
- [x] Compare transformer model against classical baseline (sentence-embedding vs TF-IDF in `docs/MODEL_CARDS.md`).
- [x] Add model cards and limitations (`docs/MODEL_CARDS.md`).

## Stage 8 — Production readiness

- [x] Add model persistence (joblib via every train command).
- [x] Add batch inference script (`feedback-intelligence predict`).
- [x] Add CLI (`feedback-intelligence` Typer app with sub-commands).
- [x] Add data validation (`data/validate.py` + schema checks in loader).
- [x] Add CI workflow (`.github/workflows/ci.yml`).
- [x] Add documentation site (`mkdocs.yml` + `docs/`, built in CI).
