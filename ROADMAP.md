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
- [ ] Create manual labelling guidelines.
- [x] Build a small labelled seed dataset (weak-supervision pipeline).

## Stage 4 — Baseline supervised models

- [x] Train TF-IDF sentiment classifier (`scripts/train_baseline.py`).
- [x] Train TF-IDF multi-label aspect classifier (`scripts/train_multilabel_model.py`).
- [ ] Train priority classifier.
- [ ] Train recommended-action classifier.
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

- [ ] Build product-improvement summary tables.
- [ ] Track negative feedback by aspect.
- [ ] Track issue priority distribution.
- [ ] Identify top product categories with packaging complaints.
- [ ] Identify reviews that explain the most frequent issues.
- [ ] Export dashboard-ready CSV files.

## Stage 7 — Advanced models

- [ ] Add sentence embeddings.
- [ ] Add transformer-based classifier.
- [ ] Add multi-task model.
- [ ] Compare transformer model against classical baseline.
- [ ] Add model cards and limitations.

## Stage 8 — Production readiness

- [ ] Add model persistence.
- [ ] Add batch inference script.
- [ ] Add CLI.
- [ ] Add data validation.
- [ ] Add CI workflow.
- [ ] Add documentation site.
