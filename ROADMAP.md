# Roadmap

## Stage 1 — Repository foundation

- [x] Create repository structure.
- [x] Add Poetry configuration.
- [x] Add source package.
- [x] Add notebooks.
- [x] Add basic tests.
- [x] Add scripts for data preparation, training, and evaluation.

## Stage 2 — Data exploration

- [ ] Add first public review dataset.
- [ ] Explore missing values.
- [ ] Explore review length.
- [ ] Explore rating distribution.
- [ ] Identify frequent product issues.
- [ ] Build first keyword-based aspect analysis.

## Stage 3 — Label schema

- [ ] Define aspect taxonomy.
- [ ] Define sentiment taxonomy.
- [ ] Define priority rules.
- [ ] Define recommended action labels.
- [ ] Create manual labelling guidelines.
- [ ] Build a small labelled seed dataset.

## Stage 4 — Baseline supervised models

- [ ] Train TF-IDF sentiment classifier.
- [ ] Train TF-IDF multi-label aspect classifier.
- [ ] Train priority classifier.
- [ ] Train recommended-action classifier.
- [ ] Save model metrics.
- [ ] Add reproducible training scripts.

## Stage 5 — Evaluation

- [ ] Add classification reports.
- [ ] Add per-label precision and recall.
- [ ] Add micro-F1 and macro-F1 metrics.
- [ ] Add confusion analysis.
- [ ] Add false positive and false negative examples.
- [ ] Add threshold tuning for multi-label classification.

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
