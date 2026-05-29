# Roadmap

The canonical, version-controlled roadmap lives in
[`ROADMAP.md`](https://github.com/DiogoRibeiro7/customer-feedback-intelligence/blob/master/ROADMAP.md)
at the repo root. This page reproduces its status snapshot.

## Stage 1 — Repository foundation

Complete. Repository structure, Poetry configuration, source package,
notebooks, basic tests, and scripts for data preparation, training,
and evaluation are all in place.

## Stage 2 — Data exploration

Complete. The first public review dataset (Yelp / Amazon via
HuggingFace) is wired in; the first exploration notebook covers
missing values, review length, rating distribution, frequent product
issues, and a keyword-based aspect analysis.

## Stage 3 — Label schema

Complete. The aspect taxonomy, sentiment taxonomy, priority rules,
and recommended-action labels are defined in
[LABEL_SCHEMA.md](LABEL_SCHEMA.md). A small labelled seed dataset is
produced by the weak-supervision pipeline. Manual labelling
guidelines for producing gold data live in
[LABELING_GUIDELINES.md](LABELING_GUIDELINES.md).

## Stage 4 — Baseline supervised models

Complete. TF-IDF sentiment, multi-label aspect, priority, and
recommended-action classifiers all ship with reproducible training
scripts and per-task metric reports under `reports/`. See
[MODEL_CARDS.md](MODEL_CARDS.md).

## Stage 5 — Evaluation

Complete. Aggregate + per-label metrics, confusion analysis with
top-confused pairs, false-positive / false-negative examples per
class and per aspect, and per-label threshold tuning are all wired
in.

## Stage 6 — Business insights

Complete. Product-improvement summary tables, aspect-by-priority
breakdowns, action distributions, and representative reviews per
aspect export to `reports/dashboard/` via
`feedback-intelligence dashboard`.

## Stage 7 — Advanced models

Complete. Sentence-embedding (Version 2), multi-task (one TF-IDF
encoder, four heads), and fine-tuned transformer (Version 3)
classifiers are wired in. The transformer baseline's Yelp metrics
are pending a torch-capable environment — see
[MODEL_CARDS.md](MODEL_CARDS.md).

## Stage 8 — Production readiness

In progress. Model persistence (joblib + HF directories), batch
inference, the `feedback-intelligence` Typer CLI, data validation,
the CI workflow, and this documentation site are all complete. The
roadmap originally bundled "documentation site" with Stage 8 — and
that is what you are reading.
