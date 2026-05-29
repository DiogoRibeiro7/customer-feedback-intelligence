# Customer Feedback Intelligence

A supervised machine learning project for analysing customer feedback and identifying what should be improved in a product or service.

The project focuses on **aspect-based feedback classification**. Instead of only predicting whether a review is positive or negative, the system classifies which part of the customer experience is being discussed, such as packaging, delivery, product quality, pricing, customer support, usability, durability, returns, or documentation.

The goal is to transform raw customer reviews into actionable product improvement signals.

> **Live demo:** the multi-task model is served behind FastAPI on
> Hugging Face Spaces — try it at
> [huggingface.co/spaces/DiogoRibeiro7/customer-feedback-intelligence](https://huggingface.co/spaces/DiogoRibeiro7/customer-feedback-intelligence).
> The Space build scaffolding (Dockerfile + Spaces README + the
> trained joblib model) lives in [`deploy/huggingface/`](deploy/huggingface/).

## Problem statement

Most customer feedback analysis stops at sentiment classification.

That is useful, but limited.

A product team needs to know:

- What part of the experience is failing?
- Is the issue about packaging, delivery, quality, price, support, or usability?
- How urgent is the issue?
- Which improvement action should be prioritised?

This repository treats feedback analysis as a supervised learning problem.

The main modelling target is:

```text
review text -> aspect labels + sentiment + priority + recommended action
```

## Example

```text
Review:
"The product is good, but the package arrived damaged and delivery took too long."

Predicted output:
aspects = ["packaging", "delivery"]
sentiment = "negative"
priority = "high"
recommended_action = "improve_packaging_and_delivery_process"
```

## Supervised learning tasks

The project supports four related supervised tasks.

### 1. Aspect classification

Predict what the customer is talking about.

Example labels:

```text
packaging
delivery
price
product_quality
customer_support
usability
durability
size_fit
availability
returns_refunds
documentation
other
```

This is usually a **multi-label classification** task because one review can mention more than one issue.

### 2. Aspect sentiment classification

Predict the sentiment associated with the feedback.

```text
positive
neutral
negative
mixed
```

### 3. Improvement priority classification

Predict how urgent the feedback is.

```text
low
medium
high
critical
```

### 4. Recommended action classification

Predict the likely improvement action.

```text
improve_packaging
fix_delivery_process
improve_quality_control
adjust_pricing
improve_support_response
update_documentation
investigate_defect
no_action_needed
```

## Repository structure

```text
customer-feedback-intelligence/
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── labels/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_label_schema_design.ipynb
│   ├── 03_text_preprocessing.ipynb
│   ├── 04_baseline_sentiment_model.ipynb
│   ├── 05_aspect_classification_model.ipynb
│   ├── 06_multilabel_feedback_classifier.ipynb
│   ├── 07_priority_classification.ipynb
│   ├── 08_error_analysis.ipynb
│   └── 09_business_insights_dashboard.ipynb
│
├── src/feedback_intelligence/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── evaluation/
│   ├── visualization/
│   └── serving/
│
├── docs/
│   ├── LABEL_SCHEMA.md
│   ├── LABELING_GUIDELINES.md
│   ├── MODEL_CARDS.md
│   ├── index.md
│   └── roadmap.md
│
├── scripts/
├── tests/
├── LICENSE
├── README.md
├── ROADMAP.md
├── mkdocs.yml
└── pyproject.toml
```

## Modelling strategy

Start simple and improve gradually. All four versions below are
shipped — see the [Results](#results) section for numbers.

### Version 1 — TF-IDF + Logistic Regression (shipped)

Four separate `class_weight="balanced"` logistic regression heads
over TF-IDF unigrams + bigrams, one per supervised task. Fast,
explainable, used as the baseline.

### Version 2 — Sentence embeddings + Logistic Regression (shipped)

`all-MiniLM-L6-v2` from `sentence-transformers` as a frozen encoder,
with the same logistic-regression head on top. Trades a bit of
accuracy for better minority-class recall on sentiment. Optional
install group: `--with embeddings`.

### Version 3 — Fine-tuned transformer (shipped)

`distilbert-base-uncased` fine-tuned for sentiment via the
HuggingFace `Trainer` API. The transformer module isolates `torch`
behind a backend Protocol so the rest of the project (and the test
suite) stays runnable without it. Optional install group:
`--with transformer`. Yelp metrics are pending a torch-capable
environment — see Version 3 in the Results section.

### Version 4 — Multi-task model (shipped)

One TF-IDF encoder feeding four classifier heads (sentiment,
priority, action, aspects) packaged as a single joblib artifact.
Per-task numbers match Version 1 within ±0.005; the win is one
transform per inference and a single model file to deploy.

The first version is the explainable baseline; the later versions
exist to be honestly compared against it.

## Install

This project uses Poetry.

```bash
poetry install --with dev
```

Optional heavyweight groups:

```bash
poetry install --with embeddings    # sentence-transformers (Version 2)
poetry install --with transformer   # transformers + torch (Version 3)
poetry install --with docs          # mkdocs + mkdocs-material
poetry install --with serving       # fastapi + uvicorn (HTTP service)
```

Activate the environment:

```bash
poetry shell
```

Run tests:

```bash
poetry run pytest
```

Run linting:

```bash
poetry run ruff check .
```

Run type checking:

```bash
poetry run mypy src
```

Build and serve the documentation site locally:

```bash
poetry install --with docs
poetry run mkdocs serve   # http://127.0.0.1:8000
poetry run mkdocs build   # static output in site/
```

The site bundles [`docs/`](docs/) — the label schema, labelling
guidelines, model cards, and roadmap — into a navigable site. CI
builds it on every push via `mkdocs build --strict`, so broken
internal links fail the build.

Run the model behind an HTTP service:

```bash
poetry install --with serving
feedback-intelligence serve --model models/yelp_multitask.joblib
# or override via env var:
FEEDBACK_MULTITASK_MODEL=models/amazon_multitask.joblib \
  feedback-intelligence serve --port 8080
```

The service loads the multi-task model once at startup and exposes
two endpoints — `GET /health` for readiness and `POST /predict` for
batch inference. The OpenAPI schema is auto-served at `/docs`.
Predict request:

```json
{
  "reviews": [
    {"review_text": "the package was crushed", "rating": 1},
    {"review_text": "loved every minute of it"}
  ]
}
```

Response:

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

## Command-line interface

After `poetry install`, the full pipeline is available through the
`feedback-intelligence` console script. Each stage is a sub-command:

```bash
feedback-intelligence --help

feedback-intelligence download yelp --n-samples 2000
feedback-intelligence label yelp
feedback-intelligence split data/labels/yelp_weakly_labeled.csv \
    data/processed/yelp_train.csv data/processed/yelp_test.csv \
    --stratify-column sentiment
feedback-intelligence train sentiment data/processed/yelp_train.csv \
    models/yelp_sentiment.joblib
feedback-intelligence train aspects data/processed/yelp_train.csv \
    models/yelp_aspects.joblib
feedback-intelligence train priority data/processed/yelp_train.csv \
    models/yelp_priority.joblib
feedback-intelligence train action data/processed/yelp_train.csv \
    models/yelp_action.joblib
feedback-intelligence train multitask data/processed/yelp_train.csv \
    models/yelp_multitask.joblib
feedback-intelligence evaluate multitask data/processed/yelp_test.csv \
    --model models/yelp_multitask.joblib --name yelp_mt
feedback-intelligence evaluate sentiment data/processed/yelp_test.csv \
    --model models/yelp_sentiment.joblib --name yelp_sentiment
feedback-intelligence evaluate aspects data/processed/yelp_test.csv \
    --model models/yelp_aspects.joblib --name yelp_aspects
feedback-intelligence evaluate priority data/processed/yelp_test.csv \
    --model models/yelp_priority.joblib --name yelp_priority
feedback-intelligence evaluate action data/processed/yelp_test.csv \
    --model models/yelp_action.joblib --name yelp_action
feedback-intelligence dashboard data/labels/yelp_weakly_labeled.csv
feedback-intelligence predict data/processed/yelp_test.csv \
    --sentiment-model models/yelp_sentiment.joblib \
    --aspect-model models/yelp_aspects.joblib \
    --priority-model models/yelp_priority.joblib \
    --action-model models/yelp_action.joblib \
    --output data/processed/yelp_predictions.csv
```

`predict` returns aspects + sentiment + priority + recommended action
for each row — the same four-label schema used during training.
When `--priority-model` or `--action-model` is omitted, that label
falls back to the weak rule (priority uses
`(sentiment, rating, aspect_count)`; action uses
`(sentiment, aspects)`).

The optional groups add six more commands:

```bash
# Version 2 — sentence embeddings (--with embeddings)
feedback-intelligence train embed-sentiment data/processed/yelp_train.csv \
    models/yelp_sentiment_embed.joblib
feedback-intelligence train embed-aspects data/processed/yelp_train.csv \
    models/yelp_aspects_embed.joblib

# Version 3 — fine-tuned transformer (--with transformer)
feedback-intelligence train transformer-sentiment \
    data/processed/yelp_train.csv models/yelp_xfmr_sentiment --epochs 2
feedback-intelligence evaluate transformer-sentiment \
    data/processed/yelp_test.csv \
    --model models/yelp_xfmr_sentiment --name yelp_xfmr

# Per-aspect threshold tuning (built-in)
feedback-intelligence tune-thresholds data/processed/yelp_train.csv \
    --model models/yelp_aspects.joblib \
    --output models/yelp_aspects_thresholds.json

# HTTP service for the multi-task model (--with serving)
feedback-intelligence serve --model models/yelp_multitask.joblib
```

## Quick start

### Option A — tiny built-in example (6 reviews)

Useful for smoke-testing the code paths without downloading anything.

```bash
poetry run python scripts/prepare_data.py
poetry run python scripts/train_baseline.py
poetry run python scripts/train_multilabel_model.py
poetry run python scripts/evaluate_model.py
```

### Option B — real public dataset + weak supervision

Download a slice of a public reviews dataset (Yelp or Amazon), derive
aspect / sentiment / priority / action labels with the weak-supervision
pipeline, then train and evaluate baselines on a held-out test split.

```bash
# 1. Download ~2000 Yelp reviews from the HuggingFace hub.
poetry run python scripts/download_dataset.py --source yelp --n-samples 2000

# 2. Apply keyword + rating based weak labels.
poetry run python scripts/apply_weak_labels.py --source yelp

# 3. Split into train and test (stratified on sentiment).
poetry run python scripts/split_dataset.py \
    --input data/labels/yelp_weakly_labeled.csv \
    --train-output data/processed/yelp_train.csv \
    --test-output data/processed/yelp_test.csv \
    --stratify-column sentiment

# 4. Train baselines on the train split.
poetry run python scripts/train_baseline.py \
    --input data/processed/yelp_train.csv \
    --output models/yelp_sentiment.joblib
poetry run python scripts/train_multilabel_model.py \
    --input data/processed/yelp_train.csv \
    --output models/yelp_aspects.joblib

# 5. Evaluate on the test split. Metrics are written to reports/.
poetry run python scripts/evaluate_model.py \
    --task sentiment \
    --input data/processed/yelp_test.csv \
    --model models/yelp_sentiment.joblib \
    --name yelp_sentiment
poetry run python scripts/evaluate_model.py \
    --task aspects \
    --input data/processed/yelp_test.csv \
    --model models/yelp_aspects.joblib \
    --name yelp
```

The Amazon Polarity dataset is available with `--source amazon`. Weak
labels are transparent rules defined in
`src/feedback_intelligence/preprocessing/weak_labels.py` and can be
audited or replaced. To produce human gold labels that stay
comparable with the weak rules, follow
[`docs/LABELING_GUIDELINES.md`](docs/LABELING_GUIDELINES.md).

## Results

Baseline numbers from a 1600/400 train/test split on 2000 Yelp reviews,
weak-supervised by the keyword + rating rules.

**Sentiment (4 classes — positive / neutral / negative / mixed)**

| metric          | value |
|-----------------|------:|
| accuracy        | 0.698 |
| precision_macro | 0.458 |
| recall_macro    | 0.468 |
| f1_macro        | 0.463 |

**Aspect classification (12 binary labels)**

| metric          | value |
|-----------------|------:|
| subset_accuracy | 0.495 |
| hamming_loss    | 0.066 |
| precision_micro | 0.707 |
| recall_micro    | 0.662 |
| f1_micro        | 0.683 |
| precision_macro | 0.359 |
| recall_macro    | 0.302 |
| f1_macro        | 0.316 |

**Priority (4 classes — low / medium / high / critical)**

| metric          | value |
|-----------------|------:|
| accuracy        | 0.570 |
| precision_macro | 0.544 |
| recall_macro    | 0.529 |
| f1_macro        | 0.536 |

Per-class F1 ranges from 0.43 (critical, 25 support) to 0.68 (low, 128
support); macro F1 is higher than for sentiment because the priority
distribution is less skewed. The classifier sees text only, while the
weak rule that produced the labels also reads the rating and aspect
count — so this is the classifier learning to recover the rule's
output from words alone. Use it as a text-only check on the rule, not
a replacement.

**Recommended action (7 classes used in this sample)**

| metric          | value |
|-----------------|------:|
| accuracy        | 0.615 |
| precision_macro | 0.342 |
| recall_macro    | 0.311 |
| f1_macro        | 0.308 |

The action label is dominated by `no_action_needed` (F1 0.76, 219
support) and `improve_support_response` (F1 0.56, 63 support); minority
actions tied to product-specific aspects (`fix_delivery_process` 18,
`improve_packaging` 9, `improve_quality_control` 16,
`update_documentation` 1) collapse to F1 0 because they are too rare in
restaurant reviews. Switching to a product-review dataset (Amazon)
should move those numbers — same finding as the aspect task.

### Cross-dataset comparison — Amazon Polarity vs Yelp

Same 1600/400 stratified split, same TF-IDF baselines, same weak rules
— but the source dataset is `amazon_polarity` (binary polarity remapped
to 1-star / 5-star). This is the test of the repeating "Amazon should
move the macro numbers" claim above.

| task                | metric    | Yelp  | Amazon | Δ |
|---------------------|-----------|------:|------:|------:|
| sentiment           | accuracy  | 0.698 | 0.782 | +0.084 |
| sentiment           | f1_macro  | 0.463 | **0.782** | **+0.319** |
| aspects             | f1_micro  | 0.683 | 0.735 | +0.052 |
| aspects             | f1_macro  | 0.316 | **0.461** | **+0.145** |
| priority            | accuracy  | 0.570 | 0.730 | +0.160 |
| priority            | f1_macro  | 0.536 | **0.651** | **+0.115** |
| recommended_action  | accuracy  | 0.615 | 0.820 | +0.205 |
| recommended_action  | f1_macro  | 0.308 | 0.358 | +0.050 |

The Amazon jump on **sentiment** is the largest because Amazon Polarity
collapses the 4-way label distribution to a clean positive/negative
split — minority-class collapse on `neutral` / `mixed` is no longer a
factor. The **aspect** macro gain is the cleanest validation of the
cross-dataset hypothesis: aspects that fall to F1 = 0 on Yelp recover
to real numbers on Amazon precisely because product reviews mention
them:

| aspect       | Yelp F1 | Amazon F1 |
|--------------|--------:|----------:|
| packaging    | 0.000   | 0.571 |
| delivery     | 0.174   | 0.600 |
| durability   | 0.000   | 0.500 |
| documentation| 0.000   | 0.190 |
| size_fit     | 0.250   | 0.571 |

One honest regression: `customer_support` drops from 0.86 (Yelp) to
0.22 (Amazon). Yelp restaurant reviews are full of staff / service
talk; Amazon product reviews barely mention support, so the training
support for that aspect shrinks to 83 rows.

Reproduce with:

```bash
feedback-intelligence download amazon --n-samples 2000
feedback-intelligence label amazon
feedback-intelligence split data/labels/amazon_weakly_labeled.csv \
    data/processed/amazon_train.csv data/processed/amazon_test.csv \
    --stratify-column sentiment
feedback-intelligence train sentiment data/processed/amazon_train.csv \
    models/amazon_sentiment.joblib
# ... same train / evaluate pattern as Yelp, with --name amazon_*
```

**Multi-task model — one TF-IDF encoder, four heads**

`feedback-intelligence train multitask` fits a single artifact that
shares one TF-IDF representation across four classifier heads
(sentiment, priority, recommended action, aspects). Per-task numbers
match the single-task baselines within ±0.005 because the heads are
independent — the win is one transform per inference and a single
joblib file. Same 1600/400 split.

| task                  | metric      | single-task | multi-task |
|-----------------------|-------------|------------:|-----------:|
| sentiment             | accuracy    | 0.698       | 0.698      |
| sentiment             | f1_macro    | 0.463       | 0.458      |
| priority              | accuracy    | 0.570       | 0.573      |
| priority              | f1_macro    | 0.536       | 0.539      |
| recommended_action    | accuracy    | 0.615       | 0.623      |
| recommended_action    | f1_macro    | 0.308       | 0.313      |
| aspects               | f1_micro    | 0.683       | 0.683      |
| aspects               | f1_macro    | 0.316       | 0.316      |

Use it when you want a single deploy artifact and don't need per-task
hyperparameter tuning; use the per-task models when you want to tune,
swap, or evaluate them independently.

**Version 2 — Sentence embeddings (`all-MiniLM-L6-v2`) + logistic regression**

Install the optional group with `poetry install --with embeddings`,
then `feedback-intelligence train embed-sentiment` /
`train embed-aspects`. Same 1600/400 split.

| sentiment metric | TF-IDF | Embeddings | Δ |
|------------------|------:|------:|------:|
| accuracy         | 0.698 | 0.655 | -0.043 |
| precision_macro  | 0.458 | 0.510 | +0.052 |
| recall_macro     | 0.468 | 0.557 | +0.089 |
| f1_macro         | 0.463 | **0.518** | **+0.055** |

| aspects metric   | TF-IDF | Embeddings |
|------------------|------:|------:|
| subset_accuracy  | 0.495 | 0.280 |
| f1_micro         | 0.683 | 0.519 |
| f1_macro         | 0.316 | 0.270 |

Embeddings lift macro F1 on **sentiment** by handling the minority
classes (neutral, mixed) better than TF-IDF — they trade accuracy on
the dominant class for balanced recall. On **aspects** they regress
because the aspect ground truth is itself defined by keyword rules:
any model without direct access to those keywords loses relative to
TF-IDF. Detailed write-ups per model live in
[`docs/MODEL_CARDS.md`](docs/MODEL_CARDS.md).

The micro/macro F1 gap on the aspect task surfaces an honest finding:
Yelp restaurant reviews under-represent aspects like packaging,
durability, and documentation, so those labels have very low support
and the keyword rules are not enough on their own. Switching to a
product-review dataset (Amazon) or extending the keyword lists will
move the macro number — the
[cross-dataset comparison](#cross-dataset-comparison--amazon-polarity-vs-yelp)
above confirms this for the TF-IDF baselines.

Version 2 numbers on Amazon are pending the same `torch` install fix
that blocks the Version 3 baseline.

**Version 3 — Fine-tuned transformer**

A `distilbert-base-uncased` head fine-tuned via the HuggingFace
`Trainer` API for sentiment. The transformer module
([`models/transformer_sentiment.py`](src/feedback_intelligence/models/transformer_sentiment.py))
isolates ``transformers`` + ``torch`` behind a backend Protocol, so:

- the public `TransformerSentimentClassifier` interface looks
  identical to the other classifiers (`.fit(data)`, `.predict(texts)`,
  `.save(dir)`, `.load(dir)`);
- unit tests inject a deterministic majority-class backend and run
  without torch installed;
- the optional dependency group only matters at real training time.

```bash
poetry install --with transformer
feedback-intelligence train transformer-sentiment \
    data/processed/yelp_train.csv models/yelp_xfmr_sentiment \
    --epochs 2
feedback-intelligence evaluate transformer-sentiment \
    data/processed/yelp_test.csv \
    --model models/yelp_xfmr_sentiment --name yelp_xfmr
```

No metric table is published here yet because training a real
transformer needs a working `torch` install (the environment used to
ship the earlier baselines has a broken `c10.dll`). Run the two
commands above on a machine with PyTorch and the numbers slot straight
into the same `reports/` layout the TF-IDF and embedding baselines
produce.

### Confusion analysis

The sentiment evaluator also writes a confusion matrix and a ranked
list of confused pairs. On this run the dominant confusion patterns
are:

| true → predicted        | count |
|-------------------------|------:|
| positive → negative     |    23 |
| negative → mixed        |    18 |
| mixed → positive        |    16 |
| mixed → negative        |    15 |
| negative → positive     |    15 |

The neutral class collapses entirely (16 true neutral examples → 0
correct predictions) because the test split only contains 16 neutrals
and the TF-IDF baseline cannot separate them from the larger negative
class. Per-class false-positive and false-negative examples are saved
under `reports/yelp_sentiment_errors/` for inspection.

### Threshold tuning

`scripts/tune_thresholds.py` (or
`feedback-intelligence tune-thresholds`) picks one decision threshold
per aspect on a held-out portion of the train split, maximising F1.
The result is dataset-dependent:

| dataset | subset_acc | f1_micro | f1_macro |
|---|---:|---:|---:|
| Yelp default thresholds | 0.495 | 0.683 | 0.316 |
| Yelp tuned thresholds | regression | regression | regression |
| Amazon default thresholds | 0.632 | 0.735 | 0.461 |
| Amazon tuned thresholds | **0.660** | **0.757** | **0.506** |

On **Yelp** the gains are negative — per-aspect supports in 320
validation rows are too small (1-5 positives for rare aspects) for
the tuned threshold to generalise to the test set. On **Amazon** the
gains are real: minority aspects with moderate support (customer
support +0.30, documentation +0.14, packaging +0.10, size_fit +0.10)
benefit from lower thresholds; well-supported aspects (price,
returns_refunds) regress slightly. The infrastructure is in place
either way; real improvement on Yelp would need cross-validated
tuning or a larger sample.

### Business insights

`scripts/build_dashboard.py` reads a labelled CSV and writes six
dashboard-ready tables to `reports/dashboard/`. Headline numbers from
the 2000-row weakly-labelled Yelp sample:

**Aspects ranked by share of negative mentions (top 6)**

| aspect            | mentions | negative | share negative |
|-------------------|---------:|---------:|---------------:|
| delivery          |       75 |       57 |          0.760 |
| returns_refunds   |      136 |       99 |          0.728 |
| price             |      551 |      361 |          0.655 |
| product_quality   |      134 |       87 |          0.649 |
| usability         |       33 |       21 |          0.636 |
| packaging         |       61 |       37 |          0.607 |

**Priority distribution**

| priority | count |
|----------|------:|
| low      |   643 |
| medium   |   789 |
| high     |   457 |
| critical |   111 |

**Top recommended actions**

| action                    | count |
|---------------------------|------:|
| no_action_needed          |  1080 |
| adjust_pricing            |   399 |
| improve_support_response  |   338 |
| improve_quality_control   |    70 |
| fix_delivery_process      |    59 |

The full CSVs include `product_improvement_summary.csv` (aspect → top
priority → top action), `top_aspects_high_priority.csv`, and
`representative_negative_reviews.csv` with sample texts per aspect for
qualitative review.

Build the tables yourself with:

```bash
poetry run python scripts/build_dashboard.py \
    --input data/labels/yelp_weakly_labeled.csv \
    --output-dir reports/dashboard
```

## Notebook workflow

1. `01_data_exploration.ipynb`  
   Explore review length, ratings, missing values, and common feedback patterns.

2. `02_label_schema_design.ipynb`  
   Define aspect labels, sentiment labels, priority labels, and action labels.

3. `03_text_preprocessing.ipynb`  
   Clean text and prepare train/test splits.

4. `04_baseline_sentiment_model.ipynb`  
   Train a first supervised sentiment classifier.

5. `05_aspect_classification_model.ipynb`  
   Train a multi-label classifier for aspects like packaging, delivery, and quality.

6. `06_multilabel_feedback_classifier.ipynb`  
   Build the main feedback classifier.

7. `07_priority_classification.ipynb`  
   Predict low, medium, high, or critical improvement priority.

8. `08_error_analysis.ipynb`  
   Analyse false positives, false negatives, and confused classes.

9. `09_business_insights_dashboard.ipynb`  
   Convert predictions into product improvement insights.

## Data format

The expected input format is a CSV file with at least:

```text
review_id
review_text
rating
product_category
created_at
```

For supervised training, labelled data should include:

```text
aspect_packaging
aspect_delivery
aspect_price
aspect_product_quality
aspect_customer_support
aspect_usability
aspect_durability
aspect_size_fit
aspect_availability
aspect_returns_refunds
aspect_documentation
aspect_other
sentiment
priority
recommended_action
```

Each aspect column is binary:

```text
0 = aspect not present
1 = aspect present
```

## Why this project is useful

A normal sentiment model says:

```text
"This review is negative."
```

This project aims to say:

```text
"Negative feedback is increasing around packaging quality, especially in category X, and should be treated as a high-priority improvement area."
```

That is more useful for product, operations, and customer experience teams.
