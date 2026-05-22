# Customer Feedback Intelligence

A supervised machine learning project for analysing customer feedback and identifying what should be improved in a product or service.

The project focuses on **aspect-based feedback classification**. Instead of only predicting whether a review is positive or negative, the system classifies which part of the customer experience is being discussed, such as packaging, delivery, product quality, pricing, customer support, usability, durability, returns, or documentation.

The goal is to transform raw customer reviews into actionable product improvement signals.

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
│   └── visualization/
│
├── scripts/
├── tests/
├── README.md
├── ROADMAP.md
└── pyproject.toml
```

## Modelling strategy

Start simple and improve gradually.

### Version 1

```text
TF-IDF + Logistic Regression
TF-IDF + Linear SVM
```

### Version 2

```text
Sentence embeddings + classical classifier
```

### Version 3

```text
Fine-tuned transformer model
```

### Version 4

```text
Multi-task model:
  - aspect classification
  - sentiment classification
  - priority classification
  - action recommendation
```

The first version should be simple, explainable, and easy to evaluate. This gives a serious baseline before using transformers or LLMs.

## Install

This project uses Poetry.

```bash
poetry install --with dev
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
audited or replaced.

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

The micro/macro F1 gap on the aspect task surfaces an honest finding:
Yelp restaurant reviews under-represent aspects like packaging,
durability, and documentation, so those labels have very low support
and the keyword rules are not enough on their own. Switching to a
product-review dataset (Amazon) or extending the keyword lists will
move the macro number.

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

`scripts/tune_thresholds.py` picks one decision threshold per aspect
on a held-out portion of the train split, maximising F1. On this
dataset the gains are negative — per-aspect supports in 320
validation rows are too small (1-5 positives for rare aspects) for the
tuned threshold to generalise to the test set. The infrastructure is
in place, but real improvement needs cross-validated tuning or a
larger dataset.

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
