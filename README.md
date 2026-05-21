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

Prepare a small example dataset:

```bash
poetry run python scripts/prepare_data.py
```

Train a baseline sentiment model:

```bash
poetry run python scripts/train_baseline.py
```

Train a multi-label aspect classifier:

```bash
poetry run python scripts/train_multilabel_model.py
```

Evaluate predictions:

```bash
poetry run python scripts/evaluate_model.py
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
