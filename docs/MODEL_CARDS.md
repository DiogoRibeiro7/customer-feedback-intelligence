# Model Cards

Short cards covering the trained models shipped with this repository.
Each card lists what the model does, how it was trained, the metrics it
reaches on the Yelp held-out test split, and its known limitations.

The training and evaluation pipeline is fully reproducible via the
`feedback-intelligence` CLI — see the README for the exact commands.

---

## TF-IDF + Logistic Regression — Sentiment

| Field | Value |
|---|---|
| Module | `feedback_intelligence.models.baseline` |
| CLI command | `feedback-intelligence train sentiment` |
| Task | Single-label classification: `positive` / `neutral` / `negative` / `mixed` |
| Features | TF-IDF unigrams + bigrams (`max_features=20000`) |
| Estimator | `LogisticRegression(max_iter=1000, class_weight='balanced')` |
| Training data | 1600 weakly-labelled Yelp reviews (stratified on sentiment) |
| Persistence | `joblib` — single `.joblib` artifact |

**Test metrics (400 reviews)**

| metric | value |
|---|---:|
| accuracy | 0.698 |
| precision_macro | 0.458 |
| recall_macro | 0.468 |
| f1_macro | 0.463 |

**Strengths**

- Trains in seconds on CPU.
- Each feature weight is interpretable.
- Strong baseline on the dominant negative class.

**Limitations**

- The `neutral` class collapses on the held-out test set — only 16 true
  neutrals, none recovered.
- Macro F1 (0.463) is moderate because the model trades accuracy on
  rare classes for accuracy on the dominant class.
- TF-IDF can't generalise across synonyms; reviews that describe an
  aspect with different vocabulary are missed.

---

## TF-IDF + One-vs-Rest Logistic Regression — Aspects

| Field | Value |
|---|---|
| Module | `feedback_intelligence.models.multilabel` |
| CLI command | `feedback-intelligence train aspects` |
| Task | Multi-label classification over 12 aspect labels |
| Features | TF-IDF unigrams + bigrams (`max_features=30000`) |
| Estimator | `OneVsRestClassifier(LogisticRegression(class_weight='balanced'))` |
| Training data | 1600 weakly-labelled Yelp reviews |
| Persistence | `joblib` |

**Test metrics (400 reviews)**

| metric | value |
|---|---:|
| subset_accuracy | 0.495 |
| hamming_loss | 0.066 |
| precision_micro | 0.707 |
| recall_micro | 0.662 |
| f1_micro | 0.683 |
| precision_macro | 0.359 |
| recall_macro | 0.302 |
| f1_macro | 0.316 |

**Strengths**

- Strong on the frequent aspects (customer_support F1 ≈ 0.86,
  product_quality F1 ≈ 0.70) because TF-IDF directly matches the
  keyword vocabulary used to generate the weak labels.
- Per-aspect decision thresholds can be tuned with
  `feedback-intelligence tune-thresholds`.

**Limitations**

- Macro F1 is dragged down by aspects with very low support on Yelp
  (packaging, durability, availability, documentation, usability).
- Because ground truth comes from the keyword rules, the model is
  essentially learning the rules — it will not generalise to a
  customer expressing an aspect with non-keyword vocabulary.
- Threshold tuning on a 320-row validation slice currently hurts macro
  F1 because per-aspect supports are too small. Cross-validated tuning
  or a larger dataset is needed.

---

## Sentence Embeddings + Logistic Regression — Sentiment (Version 2)

| Field | Value |
|---|---|
| Module | `feedback_intelligence.models.embedding_classifier` |
| CLI command | `feedback-intelligence train embed-sentiment` |
| Task | Single-label classification |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, L2-normalised) |
| Estimator | `LogisticRegression(max_iter=1000, class_weight='balanced')` |
| Optional install | `poetry install --with embeddings` |
| Training data | Same 1600 / 400 Yelp split as the TF-IDF baseline |
| Persistence | `joblib`; the heavy encoder is excluded from the pickle and re-loaded on demand |

**Test metrics (400 reviews)**

| metric | TF-IDF | Embeddings | Δ |
|---|---:|---:|---:|
| accuracy | 0.698 | 0.655 | -0.043 |
| precision_macro | 0.458 | 0.510 | +0.052 |
| recall_macro | 0.468 | 0.557 | +0.089 |
| f1_macro | 0.463 | **0.518** | **+0.055** |

**Strengths**

- Macro F1 improves by 5.5 points. The embedding model handles the
  minority classes (neutral, mixed) better than TF-IDF.
- Generalises across synonyms — a positive review phrased without the
  baseline's training vocabulary is still embedded near its peers.

**Limitations**

- Accuracy drops 4 points because the model gives up some confidence
  on the dominant negative class.
- Encoder must be downloaded on first use (~80MB); inference is ~10×
  slower than TF-IDF on CPU.
- Embeddings are not directly interpretable — debugging requires
  nearest-neighbour or probe analyses.

---

## Sentence Embeddings + One-vs-Rest LR — Aspects (Version 2)

| Field | Value |
|---|---|
| Module | `feedback_intelligence.models.embedding_classifier` |
| CLI command | `feedback-intelligence train embed-aspects` |
| Estimator | `OneVsRestClassifier(LogisticRegression(class_weight='balanced'))` on MiniLM embeddings |

**Test metrics (400 reviews)**

| metric | TF-IDF | Embeddings |
|---|---:|---:|
| subset_accuracy | 0.495 | 0.280 |
| f1_micro | 0.683 | 0.519 |
| f1_macro | 0.316 | 0.270 |

**Strengths**

- Embeddings still encode some aspect signal (micro F1 stays above
  0.5) without any keyword overlap with the weak-label rules.

**Limitations**

- The aspect ground truth is *defined by* the keyword rules, so any
  model that doesn't have direct access to those keywords loses
  relative to TF-IDF — this is a property of the labels, not of the
  embeddings. Once we replace the weak labels with human annotations
  or move to a dataset where aspects are phrased more diversely,
  embeddings should overtake TF-IDF.

---

## Fine-tuned Transformer — Sentiment (Version 3)

| Field | Value |
|---|---|
| Module | `feedback_intelligence.models.transformer_sentiment` |
| CLI command | `feedback-intelligence train transformer-sentiment` |
| Task | Single-label classification (sentiment) |
| Base model | `distilbert-base-uncased` (configurable) |
| Estimator | `AutoModelForSequenceClassification` fine-tuned via HuggingFace `Trainer` |
| Optional install | `poetry install --with transformer` |
| Training data | Same 1600 / 400 Yelp split as the TF-IDF baseline |
| Persistence | Directory containing the HF model + tokenizer + a `label_map.json` sidecar |

**Test metrics**

Not measured. The environment used to publish the earlier baselines
has a broken `torch` install (`c10.dll` initialization error on
Windows). The CLI and tests run without torch via an injected
backend; the metric table will be filled in once the model is
retrained in a working environment.

**Strengths**

- Genuinely uses subword tokenisation and a learned text encoder, so
  it can pick up paraphrases, sarcasm cues, and synonyms that escape
  both TF-IDF and frozen sentence embeddings.
- Backend Protocol means swapping `distilbert` for another HF model
  is one CLI flag — no code changes.

**Limitations**

- Heavy: `torch` + `transformers` are large installs and fine-tuning
  is slow without a GPU.
- Single artifact is a directory (~250MB for distilbert), not a small
  joblib file.
- No metrics yet — see above.

---

## Cross-cutting notes

- All four classifiers are trained on weak labels derived from rating
  + keyword rules. They are not validated against human-labelled
  ground truth, so the absolute numbers should be read as an upper
  bound on how well the rules can be reproduced — not as the true
  product-quality of the system.
- The CI workflow runs the unit-test suite on every push, but does
  not retrain or re-evaluate the models. Reported numbers come from a
  manual local run and are stable as long as the random seed and
  dataset slice are kept (`--random-state 42`, `--n-samples 2000`).
- The multi-task model (`feedback-intelligence train multitask`)
  shares one TF-IDF encoder across four heads (sentiment, priority,
  recommended action, aspects). Per-task numbers match the
  single-task baselines within ±0.005 on the same 1600/400 split — see
  the README "Multi-task model" section for the table. Use it when
  you want a single deploy artifact and one transform per inference.
- The fine-tuned transformer baseline (Version 3) is wired end-to-end
  but its metrics on Yelp are not yet published — running it needs a
  working `torch` install. The card above describes the model and
  CLI; rerun `feedback-intelligence evaluate transformer-sentiment`
  in a torch-capable environment to fill in the numbers.
- The HTTP service in `feedback_intelligence.serving.app` exposes the
  multi-task model behind FastAPI (`feedback-intelligence serve`).
  The model loads once at startup via the FastAPI lifespan hook;
  predictions return the same four-label schema as the rest of the
  pipeline, with `aspects` rendered as a list of names rather than the
  12 binary columns the model produces internally. Install with
  `poetry install --with serving`.
