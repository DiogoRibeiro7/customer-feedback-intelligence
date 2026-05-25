# Labelling guidelines

This document tells a human labeller how to produce gold data for the
four supervised labels the project tracks
([aspects, sentiment, priority, recommended action](LABEL_SCHEMA.md)).

It exists because the weak-supervision rules in
`feedback_intelligence.preprocessing.weak_labels` are deliberately
narrow — they look at keywords and ratings only. A human can read the
sentence, weigh sarcasm, resolve "but…" reversals, and pick the right
aspect even when the review uses a synonym the keyword list does not
cover. The point of gold data is to capture *those* judgements so the
model can learn them.

## Scope

Label one review at a time. For each row, fill these columns:

| Column | Type | Source |
|---|---|---|
| `aspect_packaging` … `aspect_other` | binary 0/1 | this guide |
| `sentiment` | one of `positive` / `neutral` / `negative` / `mixed` | this guide |
| `priority` | one of `low` / `medium` / `high` / `critical` | this guide |
| `recommended_action` | one of the 8 action labels in [LABEL_SCHEMA](LABEL_SCHEMA.md) | this guide |

The `review_text` and `rating` columns come from the source dataset;
do not modify them.

## Suggested order

Following this order keeps decisions consistent and makes downstream
priority / action choices fall out of the earlier ones:

1. **Aspects first.** Read once. Mark every aspect that is actually
   discussed in the text. A review can have several — that is normal.
2. **Sentiment second.** Decide the overall tone for the *whole*
   review, not per aspect.
3. **Priority third.** Combine sentiment + aspect mix + severity cues.
4. **Recommended action last.** Pick one action that names the single
   most useful change a product team could make.

If the review is in another language and you cannot read it, skip the
row and flag it for re-labelling rather than guessing.

## Aspects

Mark `aspect_X = 1` only if the review *discusses* aspect X, even
briefly. A passing mention counts; a brand mention does not.

| Aspect | Mark when the review mentions… | Do not mark for… |
|---|---|---|
| `packaging` | the box, wrapper, seal, internal protection, item arrived crushed/torn | the *brand* of the box; restaurant takeout containers in food reviews |
| `delivery` | shipping speed, tracking, courier behaviour, lost/late packages | dine-in service speed |
| `price` | cost, value, "worth it", discounts, refund amounts | refund *process* (use `returns_refunds`) |
| `product_quality` | defects, materials, "broke immediately", "high quality" | quality of *service* (use `customer_support`) |
| `customer_support` | reps, support chat, complaint handling, in-store staff | the product's UX (use `usability`) |
| `usability` | setup, instructions, UI/UX, ease/difficulty of use | missing documentation (use `documentation`) |
| `durability` | long-term reliability, "lasted X months", "fell apart after" | first-use defects (use `product_quality`) |
| `size_fit` | size, fit, dimensions, wrong size delivered | size of the *package* (use `packaging`) |
| `availability` | out of stock, sold out, backorder, restocking | discontinued models (use `other`) |
| `returns_refunds` | the return / refund / exchange *process* | refund *amount* (use `price`) |
| `documentation` | manuals, FAQs, missing or wrong instructions | software help / UI labels (use `usability`) |
| `other` | the review is on-topic but fits none of the above | empty or off-topic reviews — skip those |

**Set `aspect_other = 1` only when no other aspect column is 1.** It
is a catch-all, not an extra flag.

### Tie-breaking

If two aspects overlap, follow this table. If you still can't decide,
mark both — multi-label allows it.

| Conflict | Pick |
|---|---|
| "Box was damaged in shipping" | `packaging` AND `delivery` |
| "Refund took weeks" | `returns_refunds` (process) |
| "Refund was small" | `price` (amount) |
| "Staff were rude" | `customer_support` |
| "App is confusing" | `usability` |
| "Manual is missing" | `documentation` |
| "Broke after a year" | `durability` |
| "Broke out of the box" | `product_quality` |

## Sentiment

Decide based on the *overall* tone the customer expresses about their
experience, not per aspect.

| Label | When to pick |
|---|---|
| `positive` | The customer is clearly satisfied. Praise outweighs any minor caveat. |
| `negative` | The customer is clearly unsatisfied. Complaints dominate. |
| `mixed` | The customer praises one thing and complains about another, with *both* being substantive. Watch for "but…", "however…", "unfortunately…". |
| `neutral` | Descriptive or balanced, no strong tone either way. Common for 3-star reviews that read like a report. |

Rating is a hint, not a tie-breaker:

- 1-2 stars: usually `negative`. Rare exception: a sarcastic praise.
- 3 stars: usually `neutral`; flip to `negative` if the wording is
  clearly disappointed, or to `mixed` if there is a real plus alongside.
- 4 stars: usually `positive`; flip to `mixed` if there is a real
  complaint beyond a small caveat.
- 5 stars: usually `positive`.

If a review is one ambiguous sentence with no clues, default to
`neutral` and move on — do not over-interpret.

## Priority

Priority answers "how much does the product team need to react?". It
combines sentiment, the *severity* of cues in the text, and rating.

| Label | When to pick |
|---|---|
| `low` | Sentiment is `positive` or `neutral`, or sentiment is `negative` but the issue is minor and isolated. |
| `medium` | One negative aspect, mild-to-moderate language. Default for `negative` reviews that lack rating-1 severity. |
| `high` | Rating is 1, OR ≥2 aspects are flagged and tone is `negative`, OR strong language ("terrible", "never again", "waste"). |
| `critical` | Rating is 1 AND ≥2 negative aspects, OR explicit safety / health / repeat-failure language, OR refund escalation that has already failed. |

`mixed` sentiment defaults to `medium` unless the negative half is
specifically severe (e.g. health risk) — then `high`.

Only escalate to `critical` for reasons that would justify a product or
ops incident. Do not use `critical` for ordinary dissatisfaction.

## Recommended action

Pick *one* action. If several aspects are flagged, follow this list
top-to-bottom and stop at the first match. The order matches
`ASPECT_LABELS` in
`feedback_intelligence.preprocessing.labels`, which is also what the
weak rule iterates — so gold and weak labels stay directly comparable.

1. Sentiment is `positive` or `neutral` → `no_action_needed`.
2. `aspect_packaging` → `improve_packaging`.
3. `aspect_delivery` → `fix_delivery_process`.
4. `aspect_price` → `adjust_pricing`.
5. `aspect_product_quality` → `improve_quality_control`.
6. `aspect_customer_support` → `improve_support_response`.
7. `aspect_usability` → `update_documentation`.
8. `aspect_durability` → `investigate_defect`.
9. `aspect_size_fit` → `improve_quality_control`.
10. `aspect_availability` → `fix_delivery_process`.
11. `aspect_returns_refunds` → `improve_support_response`.
12. `aspect_documentation` → `update_documentation`.
13. None of the above (only `aspect_other`) → `no_action_needed`.

## Worked examples

> "The wings were great but it took an hour to arrive and the box was
> soaked."

- aspects: `delivery=1`, `packaging=1`, `product_quality=1`
- sentiment: `mixed` (praise for wings, real complaints for delivery + packaging)
- priority: `high` (≥2 negative aspects, strong language for packaging)
- action: `improve_packaging` (rule 2 wins over rule 3)

> "It's fine. Nothing special."

- aspects: `other=1`
- sentiment: `neutral`
- priority: `low`
- action: `no_action_needed`

> "Broke after two weeks. Support refused a refund."

- aspects: `durability=1`, `customer_support=1`, `returns_refunds=1`
- sentiment: `negative`
- priority: `critical` (rating-1 territory + refund escalation)
- action: `improve_support_response` (rule 6 — `customer_support` —
  wins over rule 8 — `durability`)

## Inter-annotator agreement

If two labellers disagree, prefer the one whose label is *closer to the
guide's tables above* rather than the more "intuitive" choice — this
keeps labels reproducible. For unresolved ties, flag the row for a
third reviewer rather than averaging.

Track disagreements by aspect. A label with frequent disagreement is a
signal that the guide is unclear for that aspect, not that the
labellers are wrong.

## Where the labels go

Save your work as a CSV with the columns named above plus
`review_id` and `review_text`. The file plugs into the pipeline at the
same point as `data/labels/yelp_weakly_labeled.csv`, e.g.:

```bash
feedback-intelligence split data/labels/gold.csv \
    data/processed/gold_train.csv data/processed/gold_test.csv \
    --stratify-column sentiment
feedback-intelligence train multitask data/processed/gold_train.csv \
    models/gold_multitask.joblib
```

From that point onward the rest of the pipeline (train, evaluate,
dashboard, predict) is identical to the weak-label workflow.
