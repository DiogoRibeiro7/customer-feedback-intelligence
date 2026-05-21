"""Create a small example labelled dataset.

This script is intentionally small. It gives the notebooks and training scripts
something to run before a real public or internal dataset is added.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from feedback_intelligence.preprocessing.labels import aspect_columns


def build_example_dataset() -> pd.DataFrame:
    """Build a small manually labelled feedback dataset.

    Returns:
        A pandas DataFrame with example reviews and supervised labels.
    """
    rows = [
        {
            "review_id": "r001",
            "review_text": "The product is good, but the package arrived damaged.",
            "rating": 3,
            "product_category": "home",
            "sentiment": "mixed",
            "priority": "high",
            "recommended_action": "improve_packaging",
            "aspect_packaging": 1,
            "aspect_delivery": 0,
            "aspect_price": 0,
            "aspect_product_quality": 0,
            "aspect_customer_support": 0,
            "aspect_usability": 0,
            "aspect_durability": 0,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 0,
            "aspect_documentation": 0,
            "aspect_other": 0,
        },
        {
            "review_id": "r002",
            "review_text": "Delivery was late and the tracking information was not clear.",
            "rating": 2,
            "product_category": "electronics",
            "sentiment": "negative",
            "priority": "high",
            "recommended_action": "fix_delivery_process",
            "aspect_packaging": 0,
            "aspect_delivery": 1,
            "aspect_price": 0,
            "aspect_product_quality": 0,
            "aspect_customer_support": 0,
            "aspect_usability": 0,
            "aspect_durability": 0,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 0,
            "aspect_documentation": 0,
            "aspect_other": 0,
        },
        {
            "review_id": "r003",
            "review_text": "The material feels cheap for the price.",
            "rating": 2,
            "product_category": "fashion",
            "sentiment": "negative",
            "priority": "medium",
            "recommended_action": "improve_quality_control",
            "aspect_packaging": 0,
            "aspect_delivery": 0,
            "aspect_price": 1,
            "aspect_product_quality": 1,
            "aspect_customer_support": 0,
            "aspect_usability": 0,
            "aspect_durability": 0,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 0,
            "aspect_documentation": 0,
            "aspect_other": 0,
        },
        {
            "review_id": "r004",
            "review_text": "Support answered quickly and solved my problem.",
            "rating": 5,
            "product_category": "electronics",
            "sentiment": "positive",
            "priority": "low",
            "recommended_action": "no_action_needed",
            "aspect_packaging": 0,
            "aspect_delivery": 0,
            "aspect_price": 0,
            "aspect_product_quality": 0,
            "aspect_customer_support": 1,
            "aspect_usability": 0,
            "aspect_durability": 0,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 0,
            "aspect_documentation": 0,
            "aspect_other": 0,
        },
        {
            "review_id": "r005",
            "review_text": "The instructions were confusing and setup took too long.",
            "rating": 3,
            "product_category": "software",
            "sentiment": "negative",
            "priority": "medium",
            "recommended_action": "update_documentation",
            "aspect_packaging": 0,
            "aspect_delivery": 0,
            "aspect_price": 0,
            "aspect_product_quality": 0,
            "aspect_customer_support": 0,
            "aspect_usability": 1,
            "aspect_durability": 0,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 0,
            "aspect_documentation": 1,
            "aspect_other": 0,
        },
        {
            "review_id": "r006",
            "review_text": "The product broke after two days and I asked for a refund.",
            "rating": 1,
            "product_category": "home",
            "sentiment": "negative",
            "priority": "critical",
            "recommended_action": "investigate_defect",
            "aspect_packaging": 0,
            "aspect_delivery": 0,
            "aspect_price": 0,
            "aspect_product_quality": 1,
            "aspect_customer_support": 0,
            "aspect_usability": 0,
            "aspect_durability": 1,
            "aspect_size_fit": 0,
            "aspect_availability": 0,
            "aspect_returns_refunds": 1,
            "aspect_documentation": 0,
            "aspect_other": 0,
        },
    ]

    dataset = pd.DataFrame(rows)

    # Keep a stable aspect column order.
    columns = [
        "review_id",
        "review_text",
        "rating",
        "product_category",
        *aspect_columns(),
        "sentiment",
        "priority",
        "recommended_action",
    ]

    return dataset[columns]


def main() -> None:
    """Write the example dataset to data/processed/example_feedback.csv."""
    output_path = Path("data/processed/example_feedback.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = build_example_dataset()
    dataset.to_csv(output_path, index=False)

    print(f"Wrote {len(dataset)} rows to {output_path}")


if __name__ == "__main__":
    main()
