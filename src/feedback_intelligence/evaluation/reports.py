"""Evaluation report helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_metrics_table(metrics: dict[str, float], output_path: str | Path) -> None:
    """Save a metrics dictionary as a CSV table.

    Args:
        metrics: Dictionary of metric names and values.
        output_path: Destination CSV path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(
        [
            {"metric": metric_name, "value": metric_value}
            for metric_name, metric_value in metrics.items()
        ]
    )
    table.to_csv(path, index=False)
