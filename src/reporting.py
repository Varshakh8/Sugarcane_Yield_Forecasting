"""Reporting utilities for professional project artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def save_dataset_profile(df: pd.DataFrame, output_path: str | Path) -> None:
    """Save dataset profiling summary as JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    profile = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "missing_values": df.isna().sum().to_dict(),
        "descriptive_statistics": df.describe(include="all").fillna("").to_dict(),
    }
    target.write_text(json.dumps(profile, indent=2), encoding="utf-8")


def save_experiment_markdown(
    metrics_df: pd.DataFrame, cv_scores: Dict[str, float], output_path: str | Path
) -> None:
    """Generate a polished markdown report for viva/project submission."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    best_row = metrics_df.iloc[0]
    lines = [
        "# Experiment Summary",
        "",
        "## Best Model",
        f"- Model: **{best_row['model']}**",
        f"- Test R2: **{best_row['r2']:.4f}**",
        f"- Test MAE: **{best_row['mae']:.4f}**",
        f"- Test RMSE: **{best_row['rmse']:.4f}**",
        "",
        "## Model Comparison",
        metrics_df.to_markdown(index=False),
        "",
        "## Cross Validation R2",
    ]

    for model_name, score in cv_scores.items():
        lines.append(f"- {model_name}: {score:.4f}")

    lines.extend(
        [
            "",
            "## Viva Talking Points",
            "- Polynomial features capture non-linear climate effects.",
            "- Ridge regularization controls overfitting by shrinking coefficients.",
            "- Residual diagnostics indicate whether prediction errors are random.",
            "- Hyperparameter tuning improved generalization over untuned baselines.",
        ]
    )

    target.write_text("\n".join(lines), encoding="utf-8")
