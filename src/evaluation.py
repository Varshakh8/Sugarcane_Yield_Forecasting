"""Model evaluation and report generation utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

LOGGER = logging.getLogger(__name__)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute common regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
    }


def evaluate_models(models: Dict[str, object], x_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Evaluate a dictionary of fitted models on test set."""
    results = []
    for name, model in models.items():
        preds = model.predict(x_test)
        metric_dict = evaluate_predictions(y_test, preds)
        metric_dict["model"] = name
        results.append(metric_dict)
        LOGGER.info("%s test metrics: %s", name, metric_dict)

    result_df = pd.DataFrame(results).sort_values(by="r2", ascending=False).reset_index(drop=True)
    return result_df


def residual_summary(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Return key residual statistics and normality test p-value."""
    residuals = y_true - y_pred
    if len(residuals) >= 3:
        shapiro_stat, shapiro_p = stats.shapiro(residuals)
    else:
        shapiro_stat, shapiro_p = np.nan, np.nan
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "shapiro_stat": float(shapiro_stat),
        "shapiro_p_value": float(shapiro_p),
    }


def save_evaluation_report(
    eval_df: pd.DataFrame,
    cv_scores: Dict[str, float],
    residual_stats: Dict[str, float],
    report_path: str | Path,
) -> None:
    """Save model metrics and residual analysis as a JSON report."""
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "test_metrics": eval_df.to_dict(orient="records"),
        "cross_validation_r2": cv_scores,
        "residual_analysis": residual_stats,
    }
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Saved evaluation report to %s", target)
