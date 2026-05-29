"""Training utilities for baseline, polynomial, and ridge models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

LOGGER = logging.getLogger(__name__)


def _get_cv_splits(sample_count: int) -> int:
    """
    Choose a safe number of CV splits so each fold has enough test samples.
    R2 is undefined for single-sample test folds, so keep at least 2 samples/fold.
    """
    if sample_count < 4:
        return 2
    return max(2, min(5, sample_count // 2))


def get_train_test_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataframe into train and test sets."""
    x = df[["rainfall", "temperature", "sunshine_hours"]]
    y = df["yield"]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def build_models() -> Dict[str, Pipeline | LinearRegression]:
    """Create model pipelines used in project comparisons."""
    return {
        "linear_baseline": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "poly_deg2_linear": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "poly_deg3_linear": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "ridge_poly": Pipeline(
            [
                ("poly", PolynomialFeatures(include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge()),
            ]
        ),
    }


def cross_validate_model(model: Pipeline, x_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Return average cross-validation R^2 score."""
    cv = KFold(n_splits=_get_cv_splits(len(y_train)), shuffle=True, random_state=42)
    scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="r2")
    return float(np.mean(scores))


def tune_ridge_polynomial(x_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Tune polynomial degree and ridge alpha using GridSearchCV."""
    pipe = Pipeline(
        [
            ("poly", PolynomialFeatures(include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ]
    )

    param_grid = {
        "poly__degree": [1, 2, 3],
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    }
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="r2",
        cv=KFold(n_splits=_get_cv_splits(len(y_train)), shuffle=True, random_state=42),
        n_jobs=-1,
        refit=True,
    )
    grid.fit(x_train, y_train)
    LOGGER.info("Best grid parameters: %s", grid.best_params_)
    return grid


def train_all_models(
    x_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[Dict[str, Pipeline], GridSearchCV, Dict[str, float]]:
    """Train all models and return fitted estimators and CV metrics."""
    models = build_models()
    cv_scores: Dict[str, float] = {}

    for name, model in models.items():
        model.fit(x_train, y_train)
        cv_scores[name] = cross_validate_model(model, x_train, y_train)
        LOGGER.info("%s cross-validated R2: %.4f", name, cv_scores[name])

    tuned_ridge = tune_ridge_polynomial(x_train, y_train)
    cv_scores["ridge_tuned"] = float(tuned_ridge.best_score_)
    return models, tuned_ridge, cv_scores


def save_model(model: Pipeline, output_path: str | Path) -> None:
    """Persist fitted model to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)
    LOGGER.info("Saved model at %s", target)


def compute_permutation_importance(
    model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Compute permutation importance for feature-level explainability."""
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="r2",
    )
    importance_df = pd.DataFrame(
        {
            "feature": x_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return importance_df.reset_index(drop=True)
