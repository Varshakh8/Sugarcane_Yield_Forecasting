"""Visualization helpers for EDA, model fit, and residual diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")


def _save_plot(output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str | Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title("Correlation Heatmap")
    _save_plot(Path(output_dir), "correlation_heatmap.png")


def plot_feature_distributions(df: pd.DataFrame, output_dir: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    cols = ["rainfall", "temperature", "sunshine_hours", "yield"]

    for idx, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[idx], color="#2E86AB")
        axes[idx].set_title(f"Distribution: {col}")
    _save_plot(Path(output_dir), "feature_distributions.png")


def plot_pairplot(df: pd.DataFrame, output_dir: str | Path) -> None:
    pair = sns.pairplot(df[["rainfall", "temperature", "sunshine_hours", "yield"]], diag_kind="kde")
    pair.fig.suptitle("Pairplot of Features and Target", y=1.02)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pair.savefig(Path(output_dir) / "pairplot.png", dpi=300)
    plt.close("all")


def plot_actual_vs_predicted(y_true: pd.Series, y_pred: np.ndarray, output_dir: str | Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true, y=y_pred, color="#FF6B6B")
    min_val, max_val = float(np.min(y_true)), float(np.max(y_true))
    plt.plot([min_val, max_val], [min_val, max_val], "k--", lw=2, label="Ideal Fit")
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Yield")
    plt.legend()
    _save_plot(Path(output_dir), "actual_vs_predicted.png")


def plot_residuals(y_true: pd.Series, y_pred: np.ndarray, output_dir: str | Path) -> Dict[str, np.ndarray]:
    residuals = y_true - y_pred
    output = Path(output_dir)

    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, kde=True, color="#6A4C93")
    plt.title("Residual Distribution")
    plt.xlabel("Residual")
    _save_plot(output, "residual_distribution.png")

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_pred, y=residuals, color="#1B9AAA")
    plt.axhline(0, linestyle="--", color="black")
    plt.title("Residual Scatter Plot")
    plt.xlabel("Predicted Yield")
    plt.ylabel("Residual")
    _save_plot(output, "residual_scatter.png")

    plt.figure(figsize=(8, 6))
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title("Q-Q Plot of Residuals")
    _save_plot(output, "residual_qq_plot.png")

    return {"residuals": residuals.to_numpy()}


def plot_model_error_comparison(eval_df: pd.DataFrame, output_dir: str | Path) -> None:
    melt_df = eval_df.melt(id_vars="model", value_vars=["mae", "rmse"], var_name="metric", value_name="value")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=melt_df, x="model", y="value", hue="metric")
    plt.title("Error Comparison by Model")
    plt.xticks(rotation=15)
    _save_plot(Path(output_dir), "error_comparison_chart.png")


def plot_polynomial_curve_visualization(
    df: pd.DataFrame, model: object, output_dir: str | Path, varying_feature: str = "rainfall"
) -> None:
    """
    Visualize how prediction changes with one feature while keeping others fixed at median.
    """
    output = Path(output_dir)
    x_grid = np.linspace(df[varying_feature].min(), df[varying_feature].max(), 100)
    med_temp = float(df["temperature"].median())
    med_sun = float(df["sunshine_hours"].median())

    grid_df = pd.DataFrame(
        {
            "rainfall": x_grid if varying_feature == "rainfall" else float(df["rainfall"].median()),
            "temperature": x_grid if varying_feature == "temperature" else med_temp,
            "sunshine_hours": x_grid if varying_feature == "sunshine_hours" else med_sun,
        }
    )

    preds = model.predict(grid_df)
    plt.figure(figsize=(8, 6))
    plt.plot(x_grid, preds, color="#D7263D", label="Polynomial Fit")
    plt.scatter(df[varying_feature], df["yield"], alpha=0.4, color="#1B998B", label="Observed Data")
    plt.title(f"Polynomial Response Curve ({varying_feature})")
    plt.xlabel(varying_feature)
    plt.ylabel("Yield")
    plt.legend()
    _save_plot(output, f"polynomial_curve_{varying_feature}.png")


def plot_feature_importance(importance_df: pd.DataFrame, output_dir: str | Path) -> None:
    """Plot permutation feature importance chart."""
    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_df, x="importance_mean", y="feature", color="#457B9D")
    plt.title("Permutation Feature Importance")
    plt.xlabel("Mean R2 Drop")
    plt.ylabel("Feature")
    _save_plot(Path(output_dir), "feature_importance.png")


def plot_yearly_trend(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Plot yield trend over years when year column exists."""
    if "year" not in df.columns:
        return
    trend = df.groupby("year", as_index=False)["yield"].mean()
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=trend, x="year", y="yield", marker="o", color="#2A9D8F")
    plt.title("Average Sugarcane Yield Trend by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Yield")
    _save_plot(Path(output_dir), "yearly_yield_trend.png")


def plot_statewise_distribution(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Plot statewise yield distribution when state column exists."""
    if "state" not in df.columns:
        return
    top_states = (
        df.groupby("state", as_index=False)["yield"].mean().sort_values("yield", ascending=False).head(10)["state"]
    )
    subset = df[df["state"].isin(top_states)]
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=subset, x="state", y="yield", color="#E9C46A")
    plt.title("Top 10 State-wise Sugarcane Yield Distribution")
    plt.xlabel("State")
    plt.ylabel("Yield")
    plt.xticks(rotation=35, ha="right")
    _save_plot(Path(output_dir), "statewise_yield_distribution.png")
