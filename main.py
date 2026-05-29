"""Main runner for sugarcane yield forecasting project."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.evaluation import evaluate_models, residual_summary, save_evaluation_report
from src.preprocessing import preprocess_pipeline
from src.reporting import save_dataset_profile, save_experiment_markdown
from src.train_model import (
    compute_permutation_importance,
    get_train_test_data,
    save_model,
    train_all_models,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_feature_distributions,
    plot_model_error_comparison,
    plot_pairplot,
    plot_polynomial_curve_visualization,
    plot_residuals,
    plot_statewise_distribution,
    plot_yearly_trend,
)


def setup_logging() -> None:
    """Configure logging format for command-line execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def run_pipeline() -> None:
    """Execute full E2E ML pipeline."""
    setup_logging()
    logger = logging.getLogger("main")

    base_dir = Path(__file__).resolve().parent
    dataset_path = base_dir / "data" / "dataset.csv"
    plots_dir = base_dir / "outputs" / "plots"
    models_dir = base_dir / "outputs" / "models"
    reports_dir = base_dir / "outputs" / "reports"

    try:
        logger.info("Starting preprocessing pipeline.")
        data = preprocess_pipeline(dataset_path)
        logger.info("Data ready for modeling with shape: %s", data.shape)

        logger.info("Creating exploratory visualizations.")
        plot_correlation_heatmap(data, plots_dir)
        plot_feature_distributions(data, plots_dir)
        plot_pairplot(data, plots_dir)
        plot_yearly_trend(data, plots_dir)
        plot_statewise_distribution(data, plots_dir)
        save_dataset_profile(data, reports_dir / "dataset_profile.json")

        x_train, x_test, y_train, y_test = get_train_test_data(data)
        models, tuned_ridge, cv_scores = train_all_models(x_train, y_train)

        # Include tuned model in final comparison table.
        fitted_models = dict(models)
        fitted_models["ridge_tuned"] = tuned_ridge.best_estimator_

        eval_df = evaluate_models(fitted_models, x_test, y_test)
        best_model_name = eval_df.iloc[0]["model"]
        best_model = fitted_models[best_model_name]
        best_preds = best_model.predict(x_test)
        resid_stats = residual_summary(y_test, best_preds)

        logger.info("Best model based on test R2: %s", best_model_name)
        plot_actual_vs_predicted(y_test, best_preds, plots_dir)
        plot_residuals(y_test, best_preds, plots_dir)
        plot_model_error_comparison(eval_df, plots_dir)
        plot_polynomial_curve_visualization(data, tuned_ridge.best_estimator_, plots_dir, varying_feature="rainfall")
        importance_df = compute_permutation_importance(best_model, x_test, y_test)
        importance_df.to_csv(reports_dir / "feature_importance.csv", index=False)
        plot_feature_importance(importance_df, plots_dir)

        save_model(tuned_ridge.best_estimator_, models_dir / "best_ridge_model.joblib")
        eval_df.to_csv(reports_dir / "metrics_comparison.csv", index=False)
        save_evaluation_report(eval_df, cv_scores, resid_stats, reports_dir / "evaluation_report.json")
        save_experiment_markdown(eval_df, cv_scores, reports_dir / "experiment_summary.md")

        # Save simple coefficient report for viva explanations.
        coef_report_path = reports_dir / "coefficient_interpretation.txt"
        reports_dir.mkdir(parents=True, exist_ok=True)
        coef_lines = [
            "Coefficient Interpretation (Tuned Ridge with Polynomial Features)",
            "=" * 64,
            f"Best Parameters: {tuned_ridge.best_params_}",
            "",
            "How to explain in viva:",
            "1. Feature with larger absolute coefficient contributes more to yield prediction.",
            "2. Interaction terms (e.g., rainfall x sunshine_hours) show combined effects.",
            "3. Very high polynomial flexibility can overfit training data.",
            "4. Ridge shrinks coefficients and controls overfitting, improving generalization.",
            "",
        ]

        poly = tuned_ridge.best_estimator_.named_steps["poly"]
        ridge = tuned_ridge.best_estimator_.named_steps["model"]
        feature_names = poly.get_feature_names_out(["rainfall", "temperature", "sunshine_hours"])
        coef_df = pd.DataFrame({"feature": feature_names, "coefficient": ridge.coef_})
        coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)
        coef_lines.extend(
            [f"{row.feature}: {row.coefficient:.6f}" for row in coef_df.head(15).itertuples(index=False)]
        )
        coef_report_path.write_text("\n".join(coef_lines), encoding="utf-8")

        logger.info("Pipeline completed successfully.")
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        raise


if __name__ == "__main__":
    run_pipeline()
