# Sugarcane Yield Forecasting using Polynomial Regression and Ridge Regression

An end-to-end machine learning project that predicts sugarcane yield using climate-driven features:
- Rainfall
- Temperature
- Sunshine Hours

This project is designed for mini-projects, lab submissions, viva presentations, and resume portfolios.

## Project Alignment (Assignment Checklist)

This repository implements the full specification for **Sugarcane Yield Forecasting with Polynomial Regression**:

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Forecast sugarcane yield from climate variables | Done | Filter `Crop == Sugarcane`; target = `yield` |
| Features: rainfall, temperature, sunshine hours | Done | `src/preprocessing.py`, `src/train_model.py` |
| Model non-linear climate–yield relationships | Done | `PolynomialFeatures` (degrees 1–3) |
| Polynomial feature expansion | Done | `poly_deg2_linear`, `poly_deg3_linear`, tuned pipeline |
| Ridge regression (regularization) | Done | `ridge_poly`, `ridge_tuned` with `GridSearchCV` |
| Interpret coefficients | Done | `outputs/reports/coefficient_interpretation.txt` |
| Plot residuals | Done | `residual_distribution.png`, `residual_scatter.png`, `residual_qq_plot.png` |
| Kaggle dataset | Supported | [Crop Yield in Indian States Dataset](https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset) → `data/dataset.csv` |
| Interactive dashboard | Done | `app/streamlit_app.py` (predict, metrics, diagnostics) |

**One-line summary for viva:**  
We predict sugarcane yield from rainfall, temperature, and sunshine using polynomial feature expansion and Ridge regression, compare multiple polynomial degrees, interpret Ridge coefficients, and analyze residuals with diagnostic plots.

**Key artifacts to show evaluators:**

| Artifact | Path |
|----------|------|
| Best saved model | `outputs/models/best_ridge_model.joblib` |
| Model comparison metrics | `outputs/reports/metrics_comparison.csv` |
| Coefficient interpretation | `outputs/reports/coefficient_interpretation.txt` |
| Residual & EDA plots | `outputs/plots/` |
| Full evaluation JSON | `outputs/reports/evaluation_report.json` |
| Viva experiment summary | `outputs/reports/experiment_summary.md` |

> **Note:** A small sample CSV is included so the pipeline runs out of the box. For submission-quality results, replace `data/dataset.csv` with the full Kaggle download and re-run `python main.py`.

## Project Objectives

- Build and compare baseline and advanced regression models for sugarcane yield.
- Apply polynomial feature expansion (degree 2 vs degree 3).
- Use ridge regularization to control overfitting and improve generalization.
- Deliver a complete workflow: preprocessing, modeling, evaluation, visualization, and deployment.
- Build a professor-grade project with experiment tracking, interpretability, and decision-support dashboard.

## Advanced Enhancements Added

- Dataset profiling report: `outputs/reports/dataset_profile.json`
- Feature importance analysis using permutation importance
- Experiment markdown summary for viva: `outputs/reports/experiment_summary.md`
- State-wise and year-wise analytics plots
- Scenario simulation in Streamlit (climate what-if analysis)
- Confidence interval style prediction band using residual spread

## Technology Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Dataset Information

- Kaggle source: [Crop Yield in Indian States Dataset](https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset)
- Place Kaggle CSV file at: `data/dataset.csv`
- A starter CSV sample is included for immediate execution, but for final results use full Kaggle data.

## Project Structure

```text
sugarcane_yield_forecasting/
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── analysis.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── reporting.py
│
├── outputs/
│   ├── plots/
│   ├── models/
│   └── reports/
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── main.py
```

## Installation

1. Clone or download this project.
2. Create virtual environment (recommended):

```bash
python -m venv .venv
```

3. Activate environment:

```bash
# Windows
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### 1) Train and Evaluate

```bash
python main.py
```

Outputs generated automatically:
- Trained model: `outputs/models/best_ridge_model.joblib`
- Metrics CSV: `outputs/reports/metrics_comparison.csv`
- JSON report: `outputs/reports/evaluation_report.json`
- Dataset profile: `outputs/reports/dataset_profile.json`
- Feature importance CSV: `outputs/reports/feature_importance.csv`
- Experiment markdown report: `outputs/reports/experiment_summary.md`
- Coefficient interpretation: `outputs/reports/coefficient_interpretation.txt`
- Plot images: `outputs/plots/*.png` (including residual diagnostics)

### 2) Launch Streamlit Dashboard

No login required — the app opens directly to the full analytics workspace.

```bash
streamlit run app/streamlit_app.py
```

Dashboard sections:
- **Predict** — live yield forecast and climate what-if scenarios
- **Performance** — model benchmark table and error charts
- **Features** — permutation importance for interpretability
- **Diagnostics** — EDA and residual plots from training

## Modeling Workflow

1. Load dataset and inspect shape/info.
2. Normalize columns and filter `Crop == Sugarcane`.
3. Handle missing values and select:
   - Features: `rainfall`, `temperature`, `sunshine_hours`
   - Target: `yield`
4. Split train/test data.
5. Train:
   - Linear Regression baseline
   - Polynomial Regression (degree 2)
   - Polynomial Regression (degree 3)
   - Ridge Regression with polynomial features
6. Hyperparameter tuning using `GridSearchCV`:
   - Polynomial degree: 1, 2, 3
   - Ridge alpha: 0.01, 0.1, 1, 10, 100
7. Evaluate using:
   - R2 score
   - MAE
   - RMSE
   - Cross-validation R2

## Generated Visualizations

Saved in `outputs/plots`:
- Correlation heatmap
- Feature distributions
- Pairplot
- Actual vs Predicted
- Residual distribution
- Residual scatter
- Q-Q plot
- Polynomial curve visualization
- Error comparison chart
- Permutation feature importance chart
- Yearly yield trend
- State-wise yield distribution

## Coefficient Interpretation (Viva Ready)

- Larger absolute coefficient means stronger influence on yield.
- Interaction terms (for example, `rainfall x sunshine_hours`) represent combined climate effects.
- High-degree polynomial models can overfit training data.
- Ridge regularization shrinks coefficients and reduces overfitting.
- This usually improves test performance compared with unregularized high-degree models.

## Residual Analysis Interpretation

- Randomly scattered residuals around zero indicate model is reasonably unbiased.
- Histogram near bell shape suggests approximate normality.
- Q-Q plot points near line imply residuals are close to normal.
- Clear patterns (curve/funnel) indicate non-linearity or heteroscedasticity.

## Conclusion

Polynomial features capture non-linear climate-yield relationships better than plain linear regression.  
Ridge regression improves stability by penalizing very large coefficients, leading to better generalization on unseen data.

## Future Scope

- Add more features (fertilizer, pesticide, area, season encoding).
- Build state-wise models and compare performance.
- Use weather API integration for real-time forecasting.
- Deploy the app on Streamlit Cloud or Hugging Face Spaces.
- Add model explainability (SHAP/LIME).

## Sample Output Screenshots

Add your screenshots here:
- `outputs/plots/correlation_heatmap.png`
- `outputs/plots/actual_vs_predicted.png`
- Streamlit prediction page screenshot

## Viva Preparation (15 Questions with Answers)

1. **What is Polynomial Regression?**  
   It is linear regression applied on transformed polynomial features to model non-linear patterns.

2. **Difference between Linear and Polynomial Regression?**  
   Linear uses straight-line relation; polynomial can model curves using powers/interactions of features.

3. **Why use Ridge Regression?**  
   To reduce overfitting by adding L2 penalty and shrinking large coefficients.

4. **What is bias-variance tradeoff?**  
   Simple models have high bias; very complex models have high variance. Best model balances both.

5. **Why scale features before Ridge?**  
   Ridge is sensitive to feature magnitude; scaling ensures fair regularization.

6. **Why compare degree 2 and degree 3?**  
   To check if higher complexity improves accuracy or causes overfitting.

7. **What is MAE?**  
   Mean absolute error; average absolute difference between actual and predicted values.

8. **What is RMSE?**  
   Root mean squared error; penalizes large errors more than MAE.

9. **What does R2 score represent?**  
   Fraction of variance in target explained by the model.

10. **Why use cross-validation?**  
    To get robust performance estimate across multiple train-validation splits.

11. **What is GridSearchCV?**  
    It tries combinations of hyperparameters and selects the best based on validation score.

12. **What are interaction terms?**  
    Multiplicative combinations of features showing joint effect on target.

13. **How do residual plots help?**  
    They reveal model bias, non-linearity, or variance issues.

14. **Why can high-degree polynomial overfit?**  
    It memorizes noise in training data and performs poorly on new data.

15. **How is this project useful in practice?**  
    It helps agricultural planning, expected yield forecasting, and climate risk management.

## Folder-wise Explanation

- `data/`: Input dataset from Kaggle.
- `src/preprocessing.py`: Cleaning, filtering, feature preparation.
- `src/train_model.py`: Training, CV, hyperparameter tuning, model saving.
- `src/evaluation.py`: Metrics, residual summary, report generation.
- `src/visualization.py`: All EDA and diagnostic plots.
- `src/reporting.py`: Dataset profile + markdown experiment report generation.
- `outputs/`: Generated artifacts (plots, model, reports).
- `app/streamlit_app.py`: Interactive prediction UI.
- `main.py`: Complete project orchestration entrypoint.

## Coding Quality Notes

- Modular functions with docstrings.
- Logging and exception handling for reliability.
- PEP8-friendly code style.
- Beginner-friendly structure and comments.
