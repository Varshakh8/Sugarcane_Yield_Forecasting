"""Streamlit dashboard for sugarcane yield forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_TITLE = "Sugarcane Yield Forecasting Platform"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_ridge_model.joblib"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "evaluation_report.json"
METRICS_PATH = PROJECT_ROOT / "outputs" / "reports" / "metrics_comparison.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "outputs" / "reports" / "feature_importance.csv"
PROFILE_PATH = PROJECT_ROOT / "outputs" / "reports" / "dataset_profile.json"


def apply_custom_styles() -> None:
    """Apply global custom CSS for a polished dashboard."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');

            html, body, [class*="css"] {
                font-family: 'DM Sans', sans-serif;
            }

            .stApp {
                background: radial-gradient(ellipse 120% 80% at 0% 0%, #e8f5ec 0%, #f4faf6 45%, #ffffff 100%);
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0f3d28 0%, #1a5c3f 100%);
            }
            [data-testid="stSidebar"] * {
                color: #f0faf4 !important;
            }
            [data-testid="stSidebar"] .stMarkdown h1,
            [data-testid="stSidebar"] .stMarkdown h2,
            [data-testid="stSidebar"] .stMarkdown h3 {
                color: #ffffff !important;
            }

            .hero-card {
                padding: 1.75rem 2rem;
                border-radius: 20px;
                background: linear-gradient(125deg, #0d4a32 0%, #1f7a4d 45%, #2d9d66 100%);
                color: white;
                box-shadow: 0 18px 40px rgba(13, 74, 50, 0.28);
                margin-bottom: 1.25rem;
            }
            .hero-title {
                font-size: 2.1rem;
                font-weight: 700;
                line-height: 1.15;
                margin-bottom: 0.4rem;
            }
            .hero-subtitle {
                font-size: 1.05rem;
                opacity: 0.92;
                margin: 0;
                max-width: 52rem;
            }

            .pill-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin-top: 1rem;
            }
            .pill {
                background: rgba(255,255,255,0.2);
                border: 1px solid rgba(255,255,255,0.35);
                border-radius: 999px;
                padding: 0.35rem 0.85rem;
                font-size: 0.85rem;
                font-weight: 600;
            }

            .section-label {
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #1f7a4d;
                margin-bottom: 0.35rem;
            }

            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid rgba(31, 122, 77, 0.2);
                border-radius: 14px;
                padding: 0.9rem 1.1rem;
                box-shadow: 0 10px 24px rgba(15, 61, 40, 0.06);
            }
            div[data-testid="stMetric"] label {
                color: #3d5c4a !important;
            }
            div[data-testid="stMetric"] [data-testid="stMetricValue"] {
                color: #0d4a32 !important;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.45rem;
                background: transparent;
            }
            .stTabs [data-baseweb="tab"] {
                height: 2.75rem;
                border-radius: 12px;
                padding: 0 1.15rem;
                background: rgba(31, 122, 77, 0.07);
                border: 1px solid rgba(31, 122, 77, 0.18);
                font-weight: 600;
                color: #1a5c3f;
            }
            .stTabs [aria-selected="true"] {
                background: linear-gradient(135deg, #1f7a4d, #2d9d66) !important;
                color: #ffffff !important;
                border-color: transparent !important;
            }

            .footer-note {
                text-align: center;
                color: #6b8a78;
                font-size: 0.85rem;
                padding: 1.5rem 0 0.5rem;
                border-top: 1px solid rgba(31, 122, 77, 0.12);
                margin-top: 2rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_trained_model(model_path: Path):
    """Load trained model from disk (cached)."""
    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python main.py` first to train and save the model."
        )
    return joblib.load(model_path)


def load_best_model_metrics() -> dict | None:
    """Return metrics for the best (ridge_tuned) model if report exists."""
    if not REPORT_PATH.exists():
        return None
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    test_metrics = report.get("test_metrics", [])
    for row in test_metrics:
        if row.get("model") == "ridge_tuned":
            return row
    return test_metrics[0] if test_metrics else None


def validate_climate_inputs(rainfall: float, temperature: float, sunshine_hours: float) -> tuple[bool, list[str]]:
    """Validate climate inputs against realistic sugarcane-friendly ranges."""
    issues: list[str] = []
    if not (300 <= rainfall <= 3500):
        issues.append("Rainfall should usually be between 300 and 3500 mm.")
    if not (10 <= temperature <= 45):
        issues.append("Temperature should usually be between 10 and 45 °C.")
    if not (2 <= sunshine_hours <= 12):
        issues.append("Sunshine hours should usually be between 2 and 12 hours/day.")
    return len(issues) == 0, issues


def render_hero() -> None:
    """Render main page hero."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🌾 Sugarcane Yield Intelligence</div>
            <p class="hero-subtitle">
                Climate-driven ML forecasting with scenario planning, model benchmarks,
                feature impact, and diagnostic visuals.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_metrics() -> None:
    """Show top-level KPIs from training outputs."""
    best = load_best_model_metrics()
    c1, c2, c3, c4 = st.columns(4)
    if best:
        c1.metric("Best model", "Ridge (tuned)")
        c2.metric("Test R²", f"{best.get('r2', 0):.3f}")
        c3.metric("Test MAE", f"{best.get('mae', 0):.3f}")
        c4.metric("Test RMSE", f"{best.get('rmse', 0):.3f}")
    else:
        c1.metric("Status", "Not trained")
        c2.metric("Test R²", "—")
        c3.metric("Test MAE", "—")
        c4.metric("Test RMSE", "—")
        st.info("Run `python main.py` once to generate models, metrics, and plots.")


def render_sidebar() -> None:
    """Render project sidebar."""
    with st.sidebar:
        st.markdown("## 🌿 Project Hub")
        st.markdown(
            """
            **Sugarcane Yield Forecasting**

            Predict yield from rainfall, temperature, and sunshine using a tuned Ridge model
            on polynomial features.
            """
        )
        st.divider()
        st.markdown("### Quick start")
        st.code("python main.py", language="bash")
        st.code("streamlit run app/streamlit_app.py", language="bash")
        st.divider()
        if PROFILE_PATH.exists():
            profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
            st.markdown("### Dataset snapshot")
            rows = profile.get("shape", {}).get("rows", profile.get("row_count", "—"))
            cols = profile.get("shape", {}).get("columns", "—")
            st.write(f"Rows: **{rows}**")
            st.write(f"Columns: **{cols}**")
        st.divider()
        st.caption("Built with scikit-learn · Streamlit · Joblib")


def render_prediction_tab(model, report_path: Path) -> None:
    """Render prediction and scenario simulation tab."""
    st.markdown('<p class="section-label">Live forecast</p>', unsafe_allow_html=True)
    st.subheader("Climate inputs → predicted yield")

    col1, col2, col3 = st.columns(3)
    rainfall = col1.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=1200.0, step=10.0)
    temperature = col2.number_input("Temperature (°C)", min_value=-5.0, max_value=60.0, value=28.0, step=0.5)
    sunshine_hours = col3.number_input(
        "Sunshine (hours/day)", min_value=0.0, max_value=15.0, value=7.5, step=0.1
    )

    st.caption("Typical ranges: rainfall 300–3500 mm · temperature 10–45 °C · sunshine 2–12 h/day.")
    is_valid, issues = validate_climate_inputs(rainfall, temperature, sunshine_hours)
    if not is_valid:
        st.warning("Adjust inputs to realistic values before predicting.")
        for issue in issues:
            st.write(f"• {issue}")
        return

    input_df = pd.DataFrame(
        [{"rainfall": rainfall, "temperature": temperature, "sunshine_hours": sunshine_hours}]
    )
    prediction = float(model.predict(input_df)[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted yield", f"{prediction:.2f}")
    m2.metric("Rainfall", f"{rainfall:.0f} mm")
    m3.metric("Temperature", f"{temperature:.1f} °C")
    m4.metric("Sunshine", f"{sunshine_hours:.1f} h")
    st.caption("Yield unit follows your dataset (typically tons/hectare).")

    if report_path.exists():
        report_json = json.loads(report_path.read_text(encoding="utf-8"))
        residual_std = report_json.get("residual_analysis", {}).get("residual_std")
        if residual_std is not None:
            low = prediction - 1.96 * residual_std
            high = prediction + 1.96 * residual_std
            st.success(f"Approximate 95% interval: **{low:.2f}** – **{high:.2f}**")

    st.divider()
    st.markdown('<p class="section-label">Scenario lab</p>', unsafe_allow_html=True)
    st.subheader("What-if climate scenarios")

    scenario_df = pd.DataFrame(
        {
            "Scenario": ["Current", "Drier climate", "Warmer climate", "More sunshine"],
            "Rainfall (mm)": [rainfall, rainfall * 0.85, rainfall, rainfall],
            "Temp (°C)": [temperature, temperature, temperature + 2, temperature],
            "Sunshine (h)": [sunshine_hours, sunshine_hours + 0.2, sunshine_hours, sunshine_hours + 1.0],
        }
    )
    predict_cols = {
        "Rainfall (mm)": "rainfall",
        "Temp (°C)": "temperature",
        "Sunshine (h)": "sunshine_hours",
    }
    scenario_df["Predicted yield"] = model.predict(
        scenario_df.rename(columns=predict_cols)[["rainfall", "temperature", "sunshine_hours"]]
    ).round(2)

    chart_col, table_col = st.columns([1.2, 1])
    with table_col:
        st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    with chart_col:
        st.line_chart(scenario_df.set_index("Scenario")["Predicted yield"])


def render_performance_tab(metrics_path: Path, report_path: Path) -> None:
    """Render model performance details tab."""
    st.markdown('<p class="section-label">Model comparison</p>', unsafe_allow_html=True)
    st.subheader("Benchmark across trained models")

    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        display_df = metrics_df.copy()
        display_df["model"] = display_df["model"].str.replace("_", " ").str.title()
        for col in ("r2", "mae", "rmse"):
            if col in display_df.columns:
                display_df[col] = display_df[col].round(4)

        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        with c2:
            st.bar_chart(metrics_df.set_index("model")[["mae", "rmse"]])
    else:
        st.warning("Metrics not found. Run `python main.py` to train models and export reports.")

    if report_path.exists():
        with st.expander("Detailed evaluation report (JSON)"):
            st.json(json.loads(report_path.read_text(encoding="utf-8")))


def render_feature_tab(importance_path: Path) -> None:
    """Render feature importance tab."""
    st.markdown('<p class="section-label">Interpretability</p>', unsafe_allow_html=True)
    st.subheader("Which climate factors matter most?")

    if importance_path.exists():
        importance_df = pd.read_csv(importance_path)
        imp_col = "importance_mean" if "importance_mean" in importance_df.columns else importance_df.columns[-1]
        display = importance_df.copy()
        display[imp_col] = display[imp_col].round(4)

        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.dataframe(display, use_container_width=True, hide_index=True)
        with c2:
            st.bar_chart(display.set_index("feature")[imp_col])
        st.info(
            "Permutation importance shows how much each feature affects predictions when shuffled. "
            "Higher values mean stronger influence on yield."
        )
    else:
        st.warning("Feature importance not found. Run `python main.py` first.")


def render_diagnostics_tab(plots_dir: Path) -> None:
    """Render diagnostics gallery in a responsive grid."""
    st.markdown('<p class="section-label">Visual diagnostics</p>', unsafe_allow_html=True)
    st.subheader("EDA & model diagnostic plots")

    gallery = sorted(plots_dir.glob("*.png"))
    if not gallery:
        st.warning("No plots in `outputs/plots/`. Run `python main.py` to generate visualizations.")
        return

    for i in range(0, len(gallery), 2):
        cols = st.columns(2)
        for col, plot_file in zip(cols, gallery[i : i + 2]):
            with col:
                st.image(
                    str(plot_file),
                    caption=plot_file.stem.replace("_", " ").title(),
                    use_container_width=True,
                )


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_styles()
    render_sidebar()
    render_hero()
    render_overview_metrics()

    try:
        model = load_trained_model(MODEL_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        st.stop()

    tab_predict, tab_performance, tab_features, tab_diagnostics = st.tabs(
        [" Predict", " Performance", " Features", " Diagnostics"]
    )
    with tab_predict:
        render_prediction_tab(model, REPORT_PATH)
    with tab_performance:
        render_performance_tab(METRICS_PATH, REPORT_PATH)
    with tab_features:
        render_feature_tab(IMPORTANCE_PATH)
    with tab_diagnostics:
        render_diagnostics_tab(PLOTS_DIR)

    st.markdown(
        '<p class="footer-note">Sugarcane Yield Forecasting · Polynomial Regression + Ridge </p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
