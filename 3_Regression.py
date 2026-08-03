"""Page: Regression — trains Linear & Multiple Linear Regression, evaluates,
and visualizes results."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from utils.evaluator import Evaluator
from utils.helpers import apply_theme, init_session_state, log_action, model_to_bytes
from utils.model_training import ModelTrainer
from utils.visualization import Visualizer

st.set_page_config(page_title="Regression", page_icon="📈", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("📈 Regression Module")

if st.session_state.clean_df is None or st.session_state.target_column is None:
    st.warning("Please clean your data and select a numeric target column on the Data Cleaning page first.")
    st.stop()

if st.session_state.problem_type != "regression":
    st.warning(f"Current detected/selected problem type is '{st.session_state.problem_type}', not regression. "
               "You can still proceed, but results may not be meaningful.")

df = st.session_state.clean_df
target = st.session_state.target_column
feature_cols = [c for c in df.columns if c != target]

test_size = st.slider("Test set size (%)", 10, 40, 20) / 100.0

if st.button("🚀 Train Regression Models", type="primary", use_container_width=True):
    with st.spinner("Training Linear Regression & Multiple Linear Regression..."):
        X = df[feature_cols]
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        trainer = ModelTrainer()
        trained = trainer.train_regression(X_train, y_train)

        results = {}
        for name, info in trained.items():
            metrics = Evaluator.evaluate_regression(info["model"], X_train, y_train, X_test, y_test)
            results[name] = {"model": info["model"], "train_time": info["train_time"], "metrics": metrics}

        st.session_state.trained_models = results
        st.session_state.X_train, st.session_state.X_test = X_train, X_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        st.session_state.leaderboard = Evaluator.build_leaderboard(results, "regression")
        log_action("Trained Linear Regression and Multiple Linear Regression models.")
    st.success("Training complete!")

if st.session_state.trained_models and st.session_state.leaderboard is not None:
    board = st.session_state.leaderboard
    st.markdown("### 🏆 Leaderboard")
    st.dataframe(board.style.highlight_max(subset=["R2"], color="#bbf7d0"), use_container_width=True)

    viz = Visualizer()
    st.plotly_chart(viz.leaderboard_bar(board, "R2"), use_container_width=True)

    st.markdown("### 🔍 Model Deep-Dive")
    model_name = st.selectbox("Select model", list(st.session_state.trained_models.keys()))
    info = st.session_state.trained_models[model_name]
    metrics = info["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MAE", f"{metrics['MAE']:.4f}")
    c2.metric("MSE", f"{metrics['MSE']:.4f}")
    c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
    c4.metric("R²", f"{metrics['R2']:.4f}")
    c5.metric("Adjusted R²", f"{metrics['Adjusted_R2']:.4f}")

    tab1, tab2, tab3 = st.tabs(["Prediction Plot", "Residual Plot", "Coefficients"])
    with tab1:
        st.plotly_chart(
            viz.prediction_plot(st.session_state.y_test.values, metrics["y_pred"]),
            use_container_width=True,
        )
    with tab2:
        st.plotly_chart(
            viz.residual_plot(st.session_state.y_test.values, metrics["y_pred"]),
            use_container_width=True,
        )
    with tab3:
        if metrics.get("coefficients"):
            coef_df = pd.DataFrame(
                {"Feature": list(metrics["coefficients"].keys()), "Coefficient": list(metrics["coefficients"].values())}
            )
            st.dataframe(coef_df, use_container_width=True)
            st.plotly_chart(
                viz.feature_importance_bar(coef_df["Feature"].tolist(), coef_df["Coefficient"].tolist(),
                                           title=f"{model_name} — Coefficients"),
                use_container_width=True,
            )
            st.caption(f"Intercept: {metrics.get('intercept')}")
        else:
            st.info("Coefficients not available for this model.")

    st.divider()
    st.download_button(
        f"⬇️ Download {model_name} (.pkl)",
        data=model_to_bytes(info["model"]),
        file_name=f"{model_name.replace(' ', '_').lower()}.pkl",
    )

    st.divider()
    st.page_link("pages/7_Comparison.py", label="Next: Comparison Leaderboard ➡️")
else:
    st.info("Click 'Train Regression Models' to begin.")
