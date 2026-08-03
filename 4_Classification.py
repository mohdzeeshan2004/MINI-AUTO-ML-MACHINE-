"""Page: Classification — trains Logistic Regression, SVM, KNN, Naive Bayes,
evaluates and visualizes results including ROC curves and confusion matrices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from utils.evaluator import Evaluator
from utils.helpers import apply_theme, init_session_state, log_action, model_to_bytes
from utils.hyperparameter import HyperparameterTuner
from utils.model_training import ModelTrainer
from utils.visualization import Visualizer

st.set_page_config(page_title="Classification", page_icon="🏷️", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🏷️ Classification Module")

if st.session_state.clean_df is None or st.session_state.target_column is None:
    st.warning("Please clean your data and select a categorical target column on the Data Cleaning page first.")
    st.stop()

if st.session_state.problem_type != "classification":
    st.warning(f"Current detected/selected problem type is '{st.session_state.problem_type}', not classification. "
               "You can still proceed, but results may not be meaningful.")

df = st.session_state.clean_df
target = st.session_state.target_column
feature_cols = [c for c in df.columns if c != target]

test_size = st.slider("Test set size (%)", 10, 40, 20) / 100.0

if st.button("🚀 Train All Classification Models", type="primary", use_container_width=True):
    with st.spinner("Training Logistic Regression, SVM, KNN, Naive Bayes..."):
        X = df[feature_cols]
        y = df[target]
        stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )

        trainer = ModelTrainer()
        trained = trainer.train_classification(X_train, y_train)

        results = {}
        for name, info in trained.items():
            metrics = Evaluator.evaluate_classification(info["model"], X_train, y_train, X_test, y_test)
            results[name] = {"model": info["model"], "train_time": info["train_time"], "metrics": metrics}

        st.session_state.trained_models = results
        st.session_state.X_train, st.session_state.X_test = X_train, X_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        st.session_state.leaderboard = Evaluator.build_leaderboard(results, "classification")
        log_action("Trained Logistic Regression, SVM, KNN, and Naive Bayes models.")
    st.success("Training complete!")

if st.session_state.trained_models and st.session_state.leaderboard is not None:
    board = st.session_state.leaderboard
    st.markdown("### 🏆 Leaderboard")
    st.dataframe(board.style.highlight_max(subset=["F1"], color="#bbf7d0"), use_container_width=True)

    viz = Visualizer()
    st.plotly_chart(viz.leaderboard_bar(board, "F1"), use_container_width=True)

    st.markdown("### 🔍 Model Deep-Dive")
    model_name = st.selectbox("Select model", list(st.session_state.trained_models.keys()))
    info = st.session_state.trained_models[model_name]
    metrics = info["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
    c2.metric("Precision", f"{metrics['Precision']:.4f}")
    c3.metric("Recall", f"{metrics['Recall']:.4f}")
    c4.metric("F1 Score", f"{metrics['F1']:.4f}")
    roc = metrics.get("ROC_AUC")
    c5.metric("ROC-AUC", f"{roc:.4f}" if roc is not None else "N/A")

    tab1, tab2, tab3, tab4 = st.tabs(["Confusion Matrix", "ROC / PR Curve", "Classification Report", "Tune Hyperparameters"])
    with tab1:
        labels = [str(l) for l in sorted(pd.unique(st.session_state.y_test))]
        st.plotly_chart(viz.confusion_matrix_plot(metrics["confusion_matrix"], labels), use_container_width=True)

    with tab2:
        y_proba = metrics.get("y_proba")
        n_classes = len(np.unique(st.session_state.y_train))
        if y_proba is not None and n_classes == 2:
            st.plotly_chart(viz.roc_curve_plot(st.session_state.y_test, y_proba[:, 1]), use_container_width=True)
            st.plotly_chart(viz.precision_recall_plot(st.session_state.y_test, y_proba[:, 1]), use_container_width=True)
        else:
            st.info("ROC / PR curves are shown for binary classification with probability estimates.")

    with tab3:
        report_df = pd.DataFrame(metrics["classification_report"]).transpose()
        st.dataframe(report_df, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.metric("Train Time (s)", f"{info['train_time']:.4f}")
        c2.metric("Predict Time (s)", f"{metrics['Predict_Time']:.4f}")

    with tab4:
        st.caption("Runs GridSearchCV to find optimal hyperparameters for the selected model.")
        method = st.radio("Search method", ["Grid Search", "Randomized Search"], horizontal=True)
        if st.button(f"🔧 Tune {model_name}"):
            try:
                with st.spinner("Searching hyperparameter space..."):
                    tuner = HyperparameterTuner()
                    result = tuner.tune_classifier(
                        model_name, st.session_state.X_train, st.session_state.y_train,
                        method="random" if "Random" in method else "grid",
                    )
                st.success(f"Best CV Score: {result['best_score']:.4f}  |  Time: {result['tuning_time']:.2f}s")
                st.json(result["best_params"])
                st.session_state.trained_models[model_name]["tuned_model"] = result["best_model"]
                st.session_state.trained_models[model_name]["tuned_params"] = result["best_params"]
            except Exception as exc:  # noqa: BLE001
                st.error(f"Tuning failed: {exc}")

    st.divider()
    st.download_button(
        f"⬇️ Download {model_name} (.pkl)",
        data=model_to_bytes(info.get("tuned_model", info["model"])),
        file_name=f"{model_name.replace(' ', '_').lower()}.pkl",
    )

    st.divider()
    st.page_link("pages/7_Comparison.py", label="Next: Comparison Leaderboard ➡️")
else:
    st.info("Click 'Train All Classification Models' to begin.")
