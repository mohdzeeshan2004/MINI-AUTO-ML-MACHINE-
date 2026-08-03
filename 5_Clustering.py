"""Page: Clustering — K-Means with automatic optimal-K selection (elbow +
silhouette), plus 2D/3D PCA visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.evaluator import Evaluator
from utils.helpers import apply_theme, df_to_csv_bytes, init_session_state, log_action, model_to_bytes
from utils.model_training import ModelTrainer
from utils.visualization import Visualizer

st.set_page_config(page_title="Clustering", page_icon="🧩", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🧩 Clustering Module (K-Means)")

if st.session_state.clean_df is None:
    st.warning("Please clean your data on the Data Cleaning page first.")
    st.stop()

df = st.session_state.clean_df
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if st.session_state.target_column and st.session_state.target_column in numeric_cols:
    numeric_cols.remove(st.session_state.target_column)

if len(numeric_cols) < 2:
    st.error("Need at least two numeric feature columns for clustering.")
    st.stop()

chosen_cols = st.multiselect("Feature columns for clustering", numeric_cols, default=numeric_cols)
k_max = st.slider("Max K to evaluate", 3, 15, 10)

if st.button("🚀 Run K-Means Clustering Analysis", type="primary", use_container_width=True):
    if len(chosen_cols) < 2:
        st.error("Select at least two feature columns.")
    else:
        with st.spinner("Fitting K-Means for K = 2.." + str(k_max) + "..."):
            X = df[chosen_cols]
            trainer = ModelTrainer()
            models, inertias = trainer.train_kmeans(X, k_range=range(2, k_max + 1))

            evaluator = Evaluator()
            silhouettes, db_scores, ch_scores = {}, {}, {}
            for k, model in models.items():
                labels = model.labels_
                m = evaluator.evaluate_clustering(X, labels)
                silhouettes[k] = m["Silhouette"]
                db_scores[k] = m["Davies_Bouldin"]
                ch_scores[k] = m["Calinski_Harabasz"]

            best_k = max(silhouettes, key=lambda k: (silhouettes[k] if silhouettes[k] is not None else -1))
            best_model = models[best_k]
            labels = best_model.labels_

            st.session_state.cluster_results = {
                "X": X, "models": models, "inertias": inertias,
                "silhouettes": silhouettes, "db_scores": db_scores, "ch_scores": ch_scores,
                "best_k": best_k, "best_model": best_model, "labels": labels, "columns": chosen_cols,
            }
            log_action(f"Ran K-Means for K=2..{k_max}; optimal K={best_k} (silhouette={silhouettes[best_k]:.3f}).")
        st.success(f"Optimal K determined: **{best_k}** (Silhouette Score = {silhouettes[best_k]:.4f})")

if st.session_state.cluster_results:
    res = st.session_state.cluster_results
    viz = Visualizer()

    st.markdown("### 📉 Optimal K Selection")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(viz.elbow_plot(list(res["inertias"].keys()), list(res["inertias"].values())),
                        use_container_width=True)
    with c2:
        st.plotly_chart(viz.silhouette_plot(list(res["silhouettes"].keys()), list(res["silhouettes"].values())),
                        use_container_width=True)

    st.markdown("### 🧮 Metrics at Optimal K")
    best_k = res["best_k"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Optimal K", best_k)
    m2.metric("Silhouette Score", f"{res['silhouettes'][best_k]:.4f}")
    m3.metric("Davies-Bouldin Index", f"{res['db_scores'][best_k]:.4f}")
    m4.metric("Calinski-Harabasz Index", f"{res['ch_scores'][best_k]:.1f}")

    st.markdown("### 🌌 Cluster Visualizations")
    tab1, tab2 = st.tabs(["2D (PCA)", "3D (PCA)"])
    with tab1:
        st.plotly_chart(viz.cluster_scatter_2d(res["X"], res["labels"]), use_container_width=True)
    with tab2:
        if res["X"].shape[1] >= 2:
            st.plotly_chart(viz.cluster_scatter_3d(res["X"], res["labels"]), use_container_width=True)

    st.markdown("### 🎯 Cluster Centroids")
    centroids_df = pd.DataFrame(res["best_model"].cluster_centers_, columns=res["columns"])
    st.dataframe(centroids_df, use_container_width=True)

    st.markdown("### 📦 Cluster Assignments")
    result_df = df.copy()
    result_df["Cluster"] = res["labels"]
    st.dataframe(result_df.head(30), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download Data with Cluster Labels (CSV)",
            data=df_to_csv_bytes(result_df),
            file_name="clustered_dataset.csv",
        )
    with c2:
        st.download_button(
            "⬇️ Download K-Means Model (.pkl)",
            data=model_to_bytes(res["best_model"]),
            file_name="kmeans_model.pkl",
        )

    st.divider()
    st.page_link("pages/8_Recommendation.py", label="Next: Recommendation ➡️")
else:
    st.info("Click 'Run K-Means Clustering Analysis' to begin.")
