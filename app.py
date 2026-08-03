"""
app.py
------
Entry point for the "ML Algorithm Recommender & AutoML Studio" Streamlit
application. Handles global configuration, theme, dataset upload, and the
Home dashboard. Individual workflow steps live in the pages/ directory
and are auto-discovered by Streamlit's multipage navigation.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.helpers import (
    apply_theme,
    human_readable_size,
    init_session_state,
    log_action,
    reset_session_state,
)
from utils.preprocessing import DataInspector, DataLoader

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="ML Algorithm Recommender & AutoML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

# --------------------------------------------------------------------------- #
# Sidebar — branding, theme, upload
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🤖 ML AutoML Studio")
    st.caption("Intelligent Algorithm Recommender")

    theme = st.radio("Theme", ["Light", "Dark"], horizontal=True,
                      index=0 if st.session_state.theme == "Light" else 1)
    st.session_state.theme = theme
    apply_theme(theme)

    st.divider()
    st.markdown("### 📂 Upload Dataset")
    uploaded_file = st.file_uploader("CSV or Excel (.xlsx)", type=["csv", "xlsx", "xls"])

    sheet_choice = None
    if uploaded_file is not None and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        try:
            sheets = DataLoader.list_excel_sheets(uploaded_file)
            if len(sheets) > 1:
                sheet_choice = st.selectbox("Select sheet", sheets)
            else:
                sheet_choice = sheets[0]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read workbook sheets: {exc}")

    if uploaded_file is not None:
        if st.button("📥 Load Dataset", use_container_width=True, type="primary"):
            try:
                with st.spinner("Loading dataset..."):
                    df = DataLoader.load(uploaded_file, sheet_name=sheet_choice)
                reset_session_state(keep_data=False)
                st.session_state.raw_df = df
                st.session_state.clean_df = None
                st.session_state.file_name = uploaded_file.name
                log_action(f"Loaded dataset '{uploaded_file.name}' with shape {df.shape}.")
                st.success(f"Loaded '{uploaded_file.name}' — {df.shape[0]} rows × {df.shape[1]} columns")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to load file: {exc}")

    if st.session_state.raw_df is not None:
        st.divider()
        if st.button("🔄 Reset Session", use_container_width=True):
            reset_session_state(keep_data=False)
            st.rerun()

    st.divider()
    st.caption("Navigate using the pages above ⬆️")

# --------------------------------------------------------------------------- #
# Main — Home dashboard
# --------------------------------------------------------------------------- #
st.title("🤖 ML Algorithm Recommender & AutoML Studio")
st.markdown(
    "A mini **AutoML platform** that inspects your data, cleans it, "
    "automatically detects the right machine-learning task, trains every "
    "applicable algorithm, and recommends the best one — with a full "
    "explanation of *why*."
)

if st.session_state.raw_df is None:
    st.info("👈 Upload a CSV or Excel file from the sidebar to get started.")

    st.markdown("### How it works")
    cols = st.columns(4)
    steps = [
        ("1️⃣ Upload", "Bring a CSV or multi-sheet Excel file."),
        ("2️⃣ Analyze & Clean", "Auto profile, impute, encode, scale."),
        ("3️⃣ Train & Compare", "All 8 algorithms benchmarked automatically."),
        ("4️⃣ Recommend & Export", "Best model explained, ready to download."),
    ]
    for col, (title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)

    st.markdown("### Supported Algorithms")
    algo_cols = st.columns(4)
    algo_groups = [
        ("📈 Regression", ["Linear Regression", "Multiple Linear Regression"]),
        ("🏷️ Classification", ["Logistic Regression", "SVM", "KNN", "Naïve Bayes"]),
        ("🧩 Clustering", ["K-Means"]),
        ("🛒 Association Rules", ["Apriori"]),
    ]
    for col, (title, algos) in zip(algo_cols, algo_groups):
        with col:
            st.markdown(f"**{title}**")
            for a in algos:
                st.caption(f"• {a}")

else:
    df = st.session_state.raw_df
    inspector = DataInspector(df)
    profile = inspector.profile()

    st.success(f"Dataset **{st.session_state.file_name}** is loaded and ready.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{profile.n_rows:,}")
    m2.metric("Columns", profile.n_cols)
    m3.metric("Duplicate Rows", profile.duplicate_rows)
    m4.metric("Memory Usage", human_readable_size(profile.memory_usage_bytes))

    m5, m6, m7, m8 = st.columns(4)
    total_nulls = sum(profile.null_counts.values())
    m5.metric("Total Missing Values", f"{total_nulls:,}")
    m6.metric("Numeric Columns", len(profile.numeric_columns))
    m7.metric("Categorical Columns", len(profile.categorical_columns))
    m8.metric("Problem Type", st.session_state.problem_type or "Not set")

    st.markdown("### Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.info(
        "➡️ Continue to **Data Analysis** in the sidebar for a full profile, "
        "then **Data Cleaning**, then the modeling pages."
    )

    if st.session_state.run_log:
        with st.expander("🪵 Activity Log"):
            for entry in reversed(st.session_state.run_log[-30:]):
                st.text(entry)

st.divider()
st.caption("ML Algorithm Recommender & AutoML Studio · Built with Streamlit, Scikit-learn & Plotly")
