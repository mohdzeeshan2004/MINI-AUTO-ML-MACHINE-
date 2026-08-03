"""Page: Data Cleaning — automatic cleaning, encoding, scaling, and
automatic ML problem-type detection with manual override."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.feature_engineering import FeatureEngineer
from utils.helpers import apply_theme, df_to_csv_bytes, init_session_state, log_action
from utils.preprocessing import DataCleaner, DataInspector

st.set_page_config(page_title="Data Cleaning", page_icon="🧹", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🧹 Data Cleaning & Problem Detection")

if st.session_state.raw_df is None:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

raw_df = st.session_state.raw_df
inspector = DataInspector(raw_df)
profile = inspector.profile()

# --------------------------------------------------------------------------- #
# Step A — Target column & problem-type detection
# --------------------------------------------------------------------------- #
st.markdown("### 1️⃣ Target Column & Problem Type")

target_options = ["(No target — clustering / association)"] + raw_df.columns.tolist()
target_choice = st.selectbox("Select target column (leave as-is for unsupervised tasks)", target_options)
target_col = None if target_choice.startswith("(No target") else target_choice

detected_type = None
if target_col:
    n_unique = raw_df[target_col].nunique()
    is_numeric = pd.api.types.is_numeric_dtype(raw_df[target_col])
    if is_numeric and n_unique > 15:
        detected_type = "regression"
    else:
        detected_type = "classification"
else:
    numeric_ratio = len(profile.numeric_columns) / max(profile.n_cols, 1)
    detected_type = "clustering" if numeric_ratio >= 0.5 else "association"

st.info(f"🧠 **Auto-detected problem type:** `{detected_type.title()}`")

override = st.checkbox("Manually override problem type")
problem_type = detected_type
if override:
    problem_type = st.selectbox(
        "Choose problem type", ["regression", "classification", "clustering", "association"],
        index=["regression", "classification", "clustering", "association"].index(detected_type),
    )

st.session_state.target_column = target_col
st.session_state.problem_type = problem_type

if target_col and problem_type == "classification":
    imbalance = inspector.detect_class_imbalance(target_col)
    if imbalance:
        max_share = max(imbalance.values())
        if max_share > 80:
            st.warning(f"⚠️ Potential class imbalance detected: {imbalance}")

st.divider()

# --------------------------------------------------------------------------- #
# Step B — Cleaning options
# --------------------------------------------------------------------------- #
st.markdown("### 2️⃣ Automatic Cleaning Options")

c1, c2 = st.columns(2)
with c1:
    missing_strategy = st.radio("Missing values", ["Auto-impute (mean/mode)", "Drop rows with nulls"])
    remove_dupes = st.checkbox("Remove duplicate rows", value=True)
    encode_method = st.radio("Categorical encoding", ["One-Hot Encoding", "Label Encoding"])
with c2:
    scale_method = st.radio("Feature scaling", ["Standard Scaling", "Min-Max Scaling", "None"])
    remove_outliers = st.checkbox("Remove outliers (IQR method)", value=False)

st.markdown("### 3️⃣ Optional Feature Engineering")
c3, c4 = st.columns(2)
with c3:
    apply_variance = st.checkbox("Apply variance threshold filter")
    apply_corr_filter = st.checkbox("Remove highly correlated features (> 0.95)")
with c4:
    apply_poly = st.checkbox("Generate polynomial features (degree 2)")

if st.button("🚀 Run Automatic Cleaning Pipeline", type="primary", use_container_width=True):
    with st.spinner("Cleaning dataset..."):
        cleaner = DataCleaner(raw_df)
        cleaner.handle_missing_values(strategy="drop" if "Drop" in missing_strategy else "auto")
        if remove_dupes:
            cleaner.remove_duplicates()

        pre_numeric_cols = cleaner.df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in pre_numeric_cols:
            pre_numeric_cols.remove(target_col)

        if remove_outliers and pre_numeric_cols:
            cleaner.remove_outliers(pre_numeric_cols)

        cleaner.encode_categoricals(
            method="label" if "Label" in encode_method else "onehot",
            target_col=target_col,
        )

        scale_cols = [c for c in cleaner.df.select_dtypes(include=[np.number]).columns if c != target_col]
        if scale_method != "None" and scale_cols:
            cleaner.scale_features(scale_cols, method="standard" if "Standard" in scale_method else "minmax")

        clean_df, clean_log = cleaner.get_result()

        fe_log = []
        if apply_variance or apply_corr_filter or apply_poly:
            fe_cols = [c for c in clean_df.select_dtypes(include=[np.number]).columns if c != target_col]
            engineer = FeatureEngineer(clean_df)
            if apply_variance:
                engineer.apply_variance_threshold(fe_cols)
            if apply_corr_filter:
                remaining = [c for c in engineer.df.columns if c in fe_cols]
                engineer.remove_correlated_features(remaining)
            if apply_poly:
                remaining = [c for c in engineer.df.columns if c in fe_cols][:5]  # cap to avoid explosion
                engineer.apply_polynomial_features(remaining, degree=2)
            clean_df, fe_log = engineer.get_result()

        st.session_state.clean_df = clean_df
        for entry in clean_log + fe_log:
            log_action(entry)

    st.success(f"Cleaning complete. Resulting shape: {clean_df.shape[0]} rows × {clean_df.shape[1]} columns.")

if st.session_state.clean_df is not None:
    st.divider()
    st.markdown("### ✅ Cleaned Dataset Preview")
    st.dataframe(st.session_state.clean_df.head(30), use_container_width=True)

    with st.expander("🪵 Cleaning Log"):
        for entry in st.session_state.run_log[-25:]:
            st.text(entry)

    st.download_button(
        "⬇️ Download Cleaned Dataset (CSV)",
        data=df_to_csv_bytes(st.session_state.clean_df),
        file_name="cleaned_dataset.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("### ➡️ Next Step")
    if problem_type == "regression":
        st.page_link("pages/3_Regression.py", label="Go to Regression Module ➡️")
    elif problem_type == "classification":
        st.page_link("pages/4_Classification.py", label="Go to Classification Module ➡️")
    elif problem_type == "clustering":
        st.page_link("pages/5_Clustering.py", label="Go to Clustering Module ➡️")
    else:
        st.page_link("pages/6_Association.py", label="Go to Association Rules Module ➡️")
else:
    st.info("Run the cleaning pipeline above to proceed.")
