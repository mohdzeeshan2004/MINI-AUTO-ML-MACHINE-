"""Page: Data Analysis — full dataset profiling & EDA visualizations."""

from __future__ import annotations

import streamlit as st

from utils.helpers import apply_theme, human_readable_size, init_session_state
from utils.preprocessing import DataInspector
from utils.visualization import Visualizer

st.set_page_config(page_title="Data Analysis", page_icon="🔍", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🔍 Data Analysis")

if st.session_state.raw_df is None:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

df = st.session_state.raw_df
inspector = DataInspector(df)
profile = inspector.profile()
viz = Visualizer()

tab_overview, tab_columns, tab_stats, tab_corr, tab_health = st.tabs(
    ["📋 Overview", "🗂️ Columns", "📊 Statistics", "🔗 Correlation", "🩺 Health Report"]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile.n_rows:,}")
    c2.metric("Columns", profile.n_cols)
    c3.metric("Duplicate Rows", profile.duplicate_rows)
    c4.metric("Memory Usage", human_readable_size(profile.memory_usage_bytes))

    st.markdown("#### Missing Value Heatmap")
    if df.isnull().sum().sum() > 0:
        st.plotly_chart(viz.missing_value_heatmap(df), use_container_width=True)
    else:
        st.success("No missing values detected in this dataset.")

    st.markdown("#### Preview")
    st.dataframe(df.head(50), use_container_width=True)

with tab_columns:
    st.markdown("#### Column Details")
    col_df = df.dtypes.rename("dtype").reset_index().rename(columns={"index": "column"})
    col_df["nulls"] = col_df["column"].map(profile.null_counts)
    col_df["null_%"] = col_df["column"].map(profile.null_percent)
    col_df["unique_values"] = col_df["column"].map(profile.unique_counts)
    st.dataframe(col_df, use_container_width=True)

    st.markdown("#### Numeric vs Categorical")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Numeric Columns**")
        st.write(profile.numeric_columns or "None")
    with c2:
        st.markdown("**Categorical Columns**")
        st.write(profile.categorical_columns or "None")

    if profile.numeric_columns:
        st.markdown("#### Column Distribution")
        col = st.selectbox("Choose a numeric column", profile.numeric_columns)
        st.plotly_chart(viz.histogram(df, col), use_container_width=True)

with tab_stats:
    st.markdown("#### Basic Statistics")
    st.dataframe(inspector.basic_statistics(), use_container_width=True)

    if len(profile.numeric_columns) >= 2:
        st.markdown("#### Scatter Matrix")
        default_cols = profile.numeric_columns[: min(4, len(profile.numeric_columns))]
        chosen = st.multiselect("Columns for scatter matrix", profile.numeric_columns, default=default_cols)
        color_col = st.selectbox("Color by (optional)", ["None"] + profile.categorical_columns)
        if len(chosen) >= 2:
            st.plotly_chart(
                viz.scatter_matrix(df, chosen, color=None if color_col == "None" else color_col),
                use_container_width=True,
            )

with tab_corr:
    corr = inspector.correlation_matrix()
    if corr.empty:
        st.info("Need at least two numeric columns to compute a correlation matrix.")
    else:
        st.plotly_chart(viz.correlation_heatmap(corr), use_container_width=True)

with tab_health:
    st.markdown("#### Automatic Dataset Health Report")
    issues = inspector.health_report()
    for category, items in issues.items():
        title = category.replace("_", " ").title()
        if items:
            with st.expander(f"⚠️ {title} ({len(items)})", expanded=False):
                for item in items:
                    st.write(f"- {item}")
        else:
            st.success(f"✅ {title}: none detected")

    st.markdown("#### Recommended Preprocessing Steps")
    recs = []
    if issues["missing_data"]:
        recs.append("Impute or drop columns/rows with significant missing data.")
    if issues["high_correlation"]:
        recs.append("Consider removing one feature from each highly correlated pair to reduce multicollinearity.")
    if issues["outliers"]:
        recs.append("Review flagged columns for outliers; consider IQR-based removal or robust scaling.")
    if issues["possible_id_leakage"]:
        recs.append("Exclude ID-like columns (all-unique) from model features to avoid leakage.")
    if issues["constant_columns"]:
        recs.append("Drop constant columns — they carry no predictive signal.")
    if not recs:
        recs.append("Dataset looks healthy — proceed to Data Cleaning for final preparation.")
    for r in recs:
        st.write(f"➡️ {r}")

st.divider()
st.page_link("pages/2_Data_Cleaning.py", label="Next: Data Cleaning ➡️")
