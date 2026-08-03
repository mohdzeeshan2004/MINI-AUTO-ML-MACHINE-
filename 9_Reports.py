"""Page: Reports — consolidated downloads for models, predictions, cleaned
data, and evaluation reports (text / CSV / Excel)."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from utils.helpers import apply_theme, df_to_csv_bytes, init_session_state, model_to_bytes
from utils.preprocessing import DataInspector
from utils.report_generator import ReportGenerator

st.set_page_config(page_title="Reports", page_icon="📑", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("📑 Reports & Downloads")

if st.session_state.raw_df is None:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

problem_type = st.session_state.problem_type or "unknown"
dataset_name = st.session_state.file_name or "dataset"
leaderboard = st.session_state.leaderboard
recommendation = st.session_state.recommendation_report

health_issues = None
if st.session_state.clean_df is not None:
    health_issues = DataInspector(st.session_state.clean_df).health_report()
elif st.session_state.raw_df is not None:
    health_issues = DataInspector(st.session_state.raw_df).health_report()

st.markdown("### 📝 Full Evaluation Report (Text)")
report_text = ReportGenerator.build_text_report(
    dataset_name=dataset_name,
    problem_type=problem_type,
    leaderboard=leaderboard,
    recommendation=recommendation,
    health_issues=health_issues,
)
st.text_area("Preview", report_text, height=300)
st.download_button(
    "⬇️ Download Report (.txt)",
    data=report_text.encode("utf-8"),
    file_name=f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
)

st.divider()
st.markdown("### 📊 Full Evaluation Report (Excel)")
rules_df = None
if st.session_state.association_rules:
    rules_df = st.session_state.association_rules.get("rules")

summary_row = {
    "Dataset": dataset_name,
    "Problem Type": problem_type,
    "Best Algorithm": st.session_state.best_algorithm or "N/A",
    "Confidence (%)": recommendation.confidence_score if recommendation else "N/A",
    "Generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
excel_bytes = ReportGenerator.build_excel_report(
    leaderboard=leaderboard, clean_df=st.session_state.clean_df, rules=rules_df, summary_row=summary_row
)
st.download_button(
    "⬇️ Download Report (.xlsx)",
    data=excel_bytes,
    file_name=f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.divider()
st.markdown("### 📦 Other Downloads")
c1, c2, c3 = st.columns(3)

with c1:
    if st.session_state.clean_df is not None:
        st.download_button(
            "⬇️ Cleaned Dataset (CSV)",
            data=df_to_csv_bytes(st.session_state.clean_df),
            file_name="cleaned_dataset.csv",
        )
    else:
        st.caption("No cleaned dataset available yet.")

with c2:
    if leaderboard is not None and not leaderboard.empty:
        st.download_button(
            "⬇️ Leaderboard (CSV)",
            data=df_to_csv_bytes(leaderboard),
            file_name="leaderboard.csv",
        )
    else:
        st.caption("No leaderboard available yet.")

with c3:
    if st.session_state.trained_models and st.session_state.best_algorithm in st.session_state.trained_models:
        best_info = st.session_state.trained_models[st.session_state.best_algorithm]
        model_obj = best_info.get("tuned_model", best_info.get("model"))
        if model_obj is not None:
            st.download_button(
                "⬇️ Best Model (.pkl)",
                data=model_to_bytes(model_obj),
                file_name=f"{st.session_state.best_algorithm.replace(' ', '_').lower()}_best_model.pkl",
            )
    else:
        st.caption("No best model available yet — visit the Recommendation page.")

st.divider()
if st.session_state.run_log:
    with st.expander("🪵 Full Activity Log"):
        for entry in st.session_state.run_log:
            st.text(entry)

st.success("Thanks for using ML Algorithm Recommender & AutoML Studio! 🎉")
