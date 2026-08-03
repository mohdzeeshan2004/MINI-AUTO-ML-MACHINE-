"""Page: Recommendation — the core intelligent recommendation report."""

from __future__ import annotations

import streamlit as st

from utils.helpers import apply_theme, init_session_state, log_action
from utils.preprocessing import DataInspector
from utils.recommendation_engine import RecommendationEngine

st.set_page_config(page_title="Recommendation", page_icon="🧠", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🧠 Intelligent Algorithm Recommendation")

engine = RecommendationEngine()
problem_type = st.session_state.problem_type

recommendation = None

if problem_type in ("regression", "classification"):
    board = st.session_state.leaderboard
    if board is None or board.empty:
        st.warning("No trained models found. Please train models on the Regression or Classification page first.")
        st.stop()
    recommendation = engine.recommend_supervised(board, problem_type)

elif problem_type == "clustering":
    if st.session_state.cluster_results is None:
        st.warning("Please run K-Means clustering first on the Clustering page.")
        st.stop()
    df = st.session_state.clean_df
    inspector = DataInspector(df)
    profile = inspector.profile()
    characteristics = {
        "numeric_ratio": len(profile.numeric_columns) / max(profile.n_cols, 1),
        "n_categorical": len(profile.categorical_columns),
    }
    recommendation = engine.recommend_unsupervised(characteristics)

elif problem_type == "association":
    if not st.session_state.association_rules or st.session_state.association_rules["rules"].empty:
        st.warning("Please run the Apriori algorithm first on the Association Rules page.")
        st.stop()
    df = st.session_state.clean_df if st.session_state.clean_df is not None else st.session_state.raw_df
    inspector = DataInspector(df)
    profile = inspector.profile()
    characteristics = {
        "numeric_ratio": len(profile.numeric_columns) / max(profile.n_cols, 1),
        "n_categorical": len(profile.categorical_columns),
    }
    recommendation = engine.recommend_unsupervised(characteristics)

else:
    st.warning("Please set a problem type on the Data Cleaning page and train models first.")
    st.stop()

if recommendation:
    st.session_state.best_algorithm = recommendation.best_algorithm
    st.session_state.recommendation_report = recommendation
    log_action(f"Generated recommendation: {recommendation.best_algorithm} "
               f"(confidence={recommendation.confidence_score}%).")

    st.markdown(
        f"""
        <div style="padding:1.5rem;border-radius:0.75rem;background:linear-gradient(135deg,#2563eb,#1e40af);color:white;">
            <div style="font-size:0.9rem;opacity:0.85;">RECOMMENDED ALGORITHM</div>
            <div style="font-size:2rem;font-weight:700;">{recommendation.best_algorithm}</div>
            <div style="font-size:1rem;margin-top:0.5rem;">Confidence Score: {recommendation.confidence_score}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(recommendation.confidence_score / 100, 1.0))

    st.markdown("### 📋 Why This Algorithm?")
    for reason in recommendation.reasons:
        st.write(f"✅ {reason}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 💪 Strengths")
        for s in recommendation.strengths:
            st.write(f"+ {s}")
    with c2:
        st.markdown("#### ⚠️ Weaknesses")
        for w in recommendation.weaknesses:
            st.write(f"- {w}")

    st.markdown("#### 🎯 When to Use")
    st.info(recommendation.use_when)
    st.markdown("#### 🚫 When Not to Use")
    st.warning(recommendation.avoid_when)

    st.markdown("#### 🏢 Business Use Cases")
    for b in recommendation.business_use_cases:
        st.write(f"• {b}")

    st.markdown("#### ⚙️ Recommended Hyperparameters")
    st.json(recommendation.recommended_hyperparameters)

    if recommendation.leaderboard is not None:
        st.markdown("### 📊 Supporting Leaderboard")
        st.dataframe(recommendation.leaderboard, use_container_width=True)

    st.divider()
    st.page_link("pages/9_Reports.py", label="Next: Download Full Reports ➡️")
