"""Page: Comparison — unified performance leaderboard across all trained
supervised models, with the winner highlighted."""

from __future__ import annotations

import streamlit as st

from utils.helpers import apply_theme, df_to_csv_bytes, init_session_state
from utils.visualization import Visualizer

st.set_page_config(page_title="Comparison", page_icon="📊", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("📊 Performance Comparison Leaderboard")

board = st.session_state.leaderboard
if board is None or board.empty:
    st.warning("No trained models yet. Visit the Regression or Classification page to train models first.")
    st.stop()

winner = board.iloc[0]
st.success(f"🏆 **Best Performing Algorithm:** {winner['Algorithm']}")

st.dataframe(
    board.style.apply(
        lambda row: ["background-color: #bbf7d0" if row.name == 0 else "" for _ in row], axis=1
    ),
    use_container_width=True,
)

viz = Visualizer()
metric_options = [c for c in board.columns if c not in ("Rank", "Algorithm", "Train_Time_s")]
metric = st.selectbox("Metric to visualize", metric_options,
                      index=metric_options.index("F1") if "F1" in metric_options else 0)
st.plotly_chart(viz.leaderboard_bar(board, metric), use_container_width=True)

st.markdown("### ⏱️ Training Time Comparison")
st.plotly_chart(viz.leaderboard_bar(board, "Train_Time_s"), use_container_width=True)

st.download_button(
    "⬇️ Download Leaderboard (CSV)",
    data=df_to_csv_bytes(board),
    file_name="leaderboard.csv",
)

st.divider()
st.page_link("pages/8_Recommendation.py", label="Next: Full Recommendation Report ➡️")
