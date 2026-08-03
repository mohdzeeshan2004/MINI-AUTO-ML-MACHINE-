"""Page: Association Rule Mining — Apriori algorithm with frequent itemsets,
rules table, network graph and downloads."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.helpers import apply_theme, df_to_csv_bytes, init_session_state, log_action
from utils.model_training import MLXTEND_AVAILABLE, ModelTrainer
from utils.visualization import Visualizer

st.set_page_config(page_title="Association Rules", page_icon="🛒", layout="wide")
init_session_state()
apply_theme(st.session_state.theme)

st.title("🛒 Association Rule Mining (Apriori)")

if not MLXTEND_AVAILABLE:
    st.error("The `mlxtend` package is required for this module. Please install it via "
             "`pip install mlxtend` and restart the app.")
    st.stop()

source_df = st.session_state.clean_df if st.session_state.clean_df is not None else st.session_state.raw_df
if source_df is None:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

st.markdown(
    "Select the categorical columns representing **items** in each transaction/row. "
    "The app will one-hot encode them into a basket matrix automatically."
)

candidate_cols = source_df.columns.tolist()
chosen_cols = st.multiselect("Columns to treat as items", candidate_cols,
                              default=[c for c in candidate_cols if source_df[c].nunique() <= 30][:6])

c1, c2 = st.columns(2)
with c1:
    min_support = st.slider("Minimum Support", 0.01, 0.5, 0.05, step=0.01)
with c2:
    min_confidence = st.slider("Minimum Confidence", 0.1, 1.0, 0.3, step=0.05)

if st.button("🚀 Run Apriori Algorithm", type="primary", use_container_width=True):
    if not chosen_cols:
        st.error("Select at least one column.")
    else:
        try:
            with st.spinner("Mining frequent itemsets and association rules..."):
                trainer = ModelTrainer()
                frequent_itemsets, rules = trainer.train_apriori(
                    source_df, min_support=min_support, min_confidence=min_confidence, columns=chosen_cols
                )
                st.session_state.association_rules = {"itemsets": frequent_itemsets, "rules": rules}
                log_action(f"Ran Apriori on columns {chosen_cols}; found {len(rules)} rules.")
            if rules.empty:
                st.warning("No association rules found at this support/confidence threshold. "
                           "Try lowering the thresholds.")
            else:
                st.success(f"Found {len(frequent_itemsets)} frequent itemsets and {len(rules)} rules.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Apriori failed: {exc}")

if st.session_state.association_rules and not st.session_state.association_rules["rules"].empty:
    itemsets = st.session_state.association_rules["itemsets"]
    rules = st.session_state.association_rules["rules"]
    viz = Visualizer()

    tab1, tab2, tab3, tab4 = st.tabs(["Frequent Itemsets", "Rules Table", "Visualizations", "Downloads"])

    with tab1:
        st.dataframe(itemsets.sort_values("support", ascending=False), use_container_width=True)

    with tab2:
        display_rules = rules.copy()
        display_rules["antecedents"] = display_rules["antecedents"].apply(lambda s: ", ".join(list(s)))
        display_rules["consequents"] = display_rules["consequents"].apply(lambda s: ", ".join(list(s)))
        cols_to_show = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
        cols_to_show = [c for c in cols_to_show if c in display_rules.columns]
        st.markdown("#### Top Rules (by Lift)")
        st.dataframe(display_rules[cols_to_show].head(50), use_container_width=True)

    with tab3:
        st.plotly_chart(viz.rules_scatter(rules), use_container_width=True)
        st.plotly_chart(viz.rules_network(rules, top_n=15), use_container_width=True)

    with tab4:
        st.download_button(
            "⬇️ Download Association Rules (CSV)",
            data=df_to_csv_bytes(display_rules),
            file_name="association_rules.csv",
        )
        st.download_button(
            "⬇️ Download Frequent Itemsets (CSV)",
            data=df_to_csv_bytes(itemsets),
            file_name="frequent_itemsets.csv",
        )

    st.divider()
    st.page_link("pages/8_Recommendation.py", label="Next: Recommendation ➡️")
else:
    st.info("Configure item columns and click 'Run Apriori Algorithm' to begin.")
