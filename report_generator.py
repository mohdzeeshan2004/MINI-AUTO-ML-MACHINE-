"""
report_generator.py
--------------------
Builds downloadable evaluation / recommendation reports in plain-text,
CSV and multi-sheet Excel formats.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd

from utils.helpers import df_to_excel_bytes
from utils.recommendation_engine import Recommendation


class ReportGenerator:
    """Assembles human-readable and machine-readable evaluation reports."""

    @staticmethod
    def build_text_report(
        dataset_name: str,
        problem_type: str,
        leaderboard: Optional[pd.DataFrame],
        recommendation: Optional[Recommendation],
        health_issues: Optional[Dict[str, Any]] = None,
    ) -> str:
        lines = []
        lines.append("=" * 70)
        lines.append("ML ALGORITHM RECOMMENDER & AUTOML STUDIO — EVALUATION REPORT")
        lines.append("=" * 70)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Dataset: {dataset_name}")
        lines.append(f"Detected Problem Type: {problem_type.title()}")
        lines.append("")

        if leaderboard is not None and not leaderboard.empty:
            lines.append("-" * 70)
            lines.append("PERFORMANCE LEADERBOARD")
            lines.append("-" * 70)
            lines.append(leaderboard.to_string(index=False))
            lines.append("")

        if recommendation is not None:
            lines.append("-" * 70)
            lines.append("RECOMMENDATION")
            lines.append("-" * 70)
            lines.append(f"Best Algorithm: {recommendation.best_algorithm}")
            lines.append(f"Confidence Score: {recommendation.confidence_score}%")
            lines.append("")
            lines.append("Reasons:")
            for r in recommendation.reasons:
                lines.append(f"  - {r}")
            lines.append("")
            lines.append("Strengths:")
            for s in recommendation.strengths:
                lines.append(f"  + {s}")
            lines.append("")
            lines.append("Weaknesses:")
            for w in recommendation.weaknesses:
                lines.append(f"  - {w}")
            lines.append("")
            lines.append(f"When to use: {recommendation.use_when}")
            lines.append(f"When not to use: {recommendation.avoid_when}")
            lines.append("")
            lines.append("Business Use Cases:")
            for b in recommendation.business_use_cases:
                lines.append(f"  * {b}")
            lines.append("")
            lines.append(f"Recommended Hyperparameters: {recommendation.recommended_hyperparameters}")
            lines.append("")

        if health_issues:
            lines.append("-" * 70)
            lines.append("DATASET HEALTH REPORT")
            lines.append("-" * 70)
            for category, items in health_issues.items():
                lines.append(f"{category.replace('_', ' ').title()}:")
                if items:
                    for item in items:
                        lines.append(f"  - {item}")
                else:
                    lines.append("  - None detected")
            lines.append("")

        lines.append("=" * 70)
        lines.append("End of Report")
        lines.append("=" * 70)
        return "\n".join(lines)

    @staticmethod
    def build_excel_report(
        leaderboard: Optional[pd.DataFrame],
        clean_df: Optional[pd.DataFrame] = None,
        rules: Optional[pd.DataFrame] = None,
        summary_row: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        sheets: Dict[str, pd.DataFrame] = {}
        if summary_row:
            sheets["Summary"] = pd.DataFrame([summary_row])
        if leaderboard is not None and not leaderboard.empty:
            sheets["Leaderboard"] = leaderboard
        if rules is not None and not rules.empty:
            display_rules = rules.copy()
            for col in ("antecedents", "consequents"):
                if col in display_rules.columns:
                    display_rules[col] = display_rules[col].apply(lambda s: ", ".join(list(s)))
            sheets["Association_Rules"] = display_rules
        if clean_df is not None:
            sheets["Cleaned_Data_Sample"] = clean_df.head(500)
        if not sheets:
            sheets["Empty"] = pd.DataFrame({"Info": ["No data available yet."]})
        return df_to_excel_bytes(sheets)
