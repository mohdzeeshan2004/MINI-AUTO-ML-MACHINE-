"""
helpers.py
----------
Cross-cutting utility functions: logging setup, Streamlit session-state
initialization, safe I/O helpers, and small formatting utilities used
across every page of the application.
"""

from __future__ import annotations

import io
import logging
import os
from datetime import datetime
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Logging configuration
# --------------------------------------------------------------------------- #

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "app.log")


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger that writes to reports/app.log."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )
        file_handler = logging.FileHandler(LOG_FILE)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


logger = get_logger("ml_auto_studio")


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

DEFAULT_STATE: Dict[str, Any] = {
    "raw_df": None,
    "clean_df": None,
    "file_name": None,
    "target_column": None,
    "problem_type": None,          # "regression" | "classification" | "clustering" | "association"
    "feature_columns": [],
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "preprocessor": None,
    "trained_models": {},          # {algo_name: {"model":..., "metrics":..., "extra":...}}
    "leaderboard": None,
    "best_algorithm": None,
    "recommendation_report": None,
    "association_rules": None,
    "cluster_results": None,
    "theme": "Light",
    "run_log": [],
}


def init_session_state() -> None:
    """Populate st.session_state with default keys the first time the app runs."""
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session_state(keep_data: bool = True) -> None:
    """Reset trained-model related state. Optionally keep the uploaded/clean data."""
    keep = {}
    if keep_data:
        keep["raw_df"] = st.session_state.get("raw_df")
        keep["clean_df"] = st.session_state.get("clean_df")
        keep["file_name"] = st.session_state.get("file_name")
    for key, value in DEFAULT_STATE.items():
        st.session_state[key] = value
    for key, value in keep.items():
        st.session_state[key] = value


def log_action(message: str) -> None:
    """Append a timestamped action message to the in-session run log and file log."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.setdefault("run_log", []).append(f"[{timestamp}] {message}")
    logger.info(message)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #

def human_readable_size(num_bytes: float) -> str:
    """Convert a byte count into a human readable string (KB, MB, ...)."""
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} TB"


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to CSV bytes for st.download_button."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def df_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Serialize one or more DataFrames into a multi-sheet Excel file (bytes)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        for sheet_name, frame in sheets.items():
            safe_name = sheet_name[:31] if sheet_name else "Sheet1"
            frame.to_excel(writer, index=False, sheet_name=safe_name)
    return buffer.getvalue()


def model_to_bytes(model: Any) -> bytes:
    """Serialize a fitted model/pipeline to bytes using joblib for download."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


def safe_divide(numerator: float, denominator: float) -> float:
    """Divide while guarding against division-by-zero errors."""
    return numerator / denominator if denominator not in (0, 0.0) else 0.0


def apply_theme(theme: str) -> None:
    """Inject light CSS tweaks depending on the selected theme."""
    if theme == "Dark":
        css = """
        <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        [data-testid="stMetricValue"] { color: #4fd1c5; }
        </style>
        """
    else:
        css = """
        <style>
        [data-testid="stMetricValue"] { color: #2563eb; }
        </style>
        """
    st.markdown(css, unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    """Render a styled metric card (thin wrapper over st.metric)."""
    st.metric(label=label, value=value, delta=delta)
