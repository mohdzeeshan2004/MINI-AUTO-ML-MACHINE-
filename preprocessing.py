"""
preprocessing.py
-----------------
Handles Step 1 (loading), Step 2 (inspection) and Step 3 (automatic
cleaning) of the AutoML workflow.

Classes
-------
DataLoader     : reads uploaded CSV / multi-sheet Excel files.
DataInspector  : produces a structured profile of a DataFrame.
DataCleaner    : automatic missing-value handling, deduplication,
                 encoding, scaling and outlier treatment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from utils.helpers import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# DataLoader
# --------------------------------------------------------------------------- #

class DataLoader:
    """Loads CSV or Excel (multi-sheet) files into pandas DataFrames."""

    @staticmethod
    def list_excel_sheets(file) -> List[str]:
        """Return the sheet names of an uploaded Excel file-like object."""
        try:
            excel_file = pd.ExcelFile(file)
            return excel_file.sheet_names
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to list Excel sheets: %s", exc)
            raise ValueError(f"Could not read Excel file: {exc}") from exc

    @staticmethod
    def load(file, sheet_name: Optional[str] = None) -> pd.DataFrame:
        """
        Load a CSV or Excel file into a DataFrame.

        Parameters
        ----------
        file : UploadedFile
            The Streamlit uploaded file object.
        sheet_name : Optional[str]
            Sheet to load if the file is an Excel workbook.
        """
        name = getattr(file, "name", "uploaded_file")
        try:
            if name.lower().endswith(".csv"):
                df = pd.read_csv(file)
            elif name.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(file, sheet_name=sheet_name or 0)
            else:
                raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")
            df.columns = [str(c).strip() for c in df.columns]
            logger.info("Loaded file '%s' with shape %s", name, df.shape)
            return df
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load file '%s': %s", name, exc)
            raise


# --------------------------------------------------------------------------- #
# DataInspector
# --------------------------------------------------------------------------- #

@dataclass
class DatasetProfile:
    """Structured summary of a dataset used throughout the app."""

    n_rows: int
    n_cols: int
    columns: List[str]
    dtypes: Dict[str, str]
    null_counts: Dict[str, int]
    null_percent: Dict[str, float]
    duplicate_rows: int
    memory_usage_bytes: int
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    unique_counts: Dict[str, int] = field(default_factory=dict)


class DataInspector:
    """Produces descriptive statistics and a health profile for a DataFrame."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def profile(self) -> DatasetProfile:
        df = self.df
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in df.columns if c not in numeric_cols]
        return DatasetProfile(
            n_rows=df.shape[0],
            n_cols=df.shape[1],
            columns=df.columns.tolist(),
            dtypes={c: str(t) for c, t in df.dtypes.items()},
            null_counts=df.isnull().sum().to_dict(),
            null_percent=(df.isnull().mean() * 100).round(2).to_dict(),
            duplicate_rows=int(df.duplicated().sum()),
            memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            unique_counts=df.nunique().to_dict(),
        )

    def correlation_matrix(self) -> pd.DataFrame:
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return pd.DataFrame()
        return numeric_df.corr()

    def basic_statistics(self) -> pd.DataFrame:
        return self.df.describe(include="all").transpose()

    def health_report(self) -> Dict[str, List[str]]:
        """
        Detect common data-quality issues:
        class imbalance, high correlation / multicollinearity,
        missing data, outliers, potential data-leakage columns.
        """
        issues: Dict[str, List[str]] = {
            "missing_data": [],
            "high_correlation": [],
            "outliers": [],
            "possible_id_leakage": [],
            "constant_columns": [],
        }
        df = self.df
        null_pct = df.isnull().mean() * 100
        issues["missing_data"] = [
            f"{col}: {pct:.1f}% missing" for col, pct in null_pct.items() if pct > 5
        ]

        corr = self.correlation_matrix()
        if not corr.empty:
            for i, col_i in enumerate(corr.columns):
                for col_j in corr.columns[i + 1:]:
                    val = corr.loc[col_i, col_j]
                    if abs(val) > 0.9:
                        issues["high_correlation"].append(
                            f"{col_i} & {col_j}: correlation={val:.2f}"
                        )

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_count = ((series < lower) | (series > upper)).sum()
            if outlier_count > 0:
                issues["outliers"].append(f"{col}: {outlier_count} potential outliers")

        for col in df.columns:
            if df[col].nunique() == df.shape[0] and df.shape[0] > 1:
                issues["possible_id_leakage"].append(col)
            if df[col].nunique() == 1:
                issues["constant_columns"].append(col)

        return issues

    def detect_class_imbalance(self, target: str) -> Optional[Dict[str, float]]:
        if target not in self.df.columns:
            return None
        counts = self.df[target].value_counts(normalize=True) * 100
        return counts.round(2).to_dict()


# --------------------------------------------------------------------------- #
# DataCleaner
# --------------------------------------------------------------------------- #

class DataCleaner:
    """Performs automatic cleaning: imputation, dedup, encoding, scaling, outliers."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.encoders: Dict[str, LabelEncoder] = {}
        self.scaler = None
        self.log: List[str] = []

    # -- missing values ---------------------------------------------------- #
    def handle_missing_values(self, strategy: str = "auto") -> "DataCleaner":
        """
        strategy:
          - "auto": mean/mode imputation
          - "drop": drop rows with any null
        """
        if strategy == "drop":
            before = len(self.df)
            self.df = self.df.dropna()
            self.log.append(f"Dropped {before - len(self.df)} rows containing nulls.")
            return self

        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        cat_cols = [c for c in self.df.columns if c not in numeric_cols]

        for col in numeric_cols:
            if self.df[col].isnull().any():
                median_val = self.df[col].median()
                self.df[col] = self.df[col].fillna(median_val)
                self.log.append(f"Filled numeric column '{col}' nulls with median ({median_val:.3f}).")

        for col in cat_cols:
            if self.df[col].isnull().any():
                mode_val = self.df[col].mode(dropna=True)
                fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                self.df[col] = self.df[col].fillna(fill_val)
                self.log.append(f"Filled categorical column '{col}' nulls with mode ('{fill_val}').")
        return self

    # -- duplicates ---------------------------------------------------------#
    def remove_duplicates(self) -> "DataCleaner":
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)
        if removed:
            self.log.append(f"Removed {removed} duplicate rows.")
        return self

    # -- encoding ------------------------------------------------------------#
    def encode_categoricals(
        self, method: str = "onehot", target_col: Optional[str] = None, max_unique: int = 20
    ) -> "DataCleaner":
        """
        Encode categorical columns.

        method: "onehot" or "label"
        Columns with very high cardinality (> max_unique) are label-encoded
        regardless of `method` to avoid dimensionality explosion.
        """
        cat_cols = [
            c for c in self.df.select_dtypes(exclude=[np.number]).columns
            if c != target_col
        ]
        if not cat_cols:
            return self

        onehot_cols, label_cols = [], []
        for col in cat_cols:
            if method == "label" or self.df[col].nunique() > max_unique:
                label_cols.append(col)
            else:
                onehot_cols.append(col)

        for col in label_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.encoders[col] = le
            self.log.append(f"Label-encoded '{col}' ({self.df[col].nunique()} categories).")

        if onehot_cols:
            self.df = pd.get_dummies(self.df, columns=onehot_cols, drop_first=True)
            self.log.append(f"One-hot encoded columns: {', '.join(onehot_cols)}.")

        # Encode target separately if categorical (kept as its own label encoder)
        if target_col and target_col in self.df.columns and self.df[target_col].dtype == object:
            le = LabelEncoder()
            self.df[target_col] = le.fit_transform(self.df[target_col].astype(str))
            self.encoders[target_col] = le
            self.log.append(f"Label-encoded target column '{target_col}'.")

        return self

    # -- scaling --------------------------------------------------------------#
    def scale_features(
        self, columns: List[str], method: str = "standard"
    ) -> "DataCleaner":
        """Scale numeric columns using StandardScaler or MinMaxScaler."""
        columns = [c for c in columns if c in self.df.columns]
        if not columns:
            return self
        self.scaler = StandardScaler() if method == "standard" else MinMaxScaler()
        self.df[columns] = self.scaler.fit_transform(self.df[columns])
        self.log.append(f"Applied {method} scaling to: {', '.join(columns)}.")
        return self

    # -- outliers ---------------------------------------------------------------#
    def remove_outliers(self, columns: List[str], factor: float = 1.5) -> "DataCleaner":
        """Remove rows that are outliers (IQR rule) in any of the given columns."""
        mask = pd.Series(True, index=self.df.index)
        for col in columns:
            if col not in self.df.columns:
                continue
            q1, q3 = self.df[col].quantile(0.25), self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - factor * iqr, q3 + factor * iqr
            mask &= self.df[col].between(lower, upper)
        before = len(self.df)
        self.df = self.df[mask]
        removed = before - len(self.df)
        if removed:
            self.log.append(f"Removed {removed} outlier rows (IQR factor={factor}).")
        return self

    def get_result(self) -> Tuple[pd.DataFrame, List[str]]:
        return self.df, self.log
