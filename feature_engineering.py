"""
feature_engineering.py
-----------------------
Automatic feature engineering utilities: variance-threshold filtering,
correlation-based redundancy removal, PCA dimensionality reduction and
polynomial feature expansion.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import PolynomialFeatures

from utils.helpers import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Collection of automatic feature-engineering transformations."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.log: List[str] = []

    # -- variance threshold ---------------------------------------------------#
    def apply_variance_threshold(self, columns: List[str], threshold: float = 0.0) -> "FeatureEngineer":
        """Drop numeric columns whose variance is below `threshold`."""
        columns = [c for c in columns if c in self.df.columns]
        if len(columns) < 2:
            return self
        selector = VarianceThreshold(threshold=threshold)
        try:
            selector.fit(self.df[columns])
            kept = [c for c, keep in zip(columns, selector.get_support()) if keep]
            dropped = [c for c in columns if c not in kept]
            if dropped:
                self.df = self.df.drop(columns=dropped)
                self.log.append(f"Variance threshold removed low-variance columns: {', '.join(dropped)}.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Variance threshold step skipped: %s", exc)
        return self

    # -- correlation removal ---------------------------------------------------#
    def remove_correlated_features(self, columns: List[str], threshold: float = 0.95) -> "FeatureEngineer":
        """Drop one column from each pair of numeric features correlated above `threshold`."""
        columns = [c for c in columns if c in self.df.columns]
        if len(columns) < 2:
            return self
        corr_matrix = self.df[columns].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        if to_drop:
            self.df = self.df.drop(columns=to_drop)
            self.log.append(f"Correlation filter removed redundant columns: {', '.join(to_drop)}.")
        return self

    # -- PCA --------------------------------------------------------------------#
    def apply_pca(self, columns: List[str], n_components: int = 2) -> Tuple[pd.DataFrame, "FeatureEngineer"]:
        """Return a new DataFrame of principal components (does not mutate self.df)."""
        columns = [c for c in columns if c in self.df.columns]
        n_components = min(n_components, len(columns)) if columns else 0
        if n_components < 1:
            return pd.DataFrame(), self
        pca = PCA(n_components=n_components)
        components = pca.fit_transform(self.df[columns])
        pca_df = pd.DataFrame(
            components, columns=[f"PC{i + 1}" for i in range(n_components)], index=self.df.index
        )
        explained = pca.explained_variance_ratio_.sum() * 100
        self.log.append(f"PCA reduced {len(columns)} columns to {n_components} components "
                         f"(explains {explained:.1f}% variance).")
        return pca_df, self

    # -- polynomial features -----------------------------------------------------#
    def apply_polynomial_features(self, columns: List[str], degree: int = 2) -> "FeatureEngineer":
        """Expand numeric columns into polynomial / interaction features (degree <= 3 recommended)."""
        columns = [c for c in columns if c in self.df.columns]
        if not columns:
            return self
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        transformed = poly.fit_transform(self.df[columns])
        feature_names = poly.get_feature_names_out(columns)
        poly_df = pd.DataFrame(transformed, columns=feature_names, index=self.df.index)
        other_cols = [c for c in self.df.columns if c not in columns]
        self.df = pd.concat([self.df[other_cols], poly_df], axis=1)
        self.log.append(f"Generated polynomial features (degree={degree}) from: {', '.join(columns)}.")
        return self

    def get_result(self) -> Tuple[pd.DataFrame, List[str]]:
        return self.df, self.log
