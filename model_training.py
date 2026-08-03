"""
model_training.py
------------------
ModelTrainer: trains every applicable algorithm for the detected problem
type (regression / classification / clustering / association rules) and
returns fitted estimators plus timing information.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    MLXTEND_AVAILABLE = True
except Exception:  # noqa: BLE001
    MLXTEND_AVAILABLE = False

from utils.helpers import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """Trains the algorithms relevant to a given ML problem type."""

    REGRESSION_MODELS = {
        "Linear Regression": lambda: LinearRegression(),
        "Multiple Linear Regression": lambda: LinearRegression(),
    }

    CLASSIFICATION_MODELS = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Support Vector Machine": lambda: SVC(probability=True, kernel="rbf"),
        "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": lambda: GaussianNB(),
    }

    # ------------------------------------------------------------------ #
    def train_regression(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train Linear Regression (single/first numeric feature framing is not
        enforced here — both entries use all supplied features; "Multiple
        Linear Regression" is simply Linear Regression over the full,
        multi-feature design matrix, consistent with statistical convention).
        """
        results = {}
        for name, builder in self.REGRESSION_MODELS.items():
            model = builder()
            start = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - start
            results[name] = {"model": model, "train_time": train_time}
            logger.info("Trained %s in %.4fs", name, train_time)
        return results

    # ------------------------------------------------------------------ #
    def train_classification(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> Dict[str, Dict[str, Any]]:
        results = {}
        for name, builder in self.CLASSIFICATION_MODELS.items():
            model = builder()
            start = time.perf_counter()
            try:
                model.fit(X_train, y_train)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s due to error: %s", name, exc)
                continue
            train_time = time.perf_counter() - start
            results[name] = {"model": model, "train_time": train_time}
            logger.info("Trained %s in %.4fs", name, train_time)
        return results

    # ------------------------------------------------------------------ #
    def train_kmeans(
        self, X: pd.DataFrame, k_range: range = range(2, 11)
    ) -> Tuple[Dict[int, KMeans], Dict[int, float]]:
        """Fit KMeans for a range of k values; return models and inertia per k."""
        models: Dict[int, KMeans] = {}
        inertias: Dict[int, float] = {}
        for k in k_range:
            if k >= len(X):
                continue
            model = KMeans(n_clusters=k, n_init=10, random_state=42)
            model.fit(X)
            models[k] = model
            inertias[k] = model.inertia_
        return models, inertias

    # ------------------------------------------------------------------ #
    def train_apriori(
        self,
        df: pd.DataFrame,
        min_support: float = 0.05,
        min_confidence: float = 0.3,
        columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run the Apriori algorithm.

        The input DataFrame is converted into a one-hot "basket" matrix:
        - If it already looks binary/boolean, it is used as-is.
        - Otherwise, categorical columns are one-hot encoded into items.
        """
        if not MLXTEND_AVAILABLE:
            raise ImportError("mlxtend is required for Apriori. Install via `pip install mlxtend`.")

        work_df = df[columns].copy() if columns else df.copy()

        is_binary = work_df.isin([0, 1, True, False]).all().all()
        if not is_binary:
            work_df = pd.get_dummies(work_df.astype(str))
            work_df = work_df.astype(bool)
        else:
            work_df = work_df.astype(bool)

        frequent_itemsets = apriori(work_df, min_support=min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return frequent_itemsets, pd.DataFrame()

        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
        return frequent_itemsets, rules
