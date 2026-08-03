"""
hyperparameter.py
------------------
Automatic hyperparameter tuning using GridSearchCV / RandomizedSearchCV
for SVM, KNN, Logistic Regression, K-Means and Naive Bayes (where
applicable).
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from utils.helpers import get_logger

logger = get_logger(__name__)

PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["lbfgs", "liblinear"],
    },
    "Support Vector Machine": {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale", "auto"],
    },
    "K-Nearest Neighbors": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
    },
    "Naive Bayes": {
        "var_smoothing": np.logspace(-11, -7, 5).tolist(),
    },
}

ESTIMATOR_BUILDERS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Support Vector Machine": lambda: SVC(probability=True),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(),
    "Naive Bayes": lambda: GaussianNB(),
}


class HyperparameterTuner:
    """Wraps GridSearchCV / RandomizedSearchCV for supported estimators."""

    @staticmethod
    def tune_classifier(
        algo_name: str, X_train, y_train, method: str = "grid", cv: int = 5, n_iter: int = 15
    ) -> Dict[str, Any]:
        """Tune a classification estimator; returns best model, params, score, time."""
        if algo_name not in PARAM_GRIDS:
            raise ValueError(f"No parameter grid defined for '{algo_name}'.")

        estimator = ESTIMATOR_BUILDERS[algo_name]()
        grid = PARAM_GRIDS[algo_name]
        cv = min(cv, len(X_train)) if len(X_train) > 1 else 2

        start = time.perf_counter()
        if method == "random":
            search = RandomizedSearchCV(
                estimator, grid, n_iter=n_iter, cv=cv, scoring="accuracy",
                random_state=42, n_jobs=-1
            )
        else:
            search = GridSearchCV(estimator, grid, cv=cv, scoring="accuracy", n_jobs=-1)

        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        return {
            "best_model": search.best_estimator_,
            "best_params": search.best_params_,
            "best_score": search.best_score_,
            "tuning_time": elapsed,
        }

    @staticmethod
    def tune_kmeans(X, k_range: range = range(2, 11)) -> Dict[str, Any]:
        """Select the K that maximizes silhouette score (a lightweight tuning approach)."""
        best_k, best_score, best_model = None, -1.0, None
        start = time.perf_counter()
        for k in k_range:
            if k >= len(X):
                continue
            model = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = model.fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(X, labels)
            if score > best_score:
                best_k, best_score, best_model = k, score, model
        elapsed = time.perf_counter() - start
        return {
            "best_model": best_model,
            "best_params": {"n_clusters": best_k},
            "best_score": best_score,
            "tuning_time": elapsed,
        }
