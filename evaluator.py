"""
evaluator.py
------------
Computes evaluation metrics for regression, classification and clustering
models, including cross-validation scores.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import cross_val_score

from utils.helpers import get_logger

logger = get_logger(__name__)


class Evaluator:
    """Stateless helper methods that compute metric dictionaries for models."""

    # ------------------------------------------------------------------ #
    @staticmethod
    def evaluate_regression(
        model: Any, X_train, y_train, X_test, y_test, cv_folds: int = 5
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_time = time.perf_counter() - start

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_test, y_pred)

        n, p = X_test.shape[0], X_test.shape[1]
        adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)

        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=min(cv_folds, len(X_train)), scoring="r2")
            cv_mean = float(np.mean(cv_scores))
        except Exception as exc:  # noqa: BLE001
            logger.warning("CV failed: %s", exc)
            cv_mean = float("nan")

        coefficients = None
        if hasattr(model, "coef_"):
            coefficients = dict(zip(X_train.columns, np.atleast_1d(model.coef_)))

        return {
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
            "Adjusted_R2": adj_r2,
            "CV_Score": cv_mean,
            "Predict_Time": predict_time,
            "y_pred": y_pred,
            "coefficients": coefficients,
            "intercept": getattr(model, "intercept_", None),
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def evaluate_classification(
        model: Any, X_train, y_train, X_test, y_test, cv_folds: int = 5
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_time = time.perf_counter() - start

        n_classes = len(np.unique(y_train))
        average = "binary" if n_classes == 2 else "weighted"

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average=average, zero_division=0)
        recall = recall_score(y_test, y_pred, average=average, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=average, zero_division=0)

        roc_auc = None
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
            try:
                if n_classes == 2:
                    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            except Exception as exc:  # noqa: BLE001
                logger.warning("ROC-AUC computation failed: %s", exc)

        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=min(cv_folds, len(X_train)), scoring="accuracy")
            cv_mean = float(np.mean(cv_scores))
        except Exception as exc:  # noqa: BLE001
            logger.warning("CV failed: %s", exc)
            cv_mean = float("nan")

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        return {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc,
            "CV_Score": cv_mean,
            "Predict_Time": predict_time,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_matrix": cm,
            "classification_report": report,
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def evaluate_clustering(X, labels) -> Dict[str, Any]:
        metrics: Dict[str, Optional[float]] = {
            "Silhouette": None,
            "Davies_Bouldin": None,
            "Calinski_Harabasz": None,
        }
        n_unique = len(set(labels))
        if 1 < n_unique < len(X):
            try:
                metrics["Silhouette"] = float(silhouette_score(X, labels))
                metrics["Davies_Bouldin"] = float(davies_bouldin_score(X, labels))
                metrics["Calinski_Harabasz"] = float(calinski_harabasz_score(X, labels))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Clustering metric computation failed: %s", exc)
        return metrics

    # ------------------------------------------------------------------ #
    @staticmethod
    def build_leaderboard(results: Dict[str, Dict[str, Any]], problem_type: str) -> pd.DataFrame:
        """Build a ranked comparison table (leaderboard) across trained models."""
        rows = []
        for name, info in results.items():
            metrics = info.get("metrics", {})
            row = {"Algorithm": name, "Train_Time_s": round(info.get("train_time", 0.0), 4)}
            if problem_type == "regression":
                row.update({
                    "MAE": round(metrics.get("MAE", np.nan), 4),
                    "MSE": round(metrics.get("MSE", np.nan), 4),
                    "RMSE": round(metrics.get("RMSE", np.nan), 4),
                    "R2": round(metrics.get("R2", np.nan), 4),
                    "Adjusted_R2": round(metrics.get("Adjusted_R2", np.nan), 4),
                    "CV_Score": round(metrics.get("CV_Score", np.nan), 4),
                })
            else:
                roc = metrics.get("ROC_AUC")
                row.update({
                    "Accuracy": round(metrics.get("Accuracy", np.nan), 4),
                    "Precision": round(metrics.get("Precision", np.nan), 4),
                    "Recall": round(metrics.get("Recall", np.nan), 4),
                    "F1": round(metrics.get("F1", np.nan), 4),
                    "ROC_AUC": round(roc, 4) if roc is not None else None,
                    "CV_Score": round(metrics.get("CV_Score", np.nan), 4),
                })
            rows.append(row)

        board = pd.DataFrame(rows)
        if board.empty:
            return board

        sort_key = "R2" if problem_type == "regression" else "F1"
        board = board.sort_values(sort_key, ascending=False).reset_index(drop=True)
        board.insert(0, "Rank", range(1, len(board) + 1))
        return board
