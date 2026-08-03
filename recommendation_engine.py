"""
recommendation_engine.py
-------------------------
The core "intelligence" of the application. Given a leaderboard of trained
models (or clustering / association metrics), this module selects the best
algorithm and generates a rich, human-readable justification report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.helpers import get_logger

logger = get_logger(__name__)


ALGORITHM_KNOWLEDGE: Dict[str, Dict[str, Any]] = {
    "Linear Regression": {
        "strengths": ["Simple and highly interpretable", "Fast to train", "Works well with linear relationships"],
        "weaknesses": ["Assumes linearity", "Sensitive to outliers", "Struggles with complex, non-linear patterns"],
        "use_when": "The relationship between features and target is approximately linear and interpretability matters.",
        "avoid_when": "The underlying relationship is highly non-linear or interactions dominate.",
        "business_use_cases": ["Sales forecasting", "Price prediction", "Trend estimation"],
        "hyperparameters": {"fit_intercept": [True, False]},
    },
    "Multiple Linear Regression": {
        "strengths": ["Captures effects of several predictors simultaneously", "Interpretable coefficients", "Computationally cheap"],
        "weaknesses": ["Sensitive to multicollinearity", "Assumes linear, additive effects", "Sensitive to outliers"],
        "use_when": "Several numeric/encoded predictors jointly explain a continuous target.",
        "avoid_when": "Predictors are highly collinear or relationships are strongly non-linear.",
        "business_use_cases": ["Real-estate price modeling", "Revenue prediction from multiple KPIs", "Demand forecasting"],
        "hyperparameters": {"fit_intercept": [True, False]},
    },
    "Logistic Regression": {
        "strengths": ["Interpretable probabilities", "Fast, low variance", "Performs well on linearly separable classes"],
        "weaknesses": ["Struggles with non-linear boundaries", "Sensitive to outliers and multicollinearity"],
        "use_when": "Classes are roughly linearly separable and probability estimates / interpretability matter.",
        "avoid_when": "Decision boundary is highly non-linear.",
        "business_use_cases": ["Churn prediction", "Credit default scoring", "Marketing response prediction"],
        "hyperparameters": {"C": [0.01, 0.1, 1, 10, 100], "solver": ["lbfgs", "liblinear"]},
    },
    "Support Vector Machine": {
        "strengths": ["Effective in high-dimensional spaces", "Handles non-linear boundaries via kernels", "Robust to overfitting with proper regularization"],
        "weaknesses": ["Slower on large datasets", "Less interpretable", "Sensitive to feature scaling"],
        "use_when": "The dataset is moderate-sized and the decision boundary is complex/non-linear.",
        "avoid_when": "The dataset is very large or requires fast real-time inference.",
        "business_use_cases": ["Image/text classification", "Fraud detection", "Bioinformatics classification"],
        "hyperparameters": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
    },
    "K-Nearest Neighbors": {
        "strengths": ["Simple, no training phase", "Naturally handles multi-class problems", "Adapts to local structure"],
        "weaknesses": ["Slow prediction on large datasets", "Sensitive to irrelevant features and scaling", "Struggles in high dimensions"],
        "use_when": "The dataset is small-to-medium and decision boundaries are irregular/local.",
        "avoid_when": "The dataset is large or high-dimensional (curse of dimensionality).",
        "business_use_cases": ["Recommendation systems", "Pattern recognition", "Anomaly detection"],
        "hyperparameters": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    },
    "Naive Bayes": {
        "strengths": ["Extremely fast to train", "Performs well with high-dimensional / text data", "Works well with limited data"],
        "weaknesses": ["Assumes feature independence", "Can be outperformed when features are correlated"],
        "use_when": "Features are roughly independent, or fast probabilistic baselines are needed.",
        "avoid_when": "Strong feature correlations exist and violate the independence assumption.",
        "business_use_cases": ["Spam filtering", "Sentiment analysis", "Document classification"],
        "hyperparameters": {"var_smoothing": [1e-9]},
    },
    "K-Means Clustering": {
        "strengths": ["Simple, fast, scales well", "Easy to interpret clusters", "Works well with spherical, well-separated clusters"],
        "weaknesses": ["Requires specifying K", "Sensitive to initialization and outliers", "Assumes roughly spherical clusters"],
        "use_when": "No labeled target exists and natural groupings are expected in continuous features.",
        "avoid_when": "Clusters are non-convex or vary widely in density.",
        "business_use_cases": ["Customer segmentation", "Market basket grouping", "Anomaly detection"],
        "hyperparameters": {"n_clusters": "auto-selected via elbow/silhouette"},
    },
    "Apriori Algorithm": {
        "strengths": ["Discovers interpretable if-then rules", "Well suited to transactional/basket data", "No target variable required"],
        "weaknesses": ["Computationally expensive on large item sets", "Can generate many redundant rules"],
        "use_when": "The dataset represents transactions/baskets of categorical items with co-occurrence patterns.",
        "avoid_when": "Data is purely numeric/continuous with no itemset structure.",
        "business_use_cases": ["Market basket analysis", "Cross-sell recommendations", "Website navigation pattern mining"],
        "hyperparameters": {"min_support": 0.05, "min_confidence": 0.3},
    },
}


@dataclass
class Recommendation:
    """Structured recommendation result rendered by the Recommendation page."""

    best_algorithm: str
    confidence_score: float
    reasons: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    use_when: str = ""
    avoid_when: str = ""
    business_use_cases: List[str] = field(default_factory=list)
    recommended_hyperparameters: Any = None
    leaderboard: Optional[pd.DataFrame] = None


class RecommendationEngine:
    """Selects the best algorithm and builds the justification report."""

    def recommend_supervised(self, leaderboard: pd.DataFrame, problem_type: str) -> Recommendation:
        if leaderboard is None or leaderboard.empty:
            raise ValueError("Leaderboard is empty; train models before requesting a recommendation.")

        best_row = leaderboard.iloc[0]
        best_algo = best_row["Algorithm"]
        knowledge = ALGORITHM_KNOWLEDGE.get(best_algo, {})

        reasons: List[str] = []
        if problem_type == "regression":
            reasons.append(f"Highest R² score among all trained models ({best_row.get('R2')}).")
            reasons.append(f"Lowest / competitive RMSE ({best_row.get('RMSE')}).")
            reasons.append(f"Strong cross-validation performance ({best_row.get('CV_Score')}).")
            top_score = best_row.get("R2", 0) or 0
        else:
            reasons.append(f"Highest F1 score among all trained models ({best_row.get('F1')}).")
            reasons.append(f"Best accuracy achieved ({best_row.get('Accuracy')}).")
            roc = best_row.get("ROC_AUC")
            if roc is not None:
                reasons.append(f"Strong discriminative ability (ROC-AUC = {roc}).")
            reasons.append(f"Robust cross-validation score ({best_row.get('CV_Score')}).")
            top_score = best_row.get("F1", 0) or 0

        # Confidence: gap between #1 and #2 model, scaled into a 0-100% range.
        if len(leaderboard) > 1:
            second_score = leaderboard.iloc[1].get("R2" if problem_type == "regression" else "F1", 0) or 0
            gap = max(top_score - second_score, 0)
            confidence = min(70 + gap * 100 + top_score * 20, 99)
        else:
            confidence = min(70 + top_score * 25, 99)
        confidence = max(confidence, 50)

        return Recommendation(
            best_algorithm=best_algo,
            confidence_score=round(float(confidence), 1),
            reasons=reasons,
            strengths=knowledge.get("strengths", []),
            weaknesses=knowledge.get("weaknesses", []),
            use_when=knowledge.get("use_when", ""),
            avoid_when=knowledge.get("avoid_when", ""),
            business_use_cases=knowledge.get("business_use_cases", []),
            recommended_hyperparameters=knowledge.get("hyperparameters"),
            leaderboard=leaderboard,
        )

    def recommend_unsupervised(
        self, dataset_characteristics: Dict[str, Any]
    ) -> Recommendation:
        """
        Decide between K-Means and Apriori when no target column exists.

        Heuristic:
          - Mostly numeric continuous columns -> K-Means
          - Mostly categorical / transactional columns -> Apriori
        """
        numeric_ratio = dataset_characteristics.get("numeric_ratio", 0.5)
        n_categorical = dataset_characteristics.get("n_categorical", 0)

        if numeric_ratio >= 0.5:
            algo = "K-Means Clustering"
            reasons = [
                f"Dataset is predominantly numeric ({numeric_ratio * 100:.0f}% numeric columns), "
                "which suits distance-based clustering.",
                "No target column present, indicating an unsupervised grouping task.",
            ]
            confidence = 60 + numeric_ratio * 30
        else:
            algo = "Apriori Algorithm"
            reasons = [
                f"Dataset is predominantly categorical ({n_categorical} categorical columns), "
                "suggesting transactional/basket-style structure.",
                "No target column present; itemset/association mining is appropriate.",
            ]
            confidence = 60 + (1 - numeric_ratio) * 30

        knowledge = ALGORITHM_KNOWLEDGE.get(algo, {})
        return Recommendation(
            best_algorithm=algo,
            confidence_score=round(min(confidence, 95), 1),
            reasons=reasons,
            strengths=knowledge.get("strengths", []),
            weaknesses=knowledge.get("weaknesses", []),
            use_when=knowledge.get("use_when", ""),
            avoid_when=knowledge.get("avoid_when", ""),
            business_use_cases=knowledge.get("business_use_cases", []),
            recommended_hyperparameters=knowledge.get("hyperparameters"),
        )
