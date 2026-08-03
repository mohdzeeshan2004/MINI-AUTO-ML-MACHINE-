"""
visualization.py
-----------------
Centralizes all Plotly chart construction so pages stay thin. Every method
returns a `plotly.graph_objects.Figure` ready to be passed to
`st.plotly_chart`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, precision_recall_curve

TEMPLATE = "plotly_white"


class Visualizer:
    """Stateless factory of Plotly figures used throughout the app."""

    # -- generic / EDA ----------------------------------------------------- #
    @staticmethod
    def missing_value_heatmap(df: pd.DataFrame) -> go.Figure:
        null_matrix = df.isnull().astype(int)
        fig = px.imshow(
            null_matrix.T, aspect="auto", color_continuous_scale="Reds",
            labels=dict(color="Missing"), template=TEMPLATE,
            title="Missing Value Heatmap",
        )
        return fig

    @staticmethod
    def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
        fig = px.imshow(
            corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, template=TEMPLATE, title="Correlation Matrix",
        )
        return fig

    @staticmethod
    def histogram(df: pd.DataFrame, column: str) -> go.Figure:
        fig = px.histogram(df, x=column, marginal="box", template=TEMPLATE,
                            title=f"Distribution of {column}", color_discrete_sequence=["#2563eb"])
        return fig

    @staticmethod
    def scatter_matrix(df: pd.DataFrame, columns: Sequence[str], color: Optional[str] = None) -> go.Figure:
        fig = px.scatter_matrix(df, dimensions=list(columns), color=color, template=TEMPLATE,
                                 title="Scatter Matrix")
        fig.update_traces(diagonal_visible=False, showupperhalf=False)
        return fig

    # -- regression ---------------------------------------------------------- #
    @staticmethod
    def residual_plot(y_true: Sequence[float], y_pred: Sequence[float]) -> go.Figure:
        residuals = np.array(y_true) - np.array(y_pred)
        fig = px.scatter(x=y_pred, y=residuals, template=TEMPLATE,
                          labels={"x": "Predicted", "y": "Residual"}, title="Residual Plot")
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        return fig

    @staticmethod
    def prediction_plot(y_true: Sequence[float], y_pred: Sequence[float]) -> go.Figure:
        fig = px.scatter(x=y_true, y=y_pred, template=TEMPLATE,
                          labels={"x": "Actual", "y": "Predicted"}, title="Actual vs Predicted")
        min_v, max_v = min(y_true), max(y_true)
        fig.add_shape(type="line", x0=min_v, y0=min_v, x1=max_v, y1=max_v,
                      line=dict(color="red", dash="dash"))
        return fig

    @staticmethod
    def feature_importance_bar(names: Sequence[str], values: Sequence[float], title: str = "Feature Importance") -> go.Figure:
        order = np.argsort(np.abs(values))[::-1]
        names_sorted = [names[i] for i in order]
        values_sorted = [values[i] for i in order]
        fig = px.bar(x=values_sorted, y=names_sorted, orientation="h", template=TEMPLATE,
                     title=title, labels={"x": "Importance / Coefficient", "y": "Feature"},
                     color=values_sorted, color_continuous_scale="Blues")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        return fig

    # -- classification -------------------------------------------------------- #
    @staticmethod
    def confusion_matrix_plot(cm: np.ndarray, labels: Optional[Sequence[str]] = None) -> go.Figure:
        labels = labels if labels is not None else [str(i) for i in range(cm.shape[0])]
        fig = ff.create_annotated_heatmap(
            z=cm, x=list(labels), y=list(labels), colorscale="Blues", showscale=True,
        )
        fig.update_layout(title="Confusion Matrix", template=TEMPLATE,
                           xaxis_title="Predicted", yaxis_title="Actual")
        return fig

    @staticmethod
    def roc_curve_plot(y_true, y_proba, title: str = "ROC Curve") -> go.Figure:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC curve", line=dict(color="#2563eb")))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="grey")))
        fig.update_layout(title=title, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                           template=TEMPLATE)
        return fig

    @staticmethod
    def precision_recall_plot(y_true, y_proba) -> go.Figure:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", line=dict(color="#16a34a")))
        fig.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision",
                           template=TEMPLATE)
        return fig

    @staticmethod
    def learning_curve_plot(train_sizes, train_scores, test_scores) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=train_sizes, y=np.mean(train_scores, axis=1),
                                  mode="lines+markers", name="Training score"))
        fig.add_trace(go.Scatter(x=train_sizes, y=np.mean(test_scores, axis=1),
                                  mode="lines+markers", name="Validation score"))
        fig.update_layout(title="Learning Curve", xaxis_title="Training Set Size", yaxis_title="Score",
                           template=TEMPLATE)
        return fig

    # -- clustering ------------------------------------------------------------- #
    @staticmethod
    def elbow_plot(k_values: Sequence[int], inertias: Sequence[float]) -> go.Figure:
        fig = px.line(x=list(k_values), y=list(inertias), markers=True, template=TEMPLATE,
                      labels={"x": "Number of Clusters (K)", "y": "Inertia"}, title="Elbow Method")
        return fig

    @staticmethod
    def silhouette_plot(k_values: Sequence[int], scores: Sequence[float]) -> go.Figure:
        fig = px.line(x=list(k_values), y=list(scores), markers=True, template=TEMPLATE,
                      labels={"x": "Number of Clusters (K)", "y": "Silhouette Score"},
                      title="Silhouette Score by K")
        return fig

    @staticmethod
    def cluster_scatter_2d(X: pd.DataFrame, labels: Sequence[int], centroids: Optional[np.ndarray] = None) -> go.Figure:
        """2D visualization of clusters (via PCA if more than 2 dims)."""
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
            x_label, y_label = "PC1", "PC2"
        else:
            coords = X.values
            x_label, y_label = X.columns[0], X.columns[1]

        plot_df = pd.DataFrame(coords, columns=[x_label, y_label])
        plot_df["Cluster"] = [str(l) for l in labels]
        fig = px.scatter(plot_df, x=x_label, y=y_label, color="Cluster", template=TEMPLATE,
                         title="Cluster Visualization (PCA-projected)")
        return fig

    @staticmethod
    def cluster_scatter_3d(X: pd.DataFrame, labels: Sequence[int]) -> go.Figure:
        if X.shape[1] > 3:
            pca = PCA(n_components=3)
            coords = pca.fit_transform(X)
            cols = ["PC1", "PC2", "PC3"]
        elif X.shape[1] == 3:
            coords = X.values
            cols = list(X.columns)
        else:
            pca = PCA(n_components=min(3, X.shape[1]))
            coords = pca.fit_transform(X)
            cols = [f"PC{i+1}" for i in range(coords.shape[1])]

        plot_df = pd.DataFrame(coords, columns=cols)
        plot_df["Cluster"] = [str(l) for l in labels]
        fig = px.scatter_3d(plot_df, x=cols[0], y=cols[1], z=cols[-1], color="Cluster",
                            template=TEMPLATE, title="3D Cluster Visualization")
        return fig

    # -- association rules -------------------------------------------------------- #
    @staticmethod
    def rules_scatter(rules: pd.DataFrame) -> go.Figure:
        fig = px.scatter(
            rules, x="support", y="confidence", size="lift", color="lift",
            template=TEMPLATE, title="Association Rules: Support vs Confidence (size = Lift)",
            color_continuous_scale="Viridis",
        )
        return fig

    @staticmethod
    def rules_network(rules: pd.DataFrame, top_n: int = 15) -> go.Figure:
        """A lightweight 'network-style' visualization built with Plotly (no networkx dependency)."""
        top_rules = rules.head(top_n)
        antecedents = top_rules["antecedents"].apply(lambda s: ", ".join(list(s)))
        consequents = top_rules["consequents"].apply(lambda s: ", ".join(list(s)))
        labels = list(pd.unique(pd.concat([antecedents, consequents])))
        idx = {label: i for i, label in enumerate(labels)}

        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
        node_x = np.cos(angles)
        node_y = np.sin(angles)

        edge_x, edge_y = [], []
        for a, c in zip(antecedents, consequents):
            x0, y0 = node_x[idx[a]], node_y[idx[a]]
            x1, y1 = node_x[idx[c]], node_y[idx[c]]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="lightgrey"), hoverinfo="none"))
        fig.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text", text=labels, textposition="top center",
                                 marker=dict(size=14, color="#2563eb")))
        fig.update_layout(title="Association Rules Network", showlegend=False, template=TEMPLATE,
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig

    # -- general dashboard helpers ------------------------------------------------- #
    @staticmethod
    def leaderboard_bar(board: pd.DataFrame, metric: str) -> go.Figure:
        fig = px.bar(board, x="Algorithm", y=metric, color=metric, template=TEMPLATE,
                    color_continuous_scale="Blues", title=f"Model Comparison — {metric}")
        return fig
