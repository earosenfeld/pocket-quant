"""
Model explainability via SHAP (SHapley Additive exPlanations).

Computes feature importance rankings and generates summary plots,
waterfall plots, and dependence plots for tree-based models.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    logger.info("SHAP not installed — run: pip install shap")


@dataclass
class ShapResult:
    """Container for SHAP analysis results."""

    shap_values: np.ndarray
    expected_value: float
    feature_names: list[str]
    feature_importance: pd.Series  # Mean absolute SHAP values
    X_sample: np.ndarray


def compute_shap_values(
    model,
    X: np.ndarray,
    feature_names: list[str],
    model_type: str = "tree",
    max_samples: int = 500,
) -> Optional[ShapResult]:
    """Compute SHAP values for model explanations.

    Args:
        model: Trained model (sklearn tree-based or Keras).
        X: Feature matrix (scaled).
        feature_names: List of feature names.
        model_type: 'tree' for tree-based models, 'kernel' for others.
        max_samples: Max samples to use for SHAP computation.

    Returns:
        ShapResult or None if SHAP is not available.
    """
    if not HAS_SHAP:
        logger.warning("SHAP not installed")
        return None

    # Subsample for speed
    n = min(len(X), max_samples)
    idx = np.random.choice(len(X), n, replace=False)
    X_sample = X[idx]

    try:
        if model_type == "tree":
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_sample)
            # For binary classification, TreeExplainer may return a list
            if isinstance(sv, list):
                sv = sv[1]  # Positive class
            expected = explainer.expected_value
            if isinstance(expected, (list, np.ndarray)):
                expected = expected[1] if len(expected) > 1 else expected[0]
        else:
            # Kernel SHAP for non-tree models
            background = shap.sample(X_sample, min(100, n))
            if hasattr(model, "predict_proba"):
                predict_fn = model.predict_proba
            elif hasattr(model, "predict"):
                predict_fn = model.predict
            else:
                logger.warning("Model has no predict method")
                return None
            explainer = shap.KernelExplainer(predict_fn, background)
            sv = explainer.shap_values(X_sample[:min(100, n)], nsamples=100)
            if isinstance(sv, list):
                sv = sv[1]
            expected = explainer.expected_value
            if isinstance(expected, (list, np.ndarray)):
                expected = expected[1] if len(expected) > 1 else expected[0]
            X_sample = X_sample[:min(100, n)]

    except Exception as e:
        logger.warning("SHAP computation failed: %s", e)
        return None

    # Compute mean absolute SHAP values for ranking
    mean_abs_shap = np.abs(sv).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)

    return ShapResult(
        shap_values=sv,
        expected_value=float(expected),
        feature_names=feature_names,
        feature_importance=importance,
        X_sample=X_sample,
    )


def get_top_features(shap_result: ShapResult, n: int = 15) -> pd.DataFrame:
    """Get top N most important features by mean |SHAP|.

    Args:
        shap_result: ShapResult from compute_shap_values.
        n: Number of top features.

    Returns:
        DataFrame with feature name, importance, and rank.
    """
    top = shap_result.feature_importance.head(n)
    return pd.DataFrame({
        "Feature": top.index,
        "Mean |SHAP|": top.values,
        "Rank": range(1, len(top) + 1),
    })


def plot_shap_summary(
    shap_result: ShapResult,
    max_features: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Generate SHAP summary (beeswarm) plot.

    Args:
        shap_result: ShapResult from compute_shap_values.
        max_features: Max features to show.
        save_path: Save path for the figure.
    """
    if not HAS_SHAP:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_result.shap_values,
        shap_result.X_sample,
        feature_names=shap_result.feature_names,
        max_display=max_features,
        show=False,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_shap_bar(
    shap_result: ShapResult,
    max_features: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Generate SHAP bar chart of feature importance.

    Args:
        shap_result: ShapResult from compute_shap_values.
        max_features: Max features to show.
        save_path: Save path for the figure.
    """
    if not HAS_SHAP:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_result.shap_values,
        shap_result.X_sample,
        feature_names=shap_result.feature_names,
        max_display=max_features,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def print_shap_summary(shap_result: ShapResult, n: int = 15) -> None:
    """Print SHAP feature importance summary."""
    print("\n" + "=" * 70)
    print("SHAP FEATURE IMPORTANCE")
    print("=" * 70)
    top = get_top_features(shap_result, n)
    for _, row in top.iterrows():
        bar = "█" * int(row["Mean |SHAP|"] / shap_result.feature_importance.max() * 30)
        print(f"  {row['Rank']:2d}. {row['Feature']:25s} {row['Mean |SHAP|']:.4f}  {bar}")
    print("=" * 70)
