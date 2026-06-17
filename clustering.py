"""
Unsupervised market regime discovery via K-Means clustering.

Clusters normalized technical indicator features into distinct market regimes,
then visualizes cluster assignments in PCA-reduced 2D space.

Also provides rule-based SPY regime classification with human-readable labels
(BULL_CALM, BULL_VOLATILE, BEAR_GRINDING, BEAR_CRISIS, NEUTRAL) and
Markov-style transition probabilities.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data_pipeline import get_feature_columns

logger = logging.getLogger(__name__)

REGIME_LABELS = {
    0: "High-Momentum Uptrend",
    1: "Volatile Consolidation",
    2: "Oversold Reversal",
    3: "Low-Volatility Drift",
    4: "Distribution/Breakdown",
}


@dataclass
class ClusterResult:
    """Container for clustering outputs."""

    labels: np.ndarray
    centers: np.ndarray
    scaler: StandardScaler
    pca: PCA
    pca_coords: np.ndarray
    inertia: float
    regime_map: dict[int, str]


def fit_regime_clusters(
    df: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> ClusterResult:
    """Fit K-Means clustering on the normalized feature matrix.

    Features are standardized before clustering. PCA is applied for
    visualization (2 components).

    Args:
        df: Feature DataFrame from data_pipeline.
        n_clusters: Number of regime clusters.
        random_state: Random seed for reproducibility.

    Returns:
        ClusterResult with labels, centers, scaler, PCA coords, and metadata.
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values.astype(np.float64)

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(X_scaled)

    # PCA for visualization
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)

    # Sort clusters by mean return so labels are semantically ordered
    regime_map = _assign_regime_labels(df, labels, n_clusters)

    logger.info(
        "Clustering complete: %d clusters, inertia=%.2f, PCA variance explained=%.1f%%",
        n_clusters,
        kmeans.inertia_,
        100.0 * pca.explained_variance_ratio_.sum(),
    )

    return ClusterResult(
        labels=labels,
        centers=kmeans.cluster_centers_,
        scaler=scaler,
        pca=pca,
        pca_coords=pca_coords,
        inertia=kmeans.inertia_,
        regime_map=regime_map,
    )


def _assign_regime_labels(
    df: pd.DataFrame,
    labels: np.ndarray,
    n_clusters: int,
) -> dict[int, str]:
    """Map cluster IDs to descriptive regime names based on feature statistics."""
    regime_map = {}
    for i in range(n_clusters):
        mask = labels == i
        if mask.sum() == 0:
            regime_map[i] = f"Regime {i}"
            continue

        cluster_data = df.iloc[mask]
        mean_return = cluster_data["Return"].mean()
        mean_rsi = cluster_data["RSI_14"].mean() if "RSI_14" in cluster_data.columns else 50.0
        mean_bb_width = cluster_data["BB_Width"].mean() if "BB_Width" in cluster_data.columns else 0.0

        # Heuristic labeling based on indicator profiles
        if mean_return > 0.001 and mean_rsi > 55:
            regime_map[i] = "High-Momentum Uptrend"
        elif mean_bb_width > 0.08 and abs(mean_return) < 0.0005:
            regime_map[i] = "Volatile Consolidation"
        elif mean_rsi < 40 and mean_return > 0:
            regime_map[i] = "Oversold Reversal"
        elif mean_bb_width < 0.04:
            regime_map[i] = "Low-Volatility Drift"
        else:
            regime_map[i] = "Distribution/Breakdown"

    return regime_map


def append_cluster_features(df: pd.DataFrame, result: ClusterResult) -> pd.DataFrame:
    """Append cluster assignment as a categorical feature column.

    Args:
        df: Original feature DataFrame.
        result: ClusterResult from fit_regime_clusters.

    Returns:
        DataFrame with 'Cluster' and 'Regime' columns added.
    """
    out = df.copy()
    out["Cluster"] = result.labels
    out["Regime"] = [result.regime_map.get(c, f"Regime {c}") for c in result.labels]
    return out


def plot_clusters(
    result: ClusterResult,
    title: str = "Market Regime Clusters (PCA)",
    save_path: Optional[str] = None,
) -> None:
    """Visualize cluster assignments in PCA-reduced 2D space.

    Args:
        result: ClusterResult from fit_regime_clusters.
        title: Plot title.
        save_path: If provided, save figure to this path instead of showing.
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    unique_labels = np.unique(result.labels)
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        mask = result.labels == label
        regime_name = result.regime_map.get(label, f"Cluster {label}")
        ax.scatter(
            result.pca_coords[mask, 0],
            result.pca_coords[mask, 1],
            c=[color],
            label=f"{label}: {regime_name}",
            alpha=0.6,
            s=20,
            edgecolors="none",
        )

    # Plot cluster centers projected to PCA space
    centers_pca = result.pca.transform(result.centers)
    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="black",
        marker="X",
        s=150,
        linewidths=1.5,
        edgecolors="white",
        label="Centroids",
        zorder=5,
    )

    explained = result.pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Cluster plot saved to %s", save_path)
        plt.close(fig)
    else:
        plt.show()


def print_regime_summary(df: pd.DataFrame, result: ClusterResult) -> None:
    """Print summary statistics for each identified regime."""
    print("\n" + "=" * 70)
    print("MARKET REGIME SUMMARY")
    print("=" * 70)

    for cluster_id in sorted(result.regime_map.keys()):
        mask = result.labels == cluster_id
        cluster_data = df.iloc[mask]
        regime_name = result.regime_map[cluster_id]

        print(f"\n--- Cluster {cluster_id}: {regime_name} ({mask.sum()} days) ---")
        print(f"  Avg Return:    {cluster_data['Return'].mean():.4%}")
        print(f"  Avg RSI:       {cluster_data['RSI_14'].mean():.1f}")
        print(f"  Avg BB Width:  {cluster_data['BB_Width'].mean():.4f}")
        print(f"  Avg ATR:       {cluster_data['ATR_14'].mean():.2f}")
        print(f"  Avg ADX:       {cluster_data['ADX_14'].mean():.1f}")

    print("=" * 70)


# ---------------------------------------------------------------------------
# Rule-based SPY regime classification with named regimes
# ---------------------------------------------------------------------------

ALL_REGIME_LABELS = ["BULL_CALM", "BULL_VOLATILE", "BEAR_GRINDING", "BEAR_CRISIS", "NEUTRAL"]


def _compute_max_drawdown(returns: pd.Series) -> float:
    """Max drawdown (negative fraction) over a returns series."""
    if len(returns) == 0:
        return 0.0
    cum = (1.0 + returns).cumprod()
    rolling_peak = cum.cummax()
    drawdown = (cum - rolling_peak) / rolling_peak
    return float(drawdown.min())


def classify_regime(
    spy_returns_history: pd.Series,
    vix_history: pd.Series,
    yield_curve_history: pd.Series,
    lookback_days: int = 63,
) -> str:
    """Classify the current SPY market regime using a 63-day lookback window.

    Args:
        spy_returns_history: Full daily return series for SPY (fraction, e.g. 0.01 = 1%).
        vix_history: Full daily VIX level series.
        yield_curve_history: Full daily T10Y3M spread series (percentage points).
        lookback_days: Window length for feature computation.

    Returns:
        One of: BULL_CALM, BULL_VOLATILE, BEAR_GRINDING, BEAR_CRISIS, NEUTRAL,
        INSUFFICIENT_DATA.
    """
    if len(spy_returns_history) < lookback_days:
        return "INSUFFICIENT_DATA"

    window = spy_returns_history.iloc[-lookback_days:]
    avg_return = float(window.mean())
    daily_vol = float(window.std())
    max_dd = _compute_max_drawdown(window)

    # Vol percentile thresholds derived from full history rolling windows.
    # Requires at least 2x the lookback to have meaningful percentile data.
    if len(spy_returns_history) >= lookback_days * 2:
        vol_series = spy_returns_history.rolling(lookback_days).std().dropna()
        p40 = float(vol_series.quantile(0.40))
        p60 = float(vol_series.quantile(0.60))
        p80 = float(vol_series.quantile(0.80))
    else:
        # Absolute SPY benchmarks: annualized vol of ~12-20% → daily ~0.75-1.25%
        p40 = 0.0065
        p60 = 0.0085
        p80 = 0.0120

    if max_dd < -0.10 and daily_vol > p80:
        return "BEAR_CRISIS"
    if avg_return < -0.0005 and p40 <= daily_vol <= p80:
        return "BEAR_GRINDING"
    if avg_return > 0.0005 and daily_vol > p60:
        return "BULL_VOLATILE"
    if avg_return > 0.0005 and daily_vol <= p60:
        return "BULL_CALM"
    return "NEUTRAL"


def regime_transition_probabilities(
    history_of_regimes: list,
    current_regime: str,
) -> dict:
    """Compute Markov-style transition probabilities from current_regime.

    Args:
        history_of_regimes: Chronological list of (date_str, regime_str) tuples.
        current_regime: The regime to compute outgoing transitions from.

    Returns:
        Dict mapping each regime label to its transition probability (sums to 1.0).
        Falls back to uniform distribution if no transitions found.
    """
    transitions = {r: 0 for r in ALL_REGIME_LABELS}
    regimes = [r for _, r in history_of_regimes if r in ALL_REGIME_LABELS]

    for i in range(len(regimes) - 1):
        if regimes[i] == current_regime and regimes[i + 1] in transitions:
            transitions[regimes[i + 1]] += 1

    total = sum(transitions.values())
    if total == 0:
        uniform = 1.0 / len(ALL_REGIME_LABELS)
        return {r: uniform for r in ALL_REGIME_LABELS}

    return {r: transitions[r] / total for r in ALL_REGIME_LABELS}


def _build_regime_history(
    spy_returns: pd.Series,
    vix_history: pd.Series,
    yield_curve_history: pd.Series,
    lookback_days: int = 63,
    years: int = 5,
) -> list:
    """Build a weekly regime sequence over the last N years.

    Samples every 5 trading days to produce a historical sequence of
    (date_str, regime) tuples for transition probability estimation.
    """
    total_trading_days = years * 252
    n = len(spy_returns)
    start_idx = max(lookback_days, n - total_trading_days)

    history = []
    idx = spy_returns.index

    for i in range(start_idx, n, 5):
        sub_returns = spy_returns.iloc[: i + 1]

        # Align ancillary series positionally
        vix_end = min(i + 1, len(vix_history))
        yc_end = min(i + 1, len(yield_curve_history))
        sub_vix = vix_history.iloc[:vix_end]
        sub_yc = yield_curve_history.iloc[:yc_end]

        regime = classify_regime(sub_returns, sub_vix, sub_yc, lookback_days)
        date_str = str(idx[i])[:10] if hasattr(idx[i], "__str__") else str(i)
        history.append((date_str, regime))

    return history


def compute_regime_classification(
    output_path: str = "output/regime_classification.json",
) -> dict:
    """Fetch market data, classify current regime, compute transition probs, write cache.

    Fetches SPY daily returns (5yr), VIX levels, and T10Y3M yield curve from
    yfinance and FRED parquet cache. Writes output/regime_classification.json.

    Returns:
        Dict with current_regime, regime_features, transition_probs,
        last_5_regime_history, classified_at.
    """
    import yfinance as yf

    logger.info("Computing regime classification…")

    # --- Fetch SPY returns (5yr + buffer for lookback) ---
    spy_raw = yf.download("SPY", period="6y", progress=False, auto_adjust=True)
    if spy_raw.empty:
        logger.warning("SPY download failed — cannot classify regime")
        return {}
    spy_close = spy_raw["Close"].squeeze().dropna()
    spy_returns = spy_close.pct_change().dropna()

    # --- Fetch VIX ---
    vix_raw = yf.download("^VIX", period="6y", progress=False, auto_adjust=True)
    vix_series = vix_raw["Close"].squeeze().dropna() if not vix_raw.empty else pd.Series(dtype=float)

    # --- Fetch T10Y3M yield curve from FRED parquet cache if available ---
    yield_series = _load_yield_curve_series()

    # Reindex ancillary series to match SPY dates (forward-fill gaps)
    if not vix_series.empty and hasattr(spy_returns.index, "normalize"):
        vix_aligned = vix_series.reindex(spy_returns.index).ffill().bfill()
    else:
        vix_aligned = vix_series

    if not yield_series.empty and hasattr(spy_returns.index, "normalize"):
        yc_aligned = yield_series.reindex(spy_returns.index).ffill().bfill()
    else:
        yc_aligned = yield_series

    current_regime = classify_regime(spy_returns, vix_aligned, yc_aligned)

    # --- Regime features for display ---
    window = spy_returns.iloc[-63:]
    regime_features = {
        "avg_daily_return_pct": round(float(window.mean()) * 100, 4),
        "daily_vol_pct": round(float(window.std()) * 100, 4),
        "max_drawdown_pct": round(_compute_max_drawdown(window) * 100, 2),
        "vix_current": round(float(vix_aligned.iloc[-1]), 2) if len(vix_aligned) > 0 else None,
        "yield_curve_current": round(float(yc_aligned.iloc[-1]), 4) if len(yc_aligned) > 0 else None,
    }

    # --- Build 5-year history (weekly samples) ---
    history = _build_regime_history(spy_returns, vix_aligned, yc_aligned)

    transition_probs = regime_transition_probabilities(history, current_regime)

    result = {
        "current_regime": current_regime,
        "regime_features": regime_features,
        "transition_probs": transition_probs,
        "last_5_regime_history": history,
        "classified_at": datetime.now(timezone.utc).isoformat(),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    logger.info("Regime classification written to %s: %s", output_path, current_regime)
    return result


def _load_yield_curve_series() -> pd.Series:
    """Load T10Y3M from FRED parquet cache if available, else return empty series."""
    cache_path = Path("output/fred_cache_T10Y3M.parquet")
    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            col = "T10Y3M" if "T10Y3M" in df.columns else df.columns[0]
            s = df[col].dropna()
            s.index = pd.to_datetime(s.index)
            return s
        except Exception:
            pass
    return pd.Series(dtype=float)
