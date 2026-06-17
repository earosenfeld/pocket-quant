"""
Exp39 — Pooled cross-sectional ML model with ticker embeddings.

The production ML system trains ONE model per ticker (~40 models, ~3000 rows
each). Daily directional BUY accuracy sits at ~47.7% (structural noise) and
per-ticker test AUC averages ~0.53 — barely above chance, starved of data.

This module trains a SINGLE pooled model across every watchlist ticker. By
pooling ~40 tickers × ~12yr of daily bars (~120k rows) the model sees ~30×
more training data and can learn cross-sectional patterns that a per-ticker
model with ~3k rows cannot.

Cross-sectional pitfall handled here: absolute price-level features (SMA_20,
EMA, OBV, VWAP, Bollinger bands, ATR, dollar volume, rolling highs/lows) are
NOT comparable across tickers — NVDA at $1000 and NIO at $4 would dominate the
splits on scale alone. We keep only SCALE-FREE features (oscillators, ratios,
percentage momentum/volatility, lagged returns, candlestick ratios) plus a
label-encoded `ticker_id` "embedding" so the tree model can still condition on
identity.

CLI:
    python pooled_model.py              # full run, writes output/exp39_findings.md
    python pooled_model.py --quick      # 8-ticker smoke run

Used as a research module — not wired into runner.py. See output/exp39_findings.md.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import build_feature_matrix, get_feature_columns
from feature_enrichment import SIGNAL_FEATURE_COLUMNS, enrich_features
from model import PurgedTimeSeriesSplit

logger = logging.getLogger(__name__)

# Held-out evaluation window — matches the W6 walk-forward window used across
# the exp* backtests (2022-04-01 → 2025-04-01).
W6_TEST_START = "2022-04-01"
W6_TEST_END = "2025-04-01"

TRAIN_LOOKBACK_YEARS = 12

# Scale-free feature allowlist. Every column here is a ratio, an oscillator,
# a percentage, or a normalized candlestick metric — i.e. comparable across
# tickers regardless of share price. Absolute-level columns from
# data_pipeline.compute_features (SMA_*, EMA_*, MACD*, BB_Upper/Lower, ATR_14,
# OBV, VWAP_20, Dollar_Volume*, Volume_SMA20, High_*/Low_*) are deliberately
# excluded — pooling them would let price scale leak in as signal.
SCALE_FREE_FEATURES = [
    "RSI_14",
    "Stoch_K",
    "Stoch_D",
    "Williams_R",
    "CCI_20",
    "ROC_10",
    "BB_Width",
    "BB_Pct",
    "ADX_14",
    "Close_to_SMA20",
    "Close_to_SMA50",
    "Close_to_SMA200",
    "Volume_Ratio",
    "Momentum_5d",
    "Momentum_10d",
    "Momentum_20d",
    "Volatility_5d",
    "Volatility_10d",
    "Volatility_20d",
    "Range_5d",
    "Range_10d",
    "Range_20d",
    "Return_Lag1",
    "Return_Lag2",
    "Return_Lag3",
    "Return_Lag5",
    "Body_Size",
    "Upper_Shadow",
    "Lower_Shadow",
]

# Column added by add_ticker_embedding — a label-encoded ticker identity.
TICKER_ID_COL = "ticker_id"


def scale_free_columns(df: pd.DataFrame) -> list[str]:
    """Return the SCALE_FREE_FEATURES actually present in `df`.

    Robust to data_pipeline adding/renaming features — only the intersection
    of the allowlist and the frame's columns is used.
    """
    present = set(df.columns)
    return [c for c in SCALE_FREE_FEATURES if c in present]


def load_watchlist_tickers(universe_path: str = "universe.yaml") -> list[str]:
    """Collect the unique ticker universe from universe.yaml accounts + top-level watchlist.

    Reads from both account `tickers` lists and the top-level `watchlist` key
    (added in exp61 for ML universe expansion). Returns a sorted list for
    deterministic pooling order.
    """
    import yaml

    with open(universe_path) as fh:
        cfg = yaml.safe_load(fh)
    tickers: set[str] = set()
    for account in cfg.get("accounts", {}).values():
        for ticker in account.get("tickers", []):
            tickers.add(ticker)
    for ticker in cfg.get("watchlist", []):
        tickers.add(ticker)
    return sorted(tickers)


def build_ticker_frame(
    ticker: str,
    start: str,
    end: str,
    feature_fn: Callable[..., pd.DataFrame] = build_feature_matrix,
    enrich_kwargs: Optional[dict] = None,
) -> pd.DataFrame:
    """Build one ticker's pooled-ready frame: Date, Ticker, scale-free features, Target.

    `feature_fn` is injectable so tests can supply synthetic data instead of
    hitting yfinance. It must return a DataFrame shaped like
    data_pipeline.compute_features output (DatetimeIndex, feature columns,
    a `Target` column).

    `enrich_kwargs` is forwarded to `feature_enrichment.enrich_features()`. Pass
    ``{"enable_signal_features": True, "inst_lookup": {...}}`` to add cross-
    sectional signal features (sig_inst_score etc.) to each ticker's frame.
    """
    feat = feature_fn(ticker, start, end)
    if enrich_kwargs:
        feat = enrich_features(feat, ticker, **enrich_kwargs)
    cols = scale_free_columns(feat)
    if not cols:
        raise ValueError(f"{ticker}: no scale-free features present")
    sig_cols = [c for c in SIGNAL_FEATURE_COLUMNS if c in feat.columns]
    out = feat[cols + sig_cols].copy()
    out["Target"] = feat["Target"].astype(int).values
    out.insert(0, "Ticker", ticker)
    out.insert(0, "Date", pd.to_datetime(feat.index))
    out.reset_index(drop=True, inplace=True)
    return out


def pool_tickers(
    tickers: list[str],
    start: str,
    end: str,
    feature_fn: Callable[..., pd.DataFrame] = build_feature_matrix,
    enrich_kwargs: Optional[dict] = None,
) -> pd.DataFrame:
    """Pool every ticker's frame into one cross-sectional DataFrame.

    Rows are sorted by (Date, Ticker) so that any positional time-series split
    sees chronological order. Tickers that fail to fetch/compute are skipped
    with a warning rather than aborting the whole pool.

    `enrich_kwargs` is forwarded to `build_ticker_frame` for each ticker.
    """
    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        try:
            frames.append(build_ticker_frame(ticker, start, end, feature_fn, enrich_kwargs))
        except Exception as exc:  # noqa: BLE001 — one bad ticker shouldn't kill the pool
            logger.warning("pool_tickers: skipping %s — %s", ticker, exc)
    if not frames:
        raise ValueError("pool_tickers: no ticker frames built")
    pooled = pd.concat(frames, ignore_index=True)
    pooled.sort_values(["Date", "Ticker"], inplace=True, kind="stable")
    pooled.reset_index(drop=True, inplace=True)
    return pooled


def add_target_encoding(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    smooth_weight: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add smoothed target encoding as ticker identity feature.

    Computes the mean Target rate per ticker from training data, smoothed
    toward the global mean (prevents overfitting on tickers with few rows).
    The mapping is applied to both train and test; unseen test tickers fall
    back to the global mean. No leakage — computed only from train labels.

    Better than label encoding because it encodes each ticker's structural
    forward-Sharpe base rate rather than an arbitrary integer.
    """
    global_rate = float(train_df["Target"].mean())
    stats = (
        train_df.groupby("Ticker")["Target"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "tk_mean", "count": "tk_n"})
    )
    stats["ticker_target_enc"] = (
        (stats["tk_n"] * stats["tk_mean"] + smooth_weight * global_rate)
        / (stats["tk_n"] + smooth_weight)
    )
    enc_map = dict(zip(stats["Ticker"], stats["ticker_target_enc"]))

    train_out = train_df.copy()
    test_out = test_df.copy()
    train_out["ticker_target_enc"] = train_out["Ticker"].map(enc_map).fillna(global_rate)
    test_out["ticker_target_enc"] = test_out["Ticker"].map(enc_map).fillna(global_rate)
    return train_out, test_out


def add_ticker_embedding(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add a label-encoded `ticker_id` column — the ticker "embedding".

    Tree models (HistGradientBoostingClassifier) treat the integer id as an
    ordinal feature they can split on, giving the pooled model a cheap way to
    condition on ticker identity without one-hot blowing up dimensionality.
    Returns the augmented frame and the {ticker: id} mapping.
    """
    out = df.copy()
    uniques = sorted(out["Ticker"].unique())
    mapping = {tk: i for i, tk in enumerate(uniques)}
    out[TICKER_ID_COL] = out["Ticker"].map(mapping).astype(int)
    return out, mapping


def _feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Extract the model feature matrix.

    Includes: scale-free technicals + ticker identity + signal features.
    Ticker identity: ticker_target_enc (target encoding) if present, else
    ticker_id (label encoding). Signal features: any SIGNAL_FEATURE_COLUMNS
    present in the frame (added by build_ticker_frame when enrich_kwargs set).
    """
    cols = scale_free_columns(df)
    # Prefer target encoding over label encoding when both exist.
    if "ticker_target_enc" in df.columns:
        cols = cols + ["ticker_target_enc"]
    elif TICKER_ID_COL in df.columns:
        cols = cols + [TICKER_ID_COL]
    # Signal features from feature_enrichment.py.
    sig_cols = [c for c in SIGNAL_FEATURE_COLUMNS if c in df.columns]
    cols = cols + sig_cols
    return df[cols].values.astype(np.float64), cols


def buy_hit_rate(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> float:
    """BUY-signal hit rate = precision of positive predictions.

    A "BUY" fires when calibrated probability >= threshold. The hit rate is the
    fraction of those rows whose Target == 1 (top-half forward Sharpe). Returns
    NaN when no row clears the threshold.
    """
    fired = probs >= threshold
    if fired.sum() == 0:
        return float("nan")
    return float(y_true[fired].mean())


def train_pooled_model(
    pooled_df: pd.DataFrame,
    test_start: str = W6_TEST_START,
    test_end: str = W6_TEST_END,
    n_splits: int = 5,
    embargo: int = 20,
    random_state: int = 42,
    use_target_encoding: bool = False,
) -> dict:
    """Train one pooled HistGradientBoosting model and evaluate on the W6 window.

    Split is date-based (no leakage): train = rows before `test_start`,
    test = rows in [test_start, test_end). PurgedTimeSeriesSplit(n_splits,
    embargo) runs inside the chronologically-sorted training portion to
    produce a CV-AUC sanity figure.

    When `use_target_encoding=True`, ticker identity is encoded as the smoothed
    mean target rate per ticker (computed from training data only — no leakage),
    replacing the default label-encoded integer. Used for exp42.

    Returns a dict of metrics + the fitted model/scaler.
    """
    if use_target_encoding:
        # Split first so target encoding is computed only from train labels.
        df = pooled_df.sort_values(["Date", "Ticker"], kind="stable").reset_index(drop=True)
        ts = pd.to_datetime(df["Date"])
        train_df = df[ts < pd.Timestamp(test_start)].reset_index(drop=True)
        test_df = df[
            (ts >= pd.Timestamp(test_start)) & (ts < pd.Timestamp(test_end))
        ].reset_index(drop=True)
        if len(train_df) == 0 or len(test_df) == 0:
            raise ValueError(
                f"empty split — train={len(train_df)} test={len(test_df)} "
                f"(window {test_start}..{test_end})"
            )
        train_df, test_df = add_target_encoding(train_df, test_df)
        mapping: dict = {}
    else:
        # Original exp39 flow: label-encode across full pool, then split.
        df, mapping = add_ticker_embedding(pooled_df)
        df = df.sort_values(["Date", "Ticker"], kind="stable").reset_index(drop=True)
        ts = pd.to_datetime(df["Date"])
        train_df = df[ts < pd.Timestamp(test_start)].reset_index(drop=True)
        test_df = df[
            (ts >= pd.Timestamp(test_start)) & (ts < pd.Timestamp(test_end))
        ].reset_index(drop=True)
        if len(train_df) == 0 or len(test_df) == 0:
            raise ValueError(
                f"empty split — train={len(train_df)} test={len(test_df)} "
                f"(window {test_start}..{test_end})"
            )

    X_train, feat_cols = _feature_matrix(train_df)
    X_test, _ = _feature_matrix(test_df)
    y_train = train_df["Target"].values.astype(int)
    y_test = test_df["Target"].values.astype(int)

    # Winsorize + RobustScaler — same treatment as the per-ticker model.py path.
    winsor_lo = np.percentile(X_train, 1.0, axis=0)
    winsor_hi = np.percentile(X_train, 99.0, axis=0)
    X_train = np.clip(X_train, winsor_lo, winsor_hi)
    X_test = np.clip(X_test, winsor_lo, winsor_hi)
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # CV sanity on the (chronologically-sorted) training portion.
    cv_aucs: list[float] = []
    tscv = PurgedTimeSeriesSplit(n_splits=n_splits, embargo=embargo)
    for tr_idx, va_idx in tscv.split(X_train_s):
        if len(np.unique(y_train[tr_idx])) < 2 or len(np.unique(y_train[va_idx])) < 2:
            continue
        fold = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=4, random_state=random_state
        )
        fold.fit(X_train_s[tr_idx], y_train[tr_idx])
        p = fold.predict_proba(X_train_s[va_idx])[:, 1]
        cv_aucs.append(roc_auc_score(y_train[va_idx], p))

    # Final model — fit on the full pre-test training pool.
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=4, random_state=random_state
    )
    model.fit(X_train_s, y_train)
    test_probs = model.predict_proba(X_test_s)[:, 1]
    test_auc = roc_auc_score(y_test, test_probs)

    return {
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "n_tickers": int(pooled_df["Ticker"].nunique()),
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "cv_auc_mean": float(np.mean(cv_aucs)) if cv_aucs else float("nan"),
        "cv_auc_std": float(np.std(cv_aucs)) if cv_aucs else float("nan"),
        "w6_test_auc": float(test_auc),
        "buy_hit_rate_050": buy_hit_rate(y_test, test_probs, 0.50),
        "buy_hit_rate_055": buy_hit_rate(y_test, test_probs, 0.55),
        "test_base_rate": float(y_test.mean()),
        "ticker_mapping": mapping,
        "model": model,
        "scaler": scaler,
    }


def run_experiment(quick: bool = False) -> dict:
    """Full Exp39 run: pool tickers, train, write output/exp39_findings.md."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    if quick:
        tickers = tickers[:8]
    logger.info("Exp39: pooling %d tickers, %s → %s", len(tickers), start, end)

    pooled = pool_tickers(tickers, start, end)
    logger.info("Pooled frame: %d rows, %d tickers", len(pooled), pooled["Ticker"].nunique())

    res = train_pooled_model(pooled)
    _write_findings(res, quick=quick)
    logger.info(
        "Exp39 done — W6 AUC %.4f | BUY hit@0.50 %.4f | rows %d",
        res["w6_test_auc"], res["buy_hit_rate_050"], res["n_train_rows"],
    )
    return res


# Per-ticker baseline numbers, read from models/*/ensemble/metadata.json at the
# time of this experiment: 45 models, mean ensemble_accuracy 0.526, mean
# per-model CV AUC 0.536. Documented BUY hit rate 47.7% (signal_backtest.py).
BASELINE_PER_TICKER_AUC = 0.536
BASELINE_BUY_HIT_RATE = 0.477


def _verdict(res: dict) -> tuple[str, str]:
    """Decide SHIP / NO-SHIP / PARK from the W6 metrics."""
    auc = res["w6_test_auc"]
    hit = res["buy_hit_rate_050"]
    if auc >= 0.55 and (np.isnan(hit) or hit >= 0.52):
        return "SHIP", "W6 AUC >= 0.55 and BUY hit rate >= 52% — clears the exp39 bar."
    if auc >= 0.52 or (not np.isnan(hit) and hit >= 0.52):
        return "PARK", (
            "Pooled model edges past per-ticker baseline but misses the 0.55 "
            "AUC / 52% hit bar — keep the module for follow-up feature work."
        )
    return "NO-SHIP", "Pooled model fails to beat the per-ticker baseline meaningfully."


def _write_findings(res: dict, quick: bool = False) -> None:
    verdict, rationale = _verdict(res)
    hit50 = res["buy_hit_rate_050"]
    hit55 = res["buy_hit_rate_055"]
    lines = [
        "# Exp39 — Pooled Cross-Sectional ML Model with Ticker Embeddings",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}"
        + ("  (QUICK 8-ticker smoke run — not authoritative)" if quick else "")
        + "_",
        "",
        "## Setup",
        "",
        "- One pooled `HistGradientBoostingClassifier` across the full watchlist, "
        "vs. the production ~40 per-ticker ensembles.",
        f"- {res['n_features']} scale-free features (oscillators / ratios / pct "
        "momentum / lagged returns / candlestick ratios) + label-encoded "
        "`ticker_id` embedding.",
        "- Absolute price-level features (SMA/EMA/BB/ATR/OBV/VWAP/dollar-volume) "
        "dropped — not comparable cross-sectionally.",
        "- Target: data_pipeline forward-5d risk-adjusted Sharpe, top-half label.",
        f"- Train = all rows before {W6_TEST_START}; held-out test = W6 window "
        f"{W6_TEST_START} → {W6_TEST_END}.",
        "- CV: PurgedTimeSeriesSplit(n_splits=5, embargo=20) on the training pool.",
        "",
        "## Results",
        "",
        "| Metric | Pooled model | Per-ticker baseline |",
        "|---|---|---|",
        f"| Train rows | {res['n_train_rows']:,} | ~3,000 / ticker |",
        f"| Test rows (W6) | {res['n_test_rows']:,} | — |",
        f"| Tickers pooled | {res['n_tickers']} | {res['n_tickers']} separate models |",
        f"| CV AUC | {res['cv_auc_mean']:.4f} ± {res['cv_auc_std']:.4f} | ~0.536 |",
        f"| **W6 held-out AUC** | **{res['w6_test_auc']:.4f}** | ~{BASELINE_PER_TICKER_AUC:.3f} |",
        f"| W6 test base rate | {res['test_base_rate']:.4f} | ~0.50 |",
        f"| BUY hit rate @0.50 | {hit50:.4f} | {BASELINE_BUY_HIT_RATE:.3f} |",
        f"| BUY hit rate @0.55 | {hit55:.4f} | — |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- Pooling lifts training data ~30× (~3k → ~120k rows), the central "
        "motivation for the experiment.",
        "- `ticker_id` label encoding is a cheap embedding; a learned embedding "
        "(entity-embedding NN) or target-encoding is the obvious follow-up if "
        "the verdict is PARK.",
        "- BUY hit rate here is the precision of positive predictions on the "
        "forward-Sharpe target — directly comparable to the documented 47.7%.",
    ]
    out_path = "output/exp39_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def _verdict_42(res: dict) -> tuple[str, str]:
    """Exp42 verdict: SHIP if BUY hit rate @0.55 >= 55%, PARK if @0.50 >= 52%."""
    hit55 = res["buy_hit_rate_055"]
    hit50 = res["buy_hit_rate_050"]
    if not np.isnan(hit55) and hit55 >= 0.55:
        return "SHIP", (
            f"BUY hit rate @0.55 threshold = {hit55:.3f} — meets the 55%+ target. "
            "Combined enrichment + target encoding delivers actionable lift."
        )
    if not np.isnan(hit50) and hit50 >= 0.52:
        return "PARK", (
            f"BUY hit rate @0.50 = {hit50:.3f} (≥52%) but @0.55 = {hit55:.3f} — "
            "beats per-ticker baseline but misses the 55% ship bar."
        )
    return "NO-SHIP", (
        f"BUY hit rate @0.50 = {hit50:.3f} — below 52% threshold. "
        "Combined enrichment + target encoding provides no material lift."
    )


def _write_findings_42(res: dict, quick: bool = False) -> None:
    """Write Exp42 results to output/exp42_findings.md."""
    verdict, rationale = _verdict_42(res)
    hit50 = res["buy_hit_rate_050"]
    hit55 = res["buy_hit_rate_055"]
    lines = [
        "# Exp42 — Pooled Model + Signal Feature Enrichment + Target Encoding",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}"
        + ("  (QUICK 8-ticker smoke run — not authoritative)" if quick else "")
        + "_",
        "",
        "## Setup",
        "",
        "- Combined exp39 (pooled cross-sectional model) + exp40 (signal feature enrichment).",
        "- Signal features vary ACROSS tickers on the same date — the cross-sectional signal.",
        "  Per-ticker models found no lift (exp40 NO-SHIP) because within one ticker the",
        "  features are near-constant. In a pooled model they vary cross-sectionally.",
        f"- {res['n_features']} features: scale-free technicals + sig_inst_score",
        "  + sig_form4_score + sig_earnings_dir + sig_sector_mom_rank + ticker_target_enc.",
        "- **ticker_id label encoding replaced by target encoding**: smoothed mean",
        "  forward-Sharpe rate per ticker, computed on training data only (no leakage).",
        "- sig_inst_score sourced from output/exp12_inst_score_lookup.json (18,490 entries,",
        "  2023-04 → 2025-04, PIT-safe as-of merge). Coverage ~2/3 of W6 test window.",
        "- Target: data_pipeline forward-5d risk-adjusted Sharpe, top-half label.",
        f"- Train = all rows before {W6_TEST_START}; held-out test = W6 window",
        f"  {W6_TEST_START} → {W6_TEST_END}.",
        "- CV: PurgedTimeSeriesSplit(n_splits=5, embargo=20) on the training pool.",
        "",
        "## Results",
        "",
        "| Metric | Exp42 (enriched) | Exp39 (baseline) | Per-ticker baseline |",
        "|---|---|---|---|",
        f"| Train rows | {res['n_train_rows']:,} | 61,646 | ~3,000 / ticker |",
        f"| Test rows (W6) | {res['n_test_rows']:,} | 30,040 | — |",
        f"| Tickers pooled | {res['n_tickers']} | 40 | 40 separate models |",
        f"| CV AUC | {res['cv_auc_mean']:.4f} ± {res['cv_auc_std']:.4f} | 0.5316 ± 0.0107 | ~0.536 |",
        f"| **W6 held-out AUC** | **{res['w6_test_auc']:.4f}** | **0.5220** | ~0.536 |",
        f"| W6 test base rate | {res['test_base_rate']:.4f} | 0.5034 | ~0.50 |",
        f"| BUY hit rate @0.50 | {hit50:.4f} | 0.5176 | 0.477 |",
        f"| BUY hit rate @0.55 | {hit55:.4f} | 0.5252 | — |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- sig_inst_score coverage starts 2023-04. Rows before that get neutral fill (0.0).",
        "  The cross-sectional variation (high vs low inst_score tickers on same date) is",
        "  the key signal — absent from per-ticker exp40 but present in the pooled frame.",
        "- sig_form4_score: 0 entries for W6 universe (consistent with exp40 finding).",
        "- sig_earnings_dir, sig_sector_mom_rank: neutral fill (no historical PIT data).",
        "- Target encoding captures each ticker's structural base rate. Tickers with",
        "  systematically higher forward-Sharpe rates get a higher embedding value,",
        "  letting the model condition on identity more informationally than a raw integer.",
        "- BUY hit rate = precision of positive predictions on the forward-Sharpe target,",
        "  directly comparable to the documented 47.7% per-ticker baseline.",
    ]
    out_path = "output/exp42_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def run_experiment_42(quick: bool = False) -> dict:
    """Exp42: Pooled model + signal feature enrichment + target encoding.

    Combines exp39 (pooled cross-sectional model) and exp40 (signal enrichment).
    The key insight: inst_score is near-constant within a single ticker's training
    window (exp40 NO-SHIP), but varies cross-sectionally across tickers on the same
    date. In the pooled model that cross-sectional variation is learnable signal.

    Also replaces label-encoded ticker_id with target encoding (mean forward-Sharpe
    rate per ticker from training data), a more informative ticker identity feature.
    """
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    lookup_path = "output/exp12_inst_score_lookup.json"
    try:
        with open(lookup_path) as fh:
            inst_lookup = json.load(fh)
        logger.info("Loaded inst_score lookup: %d entries from %s", len(inst_lookup), lookup_path)
    except FileNotFoundError:
        logger.warning("Inst score lookup not found at %s — sig_inst_score will be neutral", lookup_path)
        inst_lookup = {}

    enrich_kwargs: dict = {
        "enable_signal_features": True,
        "inst_lookup": inst_lookup,
    }

    tickers = load_watchlist_tickers()
    if quick:
        tickers = tickers[:8]
    logger.info("Exp42: pooling %d tickers with signal enrichment + target encoding", len(tickers))

    pooled = pool_tickers(tickers, start, end, enrich_kwargs=enrich_kwargs)
    logger.info("Pooled frame: %d rows, %d tickers", len(pooled), pooled["Ticker"].nunique())

    res = train_pooled_model(pooled, use_target_encoding=True)
    _write_findings_42(res, quick=quick)
    logger.info(
        "Exp42 done — W6 AUC %.4f | BUY hit@0.50 %.4f | BUY hit@0.55 %.4f",
        res["w6_test_auc"],
        res["buy_hit_rate_050"],
        res["buy_hit_rate_055"],
    )
    return res


# ---------------------------------------------------------------------------
# Exp44 — Stacked pooled model + 20d forward horizon
# ---------------------------------------------------------------------------

# Same 14-ticker subset as exp41 for a direct apples-to-apples comparison.
EXP44_TICKERS = sorted([
    "AAPL", "AMD", "AMZN", "DIS", "GOOGL", "INTC",
    "JNJ", "JPM", "KO", "META", "MSFT", "NVDA", "WMT", "XOM",
])

# W5 and W6 walk-forward windows (same boundaries as the exp* series).
EXP44_WINDOWS = [
    ("W5", "2020-04-01", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2022-04-01", "2025-04-01"),
]


def _verdict_44(w6_res: dict) -> tuple[str, str]:
    """Exp44 verdict keyed on W6 BUY hit rate @0.55."""
    hit55 = w6_res["buy_hit_rate_055"]
    hit50 = w6_res["buy_hit_rate_050"]
    if not np.isnan(hit55) and hit55 >= 0.55:
        return "SHIP", (
            f"W6 BUY hit rate @0.55 = {hit55:.3f} — clears the 55% SHIP bar. "
            "Stacking pooled model + 20d horizon delivers actionable lift."
        )
    if not np.isnan(hit50) and hit50 >= 0.52:
        return "PARK", (
            f"W6 BUY hit rate @0.50 = {hit50:.3f} (>=52%) but @0.55 = {hit55:.3f} — "
            "beats per-ticker baseline but misses the 55% SHIP threshold."
        )
    return "NO-SHIP", (
        f"W6 BUY hit rate @0.50 = {hit50:.3f} — below 52% threshold. "
        "Combined pooled + 20d horizon provides no material lift."
    )


def _write_findings_44(results: dict[str, dict], quick: bool = False) -> None:
    """Write Exp44 results to output/exp44_findings.md."""
    w5 = results.get("W5", {})
    w6 = results.get("W6", {})
    verdict, rationale = _verdict_44(w6)

    lines = [
        "# Exp44 — Stacked Pooled Model + 20d Forward Horizon",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}"
        + ("  (QUICK 5-ticker smoke run — not authoritative)" if quick else "")
        + "_",
        "",
        "## Setup",
        "",
        "- Combines exp39 (pooled cross-sectional model) + exp41 (20d horizon).",
        "- Single `HistGradientBoostingClassifier` trained on all 14 tickers pooled.",
        "- `build_feature_matrix(horizon=20)` baked in via `functools.partial` — no",
        "  changes to existing function signatures.",
        "- Target: forward-20d risk-adjusted Sharpe vs rolling 252d median.",
        "- Same 14-ticker subset as exp41 for direct comparison.",
        "- CV: PurgedTimeSeriesSplit(n_splits=5, embargo=20) on training portion.",
        "",
        "## Results",
        "",
        "| Window | CV AUC | Holdout AUC | BUY hit @0.50 | BUY hit @0.55 | base rate |",
        "|---|---|---|---|---|---|",
    ]

    for wname, wres in [("W5", w5), ("W6", w6)]:
        if not wres:
            lines.append(f"| {wname} | — | — | — | — | — |")
            continue
        lines.append(
            f"| {wname} | {wres['cv_auc_mean']:.3f} ± {wres['cv_auc_std']:.3f}"
            f" | {wres['w6_test_auc']:.3f}"
            f" | {wres['buy_hit_rate_050']:.3f}"
            f" | {wres['buy_hit_rate_055']:.3f}"
            f" | {wres['test_base_rate']:.3f} |"
        )

    lines += [
        "",
        "## Comparison vs prior experiments",
        "",
        "| Model | W6 holdout AUC | W6 BUY hit @0.50 | W6 BUY hit @0.55 |",
        "|---|---|---|---|",
        "| Per-ticker 5d baseline | ~0.536 | 0.477 | — |",
        f"| Exp39: pooled 5d | 0.522 | 0.518 | 0.525 |",
        f"| Exp41: per-ticker 20d (W6) | 0.590 | 0.536 | 0.589 |",
        f"| **Exp44: pooled 20d (W6)** | **{w6.get('w6_test_auc', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_050', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_055', float('nan')):.3f}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- 20d horizon aligns the label with the quarterly 13F/Form 4 signal cycle.",
        "- The pooled model provides ~30x more training data than per-ticker models.",
        "- W5 (2020-04 → 2023-04) tests across the COVID recovery + rate-shock period.",
        "- W6 (2022-04 → 2025-04) is the primary evaluation window.",
        "- If W5 and W6 diverge, the pooled+20d combination may be regime-dependent.",
    ]
    out_path = "output/exp44_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def run_experiment_44(quick: bool = False) -> dict[str, dict]:
    """Exp44: Stacked pooled model + 20d forward horizon.

    Combines exp39 (pooled cross-sectional model) and exp41 (20d horizon).
    Uses functools.partial to bake horizon=20 into build_feature_matrix so
    existing pool_tickers / build_ticker_frame signatures are unchanged.
    Evaluates on W5 and W6 for direct comparison with exp41's per-ticker results.
    """
    from functools import partial

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    tickers = EXP44_TICKERS
    if quick:
        tickers = tickers[:5]

    # 12-year lookback from today covers both W5 and W6 training windows.
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    # Bake in horizon=20 — no signature changes to pool_tickers / build_ticker_frame.
    feature_fn_20d = partial(build_feature_matrix, horizon=20)

    logger.info("Exp44: fetching pooled frame — %d tickers, %s → %s (horizon=20)", len(tickers), start, end)
    pooled = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    logger.info("Pooled frame: %d rows, %d tickers", len(pooled), pooled["Ticker"].nunique())

    results: dict[str, dict] = {}
    for window_name, _train_end, test_start, test_end in EXP44_WINDOWS:
        logger.info("Exp44: training model for %s (test %s → %s)", window_name, test_start, test_end)
        res = train_pooled_model(pooled, test_start=test_start, test_end=test_end)
        results[window_name] = res
        logger.info(
            "Exp44 %s — CV AUC %.4f | holdout AUC %.4f | BUY @0.50 %.4f | BUY @0.55 %.4f | n_train=%d",
            window_name,
            res["cv_auc_mean"],
            res["w6_test_auc"],
            res["buy_hit_rate_050"],
            res["buy_hit_rate_055"],
            res["n_train_rows"],
        )

    _write_findings_44(results, quick=quick)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp39 / Exp44 pooled cross-sectional ML model")
    parser.add_argument("--quick", action="store_true", help="8-ticker smoke run")
    parser.add_argument("--exp44", action="store_true", help="Run Exp44 (pooled + 20d horizon)")
    args = parser.parse_args()
    if args.exp44:
        run_experiment_44(quick=args.quick)
    else:
        run_experiment(quick=args.quick)


if __name__ == "__main__":
    main()
