"""
Exp55 — Cross-sectional relative-strength rank features in pooled model.

Hypothesis: Within-date percentile ranks (where does this ticker rank vs all
others on the same date?) are more predictive than absolute values because they
capture relative positioning — RSI 60 means something different when 39/40
peers are also above 60 vs when only 5 peers are.

Adds 5 cross-sectional percentile rank features (0-1):
  cs_rsi_rank       — RSI_14 rank among all tickers on that date
  cs_momentum_rank  — Momentum_20d rank
  cs_vol_rank       — Volatility_20d rank
  cs_sma200_rank    — Close_to_SMA200 rank
  cs_adx_rank       — ADX_14 rank

SHIP threshold: W6 BUY@0.55 > 58% (beats exp47's 57.0%).

Usage:
    .venv/Scripts/python.exe exp55_cross_sectional_ranks.py
    .venv/Scripts/python.exe exp55_cross_sectional_ranks.py --quick   # 8-ticker smoke run
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import logging
from datetime import datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from pooled_model import (
    TRAIN_LOOKBACK_YEARS,
    TICKER_ID_COL,
    add_ticker_embedding,
    buy_hit_rate,
    load_watchlist_tickers,
    pool_tickers,
    scale_free_columns,
)
from data_pipeline import build_feature_matrix
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Walk-forward windows: (name, test_start, test_end)
EXP55_WINDOWS = [
    ("W5", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

# Cross-sectional rank feature definitions: source_col -> rank_col
CS_RANK_MAP = {
    "RSI_14": "cs_rsi_rank",
    "Momentum_20d": "cs_momentum_rank",
    "Volatility_20d": "cs_vol_rank",
    "Close_to_SMA200": "cs_sma200_rank",
    "ADX_14": "cs_adx_rank",
}
CS_RANK_COLS = list(CS_RANK_MAP.values())

# Exp47 baseline for comparison
EXP47_W5_HIT55 = 0.527
EXP47_W6_HIT55 = 0.570
EXP47_W6_AUC = 0.565
SHIP_THRESHOLD = 0.58


def add_cross_sectional_ranks(pooled_df: pd.DataFrame) -> pd.DataFrame:
    """Add per-date cross-sectional percentile rank features to the pooled frame.

    For each date, ranks all tickers by the source feature and normalises to [0, 1].
    Tickers with missing source values get rank 0.5 (neutral). No look-ahead: ranks
    are computed within each date independently, not across time.
    """
    out = pooled_df.copy()
    for src_col, rank_col in CS_RANK_MAP.items():
        if src_col in out.columns:
            out[rank_col] = out.groupby("Date")[src_col].rank(pct=True, na_option="keep")
            # Fill NaN ranks (from NaN source values) with neutral 0.5
            out[rank_col] = out[rank_col].fillna(0.5)
        else:
            logger.warning("%s not in pooled frame — %s set to neutral 0.5", src_col, rank_col)
            out[rank_col] = 0.5
    return out


def _feature_matrix_exp55(df: pd.DataFrame, use_cs_ranks: bool) -> tuple[np.ndarray, list[str]]:
    """Extract feature matrix, optionally including cross-sectional rank features."""
    cols = scale_free_columns(df)
    # Ticker identity: label encoding
    if TICKER_ID_COL in df.columns:
        cols = cols + [TICKER_ID_COL]
    # Cross-sectional rank features
    if use_cs_ranks:
        cs_cols = [c for c in CS_RANK_COLS if c in df.columns]
        cols = cols + cs_cols
    return df[cols].values.astype(np.float64), cols


def train_pooled_model_exp55(
    pooled_df: pd.DataFrame,
    use_cs_ranks: bool,
    test_start: str,
    test_end: str,
    n_splits: int = 5,
    embargo: int = 20,
    random_state: int = 42,
) -> dict:
    """Train pooled HistGBM and evaluate on the specified window.

    Mirrors exp47's train_pooled_model but uses _feature_matrix_exp55 so that
    the cs_rank columns are included when use_cs_ranks=True.
    """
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

    X_train, feat_cols = _feature_matrix_exp55(train_df, use_cs_ranks)
    X_test, _ = _feature_matrix_exp55(test_df, use_cs_ranks)
    y_train = train_df["Target"].values.astype(int)
    y_test = test_df["Target"].values.astype(int)

    winsor_lo = np.percentile(X_train, 1.0, axis=0)
    winsor_hi = np.percentile(X_train, 99.0, axis=0)
    X_train = np.clip(X_train, winsor_lo, winsor_hi)
    X_test = np.clip(X_test, winsor_lo, winsor_hi)
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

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
        "use_cs_ranks": use_cs_ranks,
    }


def _verdict(w6_with: dict, w6_without: dict) -> tuple[str, str]:
    hit55_with = w6_with["buy_hit_rate_055"]
    hit55_without = w6_without["buy_hit_rate_055"]
    delta = hit55_with - hit55_without if not np.isnan(hit55_with) else float("nan")
    if not np.isnan(hit55_with) and hit55_with >= SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with cs-ranks = {hit55_with:.3f} (vs without = {hit55_without:.3f}, "
            f"delta={delta:+.3f}) — clears the {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if not np.isnan(hit55_with) and hit55_with >= EXP47_W6_HIT55:
        return "PARK", (
            f"W6 BUY@0.55 with cs-ranks = {hit55_with:.3f} — beats exp47 ({EXP47_W6_HIT55:.3f}) "
            f"but misses the {SHIP_THRESHOLD:.0%} SHIP bar (delta vs without = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with cs-ranks = {hit55_with:.3f} — no improvement over "
        f"exp47 baseline {EXP47_W6_HIT55:.3f} (delta vs without = {delta:+.3f})."
    )


def _write_findings(
    results_with: dict[str, dict],
    results_without: dict[str, dict],
    tickers_used: list[str],
) -> None:
    w5_with = results_with.get("W5", {})
    w6_with = results_with.get("W6", {})
    w5_without = results_without.get("W5", {})
    w6_without = results_without.get("W6", {})
    verdict, rationale = _verdict(w6_with, w6_without)

    def fmt_row(label: str, w5: dict, w6: dict) -> str:
        def _h(d: dict, key: str) -> str:
            v = d.get(key, float("nan"))
            return f"{v:.3f}" if not np.isnan(v) else "—"
        return (
            f"| {label}"
            f" | {_h(w5, 'cv_auc_mean')} ± {_h(w5, 'cv_auc_std')}"
            f" | {_h(w5, 'w6_test_auc')}"
            f" | {_h(w5, 'buy_hit_rate_050')}"
            f" | {_h(w5, 'buy_hit_rate_055')}"
            f" | {_h(w6, 'cv_auc_mean')} ± {_h(w6, 'cv_auc_std')}"
            f" | {_h(w6, 'w6_test_auc')}"
            f" | {_h(w6, 'buy_hit_rate_050')}"
            f" | {_h(w6, 'buy_hit_rate_055')} |"
        )

    lines = [
        "# Exp55 — Cross-Sectional Relative-Strength Rank Features",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        "## Setup",
        "",
        "- Builds on exp47 (full 40-ticker pooled 20d HistGBM, W6 BUY@0.55=57.0%).",
        "- Hypothesis: within-date percentile ranks (where does this ticker rank vs all",
        "  peers on the same date?) capture relative positioning that absolute values miss.",
        "- Added 5 cross-sectional rank features (pandas .rank(pct=True) per date group):",
        "  cs_rsi_rank, cs_momentum_rank, cs_vol_rank, cs_sma200_rank, cs_adx_rank (0-1).",
        "- Same HistGradientBoostingClassifier, horizon=20d, PurgedTimeSeriesSplit(5, 20).",
        f"- Tickers ({len(tickers_used)}): {', '.join(tickers_used)}",
        "- SHIP threshold: W6 BUY@0.55 > 58%.",
        "",
        "## Results",
        "",
        "| Model | W5 CV AUC | W5 AUC | W5 @0.50 | W5 @0.55 | W6 CV AUC | W6 AUC | W6 @0.50 | W6 @0.55 |",
        "|---|---|---|---|---|---|---|---|---|",
        fmt_row("Without cs-ranks (baseline)", w5_without, w6_without),
        fmt_row("**With cs-ranks (exp55)**", w5_with, w6_with),
        "",
        "## Cross-Sectional Rank Features",
        "",
        "| Source feature | Rank col | Interpretation |",
        "|---|---|---|",
        "| RSI_14 | cs_rsi_rank | 0=most oversold, 1=most overbought among peers |",
        "| Momentum_20d | cs_momentum_rank | 0=worst 20d momentum, 1=best momentum |",
        "| Volatility_20d | cs_vol_rank | 0=least volatile, 1=most volatile |",
        "| Close_to_SMA200 | cs_sma200_rank | 0=furthest below 200d MA, 1=furthest above |",
        "| ADX_14 | cs_adx_rank | 0=weakest trend strength, 1=strongest trend |",
        "",
        "## Comparison vs prior experiments",
        "",
        "| Model | W6 AUC | W6 BUY @0.50 | W6 BUY @0.55 |",
        "|---|---|---|---|",
        "| Exp47: pooled 20d (40-tk) | 0.565 | 0.555 | 0.570 |",
        f"| Exp55: without cs-ranks | {w6_without.get('w6_test_auc', float('nan')):.3f}"
        f" | {w6_without.get('buy_hit_rate_050', float('nan')):.3f}"
        f" | {w6_without.get('buy_hit_rate_055', float('nan')):.3f} |",
        f"| **Exp55: with cs-ranks** | **{w6_with.get('w6_test_auc', float('nan')):.3f}**"
        f" | **{w6_with.get('buy_hit_rate_050', float('nan')):.3f}**"
        f" | **{w6_with.get('buy_hit_rate_055', float('nan')):.3f}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- Cross-sectional ranks are computed per date, not across time — no look-ahead.",
        "- NaN source values get neutral rank 0.5 so missing data doesn't bias splits.",
        "- Rank features are scale-free by construction: always 0-1 regardless of market",
        "  regime, making them robust to the level-stationarity issues that plague absolute",
        "  oscillator values in trending vs ranging environments.",
        "- If SHIP: integrate cs-rank computation into pool_tickers or as a post-pool step",
        "  in runner.py or the production pooled model entrypoint.",
    ]

    out_path = "output/exp55_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp55: cross-sectional rank features in pooled model")
    parser.add_argument("--quick", action="store_true", help="8-ticker smoke run")
    args = parser.parse_args()

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    if args.quick:
        tickers = tickers[:8]
    logger.info("Exp55: pooling %d tickers, %s -> %s (horizon=20d)", len(tickers), start, end)

    feature_fn_20d = partial(build_feature_matrix, horizon=20)
    pooled = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    tickers_used = sorted(pooled["Ticker"].unique().tolist())
    logger.info(
        "Pooled frame: %d rows, %d tickers (skipped %d that failed)",
        len(pooled), len(tickers_used), len(tickers) - len(tickers_used),
    )

    # Add cross-sectional rank features once, then train with/without by selecting cols.
    pooled_with_ranks = add_cross_sectional_ranks(pooled)
    logger.info("Added cs-rank cols: %s", CS_RANK_COLS)

    results_without: dict[str, dict] = {}
    results_with: dict[str, dict] = {}

    for window_name, test_start, test_end in EXP55_WINDOWS:
        logger.info("Exp55 %s — training WITHOUT cs-ranks (baseline)...", window_name)
        res_without = train_pooled_model_exp55(
            pooled_with_ranks, use_cs_ranks=False,
            test_start=test_start, test_end=test_end,
        )
        results_without[window_name] = res_without
        logger.info(
            "Exp55 %s WITHOUT — CV AUC %.4f | holdout %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f | n=%d",
            window_name, res_without["cv_auc_mean"], res_without["w6_test_auc"],
            res_without["buy_hit_rate_050"], res_without["buy_hit_rate_055"],
            res_without["n_train_rows"],
        )

        logger.info("Exp55 %s — training WITH cs-ranks...", window_name)
        res_with = train_pooled_model_exp55(
            pooled_with_ranks, use_cs_ranks=True,
            test_start=test_start, test_end=test_end,
        )
        results_with[window_name] = res_with
        logger.info(
            "Exp55 %s WITH — CV AUC %.4f | holdout %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f | n=%d | n_feats=%d",
            window_name, res_with["cv_auc_mean"], res_with["w6_test_auc"],
            res_with["buy_hit_rate_050"], res_with["buy_hit_rate_055"],
            res_with["n_train_rows"], res_with["n_features"],
        )

    _write_findings(results_with, results_without, tickers_used)

    # Save JSON results
    json_out = {
        "with_cs_ranks": {
            k: {kk: vv for kk, vv in v.items() if kk != "feature_cols"}
            for k, v in results_with.items()
        },
        "without_cs_ranks": {
            k: {kk: vv for kk, vv in v.items() if kk != "feature_cols"}
            for k, v in results_without.items()
        },
    }
    out_json = "output/exp55_results.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(json_out, fh, indent=2)
    logger.info("Wrote %s", out_json)

    w6_with = results_with.get("W6", {})
    w6_without = results_without.get("W6", {})
    verdict, _ = _verdict(w6_with, w6_without)
    print(f"\nExp55 VERDICT: {verdict}")
    print(f"  W6 BUY@0.55 WITHOUT cs-ranks: {w6_without.get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 BUY@0.55 WITH cs-ranks:    {w6_with.get('buy_hit_rate_055', float('nan')):.4f}")
    delta = w6_with.get("buy_hit_rate_055", float("nan")) - w6_without.get("buy_hit_rate_055", float("nan"))
    print(f"  Delta (with - without):        {delta:+.4f}")
    print(f"  W6 holdout AUC with cs-ranks:  {w6_with.get('w6_test_auc', float('nan')):.4f}")
    print(f"  n_features with cs-ranks:      {w6_with.get('n_features', '?')}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
