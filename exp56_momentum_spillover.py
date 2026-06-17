"""
Exp56 — Momentum spillover features (sector peer lagged returns).

Hypothesis: If NVDA is up 5% today, AMD/INTC follow tomorrow — sector contagion
creates cross-asset predictive signal that a ticker's own price history misses.

Adds 2 PIT-safe features to the pooled model:
  peer_return_1d   equal-weight avg 1d return of same-sector peers (excl. self), lagged 1 day
  peer_return_5d   equal-weight avg 5d return of same-sector peers (excl. self), lagged 1 day

PIT safety: on date t, peer_return_Xd uses prices through close of t-1 only.

SHIP threshold: W6 BUY@0.55 > 58% (beats exp47's 57.0%).

Usage:
    .venv/Scripts/python.exe exp56_momentum_spillover.py
    .venv/Scripts/python.exe exp56_momentum_spillover.py --quick   # 8-ticker smoke run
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
from data_pipeline import build_feature_matrix, fetch_ohlcv
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Walk-forward windows: (name, test_start, test_end)
EXP56_WINDOWS = [
    ("W5", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

# Exp47 baseline for comparison
EXP47_W5_HIT55 = 0.527
EXP47_W6_HIT55 = 0.570
EXP47_W6_AUC = 0.565
SHIP_THRESHOLD = 0.58

# Spillover feature column names
SPILLOVER_COLS = ["peer_return_1d", "peer_return_5d"]

# Static GICS sector mapping for the 40-ticker watchlist universe.
# Grouped so that per-sector peer groups are non-trivial (>=2 tickers excluding self).
# ETFs with similar exposures are grouped together; bonds are isolated.
TICKER_SECTOR_MAP: dict[str, str] = {
    # Information Technology
    "AMD":  "IT",
    "INTC": "IT",
    "MSFT": "IT",
    "NVDA": "IT",
    "PATH": "IT",
    "PLTR": "IT",
    "PYPL": "IT",
    "SHOP": "IT",
    # Communication Services
    "DIS":  "Communication",
    "GOOGL": "Communication",
    "META": "Communication",
    "PINS": "Communication",
    "T":    "Communication",
    "WBD":  "Communication",
    "ZM":   "Communication",
    # Consumer Discretionary
    "AMZN": "ConsumerDisc",
    "BABA": "ConsumerDisc",
    "DG":   "ConsumerDisc",
    "JD":   "ConsumerDisc",
    "NIO":  "ConsumerDisc",
    "PTON": "ConsumerDisc",
    "TSLA": "ConsumerDisc",
    # Healthcare / Biotech
    "CVS":  "Healthcare",
    "EDIT": "Healthcare",
    "ILMN": "Healthcare",
    "INO":  "Healthcare",
    "JNJ":  "Healthcare",
    "TDOC": "Healthcare",
    # Financials
    "BAC":  "Financials",
    "USB":  "Financials",
    # Industrials
    "BA":   "Industrials",
    # Equity ETFs (broad/thematic)
    "ARKK": "ETF_Equity",
    "EEM":  "ETF_Equity",
    "QQQ":  "ETF_Equity",
    "SCHG": "ETF_Equity",
    "VGT":  "ETF_Equity",
    "VOO":  "ETF_Equity",
    "VTI":  "ETF_Equity",
    "SCHD": "ETF_Equity",
    # Bond ETF — singleton, no meaningful peer
    "BND":  "ETF_Bond",
}


def _get_sector(ticker: str) -> str:
    """Return the sector for a ticker; unknown tickers get 'Unknown'."""
    return TICKER_SECTOR_MAP.get(ticker.upper(), "Unknown")


def build_peer_return_features(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Build a long-format DataFrame with PIT-safe sector peer return features.

    Returns a DataFrame indexed by (Ticker, Date) with columns:
        peer_return_1d   — equal-weight avg 1d return of sector peers, lagged 1d
        peer_return_5d   — equal-weight avg 5d return of sector peers, lagged 1d

    PIT safety: on date t the peer return uses close[t-1] and close[t-2] (1d)
    or close[t-6] (5d) — no same-day lookahead.

    Tickers with <2 same-sector peers get NaN (filled downstream with 0.0).
    """
    # Fetch close prices for all tickers into a wide DataFrame
    close_frames: dict[str, pd.Series] = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is not None and not df.empty:
                close_frames[ticker] = df["Close"].squeeze()
        except Exception as exc:
            logger.warning("peer_features: skipping %s price fetch — %s", ticker, exc)

    if not close_frames:
        raise ValueError("build_peer_return_features: no prices fetched")

    # Build wide close price matrix; align all tickers on a common DatetimeIndex
    price_df = pd.DataFrame(close_frames)
    price_df.index = pd.to_datetime(price_df.index)
    price_df.sort_index(inplace=True)

    # PIT-safe peer return computations:
    #   pit_ret_1d[t] = peer close[t-1]/close[t-2] - 1   (yesterday's 1d return)
    #   pit_ret_5d[t] = peer close[t-1]/close[t-6] - 1   (5d return ending yesterday)
    daily_ret = price_df.pct_change()             # ret[t] = close[t]/close[t-1]-1
    pit_ret_1d = daily_ret.shift(1)               # yesterday's daily return
    pit_ret_5d = price_df.shift(1).pct_change(5) # 5d ret ending at close[t-1]

    # Group tickers by sector
    sector_peers: dict[str, list[str]] = {}
    for ticker in price_df.columns:
        sector = _get_sector(ticker)
        sector_peers.setdefault(sector, []).append(ticker)

    rows: list[dict] = []
    for ticker in price_df.columns:
        sector = _get_sector(ticker)
        peers = [p for p in sector_peers.get(sector, []) if p != ticker]
        if len(peers) < 1:
            # Singleton sector — fill with NaN (will become neutral 0.0)
            peer_1d = pd.Series(np.nan, index=price_df.index)
            peer_5d = pd.Series(np.nan, index=price_df.index)
        else:
            peer_1d = pit_ret_1d[peers].mean(axis=1)
            peer_5d = pit_ret_5d[peers].mean(axis=1)

        for date, p1, p5 in zip(price_df.index, peer_1d, peer_5d):
            rows.append({
                "Ticker": ticker,
                "Date": date,
                "peer_return_1d": p1,
                "peer_return_5d": p5,
            })

    result = pd.DataFrame(rows)
    result["Date"] = pd.to_datetime(result["Date"])
    return result


def add_spillover_features(
    pooled_df: pd.DataFrame,
    peer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge sector peer return features into the pooled frame.

    Merges on (Ticker, Date). Missing values (e.g. first 5 rows of history,
    singleton sectors) are filled with 0.0 (neutral — no peer signal).
    """
    out = pooled_df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    peer_df = peer_df.copy()
    peer_df["Date"] = pd.to_datetime(peer_df["Date"])

    out = out.merge(peer_df[["Ticker", "Date"] + SPILLOVER_COLS], on=["Ticker", "Date"], how="left")
    for col in SPILLOVER_COLS:
        out[col] = out[col].fillna(0.0)
    return out


def _feature_matrix_exp56(df: pd.DataFrame, use_spillover: bool) -> tuple[np.ndarray, list[str]]:
    """Extract feature matrix, optionally including spillover features."""
    cols = scale_free_columns(df)
    if TICKER_ID_COL in df.columns:
        cols = cols + [TICKER_ID_COL]
    if use_spillover:
        spill_cols = [c for c in SPILLOVER_COLS if c in df.columns]
        cols = cols + spill_cols
    return df[cols].values.astype(np.float64), cols


def train_pooled_model_exp56(
    pooled_df: pd.DataFrame,
    use_spillover: bool,
    test_start: str,
    test_end: str,
    n_splits: int = 5,
    embargo: int = 20,
    random_state: int = 42,
) -> dict:
    """Train pooled HistGBM and evaluate on the specified window."""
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

    X_train, feat_cols = _feature_matrix_exp56(train_df, use_spillover)
    X_test, _ = _feature_matrix_exp56(test_df, use_spillover)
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
        "use_spillover": use_spillover,
    }


def _verdict(w6_with: dict, w6_without: dict) -> tuple[str, str]:
    hit55_with = w6_with["buy_hit_rate_055"]
    hit55_without = w6_without["buy_hit_rate_055"]
    delta = hit55_with - hit55_without if not (np.isnan(hit55_with) or np.isnan(hit55_without)) else float("nan")
    if not np.isnan(hit55_with) and hit55_with >= SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with spillover = {hit55_with:.3f} (vs without = {hit55_without:.3f}, "
            f"delta={delta:+.3f}) — clears the {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if not np.isnan(hit55_with) and hit55_with >= EXP47_W6_HIT55:
        return "PARK", (
            f"W6 BUY@0.55 with spillover = {hit55_with:.3f} — beats exp47 ({EXP47_W6_HIT55:.3f}) "
            f"but misses the {SHIP_THRESHOLD:.0%} SHIP bar (delta vs without = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with spillover = {hit55_with:.3f} — no improvement over "
        f"exp47 baseline {EXP47_W6_HIT55:.3f} (delta vs without = {delta:+.3f})."
    )


def _write_findings(
    results_with: dict[str, dict],
    results_without: dict[str, dict],
    tickers_used: list[str],
    sector_coverage: dict[str, int],
) -> None:
    w5_with = results_with.get("W5", {})
    w6_with = results_with.get("W6", {})
    w5_without = results_without.get("W5", {})
    w6_without = results_without.get("W6", {})
    verdict, rationale = _verdict(w6_with, w6_without)

    def _h(d: dict, key: str) -> str:
        v = d.get(key, float("nan"))
        return f"{v:.3f}" if not (isinstance(v, float) and np.isnan(v)) else "—"

    def fmt_row(label: str, w5: dict, w6: dict) -> str:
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

    sector_lines = [
        f"  {sector}: {count} tickers"
        for sector, count in sorted(sector_coverage.items())
    ]

    lines = [
        "# Exp56 — Momentum Spillover Features (Sector Peer Lagged Returns)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        "## Setup",
        "",
        "- Builds on exp47 (full 40-ticker pooled 20d HistGBM, W6 BUY@0.55=57.0%).",
        "- Hypothesis: sector contagion — if NVDA up 5%, AMD/INTC follow next day.",
        "- Added 2 PIT-safe spillover features per (ticker, date):",
        "  - `peer_return_1d`: equal-weight avg 1d return of same-sector peers, lagged 1d",
        "  - `peer_return_5d`: equal-weight avg 5d return of same-sector peers, lagged 1d",
        "- PIT safety: on date t, peer returns use close[t-1] and earlier — no lookahead.",
        "- Same HistGradientBoostingClassifier, horizon=20d, PurgedTimeSeriesSplit(5, 20).",
        f"- Tickers ({len(tickers_used)}): {', '.join(tickers_used)}",
        "- SHIP threshold: W6 BUY@0.55 > 58%.",
        "",
        "## Sector Peer Groups",
        "",
    ] + sector_lines + [
        "",
        "## Results",
        "",
        "| Model | W5 CV AUC | W5 AUC | W5 @0.50 | W5 @0.55 | W6 CV AUC | W6 AUC | W6 @0.50 | W6 @0.55 |",
        "|---|---|---|---|---|---|---|---|---|",
        fmt_row("Without spillover (baseline)", w5_without, w6_without),
        fmt_row("**With spillover (exp56)**", w5_with, w6_with),
        "",
        "## Comparison vs prior experiments",
        "",
        "| Model | W6 AUC | W6 BUY @0.50 | W6 BUY @0.55 |",
        "|---|---|---|---|",
        "| Exp47: pooled 20d (40-tk) | 0.565 | 0.555 | 0.570 |",
        f"| Exp56: without spillover | {_h(w6_without, 'w6_test_auc')}"
        f" | {_h(w6_without, 'buy_hit_rate_050')}"
        f" | {_h(w6_without, 'buy_hit_rate_055')} |",
        f"| **Exp56: with spillover** | **{_h(w6_with, 'w6_test_auc')}**"
        f" | **{_h(w6_with, 'buy_hit_rate_050')}**"
        f" | **{_h(w6_with, 'buy_hit_rate_055')}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- Spillover signal captures momentum contagion across correlated assets in the same sector.",
        "- PIT-safe: peer returns are lagged by 1 calendar day (close[t-1] lookback).",
        "- Singleton sectors (ETF_Bond: BND only) get 0.0 fill — neutral, no peer signal.",
        "- ETFs grouped as ETF_Equity peer group; they trade as a correlated basket.",
        "- If SHIP: add peer_return_1d/5d to SCALE_FREE_FEATURES allowlist or via post-pool enrichment.",
        f"- n_features with spillover: {w6_with.get('n_features', '?')}",
        f"- n_features without spillover: {w6_without.get('n_features', '?')}",
    ]

    out_path = "output/exp56_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp56: momentum spillover features in pooled model")
    parser.add_argument("--quick", action="store_true", help="8-ticker smoke run")
    args = parser.parse_args()

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    if args.quick:
        tickers = tickers[:8]
    logger.info("Exp56: pooling %d tickers, %s -> %s (horizon=20d)", len(tickers), start, end)

    # Build pooled frame (horizon=20d)
    feature_fn_20d = partial(build_feature_matrix, horizon=20)
    pooled = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    tickers_used = sorted(pooled["Ticker"].unique().tolist())
    logger.info(
        "Pooled frame: %d rows, %d tickers (skipped %d that failed)",
        len(pooled), len(tickers_used), len(tickers) - len(tickers_used),
    )

    # Build peer return features from raw OHLCV
    logger.info("Exp56: computing sector peer return features for %d tickers...", len(tickers_used))
    peer_df = build_peer_return_features(tickers_used, start, end)
    logger.info(
        "Peer return features: %d rows, coverage: peer_return_1d non-null=%d, peer_return_5d non-null=%d",
        len(peer_df),
        int(peer_df["peer_return_1d"].notna().sum()),
        int(peer_df["peer_return_5d"].notna().sum()),
    )

    # Merge spillover features into pooled frame
    pooled_with_spillover = add_spillover_features(pooled, peer_df)
    logger.info("Added spillover cols: %s", SPILLOVER_COLS)

    # Report sector coverage
    sector_coverage: dict[str, int] = {}
    for ticker in tickers_used:
        sector = _get_sector(ticker)
        sector_coverage[sector] = sector_coverage.get(sector, 0) + 1
    logger.info("Sector coverage: %s", sector_coverage)

    results_without: dict[str, dict] = {}
    results_with: dict[str, dict] = {}

    for window_name, test_start, test_end in EXP56_WINDOWS:
        logger.info("Exp56 %s — training WITHOUT spillover (baseline)...", window_name)
        res_without = train_pooled_model_exp56(
            pooled_with_spillover, use_spillover=False,
            test_start=test_start, test_end=test_end,
        )
        results_without[window_name] = res_without
        logger.info(
            "Exp56 %s WITHOUT — CV AUC %.4f | holdout %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f | n=%d",
            window_name, res_without["cv_auc_mean"], res_without["w6_test_auc"],
            res_without["buy_hit_rate_050"], res_without["buy_hit_rate_055"],
            res_without["n_train_rows"],
        )

        logger.info("Exp56 %s — training WITH spillover...", window_name)
        res_with = train_pooled_model_exp56(
            pooled_with_spillover, use_spillover=True,
            test_start=test_start, test_end=test_end,
        )
        results_with[window_name] = res_with
        logger.info(
            "Exp56 %s WITH — CV AUC %.4f | holdout %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f | n=%d | n_feats=%d",
            window_name, res_with["cv_auc_mean"], res_with["w6_test_auc"],
            res_with["buy_hit_rate_050"], res_with["buy_hit_rate_055"],
            res_with["n_train_rows"], res_with["n_features"],
        )

    _write_findings(results_with, results_without, tickers_used, sector_coverage)

    # Save JSON results
    json_out = {
        "with_spillover": {
            k: {kk: vv for kk, vv in v.items() if kk != "feature_cols"}
            for k, v in results_with.items()
        },
        "without_spillover": {
            k: {kk: vv for kk, vv in v.items() if kk != "feature_cols"}
            for k, v in results_without.items()
        },
    }
    out_json = "output/exp56_results.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(json_out, fh, indent=2)
    logger.info("Wrote %s", out_json)

    w6_with = results_with.get("W6", {})
    w6_without = results_without.get("W6", {})
    verdict, _ = _verdict(w6_with, w6_without)
    print(f"\nExp56 VERDICT: {verdict}")
    print(f"  W6 BUY@0.55 WITHOUT spillover: {w6_without.get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 BUY@0.55 WITH spillover:    {w6_with.get('buy_hit_rate_055', float('nan')):.4f}")
    delta = w6_with.get("buy_hit_rate_055", float("nan")) - w6_without.get("buy_hit_rate_055", float("nan"))
    print(f"  Delta (with - without):         {delta:+.4f}")
    print(f"  W6 holdout AUC with spillover:  {w6_with.get('w6_test_auc', float('nan')):.4f}")
    print(f"  n_features with spillover:      {w6_with.get('n_features', '?')}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
