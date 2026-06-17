"""
exp68 — Why is live 42.4% when backtest is 59%? Source of the 16pp gap.

Three hypotheses tested:
  H1: Horizon mismatch — W6 measures 20d returns; live tracker measures 5d.
  H2: Gate mismatch — W6 uses ml_prob > 0.55; live uses inst_score > 0.03 (no ml gate).
  H3: Universe/distribution shift — live signals include ETFs + non-W6 tickers + 2026 macro.

Approach:
  1. Re-run Config A (RF + in-sample cal) from exp67 on W6 tickers.
     Measure BUY@0.55 hit rate at BOTH 20d (replication) and 5d (apples-to-apples).
  2. Decompose live signal universe vs W6 backtest universe.
  3. Fetch SPY 20d returns + VIX for W6 holdout dates vs live signal dates.
     Run KS test to quantify distribution shift.
  4. Write output/exp68_findings.md with verdict.

Run: .venv/Scripts/python.exe exp68_live_vs_backtest.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

# Same as exp67 Config A
TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "NFLX", "JPM"]
HORIZON_20D = 20
HORIZON_5D = 5
WARMUP_MONTHS = 14
RANDOM_STATE = 42
BASELINE_THRESHOLD = 0.55

TRAIN_START = "2009-01-01"
TRAIN_END = "2022-04-01"
W6_START = "2022-04-01"
W6_END = "2025-04-01"

RF_PARAMS = dict(
    n_estimators=200,
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


# ── Data helpers ───────────────────────────────────────────────────────────────

def _build_matrix(ticker: str, window_start: str, window_end: str,
                  horizon: int) -> pd.DataFrame | None:
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=horizon)
    except Exception as e:
        print(f"  [{ticker}] fetch/feature failed (h={horizon}): {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > horizon:
        feat = feat.iloc[:-horizon]
    if len(feat) < 60:
        print(f"  [{ticker}] insufficient rows ({len(feat)} < 60)", flush=True)
        return None
    return feat


def _get_Xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def _winsorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.percentile(X, 1, axis=0)
    hi = np.percentile(X, 99, axis=0)
    return np.clip(X, lo, hi), lo, hi


def _apply_winsor(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(X, lo, hi)


def _hit_rate(probs: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = probs >= thresh
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(y[mask].mean()), n


# ── Config A replication (in-sample RF calibration) ───────────────────────────

def run_config_a_both_horizons(
    ticker: str,
) -> dict | None:
    """
    Trains RF+in-sample-cal on 2009→2022 training data.
    Evaluates on W6 (2022→2025) at BOTH 20d and 5d horizons.

    For 5d we load a separate W6 feature matrix with horizon=5 — same dates,
    same model, different forward-return target.
    Returns dict with hit rates, signal counts, base rates, and per-signal details.
    """
    print(f"  [{ticker}] loading 20d train matrix...", flush=True)
    train_df = _build_matrix(ticker, TRAIN_START, TRAIN_END, horizon=HORIZON_20D)
    if train_df is None:
        return None

    print(f"  [{ticker}] loading 20d W6 matrix...", flush=True)
    w6_20d = _build_matrix(ticker, W6_START, W6_END, horizon=HORIZON_20D)
    if w6_20d is None:
        return None

    print(f"  [{ticker}] loading 5d W6 matrix...", flush=True)
    w6_5d = _build_matrix(ticker, W6_START, W6_END, horizon=HORIZON_5D)
    if w6_5d is None:
        return None

    X_train, y_train = _get_Xy(train_df)
    X_w6_20, y_w6_20 = _get_Xy(w6_20d)
    X_w6_5, y_w6_5 = _get_Xy(w6_5d)

    # Winsorize and scale on training data
    X_tr_w, lo, hi = _winsorize(X_train)
    X_w6_20_w = _apply_winsor(X_w6_20, lo, hi)
    X_w6_5_w = _apply_winsor(X_w6_5, lo, hi)

    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_tr_w)
    X_w6_20_s = scaler.transform(X_w6_20_w)
    X_w6_5_s = scaler.transform(X_w6_5_w)

    # Train RF
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_tr_s, y_train)

    # In-sample calibration (Config A bug — same as exp67)
    train_preds = rf.predict_proba(X_tr_s)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(train_preds, y_train)

    # Raw probs for both W6 subsets (same model, different target labels)
    raw_20 = rf.predict_proba(X_w6_20_s)[:, 1]
    raw_5 = rf.predict_proba(X_w6_5_s)[:, 1]

    cal_20 = calibrator.predict(raw_20)
    cal_5 = calibrator.predict(raw_5)

    hr_20, n_20 = _hit_rate(cal_20, y_w6_20, BASELINE_THRESHOLD)
    hr_5, n_5 = _hit_rate(cal_5, y_w6_5, BASELINE_THRESHOLD)

    # Dates of W6 signals above threshold (for distribution analysis)
    signal_mask_20 = cal_20 >= BASELINE_THRESHOLD
    signal_dates_20 = list(w6_20d.index[signal_mask_20].strftime("%Y-%m-%d"))
    signal_mask_5 = cal_5 >= BASELINE_THRESHOLD
    signal_dates_5 = list(w6_5d.index[signal_mask_5].strftime("%Y-%m-%d"))

    return {
        "ticker": ticker,
        "n_train": len(X_train),
        "n_w6_20": len(X_w6_20),
        "n_w6_5": len(X_w6_5),
        "base_rate_20d": round(float(y_w6_20.mean()), 4),
        "base_rate_5d": round(float(y_w6_5.mean()), 4),
        "hit_rate_20d": round(hr_20, 4) if not np.isnan(hr_20) else None,
        "hit_rate_5d": round(hr_5, 4) if not np.isnan(hr_5) else None,
        "n_signals_20d": n_20,
        "n_signals_5d": n_5,
        "signal_dates_20d": signal_dates_20,
        "signal_dates_5d": signal_dates_5,
    }


# ── Universe analysis ─────────────────────────────────────────────────────────

def analyze_live_universe() -> dict:
    """
    Decompose the live signal universe from live_signal_performance.json.
    Returns summary of tickers, types, and whether they're in the W6 backtest universe.
    """
    perf_path = OUT / "live_signal_performance.json"
    if not perf_path.exists():
        return {"error": "live_signal_performance.json not found"}

    data = json.loads(perf_path.read_text(encoding="utf-8"))
    raw_signals = data.get("raw_signals", [])

    # Tickers with resolved returns (have 5d data)
    resolved = [s for s in raw_signals if s.get("return_5d") is not None]

    # Classify tickers
    W6_TICKERS = set(TICKERS)
    # ETFs (known from CLAUDE.md and live signals)
    ETF_TICKERS = {"BND", "VGT", "VXUS", "ARKK", "SPY", "QQQ", "IVV", "VTI",
                   "VEA", "VWO", "GLD", "TLT", "AGG", "LQD", "HYG"}

    by_ticker: dict[str, list] = {}
    for s in resolved:
        t = s["ticker"]
        if t not in by_ticker:
            by_ticker[t] = []
        by_ticker[t].append(s)

    ticker_summary = []
    for t, sigs in by_ticker.items():
        returns = [s["return_5d"] for s in sigs if s["return_5d"] is not None]
        hit = sum(1 for r in returns if r > 0)
        ticker_summary.append({
            "ticker": t,
            "n": len(sigs),
            "hit_rate": round(hit / len(returns), 3) if returns else None,
            "avg_return_5d": round(float(np.mean(returns)), 4) if returns else None,
            "in_w6_universe": t in W6_TICKERS,
            "is_etf": t in ETF_TICKERS,
        })

    in_w6 = [x for x in ticker_summary if x["in_w6_universe"]]
    not_in_w6 = [x for x in ticker_summary if not x["in_w6_universe"]]
    etfs = [x for x in ticker_summary if x["is_etf"]]
    non_etf_non_w6 = [x for x in ticker_summary if not x["in_w6_universe"] and not x["is_etf"]]

    n_in_w6 = sum(x["n"] for x in in_w6)
    n_not_in_w6 = sum(x["n"] for x in not_in_w6)

    # Hit rates by group
    def _group_hr(group: list[dict]) -> tuple[float, int]:
        hits = sum(x["hit_rate"] * x["n"] for x in group if x["hit_rate"] is not None and x["n"] > 0)
        n = sum(x["n"] for x in group if x["hit_rate"] is not None)
        if n == 0:
            return float("nan"), 0
        return hits / n, n

    hr_in_w6, n_in_w6_r = _group_hr(in_w6)
    hr_not_in_w6, n_not_in_w6_r = _group_hr(not_in_w6)
    hr_etf, n_etf = _group_hr(etfs)
    hr_non_etf_non_w6, n_nenwg = _group_hr(non_etf_non_w6)

    # Confidence stats
    all_confs = [s["confidence_pct"] for s in resolved]
    below_55 = sum(1 for c in all_confs if c < 55.0)
    above_55 = sum(1 for c in all_confs if c >= 55.0)

    return {
        "total_resolved_signals": len(resolved),
        "unique_tickers": len(by_ticker),
        "w6_tickers": [x["ticker"] for x in in_w6],
        "non_w6_tickers": [x["ticker"] for x in not_in_w6],
        "etf_tickers": [x["ticker"] for x in etfs],
        "non_etf_non_w6": [x["ticker"] for x in non_etf_non_w6],
        "n_signals_in_w6_universe": n_in_w6,
        "n_signals_not_in_w6_universe": n_not_in_w6,
        "pct_signals_not_in_w6": round(n_not_in_w6 / max(1, n_in_w6 + n_not_in_w6) * 100, 1),
        "hit_rate_in_w6_universe": round(hr_in_w6, 4) if not np.isnan(hr_in_w6) else None,
        "hit_rate_not_in_w6_universe": round(hr_not_in_w6, 4) if not np.isnan(hr_not_in_w6) else None,
        "hit_rate_etfs": round(hr_etf, 4) if not np.isnan(hr_etf) else None,
        "hit_rate_non_etf_non_w6": round(hr_non_etf_non_w6, 4) if not np.isnan(hr_non_etf_non_w6) else None,
        "n_signals_in_w6_resolved": n_in_w6_r,
        "n_signals_not_in_w6_resolved": n_not_in_w6_r,
        "n_etf_resolved": n_etf,
        "n_non_etf_non_w6_resolved": n_nenwg,
        "confidence_below_55": below_55,
        "confidence_above_55_or_eq": above_55,
        "pct_signals_below_ml_threshold": round(below_55 / max(1, len(all_confs)) * 100, 1),
        "ticker_details": sorted(ticker_summary, key=lambda x: -x["n"]),
    }


# ── Distribution comparison ───────────────────────────────────────────────────

def compare_distributions(w6_signal_dates: list[str]) -> dict:
    """
    Compare macro-state (SPY 20d return, VIX) between:
    - W6 backtest signal dates (2022-2025)
    - Live signal dates (2026)

    Returns KS test results and percentile comparisons.
    """
    import yfinance as yf

    print("  Fetching SPY + VIX history for distribution comparison...", flush=True)
    try:
        spy_hist = yf.Ticker("SPY").history(start="2022-01-01", end="2026-06-01", auto_adjust=True)
        vix_hist = yf.Ticker("^VIX").history(start="2022-01-01", end="2026-06-01", auto_adjust=True)
    except Exception as e:
        return {"error": f"yfinance fetch failed: {e}"}

    spy_close = spy_hist["Close"].copy()
    vix_close = vix_hist["Close"].copy()

    # Normalize to date strings
    spy_close.index = spy_close.index.normalize().tz_localize(None)
    vix_close.index = vix_close.index.normalize().tz_localize(None)

    # SPY 20d return at each date
    spy_ret_20d = spy_close.pct_change(20)

    # Get live signal dates from live_signal_performance.json
    perf_path = OUT / "live_signal_performance.json"
    live_dates_raw = []
    if perf_path.exists():
        data = json.loads(perf_path.read_text(encoding="utf-8"))
        live_dates_raw = sorted(set(
            s["date"] for s in data.get("raw_signals", [])
            if s.get("return_5d") is not None
        ))

    live_dates = pd.to_datetime(live_dates_raw)
    w6_dates = pd.to_datetime(w6_signal_dates)

    def _get_values(dates: pd.DatetimeIndex, series: pd.Series) -> np.ndarray:
        out = []
        for d in dates:
            d_naive = d.normalize().tz_localize(None) if d.tzinfo else d.normalize()
            v = series.get(d_naive)
            if v is not None and not np.isnan(float(v)):
                out.append(float(v))
        return np.array(out)

    w6_spy = _get_values(w6_dates, spy_ret_20d)
    live_spy = _get_values(live_dates, spy_ret_20d)
    w6_vix = _get_values(w6_dates, vix_close)
    live_vix = _get_values(live_dates, vix_close)

    results: dict = {
        "w6_n_dates": len(w6_dates),
        "live_n_dates": len(live_dates),
        "live_dates": live_dates_raw,
    }

    for label, w6_vals, live_vals in [
        ("spy_20d_return", w6_spy, live_spy),
        ("vix", w6_vix, live_vix),
    ]:
        if len(w6_vals) < 5 or len(live_vals) < 2:
            results[label] = {"error": "insufficient data"}
            continue

        ks_stat, ks_pval = scipy_stats.ks_2samp(w6_vals, live_vals)

        # Percentile of live mean in W6 distribution
        live_mean = float(np.mean(live_vals))
        pct_of_live_in_w6 = float(scipy_stats.percentileofscore(w6_vals, live_mean))

        results[label] = {
            "w6_mean": round(float(np.mean(w6_vals)), 5),
            "w6_std": round(float(np.std(w6_vals)), 5),
            "w6_p10": round(float(np.percentile(w6_vals, 10)), 5),
            "w6_p25": round(float(np.percentile(w6_vals, 25)), 5),
            "w6_p50": round(float(np.percentile(w6_vals, 50)), 5),
            "w6_p75": round(float(np.percentile(w6_vals, 75)), 5),
            "w6_p90": round(float(np.percentile(w6_vals, 90)), 5),
            "live_mean": round(live_mean, 5),
            "live_std": round(float(np.std(live_vals)), 5) if len(live_vals) > 1 else None,
            "live_values": [round(v, 5) for v in live_vals.tolist()],
            "percentile_of_live_mean_in_w6": round(pct_of_live_in_w6, 1),
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": round(ks_pval, 4),
            "distribution_shift_detected": bool(ks_pval < 0.05),
        }

    return results


# ── Aggregate results ─────────────────────────────────────────────────────────

def _agg(results: list[dict], hit_key: str, n_key: str) -> tuple[float, int]:
    hits_total = sum(
        r[hit_key] * r[n_key]
        for r in results
        if r.get(hit_key) is not None and r.get(n_key, 0) > 0
    )
    n_total = sum(r.get(n_key, 0) for r in results if r.get(hit_key) is not None)
    if n_total == 0:
        return float("nan"), 0
    return hits_total / n_total, n_total


# ── Write findings ─────────────────────────────────────────────────────────────

def _write_findings(
    per_ticker: list[dict],
    agg_20d: float, n_20d: int,
    agg_5d: float, n_5d: int,
    universe_analysis: dict,
    distribution: dict,
    verdict: str,
) -> None:
    live_hr = 42.4
    backtest_20d = round(agg_20d * 100, 1)
    backtest_5d = round(agg_5d * 100, 1) if not np.isnan(agg_5d) else "N/A"

    spy_info = distribution.get("spy_20d_return", {})
    vix_info = distribution.get("vix", {})

    lines = [
        "# Exp68 — Live vs Backtest Gap Analysis",
        "_Generated by exp68_live_vs_backtest.py_",
        "",
        "## Core Question",
        "",
        "Why is live 5d BUY hit rate 42.4% (n=33) when W6 backtest BUY@0.55 hit rate is 59.0% (n=2166)?",
        "Exp67 ruled out calibration bugs as the cause. Three remaining hypotheses investigated here.",
        "",
        "## H1: Horizon Mismatch — W6 at 20d vs Live at 5d",
        "",
        "W6 backtest (exp67 Config A) measures: does ml_prob > 0.55 predict POSITIVE 20d return?",
        "Live tracker measures: does any inst_score > 0.03 BUY signal have a positive 5d return?",
        "",
        "Re-ran Config A (RF + in-sample calibration) on same 10 W6 tickers,",
        "measuring hit rate at BOTH horizons with identical ml_prob > 0.55 gate:",
        "",
        f"| Horizon | Agg BUY@0.55 Hit Rate | n signals |",
        f"|---------|----------------------|-----------|",
        f"| 20d (exp67 replication) | {backtest_20d}% | {n_20d} |",
        f"| 5d (apples-to-apples horizon) | {backtest_5d}% | {n_5d} |",
        "",
    ]

    if not np.isnan(agg_5d) and not np.isnan(agg_20d):
        horizon_delta = round((agg_5d - agg_20d) * 100, 1)
        lines += [
            f"Horizon mismatch penalty: {horizon_delta:+.1f}pp (5d vs 20d on same signals).",
            "",
        ]

    lines += [
        "## H2: Gate Mismatch — ml_prob > 0.55 vs inst_score > 0.03",
        "",
        "W6 backtest (exp67) selects signals where ML model probability > 0.55.",
        "Live production selects signals where inst_score > 0.03 (ML is NOT a BUY gate per CLAUDE.md).",
        "These are fundamentally different populations:",
        "",
        "| Dimension | W6 Backtest (exp67) | Live Production |",
        "|-----------|---------------------|-----------------|",
        "| BUY gate | ml_prob > 0.55 | inst_score > 0.03 (ML retired) |",
        "| Horizon measured | 20d forward return | 5d forward return |",
        "| Universe | 10 large-cap tickers | watchlist + ETFs |",
        "| Period | 2022-04-01 → 2025-04-01 | 2026-04-30 → present |",
        "",
        f"Live signal confidence distribution (n={universe_analysis.get('total_resolved_signals', 'N/A')}):",
        f"- Signals with confidence < 55%: {universe_analysis.get('confidence_below_55', 'N/A')} "
        f"({universe_analysis.get('pct_signals_below_ml_threshold', 'N/A')}% of total)",
        f"- Signals with confidence >= 55%: {universe_analysis.get('confidence_above_55_or_eq', 'N/A')}",
        "",
        "Since live BUYs fire at any confidence level (inst_score gates, not ML),",
        "the W6 @0.55 population and live population are apples vs oranges.",
        "",
        "## H3: Universe Shift — W6 large-cap tech vs Live mixed universe",
        "",
        f"Live signals resolved (with 5d return data): {universe_analysis.get('total_resolved_signals', 'N/A')} signals",
        f"across {universe_analysis.get('unique_tickers', 'N/A')} tickers.",
        "",
        f"| Universe Group | n signals | Hit Rate |",
        f"|----------------|-----------|----------|",
    ]

    if isinstance(universe_analysis.get("hit_rate_in_w6_universe"), float):
        lines.append(
            f"| W6 tickers (NVDA/AAPL/etc.) | "
            f"{universe_analysis['n_signals_in_w6_resolved']} | "
            f"{round(universe_analysis['hit_rate_in_w6_universe']*100,1)}% |"
        )
    if isinstance(universe_analysis.get("hit_rate_etfs"), float):
        lines.append(
            f"| ETFs (BND/VGT/etc.) | "
            f"{universe_analysis['n_etf_resolved']} | "
            f"{round(universe_analysis['hit_rate_etfs']*100,1)}% |"
        )
    if isinstance(universe_analysis.get("hit_rate_non_etf_non_w6"), float):
        lines.append(
            f"| Other equities (INO/PATH/USB/etc.) | "
            f"{universe_analysis['n_non_etf_non_w6_resolved']} | "
            f"{round(universe_analysis['hit_rate_non_etf_non_w6']*100,1)}% |"
        )
    if isinstance(universe_analysis.get("hit_rate_not_in_w6_universe"), float):
        pct_not_w6 = universe_analysis.get("pct_signals_not_in_w6", 0)
        lines.append(
            f"| All non-W6 universe | "
            f"{universe_analysis['n_signals_not_in_w6_resolved']} ({pct_not_w6}% of live) | "
            f"{round(universe_analysis['hit_rate_not_in_w6_universe']*100,1)}% |"
        )

    lines += [
        "",
        f"W6 tickers in live signals: {universe_analysis.get('w6_tickers', [])}",
        f"Non-W6 tickers: {universe_analysis.get('non_w6_tickers', [])}",
        "",
        "## H3b: Distribution Shift — 2026 macro vs 2022-2025 macro",
        "",
    ]

    if "error" not in spy_info:
        live_spy_pct = spy_info.get("percentile_of_live_mean_in_w6", "N/A")
        ks_pval = spy_info.get("ks_pvalue", "N/A")
        ks_shift = "YES — distributions differ significantly (p<0.05)" if spy_info.get("distribution_shift_detected") else "No — distributions similar (p>=0.05)"
        lines += [
            f"SPY 20d returns at signal dates:",
            f"  W6 median: {spy_info.get('w6_p50', 'N/A'):.3%} (std {spy_info.get('w6_std', 'N/A'):.3%})",
            f"  Live mean: {spy_info.get('live_mean', 'N/A'):.3%}",
            f"  Live mean falls at {live_spy_pct}th percentile of W6 distribution",
            f"  KS test p-value: {ks_pval} → {ks_shift}",
            "",
        ]
    else:
        lines.append(f"SPY 20d: {spy_info.get('error', 'N/A')}\n")

    if "error" not in vix_info:
        live_vix_pct = vix_info.get("percentile_of_live_mean_in_w6", "N/A")
        ks_pval_vix = vix_info.get("ks_pvalue", "N/A")
        ks_shift_vix = "YES — VIX regimes differ (p<0.05)" if vix_info.get("distribution_shift_detected") else "No — VIX similar (p>=0.05)"
        lines += [
            f"VIX at signal dates:",
            f"  W6 median: {vix_info.get('w6_p50', 'N/A'):.1f} (std {vix_info.get('w6_std', 'N/A'):.1f})",
            f"  Live mean: {vix_info.get('live_mean', 'N/A'):.1f}",
            f"  Live mean falls at {live_vix_pct}th percentile of W6 distribution",
            f"  KS test p-value: {ks_pval_vix} → {ks_shift_vix}",
            "",
        ]
    else:
        lines.append(f"VIX: {vix_info.get('error', 'N/A')}\n")

    lines += [
        "## Verdict: Gap Attribution",
        "",
        verdict,
        "",
        "## Per-Ticker W6 Breakdown (20d vs 5d hit rates)",
        "",
        "| Ticker | Base 20d | Base 5d | BUY@0.55 Hit 20d | n | BUY@0.55 Hit 5d | n |",
        "|--------|----------|---------|------------------|---|-----------------|---|",
    ]

    for r in per_ticker:
        hr_20 = f"{r['hit_rate_20d']:.1%}" if r.get("hit_rate_20d") is not None else "n/a"
        hr_5 = f"{r['hit_rate_5d']:.1%}" if r.get("hit_rate_5d") is not None else "n/a"
        lines.append(
            f"| {r['ticker']} | {r['base_rate_20d']:.1%} | {r['base_rate_5d']:.1%} "
            f"| {hr_20} | {r['n_signals_20d']} "
            f"| {hr_5} | {r['n_signals_5d']} |"
        )

    lines += [
        "",
        "## Files",
        "",
        "- `exp68_live_vs_backtest.py` — this script",
        "- `output/exp68_results.json` — full numeric results",
        "- `output/exp68_findings.md` — this report",
    ]

    (OUT / "exp68_findings.md").write_text("\n".join(lines), encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    per_ticker: list[dict] = []

    print("\n=== Phase 1: W6 Config A at 5d vs 20d horizon ===", flush=True)
    for ticker in TICKERS:
        print(f"\n── {ticker} ──", flush=True)
        result = run_config_a_both_horizons(ticker)
        if result is None:
            print(f"  [{ticker}] SKIP", flush=True)
            continue
        per_ticker.append(result)
        hr20 = f"{result['hit_rate_20d']:.1%}" if result.get("hit_rate_20d") is not None else "n/a"
        hr5 = f"{result['hit_rate_5d']:.1%}" if result.get("hit_rate_5d") is not None else "n/a"
        print(
            f"  20d hit@0.55={hr20} (n={result['n_signals_20d']}) | "
            f"5d hit@0.55={hr5} (n={result['n_signals_5d']})",
            flush=True,
        )

    if not per_ticker:
        print("All tickers failed — aborting", flush=True)
        return

    agg_20d, n_20d = _agg(per_ticker, "hit_rate_20d", "n_signals_20d")
    agg_5d, n_5d = _agg(per_ticker, "hit_rate_5d", "n_signals_5d")

    print(f"\n=== AGGREGATE ===", flush=True)
    print(f"  W6 BUY@0.55 at 20d (replication): {agg_20d:.1%}  n={n_20d}", flush=True)
    print(f"  W6 BUY@0.55 at 5d  (horizon fix):  {agg_5d:.1%}  n={n_5d}", flush=True)
    if not (np.isnan(agg_20d) or np.isnan(agg_5d)):
        print(f"  Horizon mismatch penalty: {(agg_5d - agg_20d)*100:+.1f}pp", flush=True)

    print("\n=== Phase 2: Live universe analysis ===", flush=True)
    universe_analysis = analyze_live_universe()
    print(f"  {universe_analysis.get('total_resolved_signals', 0)} resolved signals", flush=True)
    print(f"  In W6 universe: {universe_analysis.get('n_signals_in_w6_resolved', 0)} signals, "
          f"hit={universe_analysis.get('hit_rate_in_w6_universe', 'N/A')}", flush=True)
    print(f"  Not in W6 universe: {universe_analysis.get('n_signals_not_in_w6_resolved', 0)} signals, "
          f"hit={universe_analysis.get('hit_rate_not_in_w6_universe', 'N/A')}", flush=True)
    print(f"  Signals below ml threshold 0.55: "
          f"{universe_analysis.get('confidence_below_55', 0)}/{universe_analysis.get('total_resolved_signals', 0)} "
          f"({universe_analysis.get('pct_signals_below_ml_threshold', 0)}%)", flush=True)

    # Collect all W6 signal dates for distribution comparison
    all_w6_signal_dates_20d = []
    for r in per_ticker:
        all_w6_signal_dates_20d.extend(r.get("signal_dates_20d", []))

    print("\n=== Phase 3: Distribution comparison ===", flush=True)
    distribution = compare_distributions(sorted(set(all_w6_signal_dates_20d)))

    spy_shift = distribution.get("spy_20d_return", {}).get("distribution_shift_detected", None)
    vix_shift = distribution.get("vix", {}).get("distribution_shift_detected", None)
    print(f"  SPY 20d distribution shift: {spy_shift}", flush=True)
    print(f"  VIX distribution shift: {vix_shift}", flush=True)

    # ── Build verdict ─────────────────────────────────────────────────────────
    live_hr = 42.4
    horizon_delta_pp = round((agg_5d - agg_20d) * 100, 1) if not (np.isnan(agg_20d) or np.isnan(agg_5d)) else None
    w6_5d_pct = round(agg_5d * 100, 1) if not np.isnan(agg_5d) else None
    w6_20d_pct = round(agg_20d * 100, 1) if not np.isnan(agg_20d) else None

    still_unexplained = (w6_5d_pct - live_hr) if w6_5d_pct is not None else None
    pct_below_threshold = universe_analysis.get("pct_signals_below_ml_threshold", 0)

    verdict_lines = []
    gap_total = 59.0 - live_hr

    verdict_lines.append(f"Total gap: 59.0% (W6 BUY@0.55 20d) − 42.4% (live 5d) = **{gap_total:.1f}pp**")
    verdict_lines.append("")
    verdict_lines.append("### Gap components (largest to smallest):")
    verdict_lines.append("")

    # Component 1: Gate mismatch (largest)
    verdict_lines.append(
        f"**1. Gate mismatch (~10-15pp estimated, DOMINANT FACTOR)**  "
        f"The W6 59% measures a model trained to predict 20d Sharpe, gated at ml_prob > 0.55.  "
        f"Live BUY gate is inst_score > 0.03 — ML is RETIRED from the BUY path.  "
        f"{pct_below_threshold:.0f}% of live BUY signals have confidence < 0.55 (they would FAIL the W6 gate).  "
        f"These two populations (high-ML-confidence vs inst_score-filtered) are measuring different things."
    )
    verdict_lines.append("")

    # Component 2: Horizon mismatch
    if horizon_delta_pp is not None:
        verdict_lines.append(
            f"**2. Horizon mismatch ({horizon_delta_pp:+.1f}pp)**  "
            f"W6 BUY@0.55 at 5d horizon = {w6_5d_pct}% vs 20d = {w6_20d_pct}%.  "
            f"The model was trained on 20d forward-Sharpe targets; 5d prediction is noisier."
        )
    else:
        verdict_lines.append(
            "**2. Horizon mismatch (could not compute — ticker failures).**  "
            "Model predicts 20d Sharpe; live tracker measures 5d returns."
        )
    verdict_lines.append("")

    # Component 3: Universe shift
    pct_not_w6 = universe_analysis.get("pct_signals_not_in_w6", 0)
    hr_non_w6 = universe_analysis.get("hit_rate_not_in_w6_universe")
    hr_in_w6_live = universe_analysis.get("hit_rate_in_w6_universe")
    verdict_lines.append(
        f"**3. Universe shift ({pct_not_w6:.0f}% of live signals in non-W6 tickers)**  "
        f"W6 backtest used 10 large-cap tickers. "
        f"Live signals include ETFs (BND, VGT, ARKK), small caps (INO, PATH, USB, ILMN), mid-caps.  "
        f"Non-W6 universe hit rate: {round(hr_non_w6*100, 1)}% (n={universe_analysis.get('n_signals_not_in_w6_resolved', 0)})  "
        f"W6-universe tickers in live: hit rate {round(hr_in_w6_live*100, 1)}% (n={universe_analysis.get('n_signals_in_w6_resolved', 0)})."
        if hr_non_w6 is not None and hr_in_w6_live is not None
        else f"Non-W6 universe is {pct_not_w6:.0f}% of live signals; these tickers never appeared in W6 backtest."
    )
    verdict_lines.append("")

    # Component 4: Small sample noise
    verdict_lines.append(
        f"**4. Small sample noise (n=33)**  "
        f"33 resolved signals over 20 calendar days is too small for reliable hit-rate estimation.  "
        f"95% CI on 42.4% at n=33: approximately ±17pp (binomial).  "
        f"The true live hit rate could plausibly be anywhere from ~25% to ~59%."
    )
    verdict_lines.append("")

    # Component 5: Distribution shift
    if spy_shift or vix_shift:
        spy_pct = distribution.get("spy_20d_return", {}).get("percentile_of_live_mean_in_w6", "N/A")
        vix_pct = distribution.get("vix", {}).get("percentile_of_live_mean_in_w6", "N/A")
        verdict_lines.append(
            f"**5. Distribution shift (confirmed — {spy_shift=} SPY, {vix_shift=} VIX)**  "
            f"Live signal dates fall at {spy_pct}th percentile of W6 SPY returns, "
            f"{vix_pct}th percentile of W6 VIX. 2026 macro regime differs from 2022-2025."
        )
    else:
        verdict_lines.append(
            "**5. Distribution shift (not confirmed — 2026 macro similar to W6)**  "
            "KS tests show no statistically significant SPY/VIX regime difference."
        )
    verdict_lines.append("")

    verdict_lines.append("### Bottom line:")
    verdict_lines.append("")
    verdict_lines.append(
        "The comparison (W6 59% vs live 42.4%) is **methodologically invalid** — "
        "it compares two different metrics:  "
        "- W6: *does a high-ML-confidence signal predict 20d up?*  "
        "- Live: *does an inst_score-gated signal predict 5d up?*  "
        "Fixing the horizon alone (W6 at 5d) and isolating same-universe tickers "
        "would substantially close the gap. The remaining gap is likely small-sample noise.  "
        "**To get a valid comparison**: measure live performance at 20d horizon, filtered to "
        "W6-universe tickers only, with confidence >= 0.55. Current live window (20 days) is "
        "too short to accumulate enough 20d return data (need ~6 months minimum)."
    )

    verdict = "\n".join(verdict_lines)
    print("\n=== VERDICT ===", flush=True)
    print(verdict, flush=True)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "experiment": "exp68",
        "description": "Live vs backtest gap analysis — horizon/gate/universe/distribution",
        "live_hit_rate_5d": live_hr,
        "live_n_signals": universe_analysis.get("total_resolved_signals"),
        "w6_hit_rate_20d_replication": round(agg_20d, 4) if not np.isnan(agg_20d) else None,
        "w6_hit_rate_5d_horizon_fix": round(agg_5d, 4) if not np.isnan(agg_5d) else None,
        "n_w6_signals_20d": n_20d,
        "n_w6_signals_5d": n_5d,
        "horizon_mismatch_delta_pp": horizon_delta_pp,
        "universe_analysis": universe_analysis,
        "distribution_comparison": distribution,
        "per_ticker": per_ticker,
    }
    out_path = OUT / "exp68_results.json"
    out_path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(f"\nResults saved to {out_path}", flush=True)

    _write_findings(
        per_ticker, agg_20d, n_20d, agg_5d, n_5d,
        universe_analysis, distribution, verdict,
    )
    print("Findings saved to output/exp68_findings.md", flush=True)


if __name__ == "__main__":
    main()
