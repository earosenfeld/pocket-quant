"""
exp64 — Per-regime model specialization for per-ticker 20d GBM.

Hypothesis: training separate BULL/NEUTRAL/BEAR specialist models, then
routing at inference via the classify_regime function, captures regime-
conditional alpha that a single cross-regime model averages away.

This is structurally different from exp62 (which added regime as a feature
to a pooled model). Here each specialist model has its own learned patterns
for its subset of the training data.

Method:
- 5 tickers: NVDA, AAPL, MSFT, GOOGL, AMZN
- Horizon: 20d (production default)
- Train period: 2012-01-01 to 2022-04-01 (before W6)
- W6 holdout: 2022-04-01 to 2025-04-01
- Regime labels: precomputed daily via classify_regime(lookback=63) on SPY history
- Partitions: BULL=BULL_CALM+BULL_VOLATILE, NEUTRAL, BEAR=BEAR_GRINDING+BEAR_CRISIS
- Minimum 300 rows per partition to train; else fall back to general model
- Routing: at each W6 test date, classify regime from SPY history up to that date

Run: .venv/Scripts/python.exe exp64_regime_specialist.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import joblib
import yfinance as yf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from clustering import classify_regime

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN"]

HORIZON = 20
# Fetch from 2012 so we have enough warmup for classify_regime (63d) and
# SMA_200 / rolling-252d median (WARMUP_MONTHS=14)
FETCH_START = "2011-09-01"   # buffer before TRAIN_START
TRAIN_START = "2012-01-01"
TRAIN_END = "2022-04-01"     # exclusive: W6 test starts here
W6_START = "2022-04-01"
W6_END = "2025-04-01"
SPY_FETCH_START = "2011-09-01"  # same buffer for vol-percentile warmup

MIN_REGIME_SAMPLES = 300
BUY_THRESHOLD = 0.55

GBM_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    subsample=1.0,
    random_state=42,
)

REGIME_GROUPS = {
    "BULL": {"BULL_CALM", "BULL_VOLATILE"},
    "NEUTRAL": {"NEUTRAL"},
    "BEAR": {"BEAR_GRINDING", "BEAR_CRISIS"},
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_fred_t10y3m() -> pd.Series:
    cache = Path("output/fred_cache_T10Y3M.parquet")
    if cache.exists():
        try:
            df = pd.read_parquet(cache)
            col = "T10Y3M" if "T10Y3M" in df.columns else df.columns[0]
            s = df[col].dropna()
            s.index = pd.to_datetime(s.index)
            return s
        except Exception:
            pass
    return pd.Series(dtype=float)


def _fetch_spy_vix_yc(start: str, end: str):
    """Return (spy_returns, vix_series, yc_series) aligned to spy trading days."""
    spy_raw = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
    if spy_raw.empty:
        raise RuntimeError("SPY download failed")
    spy_close = spy_raw["Close"].squeeze().dropna()
    spy_returns = spy_close.pct_change().dropna()

    vix_raw = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)
    vix_series = vix_raw["Close"].squeeze().dropna() if not vix_raw.empty else pd.Series(dtype=float)

    yc_series = _load_fred_t10y3m()

    # Reindex ancillary series to spy trading days
    if not vix_series.empty:
        vix_aligned = vix_series.reindex(spy_returns.index).ffill().bfill()
    else:
        vix_aligned = pd.Series(np.full(len(spy_returns), 0.02), index=spy_returns.index)

    if not yc_series.empty:
        yc_aligned = yc_series.reindex(spy_returns.index).ffill().bfill()
    else:
        yc_aligned = pd.Series(np.full(len(spy_returns), 0.5), index=spy_returns.index)

    return spy_returns, vix_aligned, yc_aligned


def build_regime_series(spy_returns: pd.Series, vix_aligned: pd.Series, yc_aligned: pd.Series) -> pd.Series:
    """Compute daily regime label for every SPY trading date (PIT-safe lookback)."""
    regimes = {}
    idx = spy_returns.index
    for i in range(len(idx)):
        r_sub = spy_returns.iloc[: i + 1]
        v_sub = vix_aligned.iloc[: i + 1]
        y_sub = yc_aligned.iloc[: i + 1]
        regime = classify_regime(r_sub, v_sub, y_sub)
        regimes[idx[i]] = regime
    return pd.Series(regimes)


# ---------------------------------------------------------------------------
# Per-ticker experiment
# ---------------------------------------------------------------------------

def run_ticker(ticker: str, regime_series: pd.Series) -> dict:
    print(f"  {ticker}: fetching data...", flush=True)
    try:
        raw = fetch_ohlcv(ticker, FETCH_START, W6_END, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  {ticker}: SKIP — {e}", flush=True)
        return {"ticker": ticker, "error": str(e)}

    feat_cols = [c for c in get_feature_columns(feat)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")]

    # Attach regime label — align by date
    regime_aligned = regime_series.reindex(feat.index).ffill().bfill()
    feat = feat.copy()
    feat["_regime"] = regime_aligned.values

    # Split train / test
    train_mask = (feat.index >= pd.Timestamp(TRAIN_START)) & (feat.index < pd.Timestamp(TRAIN_END))
    test_mask = (feat.index >= pd.Timestamp(W6_START)) & (feat.index < pd.Timestamp(W6_END))

    df_train = feat[train_mask].copy()
    df_test = feat[test_mask].copy()

    if len(df_train) < 500:
        print(f"  {ticker}: SKIP — insufficient training rows ({len(df_train)})", flush=True)
        return {"ticker": ticker, "error": f"only {len(df_train)} train rows"}

    # Drop last HORIZON rows from training to avoid lookahead
    if len(df_train) > HORIZON:
        df_train = df_train.iloc[:-HORIZON]

    X_train_raw = df_train[feat_cols].to_numpy(dtype=np.float64)
    y_train = df_train["Target"].to_numpy(dtype=np.int32)

    # Winsorize + scale (fit on training, apply to test)
    lo = np.percentile(X_train_raw, 1, axis=0)
    hi = np.percentile(X_train_raw, 99, axis=0)
    X_train_clipped = np.clip(X_train_raw, lo, hi)
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_clipped)

    X_test_raw = df_test[feat_cols].to_numpy(dtype=np.float64)
    X_test = scaler.transform(np.clip(X_test_raw, lo, hi))
    y_test = df_test["Target"].to_numpy(dtype=np.int32)

    # --- Train GENERAL model ---
    print(f"  {ticker}: training general model (n={len(X_train)})...", flush=True)
    general_clf = CalibratedClassifierCV(
        GradientBoostingClassifier(**GBM_PARAMS), cv=5, method="isotonic"
    )
    general_clf.fit(X_train, y_train)
    general_probs = general_clf.predict_proba(X_test)[:, 1]

    # --- Compute regime-partitioned training sets ---
    regime_stats = {}
    specialist_models: dict[str, object] = {}
    scalers: dict[str, object] = {}
    lo_hi: dict[str, tuple] = {}

    for regime_group, regime_set in REGIME_GROUPS.items():
        mask = df_train["_regime"].isin(regime_set)
        n = int(mask.sum())
        regime_stats[regime_group] = n

        if n < MIN_REGIME_SAMPLES:
            print(f"    {ticker}/{regime_group}: {n} samples < {MIN_REGIME_SAMPLES} → will use general", flush=True)
            continue

        X_r_raw = df_train.loc[mask, feat_cols].to_numpy(dtype=np.float64)
        y_r = df_train.loc[mask, "Target"].to_numpy(dtype=np.int32)

        # Fit fresh scaler on this partition
        lo_r = np.percentile(X_r_raw, 1, axis=0)
        hi_r = np.percentile(X_r_raw, 99, axis=0)
        scaler_r = RobustScaler()
        X_r = scaler_r.fit_transform(np.clip(X_r_raw, lo_r, hi_r))

        print(f"    {ticker}/{regime_group}: training specialist (n={n})...", flush=True)
        cv_splits = min(5, n // 100)
        if cv_splits < 2:
            cv_splits = 2
        clf_r = CalibratedClassifierCV(
            GradientBoostingClassifier(**GBM_PARAMS), cv=cv_splits, method="isotonic"
        )
        clf_r.fit(X_r, y_r)
        specialist_models[regime_group] = clf_r
        scalers[regime_group] = scaler_r
        lo_hi[regime_group] = (lo_r, hi_r)

    # --- Specialist routing at W6 inference ---
    specialist_probs = np.zeros(len(X_test))
    routing_info = []  # (date, regime, used_specialist)

    for i, (date, row) in enumerate(df_test.iterrows()):
        test_regime = row["_regime"]
        # Map raw regime to group
        used_group = None
        for grp, rset in REGIME_GROUPS.items():
            if test_regime in rset:
                used_group = grp
                break

        if used_group and used_group in specialist_models:
            # Use specialist
            x_raw = df_test.iloc[i][feat_cols].to_numpy(dtype=np.float64).reshape(1, -1)
            lo_r, hi_r = lo_hi[used_group]
            x_scaled = scalers[used_group].transform(np.clip(x_raw, lo_r, hi_r))
            specialist_probs[i] = specialist_models[used_group].predict_proba(x_scaled)[0, 1]
            routing_info.append((date, test_regime, used_group, True))
        else:
            # Fall back to general
            specialist_probs[i] = general_probs[i]
            routing_info.append((date, test_regime, used_group or "UNKNOWN", False))

    # --- Evaluate W6 BUY@0.55 ---
    def buy_hit_rate(probs, labels, threshold=BUY_THRESHOLD):
        mask = probs >= threshold
        if mask.sum() == 0:
            return 0.0, 0
        return float((labels[mask] == 1).mean()), int(mask.sum())

    specialist_hr, specialist_n = buy_hit_rate(specialist_probs, y_test)
    general_hr, general_n = buy_hit_rate(general_probs, y_test)

    # Per-regime breakdown
    routing_df = pd.DataFrame(routing_info, columns=["date", "regime", "group", "used_specialist"])
    routing_df["specialist_prob"] = specialist_probs
    routing_df["general_prob"] = general_probs
    routing_df["target"] = y_test

    per_regime_results = {}
    for grp in list(REGIME_GROUPS.keys()) + ["UNKNOWN"]:
        mask_grp = routing_df["group"] == grp
        if mask_grp.sum() == 0:
            continue
        g_sub = routing_df[mask_grp]
        spec_hr_g, spec_n_g = buy_hit_rate(
            g_sub["specialist_prob"].values, g_sub["target"].values
        )
        gen_hr_g, gen_n_g = buy_hit_rate(
            g_sub["general_prob"].values, g_sub["target"].values
        )
        per_regime_results[grp] = {
            "n_test_rows": int(mask_grp.sum()),
            "n_buy_signals_specialist": spec_n_g,
            "specialist_buy_hit": round(spec_hr_g, 4),
            "n_buy_signals_general": gen_n_g,
            "general_buy_hit": round(gen_hr_g, 4),
            "delta_pp": round((spec_hr_g - gen_hr_g) * 100, 2),
            "has_specialist": grp in specialist_models,
        }

    # AUC
    try:
        spec_auc = float(roc_auc_score(y_test, specialist_probs))
        gen_auc = float(roc_auc_score(y_test, general_probs))
    except Exception:
        spec_auc = gen_auc = float("nan")

    result = {
        "ticker": ticker,
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "regime_train_samples": regime_stats,
        "specialists_trained": list(specialist_models.keys()),
        "w6_buy_hit_specialist": round(specialist_hr, 4),
        "w6_buy_n_specialist": specialist_n,
        "w6_buy_hit_general": round(general_hr, 4),
        "w6_buy_n_general": general_n,
        "w6_auc_specialist": round(spec_auc, 4),
        "w6_auc_general": round(gen_auc, 4),
        "delta_buy_hit_pp": round((specialist_hr - general_hr) * 100, 2),
        "per_regime": per_regime_results,
    }

    # Save specialist models if they all beat baseline by >0pp
    if specialist_hr > general_hr:
        for grp, clf in specialist_models.items():
            model_path = MODELS_DIR / f"{ticker}_{grp.lower()}.joblib"
            joblib.dump({"model": clf, "scaler": scalers[grp], "lo": lo_hi[grp][0], "hi": lo_hi[grp][1]},
                        model_path)
            print(f"    Saved {model_path.name}", flush=True)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("exp64: fetching SPY / VIX / T10Y3M...", flush=True)
    spy_returns, vix_aligned, yc_aligned = _fetch_spy_vix_yc(SPY_FETCH_START, W6_END)
    print(f"  SPY rows: {len(spy_returns)}", flush=True)

    print("Building daily regime series (PIT-safe, may take ~60s)...", flush=True)
    regime_series = build_regime_series(spy_returns, vix_aligned, yc_aligned)

    # Summary of regimes across 2012-2025
    train_regimes = regime_series[
        (regime_series.index >= pd.Timestamp(TRAIN_START)) &
        (regime_series.index < pd.Timestamp(TRAIN_END))
    ]
    test_regimes = regime_series[
        (regime_series.index >= pd.Timestamp(W6_START)) &
        (regime_series.index < pd.Timestamp(W6_END))
    ]
    regime_counts_train = train_regimes.value_counts().to_dict()
    regime_counts_test = test_regimes.value_counts().to_dict()
    print(f"  Train regime distribution: {regime_counts_train}", flush=True)
    print(f"  Test  regime distribution: {regime_counts_test}", flush=True)

    results = []
    for ticker in TICKERS:
        print(f"\n--- {ticker} ---", flush=True)
        r = run_ticker(ticker, regime_series)
        results.append(r)
        if "error" not in r:
            print(
                f"  W6 BUY@0.55: specialist={r['w6_buy_hit_specialist']:.3f} (n={r['w6_buy_n_specialist']})"
                f" vs general={r['w6_buy_hit_general']:.3f} (n={r['w6_buy_n_general']})"
                f"  Δ={r['delta_buy_hit_pp']:+.1f}pp",
                flush=True,
            )

    # Aggregate W6 BUY@0.55 across all tickers
    valid = [r for r in results if "error" not in r and r["w6_buy_n_specialist"] > 0]
    if valid:
        total_specialist_correct = sum(
            r["w6_buy_hit_specialist"] * r["w6_buy_n_specialist"] for r in valid
        )
        total_specialist_n = sum(r["w6_buy_n_specialist"] for r in valid)
        agg_specialist = total_specialist_correct / total_specialist_n if total_specialist_n else 0.0

        total_general_correct = sum(
            r["w6_buy_hit_general"] * r["w6_buy_n_general"] for r in valid
        )
        total_general_n = sum(r["w6_buy_n_general"] for r in valid)
        agg_general = total_general_correct / total_general_n if total_general_n else 0.0
    else:
        agg_specialist = agg_general = 0.0
        total_specialist_n = total_general_n = 0

    # Verdict
    if agg_specialist > 0.600:
        verdict = "SHIP"
    elif agg_specialist > 0.590:
        verdict = "PARK"
    else:
        verdict = "NO-SHIP"

    summary = {
        "experiment": "exp64",
        "run_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "tickers": TICKERS,
        "w6_window": f"{W6_START} → {W6_END}",
        "aggregate_specialist_buy_hit": round(agg_specialist, 4),
        "aggregate_specialist_n": total_specialist_n,
        "aggregate_general_buy_hit": round(agg_general, 4),
        "aggregate_general_n": total_general_n,
        "aggregate_delta_pp": round((agg_specialist - agg_general) * 100, 2),
        "verdict": verdict,
        "regime_counts_train": regime_counts_train,
        "regime_counts_test": regime_counts_test,
        "per_ticker": results,
    }

    out_path = OUT / "exp64_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}", flush=True)

    # Print summary
    print("\n" + "=" * 60, flush=True)
    print("EXP64 SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"  Specialist aggregate W6 BUY@0.55: {agg_specialist:.4f} (n={total_specialist_n})", flush=True)
    print(f"  General   aggregate W6 BUY@0.55: {agg_general:.4f} (n={total_general_n})", flush=True)
    print(f"  Delta: {(agg_specialist - agg_general) * 100:+.2f}pp", flush=True)
    print(f"  VERDICT: {verdict}", flush=True)

    # Per-ticker table
    print("\nPer-ticker breakdown:", flush=True)
    for r in results:
        if "error" in r:
            print(f"  {r['ticker']}: ERROR — {r['error']}", flush=True)
        else:
            spec_trained = r.get("specialists_trained", [])
            print(
                f"  {r['ticker']}: spec={r['w6_buy_hit_specialist']:.3f}(n={r['w6_buy_n_specialist']})"
                f" gen={r['w6_buy_hit_general']:.3f}(n={r['w6_buy_n_general']})"
                f" Δ={r['delta_buy_hit_pp']:+.1f}pp specialists={spec_trained}",
                flush=True,
            )

    write_findings(summary)
    return summary


def write_findings(summary: dict) -> None:
    ticker_rows = []
    for r in summary["per_ticker"]:
        if "error" in r:
            ticker_rows.append(f"| {r['ticker']} | ERROR | — | — | — | — | — |")
            continue
        regime_train = r.get("regime_train_samples", {})
        spec_trained = ", ".join(r.get("specialists_trained", [])) or "none"
        ticker_rows.append(
            f"| {r['ticker']} | "
            f"BULL:{regime_train.get('BULL', 0)} NEUT:{regime_train.get('NEUTRAL', 0)} BEAR:{regime_train.get('BEAR', 0)} | "
            f"{spec_trained} | "
            f"{r['w6_buy_hit_specialist']:.3f} (n={r['w6_buy_n_specialist']}) | "
            f"{r['w6_buy_hit_general']:.3f} (n={r['w6_buy_n_general']}) | "
            f"{r['delta_buy_hit_pp']:+.1f}pp | "
            f"spec AUC {r['w6_auc_specialist']:.3f} |"
        )

    # Per-regime wins (>+3pp in any regime)
    notable_rows = []
    for r in summary["per_ticker"]:
        if "error" in r:
            continue
        for grp, rr in r.get("per_regime", {}).items():
            if rr.get("delta_pp", 0) > 3.0 and rr.get("has_specialist"):
                notable_rows.append(
                    f"- {r['ticker']}/{grp}: spec {rr['specialist_buy_hit']:.3f}"
                    f" vs gen {rr['general_buy_hit']:.3f}"
                    f" (+{rr['delta_pp']:.1f}pp, n_spec={rr['n_buy_signals_specialist']})"
                )

    rc_train = summary.get("regime_counts_train", {})
    rc_test = summary.get("regime_counts_test", {})

    findings = f"""# Exp64 — Per-Regime Model Specialization

_Run: {summary['run_date']}_

## Setup

- Tickers: {', '.join(summary['tickers'])}
- Horizon: 20d (production default)
- Train: {FETCH_START} → {TRAIN_END} (data window), restricted to {TRAIN_START} onward
- W6 holdout: {W6_START} → {W6_END}
- Regime partitions: BULL=(BULL_CALM+BULL_VOLATILE), NEUTRAL, BEAR=(BEAR_GRINDING+BEAR_CRISIS)
- Minimum samples per partition: {MIN_REGIME_SAMPLES}
- SHIP if aggregate W6 BUY@0.55 > 60.0%, PARK if 59.0-60.0%, NO-SHIP if <59.0%

## Regime Distribution

### Training period ({TRAIN_START}–{TRAIN_END})
| Regime | Days |
|---|---|
{chr(10).join(f"| {k} | {v} |" for k, v in sorted(rc_train.items()))}

### W6 test period ({W6_START}–{W6_END})
| Regime | Days |
|---|---|
{chr(10).join(f"| {k} | {v} |" for k, v in sorted(rc_test.items()))}

## Per-Ticker Results

| Ticker | Train samples (BULL/NEUT/BEAR) | Specialists trained | Specialist W6 BUY@0.55 | General W6 BUY@0.55 | Delta | Notes |
|---|---|---|---|---|---|---|
{chr(10).join(ticker_rows)}

## Aggregate W6 Results

| Model | BUY@0.55 hit rate | n signals |
|---|---|---|
| **Specialist routing** | **{summary['aggregate_specialist_buy_hit']:.4f}** | {summary['aggregate_specialist_n']} |
| General (baseline) | {summary['aggregate_general_buy_hit']:.4f} | {summary['aggregate_general_n']} |
| **Delta** | **{summary['aggregate_delta_pp']:+.2f}pp** | — |

## Notable Regime-Level Wins (>+3pp)

{chr(10).join(notable_rows) if notable_rows else "None — no regime showed >+3pp specialist advantage."}

## Verdict

**{summary['verdict']}** — aggregate W6 BUY@0.55 = {summary['aggregate_specialist_buy_hit']:.4f}
(baseline = {summary['aggregate_general_buy_hit']:.4f}, delta = {summary['aggregate_delta_pp']:+.2f}pp)

Threshold: SHIP >60.0%, PARK 59.0–60.0%, NO-SHIP <59.0%.

## Analysis

The per-regime specialist approach {"shows improvement over the single general model" if summary['aggregate_specialist_buy_hit'] > summary['aggregate_general_buy_hit'] else "does not outperform the single general model"}.

Key structural difference from exp62 (NO-SHIP, -4.8pp): exp62 added regime as a feature to a
pooled model — regime was the same value for all tickers on a given date, degrading
cross-sectional signal. Exp64 trains separate models per regime, giving each specialist
its own learned patterns for BULL/NEUTRAL/BEAR market conditions.

{"## Integration Plan (SHIP)" if summary['verdict'] == "SHIP" else ""}
{"Save specialist models as models/<ticker>_<regime_group>.joblib. Add a `predict_with_regime_routing(ticker, df, spy_returns, vix_series, yc_series)` function to a new `regime_specialist.py` module. Wire into runner.py as an opt-in alternative to the production GBM via `enable_regime_specialist=True` in BacktestConfig. DO NOT modify data_pipeline.py." if summary['verdict'] == "SHIP" else ""}
"""

    findings_path = OUT / "exp64_findings.md"
    with open(findings_path, "w", encoding="utf-8") as f:
        f.write(findings)
    print(f"Findings written to {findings_path}", flush=True)


if __name__ == "__main__":
    main()
