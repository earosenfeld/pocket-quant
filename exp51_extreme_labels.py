"""
exp51 — Extreme-label target: top/bottom quintile vs median binary.

Hypothesis: the rolling-median binary label has lots of noise near the 50%
boundary. Training only on clear winners (top-20%) vs losers (bottom-20%)
and dropping the ambiguous middle 60% should sharpen BUY precision.

Method:
- Same 14 tickers as exp41/exp46, horizon=20d forward Sharpe
- Quintile label: rolling 252d window, label=1 for top-20%, label=0 for
  bottom-20%, drop rows in quintiles 2-4 (middle ~60%)
- GBM per ticker, PurgedTimeSeriesSplit n_splits=4, embargo=20
- Evaluate W5 (2019-04-01..2022-04-01) and W6 (2022-04-01..2025-04-01)
- Report: BUY precision @0.55 and @0.60, n_trades vs baseline
- SHIP if W6 BUY@0.55 precision > 62%

Run: .venv/Scripts/python.exe exp51_extreme_labels.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns, FORWARD_HORIZON_DAYS
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

HORIZON = 20
WARMUP_MONTHS = 14

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

N_SPLITS_CV = 4
EMBARGO_DAYS = 20
RANDOM_STATE = 42
TEST_FRACTION = 0.20

# Consensus GBM params from exp46 (aggregated across 14 tickers)
GBM_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

# Baseline BUY@0.55 n_trades from exp41 (W5 20d n_test=2011, W6 20d n_test=1991)
# Used to compute trade-count reduction
BASELINE_NTRADES = {"W5": 846, "W6": 474}
BASELINE_PREC = {"W5": 0.420, "W6": 0.589}


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def apply_extreme_label(feat: pd.DataFrame, q_low: float = 0.20, q_high: float = 0.80) -> pd.DataFrame:
    """Replace median-binary Target with extreme quintile label.

    Rows in the middle (quintile 2-4) are dropped. Returns a copy with
    only top-20% (label=1) and bottom-20% (label=0) rows.
    """
    fwd_sharpe = feat["_fwd_sharpe"]
    rolling_q_low = fwd_sharpe.rolling(252, min_periods=60).quantile(q_low)
    rolling_q_high = fwd_sharpe.rolling(252, min_periods=60).quantile(q_high)

    target = np.where(
        fwd_sharpe > rolling_q_high, 1.0,
        np.where(fwd_sharpe < rolling_q_low, 0.0, np.nan)
    )
    result = feat.copy()
    result["Target"] = target
    result = result.dropna(subset=["Target"])
    result["Target"] = result["Target"].astype(int)
    return result


def evaluate_ticker(tk: str, window: str) -> dict | None:
    ws, we = WINDOWS[window]
    fetch_start = _warmup_start(ws)
    try:
        raw = fetch_ohlcv(tk, fetch_start, we, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"    [{tk}] {window} skipped: {e}", flush=True)
        return None

    # Restrict to window and drop last horizon rows (forward return not observable)
    feat = feat[feat.index >= pd.Timestamp(ws)]
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]

    # Apply extreme-quintile labeling (drops middle 60%)
    feat = apply_extreme_label(feat)
    if len(feat) < 80:
        print(f"    [{tk}] {window} too few rows after extreme labeling ({len(feat)})", flush=True)
        return None

    feat_cols = [c for c in get_feature_columns(feat)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                 and not c.startswith("cluster")]
    X = feat[feat_cols].to_numpy(dtype=np.float64)
    y = feat["Target"].to_numpy(dtype=np.float64)

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr_raw, Xte_raw = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    if len(Xtr_raw) < 40 or len(Xte_raw) < 10:
        return None

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    # Train calibrated GBM with PurgedTimeSeriesSplit CV
    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    base_gbm = GradientBoostingClassifier(**GBM_PARAMS)
    # Calibrate on cross-val folds for well-calibrated probabilities
    try:
        clf = CalibratedClassifierCV(base_gbm, cv=tscv, method="isotonic")
        clf.fit(Xtr, ytr)
    except Exception:
        # Fallback: uncalibrated if calibration fails (e.g. too few samples per fold)
        clf = GradientBoostingClassifier(**GBM_PARAMS)
        clf.fit(Xtr, ytr)

    preds = clf.predict_proba(Xte)[:, 1]

    holdout_auc = float(roc_auc_score(yte, preds)) if len(np.unique(yte)) > 1 else float("nan")

    return {
        "ticker": tk,
        "window": window,
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "base_rate": round(float(yte.mean()), 4),
        "holdout_auc": round(holdout_auc, 4) if not np.isnan(holdout_auc) else None,
        "preds": preds.tolist(),
        "yte": yte.tolist(),
    }


def pool_window_results(ticker_results: list[dict]) -> dict:
    """Pool all tickers' test predictions to compute window-level precision."""
    all_preds = np.concatenate([np.array(r["preds"]) for r in ticker_results])
    all_yte = np.concatenate([np.array(r["yte"]) for r in ticker_results])
    total_rows = sum(r["n_test"] for r in ticker_results)

    def buy_hit(thresh: float) -> tuple:
        mask = all_preds >= thresh
        n = int(mask.sum())
        hit = float(all_yte[mask].mean()) if n > 0 else float("nan")
        return hit, n

    hit55, n55 = buy_hit(0.55)
    hit60, n60 = buy_hit(0.60)
    auc_vals = [r["holdout_auc"] for r in ticker_results if r["holdout_auc"] is not None]
    mean_auc = round(float(np.mean(auc_vals)), 4) if auc_vals else None

    return {
        "n_tickers": len(ticker_results),
        "total_test_rows": total_rows,
        "mean_holdout_auc": mean_auc,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "buy_hit_60": round(hit60, 4) if not np.isnan(hit60) else None,
        "buy_n_60": n60,
    }


def run() -> dict:
    results = {}
    for window in WINDOWS:
        print(f"\n=== {window} ===", flush=True)
        ticker_results = []
        for tk in TICKERS:
            r = evaluate_ticker(tk, window)
            if r is not None:
                print(f"  [{tk}] n_test={r['n_test']} auc={r['holdout_auc']}", flush=True)
                ticker_results.append(r)
        if ticker_results:
            pooled = pool_window_results(ticker_results)
            results[window] = pooled
            print(f"  POOLED: BUY@0.55={pooled['buy_hit_55']} (n={pooled['buy_n_55']}) "
                  f"BUY@0.60={pooled['buy_hit_60']} (n={pooled['buy_n_60']}) "
                  f"AUC={pooled['mean_holdout_auc']}", flush=True)
        else:
            print(f"  {window}: no usable tickers", flush=True)
    return results


def verdict(results: dict) -> tuple[str, str]:
    w6 = results.get("W6", {})
    hit55 = w6.get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP", "W6 results unavailable"
    if hit55 > 0.62:
        v = "SHIP"
        reason = f"W6 BUY@0.55={hit55:.3f} > 62% threshold"
    elif hit55 > 0.58:
        v = "PARK"
        reason = f"W6 BUY@0.55={hit55:.3f} above baseline 58.9% but below 62% SHIP bar"
    else:
        v = "NO-SHIP"
        reason = f"W6 BUY@0.55={hit55:.3f} does not beat baseline 58.9%"
    return v, reason


def write_findings(results: dict, v: str, reason: str) -> None:
    w5 = results.get("W5", {})
    w6 = results.get("W6", {})

    base_n_w5 = BASELINE_NTRADES["W5"]
    base_n_w6 = BASELINE_NTRADES["W6"]
    n55_w5 = w5.get("buy_n_55", 0)
    n55_w6 = w6.get("buy_n_55", 0)
    reduction_w5 = round((1 - n55_w5 / base_n_w5) * 100, 1) if base_n_w5 else None
    reduction_w6 = round((1 - n55_w6 / base_n_w6) * 100, 1) if base_n_w6 else None

    lines = [
        "# exp51 — Extreme-Label Target (Top/Bottom Quintile vs Median Binary)",
        "",
        f"**VERDICT: {v}** — {reason}",
        "",
        "## Hypothesis",
        "",
        "The rolling-median binary label has noise near the 50% boundary. Training",
        "only on clear winners (top-20% forward-Sharpe quintile, label=1) vs clear",
        "losers (bottom-20%, label=0), dropping the middle 60%, should improve BUY",
        "precision at the 0.55 threshold.",
        "",
        "## Method",
        "",
        "- 14 tickers (INTC/AMD/NVDA/MSFT/AMZN/META/GOOGL/AAPL/JNJ/KO/DIS/JPM/XOM/WMT)",
        "- Horizon: 20d forward Sharpe (production default from exp43)",
        "- Quintile boundaries: rolling 252d window (min 60 obs), Q20 and Q80",
        "- Middle 60% dropped; remaining ~40% of rows used for training/eval",
        "- GBM (n_estimators=200, max_depth=3, lr=0.1, min_samples_leaf=15), calibrated isotonic",
        "- PurgedTimeSeriesSplit(n_splits=4, embargo=20), 80/20 train/test per ticker per window",
        "- Pooled test predictions across tickers for window-level precision",
        "",
        "## Results",
        "",
        "| Window | Tickers | Total test rows | BUY@0.55 prec | BUY@0.55 n | BUY@0.60 prec | BUY@0.60 n | Mean AUC |",
        "|---|---|---|---|---|---|---|---|",
        f"| W5 | {w5.get('n_tickers', 0)} | {w5.get('total_test_rows', 0)} "
        f"| {w5.get('buy_hit_55', 'N/A')} | {w5.get('buy_n_55', 0)} "
        f"| {w5.get('buy_hit_60', 'N/A')} | {w5.get('buy_n_60', 0)} "
        f"| {w5.get('mean_holdout_auc', 'N/A')} |",
        f"| W6 | {w6.get('n_tickers', 0)} | {w6.get('total_test_rows', 0)} "
        f"| {w6.get('buy_hit_55', 'N/A')} | {w6.get('buy_n_55', 0)} "
        f"| {w6.get('buy_hit_60', 'N/A')} | {w6.get('buy_n_60', 0)} "
        f"| {w6.get('mean_holdout_auc', 'N/A')} |",
        "",
        "## Trade Count vs Baseline (exp41 per-ticker 20d)",
        "",
        f"| Window | Baseline BUY@0.55 n | Extreme-label BUY@0.55 n | Reduction |",
        f"|---|---|---|---|",
        f"| W5 | {base_n_w5} | {n55_w5} | {reduction_w5}% |",
        f"| W6 | {base_n_w6} | {n55_w6} | {reduction_w6}% |",
        "",
        "## Verdict Rule",
        "",
        "- SHIP if W6 BUY@0.55 > 62%",
        "- PARK if W6 BUY@0.55 > 58.9% (beats baseline) but <= 62%",
        "- NO-SHIP if W6 BUY@0.55 <= 58.9%",
        "",
        f"**{v}: {reason}**",
        "",
        "## Notes",
        "",
        "- Baseline comparison: exp41 pooled RF+XGB 20d W6 BUY@0.55 = 58.9% (n=474)",
        "- Extreme labeling reduces dataset size by ~60%, creating a cleaner but smaller signal",
        "- Middle 60% drop reduces total observable trades in production — tradeoff vs precision",
    ]

    (OUT / "exp51_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp51_results.json").write_text(
        json.dumps({"results": results, "verdict": v, "reason": reason,
                    "baseline": {"prec": BASELINE_PREC, "n_trades": BASELINE_NTRADES}},
                   indent=2),
        encoding="utf-8"
    )
    print(f"\nFindings: {OUT / 'exp51_findings.md'}", flush=True)


def main() -> None:
    print("exp51 — Extreme-Label Target (quintile vs median binary)", flush=True)
    print(f"Tickers: {len(TICKERS)}, Horizon: {HORIZON}d, Quintile: 20/80", flush=True)
    results = run()
    v, reason = verdict(results)
    write_findings(results, v, reason)
    w6 = results.get("W6", {})
    print(f"\nVERDICT: {v} — {reason}", flush=True)
    print(f"W6 BUY@0.55={w6.get('buy_hit_55')} (n={w6.get('buy_n_55')}) "
          f"BUY@0.60={w6.get('buy_hit_60')} (n={w6.get('buy_n_60')})", flush=True)
    print(f"Baseline W6 BUY@0.55=0.589 (n=474) from exp41", flush=True)


if __name__ == "__main__":
    main()
