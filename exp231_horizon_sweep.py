"""
exp231 — Label-horizon sweep on the CURRENT pipeline.

20d was promoted (exp43, 2026-05-16) as the production forward-Sharpe target
horizon, replacing 5d (unforecastable per signal_backtest 47.7%). This re-runs
the horizon question on the current pipeline / V4-era data to confirm 20d is
still optimal vs {5,10,15,20,30,40}d.

Protocol (mirrors exp226 so numbers are comparable to the 58.9% ceiling):
  - per-ticker GBM on data_pipeline.compute_features(horizon=H)
  - target = top-half of rolling-252d forward-H-day risk-adjusted Sharpe
  - PurgedTimeSeriesSplit embargo SCALED to horizon (embargo = H) — used for the
    purge trim between train and test (last H rows of every matrix dropped so a
    train-block target never peeks into the test window).
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - metric: N-weighted BUY@0.55 hit-rate + AUC across the 10-ticker subset
  - W3 OOS (2019-04-01..2022-04-01) run for 20d baseline + the best W6 horizon.

VERDICT: confirm 20d, OR propose a new horizon ONLY if it beats 20d on W6 AND W3
  (BUY@0.55 hit) by >= LIFT_TOL.

Run: .venv/Scripts/python.exe exp231_horizon_sweep.py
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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]
HORIZONS = [5, 10, 15, 20, 30, 40]
BASELINE_H = 20

WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42
LIFT_TOL = 0.005  # a new horizon must beat 20d by >= this on BOTH W6 and W3

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Data helpers (mirror exp226) ─────────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None


def build_matrix(raw: pd.DataFrame, window_start: str, horizon: int) -> pd.DataFrame | None:
    """Build feature matrix at a given horizon; drop the last `horizon` rows so a
    train-block forward-target can never bleed into the next (test) window."""
    try:
        feat = compute_features(raw, horizon=horizon)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > horizon:
        feat = feat.iloc[:-horizon]
    feat = feat.dropna()
    if len(feat) < 80:
        return None
    return feat


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    m55 = probs >= 0.55
    n55 = int(m55.sum())
    hit55 = float(y_true[m55].mean()) if n55 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


def fit_gbm(Xtr, ytr, Xte):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    return gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]


def agg_hit55(per_ticker: dict) -> tuple[float | None, int]:
    tc, tn = 0.0, 0
    for m in per_ticker.values():
        h, n = m.get("buy_hit_55"), m.get("buy_n_55", 0)
        if h is not None and n > 0:
            tc += h * n
            tn += n
    return (round(tc / tn, 4) if tn else None), tn


def agg_auc(per_ticker: dict) -> float | None:
    vals, ns = [], []
    for m in per_ticker.values():
        if m.get("auc") is not None:
            vals.append(m["auc"] * m["n_total"])
            ns.append(m["n_total"])
    return round(sum(vals) / sum(ns), 4) if ns else None


def eval_window(win_start: str, win_end: str, horizon: int, raw_cache: dict) -> dict:
    """Train (12yr before win_start) -> test on [win_start, win_end] at `horizon`."""
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    per: dict[str, dict] = {}
    for tk in TICKERS:
        key_tr = (tk, train_start, win_start)
        key_te = (tk, win_start, win_end)
        raw_tr = raw_cache.get(key_tr) if key_tr in raw_cache else raw_cache.setdefault(key_tr, _fetch_raw(tk, train_start, win_start))
        raw_te = raw_cache.get(key_te) if key_te in raw_cache else raw_cache.setdefault(key_te, _fetch_raw(tk, win_start, win_end))
        if raw_tr is None or raw_te is None:
            continue
        df_tr = build_matrix(raw_tr, train_start, horizon)
        df_te = build_matrix(raw_te, win_start, horizon)
        if df_tr is None or df_te is None:
            continue
        cols = [c for c in feature_cols(df_tr) if c in df_te.columns]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20 or len(np.unique(y_tr)) < 2:
            continue
        p = fit_gbm(df_tr[cols].to_numpy(np.float64), y_tr, df_te[cols].to_numpy(np.float64))
        per[tk] = metrics(y_te, p)
    hit, n = agg_hit55(per)
    return {"per_ticker": per, "agg_hit55": hit, "agg_buy_n": n, "agg_auc": agg_auc(per)}


def main():
    print(f"{'='*66}\nexp231 horizon sweep — W6 {W6_START}..{W6_END}, {LOOKBACK_YEARS}yr train\n{'='*66}", flush=True)
    raw_cache: dict = {}
    results = {"config": {"tickers": TICKERS, "horizons": HORIZONS, "lookback_years": LOOKBACK_YEARS,
                          "W6": [W6_START, W6_END], "W3": [W3_START, W3_END], "baseline_h": BASELINE_H},
               "w6": {}, "w3": {}}

    # ── W6 sweep across all horizons ──
    for h in HORIZONS:
        r = eval_window(W6_START, W6_END, h, raw_cache)
        results["w6"][str(h)] = r
        tag = " <-- baseline" if h == BASELINE_H else ""
        print(f"[W6 h={h:>2}] BUY@.55 hit={r['agg_hit55']} (n={r['agg_buy_n']})  AUC={r['agg_auc']}{tag}", flush=True)

    # ── pick best W6 horizon by hit (tie-break: AUC) ──
    def w6key(h):
        r = results["w6"][str(h)]
        return (r["agg_hit55"] or 0, r["agg_auc"] or 0)
    best_h = max(HORIZONS, key=w6key)
    base_w6 = results["w6"][str(BASELINE_H)]["agg_hit55"] or 0
    best_w6 = results["w6"][str(best_h)]["agg_hit55"] or 0
    print(f"\nbest W6 horizon = {best_h} (hit={best_w6}) vs 20d baseline (hit={base_w6})", flush=True)

    # ── W3 OOS for baseline + best ──
    w3_horizons = sorted({BASELINE_H, best_h})
    for h in w3_horizons:
        r = eval_window(W3_START, W3_END, h, raw_cache)
        results["w3"][str(h)] = r
        print(f"[W3 h={h:>2}] BUY@.55 hit={r['agg_hit55']} (n={r['agg_buy_n']})  AUC={r['agg_auc']}", flush=True)

    # ── verdict ──
    base_w3 = results["w3"].get(str(BASELINE_H), {}).get("agg_hit55") or 0
    best_w3 = results["w3"].get(str(best_h), {}).get("agg_hit55") or 0
    if best_h == BASELINE_H:
        verdict = "20d-CONFIRMED"
        reason = "20d is the W6 winner."
    elif (best_w6 - base_w6) >= LIFT_TOL and (best_w3 - base_w3) >= LIFT_TOL:
        verdict = f"CHANGE-to-{best_h}d"
        reason = (f"{best_h}d beats 20d on BOTH W6 (+{best_w6-base_w6:.4f}) and "
                  f"W3 (+{best_w3-base_w3:.4f}).")
    else:
        verdict = "20d-CONFIRMED"
        reason = (f"{best_h}d won W6 (+{best_w6-base_w6:.4f}) but FAILED W3 OOS "
                  f"(Δ={best_w3-base_w3:+.4f} < {LIFT_TOL}) — W6 win is not robust.")

    results["verdict"] = {"verdict": verdict, "best_h": best_h, "reason": reason,
                          "w6": {"baseline": base_w6, "best": best_w6},
                          "w3": {"baseline": base_w3, "best": best_w3}}
    print(f"\nVERDICT: {verdict}\n  {reason}", flush=True)

    (OUT / "exp231_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote output/exp231_results.json", flush=True)
    return results


if __name__ == "__main__":
    main()
