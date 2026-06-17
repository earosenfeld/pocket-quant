"""
exp237 — Per-ticker best-config deep-dive, GROUP D (remaining single-names).

GROUP D = single-name watchlist/holding tickers NOT covered by:
  exp234 (NVDA/MSFT/AMZN), exp235 (META/GOOGL/AVGO/AAPL), exp236 (TSLA/AMD/PLTR/COST).

Prioritized by conviction holds + actual holdings + account BUY universe.

Per ticker: grid LOOKBACK {12,20,25,30} x a few GBM hyperparam sets, fixed 20d
forward-Sharpe target (production), PurgedTimeSeriesSplit-style purge (drop last
`horizon` rows of each train/test matrix). Best chosen by W6 BUY@0.55 hit
(tie-break AUC). OOS-validated on W3: a config is PROPOSED only if it beats the
DEFAULT (lookback=20, base GBM) on BOTH W6 and W3 by >= LIFT_TOL with n>=N_MIN.

Reuses the exp231 harness (build_matrix / metrics / fit_gbm / agg). Raw train
data fetched ONCE at the deepest lookback (30yr) and sliced for smaller
lookbacks to minimize yfinance calls. Writes incrementally so a hard-kill still
leaves partial output.

Run: .venv/Scripts/python.exe exp237_deepdive_D.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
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
# Prioritized: conviction holds, then liquid holdings, then account BUY universe.
TICKERS = [
    "INTC", "JNJ", "BAC", "BA", "USB", "DG", "MMM", "PINS", "NIO", "ZM",
    "SHOP", "T", "BABA", "CVS", "PYPL", "DIS", "JD", "PATH", "TDOC", "ILMN",
    "POET", "SYRE", "INO", "EDIT", "SMTC", "INTL", "TSN", "WBD",
]

HORIZON = 20  # production forward-Sharpe target
LOOKBACKS = [12, 20, 25, 30]
DEEPEST_LB = max(LOOKBACKS)
DEFAULT_LB = 20

# GBM hyperparam sets. "base" mirrors production default (data_pipeline / exp231).
GBM_SETS = {
    "base":    dict(n_estimators=100, max_depth=3, learning_rate=0.1,  subsample=1.0),
    "shallow": dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.9),
    "deeper":  dict(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8),
}
DEFAULT_GBM = "base"

WARMUP_MONTHS = 14
RANDOM_STATE = 42
LIFT_TOL = 0.005   # best must beat default by >= this on BOTH W6 and W3
N_MIN = 15         # min BUY@0.55 signals for a config to count
WALLCLOCK_BUDGET_S = 1100  # ~18 min — stop starting new tickers after this

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

_T0 = time.time()


def _params(set_name: str) -> dict:
    return dict(GBM_SETS[set_name], min_samples_split=2, min_samples_leaf=1,
               random_state=RANDOM_STATE)


# ── Data helpers (mirror exp231) ─────────────────────────────────────────────

def _fetch_raw(ticker: str, start: str, end: str):
    fetch_start = (pd.Timestamp(start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    for attempt in range(3):
        try:
            df = fetch_ohlcv(ticker, fetch_start, end, use_cache=True)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            if attempt == 2:
                print(f"  [{ticker}] fetch failed: {e}", flush=True)
    return None


def _slice_raw(raw_full: pd.DataFrame, train_start: str):
    """Slice the deep-lookback raw frame to a shallower train_start, keeping a
    WARMUP_MONTHS pad before train_start so feature computation has history."""
    pad = (pd.Timestamp(train_start) - pd.DateOffset(months=WARMUP_MONTHS))
    sl = raw_full[raw_full.index >= pad].copy()
    return sl if len(sl) > 60 else None


def build_matrix(raw: pd.DataFrame, window_start: str):
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    feat = feat.dropna()
    return feat if len(feat) >= 80 else None


def feature_cols(df: pd.DataFrame):
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]


def metrics(y_true, probs):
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


def fit_gbm(Xtr, ytr, Xte, set_name):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**_params(set_name))
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    return gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]


def eval_combo(df_tr, df_te, set_name):
    cols = [c for c in feature_cols(df_tr) if c in df_te.columns]
    y_tr = df_tr["Target"].to_numpy(np.float64)
    y_te = df_te["Target"].to_numpy(np.float64)
    if len(y_te) < 20 or len(np.unique(y_tr)) < 2:
        return None
    p = fit_gbm(df_tr[cols].to_numpy(np.float64), y_tr, df_te[cols].to_numpy(np.float64), set_name)
    return metrics(y_te, p)


# ── Per-ticker driver ────────────────────────────────────────────────────────

def run_ticker(tk: str) -> dict | None:
    deep_start = (pd.Timestamp(W6_START) - pd.DateOffset(years=DEEPEST_LB)).strftime("%Y-%m-%d")
    deep_start_w3 = (pd.Timestamp(W3_START) - pd.DateOffset(years=DEEPEST_LB)).strftime("%Y-%m-%d")

    raw_tr_w6 = _fetch_raw(tk, deep_start, W6_START)
    raw_te_w6 = _fetch_raw(tk, W6_START, W6_END)
    if raw_tr_w6 is None or raw_te_w6 is None:
        print(f"[{tk}] SKIP — no data", flush=True)
        return {"ticker": tk, "status": "no_data"}

    df_te_w6 = build_matrix(raw_te_w6, W6_START)
    if df_te_w6 is None:
        print(f"[{tk}] SKIP — W6 test matrix too small", flush=True)
        return {"ticker": tk, "status": "thin_test"}

    # build train matrices per lookback (slice the deep frame)
    w6_grid = {}
    for lb in LOOKBACKS:
        ts = (pd.Timestamp(W6_START) - pd.DateOffset(years=lb)).strftime("%Y-%m-%d")
        sl = _slice_raw(raw_tr_w6, ts)
        if sl is None:
            continue
        df_tr = build_matrix(sl, ts)
        if df_tr is None:
            continue
        for gs in GBM_SETS:
            m = eval_combo(df_tr, df_te_w6, gs)
            if m is not None:
                w6_grid[(lb, gs)] = m

    if not w6_grid:
        print(f"[{tk}] SKIP — no valid W6 combos", flush=True)
        return {"ticker": tk, "status": "no_combos"}

    default_key = (DEFAULT_LB, DEFAULT_GBM)
    default_w6 = w6_grid.get(default_key)

    # best by (hit, auc) among combos with n>=N_MIN; fall back to any if none
    def keyf(item):
        m = item[1]
        h = m["buy_hit_55"] if (m["buy_hit_55"] is not None and m["buy_n_55"] >= N_MIN) else -1
        return (h, m["auc"] or 0)
    best_key, best_w6 = max(w6_grid.items(), key=keyf)

    # ── W3 OOS for default + best ──
    raw_tr_w3 = _fetch_raw(tk, deep_start_w3, W3_START)
    raw_te_w3 = _fetch_raw(tk, W3_START, W3_END)
    w3 = {}
    if raw_tr_w3 is not None and raw_te_w3 is not None:
        df_te_w3 = build_matrix(raw_te_w3, W3_START)
        if df_te_w3 is not None:
            for key in {default_key, best_key}:
                lb, gs = key
                ts = (pd.Timestamp(W3_START) - pd.DateOffset(years=lb)).strftime("%Y-%m-%d")
                sl = _slice_raw(raw_tr_w3, ts)
                if sl is None:
                    continue
                df_tr = build_matrix(sl, ts)
                if df_tr is None:
                    continue
                m = eval_combo(df_tr, df_te_w3, gs)
                if m is not None:
                    w3[key] = m

    def hit(m):
        return m["buy_hit_55"] if (m and m["buy_hit_55"] is not None) else None

    d_w6, b_w6 = hit(default_w6), hit(best_w6)
    d_w3, b_w3 = hit(w3.get(default_key)), hit(w3.get(best_key))

    proposed = False
    reason = ""
    if best_key == default_key:
        reason = "best config IS the default (lookback=20, base GBM)."
    elif None in (d_w6, b_w6, d_w3, b_w3):
        reason = "missing W3 OOS data for default or best — cannot validate."
    elif best_w6["buy_n_55"] < N_MIN or w3.get(best_key, {}).get("buy_n_55", 0) < N_MIN:
        reason = f"best config thin (W6 n={best_w6['buy_n_55']}, W3 n={w3.get(best_key,{}).get('buy_n_55',0)}) < {N_MIN}."
    elif (b_w6 - d_w6) >= LIFT_TOL and (b_w3 - d_w3) >= LIFT_TOL:
        proposed = True
        reason = (f"beats default on BOTH W6 (+{b_w6-d_w6:.4f}) and W3 (+{b_w3-d_w3:.4f}).")
    else:
        reason = (f"won W6 (Δ{(b_w6-d_w6) if b_w6 is not None and d_w6 is not None else float('nan'):+.4f}) "
                  f"but FAILED W3 OOS (Δ{(b_w3-d_w3) if b_w3 is not None and d_w3 is not None else float('nan'):+.4f}) — not robust.")

    res = {
        "ticker": tk,
        "status": "ok",
        "default": {"lookback": DEFAULT_LB, "gbm": DEFAULT_GBM,
                    "w6_hit": d_w6, "w6_n": (default_w6 or {}).get("buy_n_55"),
                    "w3_hit": d_w3, "w3_n": w3.get(default_key, {}).get("buy_n_55")},
        "best": {"lookback": best_key[0], "gbm": best_key[1],
                 "w6_hit": b_w6, "w6_n": best_w6.get("buy_n_55"), "w6_auc": best_w6.get("auc"),
                 "w3_hit": b_w3, "w3_n": w3.get(best_key, {}).get("buy_n_55")},
        "proposed": proposed,
        "reason": reason,
        "w6_grid": {f"{lb}/{gs}": m for (lb, gs), m in w6_grid.items()},
    }
    flag = "PROPOSE" if proposed else "keep-default"
    print(f"[{tk}] best=lb{best_key[0]}/{best_key[1]} W6 {b_w6}(n{best_w6.get('buy_n_55')}) "
          f"W3 {b_w3} | default W6 {d_w6} W3 {d_w3} -> {flag}: {reason}", flush=True)
    return res


def main():
    print(f"{'='*70}\nexp237 per-ticker deep-dive D — W6 {W6_START}..{W6_END}\n"
          f"grid lookback{LOOKBACKS} x gbm{list(GBM_SETS)} | default=lb{DEFAULT_LB}/{DEFAULT_GBM}\n{'='*70}", flush=True)
    results = {"config": {"tickers": TICKERS, "horizon": HORIZON, "lookbacks": LOOKBACKS,
                          "gbm_sets": GBM_SETS, "default": [DEFAULT_LB, DEFAULT_GBM],
                          "lift_tol": LIFT_TOL, "n_min": N_MIN,
                          "W6": [W6_START, W6_END], "W3": [W3_START, W3_END]},
               "tickers": {}, "covered": [], "skipped": []}

    for tk in TICKERS:
        if time.time() - _T0 > WALLCLOCK_BUDGET_S:
            results["skipped"].append(tk)
            print(f"[{tk}] SKIP — wall-clock budget exhausted", flush=True)
            continue
        try:
            r = run_ticker(tk)
        except Exception as e:
            print(f"[{tk}] ERROR {e}", flush=True)
            r = {"ticker": tk, "status": f"error: {e}"}
        results["tickers"][tk] = r
        if r and r.get("status") == "ok":
            results["covered"].append(tk)
        else:
            results["skipped"].append(tk)
        # incremental write so a hard-kill still leaves partial output
        (OUT / "exp237_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # proposed config dump
    proposed = {tk: {"lookback": r["best"]["lookback"], "gbm": r["best"]["gbm"],
                     "w6_hit": r["best"]["w6_hit"], "w3_hit": r["best"]["w3_hit"],
                     "default_w6": r["default"]["w6_hit"], "default_w3": r["default"]["w3_hit"],
                     "reason": r["reason"]}
                for tk, r in results["tickers"].items()
                if r and r.get("status") == "ok" and r.get("proposed")}
    results["proposed_summary"] = proposed
    (OUT / "exp237_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "exp237_proposed.json").write_text(json.dumps(proposed, indent=2), encoding="utf-8")

    n_cov = len(results["covered"])
    n_prop = len(proposed)
    print(f"\n{'='*70}\nCOVERED {n_cov} tickers | PROPOSED {n_prop} configs beat default OOS\n"
          f"skipped: {results['skipped']}\n{'='*70}", flush=True)
    return results


if __name__ == "__main__":
    main()
