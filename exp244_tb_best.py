"""
exp244 — Triple-barrier labeling (exp213) on the BEST-baseline tickers.

Combines the two least-dead research threads:
  1. Triple-barrier labeling (Lopez de Prado, AFML ch.3) — exp213.
  2. Per-ticker focus — exp234/142 found tuning helps a FEW names.

Hypothesis: the 58.9% fixed-horizon ceiling is partly a TARGET problem, and the
path-aware triple-barrier label may only pay off where the GBM already has
signal (high-baseline names). So instead of the universe-wide exp213 sweep, we
test triple-barrier ONLY on the tickers whose fixed-horizon baseline W6 BUY@0.55
is highest, with PER-TICKER vol-scaled barriers (k * daily_vol).

Method (mirrors exp234's harness exactly so baseline is apples-to-apples):
  - data_pipeline.fetch_ohlcv + compute_features(horizon=20) + get_feature_columns
  - GBM default params, 1/99 winsor + RobustScaler, BUY@0.55 hit + AUC.
  - BASELINE = fixed-horizon `Target` (20d fwd-Sharpe vs rolling median).
  - TRIPLE-BARRIER = replace Target with first-touch of {+k*vol, -k*vol, vertical=20}.
  - Per ticker: sweep k in {1.0, 1.5, 2.0}; pick best-k by W6 hit (n>=MIN_N);
    OOS-validate that k on W3 (W3 never used to pick the winner).

Selection of "best tickers": from a strong-baseline mega-cap pool, take the
top-5 by fixed-horizon W6 baseline hit (n>=20).

VERDICT logic: SHIP only if, restricted to the selected best tickers, the
triple-barrier label beats the fixed-horizon baseline on BOTH W6 (win) and
W3 (holds) in aggregate (signal-weighted). Else NO-SHIP. Propose only.

NOTE on comparability: TB label==1 means "profit barrier touched before stop"
while fixed-horizon label==1 means "top-half forward Sharpe". They are different
success definitions; both represent "fraction of confident BUYs that worked out".
The TB definition is arguably more trade-aligned (path-aware). We report both.

Run: .venv/Scripts/python.exe exp244_tb_best.py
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

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# --- Config ---
# Strong-baseline mega-cap pool (GBM-works-best names per exp63/exp69/exp234).
CANDIDATE_POOL = ["NVDA", "MSFT", "AMZN", "META", "GOOGL", "AAPL", "NFLX", "AVGO"]
N_BEST = 5                  # how many top-baseline tickers to carry into the TB test
HORIZON = 20                # vertical barrier == production fwd horizon
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_N = 30                  # min BUY@0.55 predictions for a hit-rate to be trustworthy
MIN_N_SELECT = 20           # min n to qualify a ticker for "best baseline" ranking
MIN_TRAIN_ROWS = 300
LOOKBACK = 20               # production TRAIN_LOOKBACK_YEARS
K_SWEEP = [1.0, 1.5, 2.0]   # per-ticker barrier widths (× daily_vol)
VERTICAL = HORIZON

DEFAULT_PARAMS = dict(n_estimators=100, max_depth=3, learning_rate=0.10,
                      subsample=1.0, min_samples_split=2, min_samples_leaf=1)

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"


# ── Triple-barrier labeling (from exp213) ───────────────────────────────────
def daily_vol(close: pd.Series, span: int = 20) -> pd.Series:
    return close.pct_change().ewm(span=span).std()


def triple_barrier_labels(close_s: pd.Series, k: float, vertical: int) -> np.ndarray:
    """First-touch label on the Close path. 1=profit-take, 0=stop, vertical=sign."""
    close = close_s.values.astype(np.float64)
    vol = daily_vol(close_s).values
    n = len(close)
    labels = np.full(n, np.nan)
    for i in range(n):
        v = vol[i]
        if not np.isfinite(v) or v <= 0:
            continue
        end = min(i + vertical, n - 1)
        if end <= i:
            continue
        up = close[i] * (1.0 + k * v)
        dn = close[i] * (1.0 - k * v)
        label = None
        for j in range(i + 1, end + 1):
            if close[j] >= up:
                label = 1
                break
            if close[j] <= dn:
                label = 0
                break
        if label is None:
            label = 1 if close[end] > close[i] else 0
        labels[i] = label
    return labels


# ── Data / model helpers (verbatim shape from exp234) ───────────────────────
def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] fetch/feature failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    return feat


def feat_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float = 0.55):
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else None
    return hit, n


def add_tb_target(df: pd.DataFrame, k: float) -> pd.DataFrame:
    """Return a copy with `Target` replaced by triple-barrier labels."""
    out = df.copy()
    out["Target"] = triple_barrier_labels(out["Close"], k, VERTICAL)
    return out.dropna(subset=["Target"])


def fit_eval(df_tr: pd.DataFrame, df_te: pd.DataFrame) -> dict | None:
    """Train on df_tr, eval BUY@0.55 + AUC on df_te. Winsor 1/99 + RobustScaler."""
    if df_tr is None or df_te is None or len(df_tr) < MIN_TRAIN_ROWS or len(df_te) < 20:
        return None
    common = [c for c in feat_cols(df_tr) if c in feat_cols(df_te)]
    if not common:
        return None
    Xtr_raw = df_tr[common].to_numpy(dtype=np.float64)
    ytr = df_tr["Target"].to_numpy(dtype=np.float64)
    Xte_raw = df_te[common].to_numpy(dtype=np.float64)
    yte = df_te["Target"].to_numpy(dtype=np.float64)
    if len(np.unique(ytr)) < 2:
        return None

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    gbm = GradientBoostingClassifier(random_state=RANDOM_STATE, **DEFAULT_PARAMS)
    gbm.fit(Xtr, ytr)
    preds = gbm.predict_proba(Xte)[:, 1]
    h, n = buy_hit(preds, yte)
    try:
        auc = float(roc_auc_score(yte, preds))
    except ValueError:
        auc = None
    return {
        "buy_hit_55": round(h, 4) if h is not None else None,
        "buy_n_55": n,
        "auc": round(auc, 4) if auc is not None else None,
        "base_rate": round(float(yte.mean()), 4),
        "n_train": int(len(ytr)),
    }


def run_ticker(ticker: str) -> dict | None:
    t0 = time.time()
    print(f"\n[{ticker}] building matrices", flush=True)
    train_start6 = (pd.Timestamp(W6_START) - pd.DateOffset(years=LOOKBACK)).strftime("%Y-%m-%d")
    train_start3 = (pd.Timestamp(W3_START) - pd.DateOffset(years=LOOKBACK)).strftime("%Y-%m-%d")
    w6_tr = build_matrix(ticker, train_start6, W6_START)
    w6_te = build_matrix(ticker, W6_START, W6_END)
    w3_tr = build_matrix(ticker, train_start3, W3_START)
    w3_te = build_matrix(ticker, W3_START, W3_END)
    if any(x is None for x in (w6_tr, w6_te, w3_tr, w3_te)):
        print(f"[{ticker}] matrix build failed — skip", flush=True)
        return None

    # ---- Baseline (fixed-horizon Target, as-built) ----
    base_w6 = fit_eval(w6_tr, w6_te)
    base_w3 = fit_eval(w3_tr, w3_te)
    if base_w6 is None or base_w3 is None:
        print(f"[{ticker}] baseline eval failed — skip", flush=True)
        return None

    # ---- Triple-barrier: per-ticker k sweep on W6, OOS on W3 ----
    tb_grid = []
    for k in K_SWEEP:
        tr6 = add_tb_target(w6_tr, k)
        te6 = add_tb_target(w6_te, k)
        m = fit_eval(tr6, te6)
        if m is not None:
            m["k"] = k
            tb_grid.append(m)
    # choose best-k by W6 hit with n>=MIN_N (else best available by hit)
    valid = [m for m in tb_grid if m["buy_hit_55"] is not None and m["buy_n_55"] >= MIN_N]
    pool = valid if valid else [m for m in tb_grid if m["buy_hit_55"] is not None]
    tb_w6 = max(pool, key=lambda m: m["buy_hit_55"]) if pool else None
    tb_w3 = None
    if tb_w6 is not None:
        bk = tb_w6["k"]
        tb_w3 = fit_eval(add_tb_target(w3_tr, bk), add_tb_target(w3_te, bk))
        if tb_w3 is not None:
            tb_w3["k"] = bk

    print(f"[{ticker}] base W6={base_w6['buy_hit_55']} (n{base_w6['buy_n_55']}) "
          f"W3={base_w3['buy_hit_55']} (n{base_w3['buy_n_55']}) | "
          f"TB W6={tb_w6['buy_hit_55'] if tb_w6 else None} (k{tb_w6['k'] if tb_w6 else '-'}) "
          f"W3={tb_w3['buy_hit_55'] if tb_w3 else None}  [{time.time()-t0:.0f}s]", flush=True)

    return {
        "ticker": ticker,
        "baseline_w6": base_w6,
        "baseline_w3": base_w3,
        "tb_w6": tb_w6,
        "tb_w3": tb_w3,
        "tb_grid": tb_grid,
    }


def agg_weighted(rows, key_w6, key_w3):
    """Signal-weighted aggregate hit on W6 and W3 across rows for a given label-type."""
    def whit(rows, key):
        hits = [(r[key]["buy_hit_55"], r[key]["buy_n_55"]) for r in rows
                if r.get(key) and r[key].get("buy_hit_55") is not None]
        tot = sum(n for _, n in hits)
        return (round(sum(h * n for h, n in hits) / tot * 100, 2) if tot else None, tot)
    w6, n6 = whit(rows, key_w6)
    w3, n3 = whit(rows, key_w3)
    return {"w6_hit_wtd": w6, "w6_n": n6, "w3_hit_wtd": w3, "w3_n": n3}


def run():
    print(f"=== exp244 triple-barrier on best tickers (pool={CANDIDATE_POOL}) ===", flush=True)
    all_rows = []
    for t in CANDIDATE_POOL:
        r = run_ticker(t)
        if r is not None:
            all_rows.append(r)
        # checkpoint
        with open(OUT / "exp244_results.json", "w") as f:
            json.dump({"in_progress": True, "rows": all_rows}, f, indent=2)

    # Select the N_BEST tickers by fixed-horizon W6 baseline hit (n>=MIN_N_SELECT)
    ranked = sorted(
        [r for r in all_rows
         if r["baseline_w6"]["buy_hit_55"] is not None
         and r["baseline_w6"]["buy_n_55"] >= MIN_N_SELECT],
        key=lambda r: -r["baseline_w6"]["buy_hit_55"],
    )
    best = ranked[:N_BEST]
    best_tickers = [r["ticker"] for r in best]
    print(f"\nBest-baseline tickers ({N_BEST}): {best_tickers}", flush=True)

    agg_base = agg_weighted(best, "baseline_w6", "baseline_w3")
    agg_tb = agg_weighted(best, "tb_w6", "tb_w3")

    # Per-ticker SHIP test: TB beats baseline on BOTH W6 and W3
    per_ticker_verdict = []
    n_both = 0
    for r in best:
        b6, b3 = r["baseline_w6"]["buy_hit_55"], r["baseline_w3"]["buy_hit_55"]
        t6 = r["tb_w6"]["buy_hit_55"] if r.get("tb_w6") else None
        t3 = r["tb_w3"]["buy_hit_55"] if r.get("tb_w3") else None
        wins = (t6 is not None and b6 is not None and t6 > b6
                and t3 is not None and b3 is not None and t3 >= b3)
        if wins:
            n_both += 1
        per_ticker_verdict.append({
            "ticker": r["ticker"],
            "base_w6": b6, "tb_w6": t6, "base_w3": b3, "tb_w3": t3,
            "tb_k": r["tb_w6"]["k"] if r.get("tb_w6") else None,
            "tb_beats_both": bool(wins),
        })

    # Aggregate SHIP: TB beats baseline W6 AND holds (>=) on W3, signal-weighted.
    ship = (agg_tb["w6_hit_wtd"] is not None and agg_base["w6_hit_wtd"] is not None
            and agg_tb["w6_hit_wtd"] > agg_base["w6_hit_wtd"]
            and agg_tb["w3_hit_wtd"] is not None and agg_base["w3_hit_wtd"] is not None
            and agg_tb["w3_hit_wtd"] >= agg_base["w3_hit_wtd"])
    decision = "SHIP" if ship else "NO-SHIP"

    results = {
        "in_progress": False,
        "config": {
            "candidate_pool": CANDIDATE_POOL, "n_best": N_BEST, "horizon": HORIZON,
            "lookback": LOOKBACK, "k_sweep": K_SWEEP, "vertical": VERTICAL,
            "w6": [W6_START, W6_END], "w3": [W3_START, W3_END],
        },
        "best_tickers": best_tickers,
        "agg_baseline": agg_base,
        "agg_triple_barrier": agg_tb,
        "per_ticker_verdict": per_ticker_verdict,
        "n_tickers_tb_beats_both": n_both,
        "decision": decision,
        "rows": all_rows,
        "generated": "2026-05-28",
    }
    with open(OUT / "exp244_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== AGGREGATE over best {best_tickers} ===")
    print(f"  baseline  W6={agg_base['w6_hit_wtd']}% (n{agg_base['w6_n']})  "
          f"W3={agg_base['w3_hit_wtd']}% (n{agg_base['w3_n']})")
    print(f"  triple-b  W6={agg_tb['w6_hit_wtd']}% (n{agg_tb['w6_n']})  "
          f"W3={agg_tb['w3_hit_wtd']}% (n{agg_tb['w3_n']})")
    print(f"  per-ticker TB beats baseline on BOTH W6+W3: {n_both}/{len(best)}")
    print(f"\nDECISION: {decision}")
    return results


if __name__ == "__main__":
    run()
