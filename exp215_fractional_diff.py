"""
exp215 — Fractional Differentiation features vs GBM ceiling (58.9% W6 BUY@0.55)

Lopez de Prado, AFML ch.5. Price levels are non-stationary (bad for ML); plain
returns are stationary but memory-less. Fractional differentiation finds the
MINIMUM differencing order d (0<d<1) that makes a series stationary (ADF rejects
the unit root) while PRESERVING maximum long-memory — the best of both. Our
production feature set is returns + technicals (all short-memory), so a
fractionally-differentiated log-price could carry genuinely new long-memory
predictive info the per-ticker GBM has never seen.

Method: fixed-width-window (FFD) frac-diff. Weights w_k = -w_{k-1}*(d-k+1)/k,
truncated when |w_k| < tau. The series value at t is a causal dot product of the
weights with the last len(w) observations — no look-ahead. d is selected PER
TICKER on the TRAIN window only (search d in 0.1..0.9, pick the smallest d whose
FFD series passes ADF at p<0.05), then the same d is applied to train AND test.

Protocol mirrors exp216 / exp72 so numbers are comparable:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - per-ticker GBM, N-weighted BUY@0.55 hit-rate + AUC
  - in-experiment baseline GBM (no frac-diff) trained on identical samples so the
    +fracdiff comparison is apples-to-apples, not just vs the documented 58.9%.

OOS: re-validate on W3 (2019-04-01..2022-04-01).

DECISION: SHIP if +fracdiff beats baseline on W6 AND holds on W3; else NO-SHIP.

Run: .venv/Scripts/python.exe exp215_fractional_diff.py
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
from statsmodels.tsa.stattools import adfuller

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]

HORIZON = 20
WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

FD_THRES = 1e-4          # weight-truncation threshold (fixed-width window)
FD_D_GRID = np.round(np.arange(0.1, 1.0, 0.1), 2)
ADF_P = 0.05

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Fractional differentiation (AFML ch.5) ──────────────────────────────────

def frac_diff_weights(d: float, thres: float = FD_THRES) -> np.ndarray:
    """Fixed-width-window weights. w[0]=1 pairs x_t, w[k] pairs x_{t-k}."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
        if k > 10000:
            break
    return np.array(w)


def frac_diff_ffd(vals: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Causal fixed-width frac-diff: out[t] = sum_k w[k]*x_{t-k}. NaN for warmup."""
    width = len(w) - 1
    out = np.full(len(vals), np.nan)
    wr = w[::-1]  # so the convolution lines up with vals[i-width:i+1]
    for i in range(width, len(vals)):
        out[i] = np.dot(wr, vals[i - width: i + 1])
    return out


def find_min_d(vals: np.ndarray) -> tuple[float, float, int]:
    """Smallest d in grid whose FFD series passes ADF (p<ADF_P).

    Returns (d, adf_pvalue, weight_window_width). Falls back to d=0.9 if none
    pass (series still has a unit root at d=0.9, very rare for log-price).
    """
    for d in FD_D_GRID:
        w = frac_diff_weights(d)
        fd = frac_diff_ffd(vals, w)
        fd = fd[~np.isnan(fd)]
        if len(fd) < 50:
            continue
        try:
            p = adfuller(fd, maxlag=1, regression="c", autolag=None)[1]
        except Exception:
            continue
        if p < ADF_P:
            return float(d), float(p), len(w) - 1
    # fallback: heaviest differencing in grid
    w = frac_diff_weights(0.9)
    fd = frac_diff_ffd(vals, w)
    fd = fd[~np.isnan(fd)]
    p = adfuller(fd, maxlag=1, regression="c", autolag=None)[1] if len(fd) >= 50 else 1.0
    return 0.9, float(p), len(w) - 1


# ── Data helpers (mirror exp216) ────────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None


def build_matrix(raw: pd.DataFrame, window_start: str,
                 d_close: float | None = None, d_vol: float | None = None) -> pd.DataFrame | None:
    """Baseline features + (optional) frac-diff columns, trimmed to window."""
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None

    if d_close is not None:
        # frac-diff computed on the FULL fetched raw (warmup+window) — causal,
        # so the warmup is consumed by the weight window, not leaked.
        logc = np.log(raw["Close"].values.astype(np.float64))
        logv = np.log(raw["Volume"].values.astype(np.float64) + 1.0)
        fd_c = frac_diff_ffd(logc, frac_diff_weights(d_close))
        fd_v = frac_diff_ffd(logv, frac_diff_weights(d_vol))
        fd_df = pd.DataFrame(
            {"FracDiff_LogClose": fd_c, "FracDiff_LogVol": fd_v},
            index=raw.index,
        )
        fd_df["FracDiff_LogClose_Lag1"] = fd_df["FracDiff_LogClose"].shift(1)
        feat = feat.join(fd_df, how="left")

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna()
    if len(feat) < 80:
        return None
    return feat


def feature_cols(df: pd.DataFrame, include_fd: bool) -> list[str]:
    cols = [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]
    if not include_fd:
        cols = [c for c in cols if not c.startswith("FracDiff_")]
    return cols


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


def fit_gbm(Xtr, ytr, Xte, cols):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    p = gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]
    return p, gbm


def agg_hit55(per_ticker: dict, key: str) -> tuple[float | None, int]:
    tc, tn = 0.0, 0
    for d in per_ticker.values():
        m = d.get(key)
        if not m:
            continue
        h, n = m.get("buy_hit_55"), m.get("buy_n_55", 0)
        if h is not None and n > 0:
            tc += h * n
            tn += n
    return (tc / tn if tn else None), tn


# ── Window runner ───────────────────────────────────────────────────────────

def run_window(win_start: str, win_end: str, label: str, d_map: dict | None) -> tuple[dict, dict]:
    """Returns (window_result, d_map). d_map is computed on this window's train
    if not provided (W6); reused for W3 OOS so d-selection itself is not refit OOS."""
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    own_d_map = d_map is None
    if own_d_map:
        d_map = {}

    per_ticker: dict[str, dict] = {}
    fd_importance_rows = []

    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, win_start)
        raw_te = _fetch_raw(tk, win_start, win_end)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (missing raw)", flush=True)
            continue

        # ── min-d on TRAIN log-price/volume only ──
        if own_d_map:
            logc_tr = np.log(raw_tr["Close"].values.astype(np.float64))
            logv_tr = np.log(raw_tr["Volume"].values.astype(np.float64) + 1.0)
            d_c, p_c, width_c = find_min_d(logc_tr)
            d_v, p_v, _ = find_min_d(logv_tr)
            d_map[tk] = {"d_close": d_c, "adf_p_close": round(p_c, 4),
                         "fd_width_close": width_c, "d_vol": d_v, "adf_p_vol": round(p_v, 4)}
        d_c = d_map[tk]["d_close"]
        d_v = d_map[tk]["d_vol"]

        df_tr = build_matrix(raw_tr, train_start, d_close=d_c, d_vol=d_v)
        df_te = build_matrix(raw_te, win_start, d_close=d_c, d_vol=d_v)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (missing matrix)", flush=True)
            continue

        cols_base = [c for c in feature_cols(df_tr, include_fd=False) if c in df_te.columns]
        cols_fd = [c for c in feature_cols(df_tr, include_fd=True) if c in df_te.columns]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue

        # ── baseline GBM (no frac-diff) ──
        Xtr_b = df_tr[cols_base].to_numpy(np.float64)
        Xte_b = df_te[cols_base].to_numpy(np.float64)
        p_b, _ = fit_gbm(Xtr_b, y_tr, Xte_b, cols_base)
        m_base = metrics(y_te, p_b)

        # ── +fracdiff GBM ──
        Xtr_f = df_tr[cols_fd].to_numpy(np.float64)
        Xte_f = df_te[cols_fd].to_numpy(np.float64)
        p_f, gbm_f = fit_gbm(Xtr_f, y_tr, Xte_f, cols_fd)
        m_fd = metrics(y_te, p_f)

        # frac-diff feature importance (share of total + rank)
        imp = gbm_f.feature_importances_
        order = np.argsort(imp)[::-1]
        rank_of = {cols_fd[idx]: int(r) for r, idx in enumerate(order)}
        fd_imp = {c: float(imp[cols_fd.index(c)]) for c in cols_fd if c.startswith("FracDiff_")}
        fd_imp_share = round(sum(fd_imp.values()), 4)
        fd_best_rank = min((rank_of[c] for c in fd_imp), default=None)
        fd_importance_rows.append((tk, fd_imp_share, fd_best_rank, len(cols_fd)))

        per_ticker[tk] = {
            "baseline": m_base, "fracdiff": m_fd,
            "d_close": d_c, "d_vol": d_v,
            "fd_importance_share": fd_imp_share,
            "fd_best_rank": fd_best_rank,
            "n_features_fd": len(cols_fd),
        }
        print(f"  [{tk}] base BUY@.55={m_base['buy_hit_55']}(n={m_base['buy_n_55']}) AUC={m_base['auc']}"
              f" | +FD={m_fd['buy_hit_55']}(n={m_fd['buy_n_55']}) AUC={m_fd['auc']}"
              f" | d_c={d_c} FDimp={fd_imp_share} rank={fd_best_rank}", flush=True)

    base_agg, base_n = agg_hit55(per_ticker, "baseline")
    fd_agg, fd_n = agg_hit55(per_ticker, "fracdiff")
    mean_fd_imp = round(float(np.mean([r[1] for r in fd_importance_rows])), 4) if fd_importance_rows else None
    print(f"[{label}] BASELINE agg BUY@.55={round(base_agg,4) if base_agg else None} (n={base_n}) | "
          f"+FRACDIFF agg={round(fd_agg,4) if fd_agg else None} (n={fd_n}) | mean FD imp share={mean_fd_imp}",
          flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "per_ticker": per_ticker,
        "baseline_agg": round(base_agg, 4) if base_agg else None,
        "baseline_n": base_n,
        "fracdiff_agg": round(fd_agg, 4) if fd_agg else None,
        "fracdiff_n": fd_n,
        "mean_fd_importance_share": mean_fd_imp,
        "d_map": d_map,
    }, d_map


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    results = {"experiment": "exp215_fractional_diff", "horizon": HORIZON,
               "fd_thres": FD_THRES, "adf_p": ADF_P,
               "gbm_documented_baseline_w6_buy55": 0.589, "tickers": TICKERS}

    w6, d_map = run_window(W6_START, W6_END, "W6", d_map=None)
    results["W6"] = w6
    results["d_map"] = d_map

    w3, _ = run_window(W3_START, W3_END, "W3", d_map=d_map)  # reuse W6 d-selection
    results["W3"] = w3

    base_w6 = w6["baseline_agg"] or 0
    fd_w6 = w6["fracdiff_agg"] or 0
    base_w3 = w3["baseline_agg"] or 0
    fd_w3 = w3["fracdiff_agg"] or 0

    delta_w6 = round(fd_w6 - base_w6, 4)
    delta_w3 = round(fd_w3 - base_w3, 4)

    # SHIP if frac-diff beats in-experiment baseline on W6 by a real margin AND
    # does not degrade OOS on W3 (reliability-first standard).
    beats_w6 = fd_w6 > base_w6 and delta_w6 >= 0.01
    holds_w3 = delta_w3 >= -0.005
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "baseline_w6": base_w6, "fracdiff_w6": fd_w6, "delta_w6": delta_w6,
        "baseline_w3": base_w3, "fracdiff_w3": fd_w3, "delta_w3": delta_w3,
        "beats_w6": beats_w6, "holds_w3": holds_w3,
        "doc_baseline_w6": 0.589,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}\n"
          f"  W6: base={base_w6:.4f} +FD={fd_w6:.4f} (Δ{delta_w6:+.4f})\n"
          f"  W3: base={base_w3:.4f} +FD={fd_w3:.4f} (Δ{delta_w3:+.4f})\n{'='*64}", flush=True)

    (OUT / "exp215_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp215_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
