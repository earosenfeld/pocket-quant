"""
exp226 — MDA (Mean-Decrease-Accuracy) feature selection on the production GBM.

The per-ticker 20d GBM ingests ~50 technical/return features (data_pipeline.
compute_features). Some are likely noise that hurts OOS robustness. Lopez de
Prado's MDA (Advances in Financial ML, Ch. 8) ranks features by the accuracy
(here: ROC-AUC) DROP when a single feature column is permuted under purged CV.
Zero/negative drop = the model does not rely on the feature = noise candidate.

Protocol (mirrors exp222 so numbers are comparable to the 58.9% ceiling):
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - per-ticker GBM, N-weighted BUY@0.55 hit-rate + AUC
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - MDA computed IN-SAMPLE on each ticker's W6 TRAIN block via
    PurgedTimeSeriesSplit(n_splits=5, embargo=20) — no W6/W3 holdout leakage.
  - Aggregate MDA across tickers (N-weighted by fold val size); features whose
    aggregate MDA <= NOISE_EPS are the prune candidates.
  - Retrain GBM with pruned feature set; compare W6 BUY@0.55 + AUC vs full set.
  - OOS spot-check on W3 (2019-04-01..2022-04-01) with the SAME pruned set
    (selection done only on W6 train, so W3 is genuinely out-of-sample).

DECISION: PRUNE if pruned model >= full-feature baseline on W6 AND W3
  (Δ >= -PRUNE_TOL on both, BUY@0.55 hit) — propose reduced set; else KEEP-ALL.

Run: .venv/Scripts/python.exe exp226_mda_selection.py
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

HORIZON = 20
WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42
N_SPLITS = 5
EMBARGO = 20
N_PERMUTE = 3          # permutation repeats per feature per fold (averaged)
NOISE_EPS = 0.0        # aggregate MDA <= this => prune candidate
PRUNE_TOL = 0.005      # pruned may underperform full by at most this on W6 & W3

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Purged CV (De Prado Ch.7) — inlined to avoid tensorflow import in model.py ─
class PurgedTimeSeriesSplit:
    def __init__(self, n_splits: int = 5, embargo: int = 20):
        self.n_splits = n_splits
        self.embargo = embargo

    def split(self, X):
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        for i in range(self.n_splits):
            train_end = fold_size * (i + 1)
            test_start = train_end + self.embargo
            test_end = min(test_start + fold_size, n)
            if test_start >= n:
                break
            yield np.arange(0, train_end), np.arange(test_start, test_end)


# ── Data helpers (mirror exp222) ─────────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None


def build_matrix(raw: pd.DataFrame, window_start: str) -> pd.DataFrame | None:
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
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
    p = gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]
    return p, gbm, (sc, lo, hi)


def _auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


# ── MDA on one ticker's train block via purged CV ────────────────────────────

def mda_for_ticker(df_tr: pd.DataFrame, cols: list[str], rng: np.random.Generator):
    """Return {feat: [(mda, n_val), ...]} contributions across purged folds."""
    X = df_tr[cols].to_numpy(np.float64)
    y = df_tr["Target"].to_numpy(np.float64)
    cv = PurgedTimeSeriesSplit(n_splits=N_SPLITS, embargo=EMBARGO)
    contrib = {c: [] for c in cols}
    for tr_idx, va_idx in cv.split(X):
        if len(tr_idx) < 60 or len(va_idx) < 20:
            continue
        ytr, yva = y[tr_idx], y[va_idx]
        if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
            continue
        lo = np.percentile(X[tr_idx], 1, axis=0)
        hi = np.percentile(X[tr_idx], 99, axis=0)
        sc = RobustScaler().fit(np.clip(X[tr_idx], lo, hi))
        gbm = GradientBoostingClassifier(**GBM_PARAMS)
        gbm.fit(sc.transform(np.clip(X[tr_idx], lo, hi)), ytr)

        Xva = np.clip(X[va_idx], lo, hi)
        base_auc = _auc(yva, gbm.predict_proba(sc.transform(Xva))[:, 1])
        if np.isnan(base_auc):
            continue
        nval = len(va_idx)
        for j, c in enumerate(cols):
            drops = []
            for _ in range(N_PERMUTE):
                Xp = Xva.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                perm_auc = _auc(yva, gbm.predict_proba(sc.transform(Xp))[:, 1])
                if not np.isnan(perm_auc):
                    drops.append(base_auc - perm_auc)  # MDA: positive = useful
            if drops:
                contrib[c].append((float(np.mean(drops)), nval))
    return contrib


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


def agg_auc(per_ticker: dict, key: str) -> float | None:
    vals, ns = [], []
    for d in per_ticker.values():
        m = d.get(key)
        if m and m.get("auc") is not None:
            vals.append(m["auc"] * m["n_total"])
            ns.append(m["n_total"])
    return round(sum(vals) / sum(ns), 4) if ns else None


# ── Phase 1: compute MDA + cache W6 train/test matrices ──────────────────────

def main():
    rng = np.random.default_rng(RANDOM_STATE)
    train_start = (pd.Timestamp(W6_START) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"{'='*64}\nexp226 MDA — W6 holdout {W6_START}..{W6_END} train from {train_start}\n{'='*64}", flush=True)

    # collect MDA contributions + cache matrices for W6 eval
    mda_contrib: dict[str, list] = {}
    w6_data: dict[str, tuple] = {}   # tk -> (df_tr, df_te, cols)
    ref_cols: list[str] | None = None

    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, W6_START)
        raw_te = _fetch_raw(tk, W6_START, W6_END)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (raw)", flush=True)
            continue
        df_tr = build_matrix(raw_tr, train_start)
        df_te = build_matrix(raw_te, W6_START)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (matrix)", flush=True)
            continue
        cols = [c for c in feature_cols(df_tr) if c in df_te.columns]
        if ref_cols is None:
            ref_cols = list(cols)
        cols = [c for c in ref_cols if c in cols]  # consistent ordering/set
        w6_data[tk] = (df_tr, df_te, cols)

        contrib = mda_for_ticker(df_tr, cols, rng)
        for c, lst in contrib.items():
            mda_contrib.setdefault(c, []).extend(lst)
        print(f"  [{tk}] MDA folds done ({len(cols)} feats)", flush=True)

    # aggregate MDA (N-weighted across folds & tickers)
    mda_agg = {}
    for c, lst in mda_contrib.items():
        if not lst:
            mda_agg[c] = 0.0
            continue
        num = sum(v * n for v, n in lst)
        den = sum(n for _, n in lst)
        mda_agg[c] = num / den if den else 0.0
    ranked = sorted(mda_agg.items(), key=lambda kv: kv[1], reverse=True)

    prune = [c for c, v in ranked if v <= NOISE_EPS]
    keep = [c for c, v in ranked if v > NOISE_EPS]
    print(f"\n[MDA] ranked {len(ranked)} feats; keep={len(keep)} prune={len(prune)}", flush=True)
    print("  TOP 10:   " + ", ".join(f"{c}={v:+.4f}" for c, v in ranked[:10]), flush=True)
    print("  BOTTOM 10:" + ", ".join(f"{c}={v:+.4f}" for c, v in ranked[-10:]), flush=True)
    print(f"  PRUNE ({len(prune)}): {prune}", flush=True)

    # ── Phase 2: W6 full vs pruned ──
    per_w6: dict[str, dict] = {}
    for tk, (df_tr, df_te, cols) in w6_data.items():
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue
        kept = [c for c in keep if c in cols]
        # full
        pf, _, _ = fit_gbm(df_tr[cols].to_numpy(np.float64), y_tr, df_te[cols].to_numpy(np.float64))
        m_full = metrics(y_te, pf)
        # pruned
        pp, _, _ = fit_gbm(df_tr[kept].to_numpy(np.float64), y_tr, df_te[kept].to_numpy(np.float64))
        m_pru = metrics(y_te, pp)
        per_w6[tk] = {"full": m_full, "pruned": m_pru, "n_kept": len(kept)}
        print(f"  [W6 {tk}] full BUY@.55={m_full['buy_hit_55']}(n={m_full['buy_n_55']}) AUC={m_full['auc']}"
              f" | pruned={m_pru['buy_hit_55']}(n={m_pru['buy_n_55']}) AUC={m_pru['auc']}", flush=True)

    # ── Phase 3: W3 OOS full vs pruned (same kept set) ──
    w3_train_start = (pd.Timestamp(W3_START) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    per_w3: dict[str, dict] = {}
    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, w3_train_start, W3_START)
        raw_te = _fetch_raw(tk, W3_START, W3_END)
        if raw_tr is None or raw_te is None:
            continue
        df_tr = build_matrix(raw_tr, w3_train_start)
        df_te = build_matrix(raw_te, W3_START)
        if df_tr is None or df_te is None:
            continue
        cols = [c for c in (ref_cols or []) if c in df_tr.columns and c in df_te.columns]
        kept = [c for c in keep if c in cols]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue
        pf, _, _ = fit_gbm(df_tr[cols].to_numpy(np.float64), y_tr, df_te[cols].to_numpy(np.float64))
        m_full = metrics(y_te, pf)
        pp, _, _ = fit_gbm(df_tr[kept].to_numpy(np.float64), y_tr, df_te[kept].to_numpy(np.float64))
        m_pru = metrics(y_te, pp)
        per_w3[tk] = {"full": m_full, "pruned": m_pru, "n_kept": len(kept)}
        print(f"  [W3 {tk}] full BUY@.55={m_full['buy_hit_55']}(n={m_full['buy_n_55']}) AUC={m_full['auc']}"
              f" | pruned={m_pru['buy_hit_55']}(n={m_pru['buy_n_55']}) AUC={m_pru['auc']}", flush=True)

    # ── Aggregate + verdict ──
    full_w6, full_w6_n = agg_hit55(per_w6, "full")
    pru_w6, pru_w6_n = agg_hit55(per_w6, "pruned")
    full_w3, full_w3_n = agg_hit55(per_w3, "full")
    pru_w3, pru_w3_n = agg_hit55(per_w3, "pruned")
    full_w6 = full_w6 or 0; pru_w6 = pru_w6 or 0
    full_w3 = full_w3 or 0; pru_w3 = pru_w3 or 0
    d_w6 = round(pru_w6 - full_w6, 4)
    d_w3 = round(pru_w3 - full_w3, 4)

    holds_w6 = d_w6 >= -PRUNE_TOL
    holds_w3 = d_w3 >= -PRUNE_TOL
    verdict = "PRUNE" if (prune and holds_w6 and holds_w3) else "KEEP-ALL"

    results = {
        "experiment": "exp226_mda_selection",
        "horizon": HORIZON, "tickers": TICKERS,
        "n_splits": N_SPLITS, "embargo": EMBARGO, "n_permute": N_PERMUTE,
        "noise_eps": NOISE_EPS, "prune_tol": PRUNE_TOL,
        "doc_baseline_w6_buy55": 0.589,
        "mda_ranked": [[c, round(v, 5)] for c, v in ranked],
        "prune_candidates": prune,
        "kept_features": keep,
        "w6": {"per_ticker": per_w6,
               "full_agg": round(full_w6, 4), "full_n": full_w6_n,
               "pruned_agg": round(pru_w6, 4), "pruned_n": pru_w6_n,
               "full_auc": agg_auc(per_w6, "full"), "pruned_auc": agg_auc(per_w6, "pruned"),
               "delta": d_w6},
        "w3": {"per_ticker": per_w3,
               "full_agg": round(full_w3, 4), "full_n": full_w3_n,
               "pruned_agg": round(pru_w3, 4), "pruned_n": pru_w3_n,
               "full_auc": agg_auc(per_w3, "full"), "pruned_auc": agg_auc(per_w3, "pruned"),
               "delta": d_w3},
        "decision": {"verdict": verdict, "n_pruned": len(prune), "n_kept": len(keep),
                     "holds_w6": holds_w6, "holds_w3": holds_w3,
                     "w6_full": full_w6, "w6_pruned": pru_w6, "w6_delta": d_w6,
                     "w3_full": full_w3, "w3_pruned": pru_w3, "w3_delta": d_w3},
    }
    (OUT / "exp226_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n{'='*64}\n[VERDICT] {verdict}  (pruned {len(prune)}/{len(ranked)} feats)\n"
          f"  W6: full={full_w6:.4f} pruned={pru_w6:.4f} (Δ{d_w6:+.4f})  AUC {results['w6']['full_auc']}->{results['w6']['pruned_auc']}\n"
          f"  W3: full={full_w3:.4f} pruned={pru_w3:.4f} (Δ{d_w3:+.4f})  AUC {results['w3']['full_auc']}->{results['w3']['pruned_auc']}\n{'='*64}", flush=True)
    print(f"Wrote {OUT/'exp226_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
