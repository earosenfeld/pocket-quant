"""
exp233 — Engineered pairwise interaction features vs GBM ceiling (58.9% W6 BUY@0.55)

Hypothesis: GBMs capture interactions implicitly via sequential tree splits, but
EXPLICIT pairwise interactions (products and ratios) of the strongest existing
features sometimes help a shallow GBM (max_depth=3) that can only express
limited multiplicative structure per tree path. Test whether engineered
interactions of the top-importance base features add forecastable signal.

Method (causal, leak-free):
  1. Fit a baseline GBM on the TRAIN window only; rank feature importances.
  2. Select the top-K (=8) base features ON TRAIN.
  3. Build interaction columns row-wise on BOTH train and test:
       - all C(K,2)=28 pairwise PRODUCTS  (f_i * f_j)
       - all C(K,2)=28 pairwise RATIOS    (f_i / (f_j + eps))
     These are point-in-time transforms of point-in-time features -> no look-ahead.
     fit_gbm winsorizes at 1/99 pct so ratio blow-ups are clipped.
  4. Retrain GBM on base + interaction columns; compare to in-experiment baseline.

Protocol mirrors exp215 / exp216 / exp72 so numbers are comparable:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - per-ticker GBM, N-weighted BUY@0.55 hit-rate + AUC
  - in-experiment baseline GBM (no interactions) on identical samples (apples-to-apples)
  - OOS re-validation on W3 (2019-04-01..2022-04-01); top-K selection reused from W6.

DECISION: SHIP if +interactions beats baseline on W6 by >=+1.0pp AND holds OOS on
W3 (delta >= -0.5pp); else NO-SHIP. (reliability-first standard)

Run: .venv/Scripts/python.exe exp233_interactions.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from itertools import combinations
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
TOP_K = 8                  # number of base features whose pairs we interact
RATIO_EPS = 1e-6

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Data helpers (mirror exp215) ────────────────────────────────────────────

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
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna()
    if len(feat) < 80:
        return None
    return feat


def base_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]


def interaction_names(top_feats: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Returns (product_pairs, ratio_pairs)."""
    pairs = list(combinations(top_feats, 2))
    return pairs, pairs


def add_interactions(df: pd.DataFrame, top_feats: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Append product + ratio columns built from top_feats. Returns (df, new_cols)."""
    out = df.copy()
    new_cols: list[str] = []
    prod_pairs, ratio_pairs = interaction_names(top_feats)
    for a, b in prod_pairs:
        name = f"IX_{a}__x__{b}"
        out[name] = out[a].to_numpy(np.float64) * out[b].to_numpy(np.float64)
        new_cols.append(name)
    for a, b in ratio_pairs:
        name = f"IX_{a}__div__{b}"
        out[name] = out[a].to_numpy(np.float64) / (out[b].to_numpy(np.float64) + RATIO_EPS)
        new_cols.append(name)
    out = out.replace([np.inf, -np.inf], np.nan)
    # fill any NaN introduced by ratios with 0 (rare; winsorization handles tails)
    out[new_cols] = out[new_cols].fillna(0.0)
    return out, new_cols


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
    return p, gbm


def select_top_features(Xtr, ytr, cols, k):
    """Fit a quick GBM on TRAIN only and return the top-k feature names."""
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    imp = gbm.feature_importances_
    order = np.argsort(imp)[::-1]
    return [cols[i] for i in order[:k]]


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

def run_window(win_start: str, win_end: str, label: str, top_map: dict | None) -> tuple[dict, dict]:
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    own_top = top_map is None
    if own_top:
        top_map = {}

    per_ticker: dict[str, dict] = {}
    ix_importance_rows = []

    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, win_start)
        raw_te = _fetch_raw(tk, win_start, win_end)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (missing raw)", flush=True)
            continue

        df_tr = build_matrix(raw_tr, train_start)
        df_te = build_matrix(raw_te, win_start)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (missing matrix)", flush=True)
            continue

        cols_base = [c for c in base_feature_cols(df_tr) if c in df_te.columns]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue

        Xtr_b = df_tr[cols_base].to_numpy(np.float64)
        Xte_b = df_te[cols_base].to_numpy(np.float64)

        # ── select top-K base feats ON TRAIN (reuse W6 selection for W3 OOS) ──
        if own_top:
            top_map[tk] = select_top_features(Xtr_b, y_tr, cols_base, TOP_K)
        top_feats = [c for c in top_map[tk] if c in cols_base]

        # ── baseline GBM (no interactions) ──
        p_b, _ = fit_gbm(Xtr_b, y_tr, Xte_b)
        m_base = metrics(y_te, p_b)

        # ── +interactions GBM ──
        df_tr_ix, new_cols = add_interactions(df_tr, top_feats)
        df_te_ix, _ = add_interactions(df_te, top_feats)
        cols_ix = cols_base + new_cols
        Xtr_i = df_tr_ix[cols_ix].to_numpy(np.float64)
        Xte_i = df_te_ix[cols_ix].to_numpy(np.float64)
        p_i, gbm_i = fit_gbm(Xtr_i, y_tr, Xte_i)
        m_ix = metrics(y_te, p_i)

        # interaction feature-importance share + best rank
        imp = gbm_i.feature_importances_
        order = np.argsort(imp)[::-1]
        rank_of = {cols_ix[idx]: int(r) for r, idx in enumerate(order)}
        ix_imp = {c: float(imp[cols_ix.index(c)]) for c in new_cols}
        ix_imp_share = round(sum(ix_imp.values()), 4)
        ix_best_rank = min((rank_of[c] for c in new_cols), default=None)
        # name of top interaction feature
        top_ix = max(ix_imp, key=ix_imp.get) if ix_imp else None
        ix_importance_rows.append((tk, ix_imp_share, ix_best_rank))

        per_ticker[tk] = {
            "baseline": m_base, "interactions": m_ix,
            "top_feats": top_feats,
            "n_interactions": len(new_cols),
            "ix_importance_share": ix_imp_share,
            "ix_best_rank": ix_best_rank,
            "top_interaction": top_ix,
        }
        print(f"  [{tk}] base BUY@.55={m_base['buy_hit_55']}(n={m_base['buy_n_55']}) AUC={m_base['auc']}"
              f" | +IX={m_ix['buy_hit_55']}(n={m_ix['buy_n_55']}) AUC={m_ix['auc']}"
              f" | IXimp={ix_imp_share} rank={ix_best_rank}", flush=True)

    base_agg, base_n = agg_hit55(per_ticker, "baseline")
    ix_agg, ix_n = agg_hit55(per_ticker, "interactions")
    mean_ix_imp = round(float(np.mean([r[1] for r in ix_importance_rows])), 4) if ix_importance_rows else None
    print(f"[{label}] BASELINE agg BUY@.55={round(base_agg,4) if base_agg else None} (n={base_n}) | "
          f"+IX agg={round(ix_agg,4) if ix_agg else None} (n={ix_n}) | mean IX imp share={mean_ix_imp}",
          flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "per_ticker": per_ticker,
        "baseline_agg": round(base_agg, 4) if base_agg else None,
        "baseline_n": base_n,
        "interactions_agg": round(ix_agg, 4) if ix_agg else None,
        "interactions_n": ix_n,
        "mean_ix_importance_share": mean_ix_imp,
    }, top_map


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    results = {"experiment": "exp233_interactions", "horizon": HORIZON,
               "top_k": TOP_K, "ratio_eps": RATIO_EPS,
               "gbm_documented_baseline_w6_buy55": 0.589, "tickers": TICKERS}

    w6, top_map = run_window(W6_START, W6_END, "W6", top_map=None)
    results["W6"] = w6
    results["top_map"] = {k: v for k, v in top_map.items()}

    w3, _ = run_window(W3_START, W3_END, "W3", top_map=top_map)  # reuse W6 top-K selection
    results["W3"] = w3

    base_w6 = w6["baseline_agg"] or 0
    ix_w6 = w6["interactions_agg"] or 0
    base_w3 = w3["baseline_agg"] or 0
    ix_w3 = w3["interactions_agg"] or 0

    delta_w6 = round(ix_w6 - base_w6, 4)
    delta_w3 = round(ix_w3 - base_w3, 4)

    beats_w6 = delta_w6 >= 0.01
    holds_w3 = delta_w3 >= -0.005
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "baseline_w6": base_w6, "interactions_w6": ix_w6, "delta_w6": delta_w6,
        "baseline_w3": base_w3, "interactions_w3": ix_w3, "delta_w3": delta_w3,
        "beats_w6": beats_w6, "holds_w3": holds_w3,
        "doc_baseline_w6": 0.589,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}\n"
          f"  W6: base={base_w6:.4f} +IX={ix_w6:.4f} (D{delta_w6:+.4f})\n"
          f"  W3: base={base_w3:.4f} +IX={ix_w3:.4f} (D{delta_w3:+.4f})\n{'='*64}", flush=True)

    (OUT / "exp233_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp233_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
