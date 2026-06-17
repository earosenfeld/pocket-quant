"""
exp240 — Confidence interval on the 58.9% ceiling itself.

We keep comparing every new technique to "58.9%" as though it were exact. It is
a POINT ESTIMATE of the production per-ticker 20d-GBM W6 BUY@0.55 hit-rate and
carries sampling noise. This experiment quantifies that noise two ways:

  (A) BOOTSTRAP CI on the metric.  The production GBM is deterministic
      (subsample=1.0, fixed seed) so re-seeding the *model* does nothing. The
      real sampling variability of the 58.9% number comes from the finite set
      of BUY@0.55 signals whose 0/1 outcomes we average. We pool every BUY@0.55
      signal across the W6 tickers and bootstrap-resample those binary outcomes
      B times -> sampling distribution of the hit-rate -> mean, std, 95% CI.

  (B) MODEL-STOCHASTICITY ensemble.  To see how much the number moves if the
      model itself is perturbed, we retrain a STOCHASTIC variant (subsample=0.8)
      across N seeds and record the W6 BUY@0.55 each seed produces. Production
      is subsample=1.0/deterministic, so this seed-spread is an UPPER BOUND on
      model-induced variance, not the production variance.

Protocol mirrors exp226 (same 10 tickers, 20d risk-adj-Sharpe target, 12yr
lookback, W6 2022-04-01..2025-04-01, RobustScaler+winsorize) so the point
estimate is directly comparable to the 58.9% doc figure.

Then: given the bootstrap 95% CI, which of this session's NO-SHIP W6 results
(54-62%) were ever statistically distinguishable from baseline?

Run: .venv/Scripts/python.exe exp240_ceiling_ci.py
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

# ── Config (mirror exp226) ───────────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]
HORIZON = 20
WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42
W6_START, W6_END = "2022-04-01", "2025-04-01"

N_BOOT = 10000        # bootstrap resamples of pooled BUY outcomes
N_SEEDS = 20          # stochastic-GBM retrains
SUBSAMPLE_STOCH = 0.8 # <1.0 so the seed actually perturbs the fit

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

# This session's NO-SHIP W6 BUY@0.55 headline numbers (from git log / CLAUDE.md).
SESSION_RESULTS = {
    "exp228_quantile":    0.617,
    "exp215_fracdiff":    0.611,
    "exp220_transformer": 0.588,
    "exp227_bma":         0.587,
    "exp212_stacking":    0.580,
    "exp222_garch":       0.568,
    "exp223_wavelet":     0.567,
    "exp214_metalabel":   0.564,
    "exp216_lstm":        0.551,
    "exp226_mda_pruned":  0.549,
    "exp219_graph":       0.549,
    "exp218_moe":         0.544,
}


# ── Data helpers (mirror exp226) ─────────────────────────────────────────────
def _fetch_raw(ticker, window_start, window_end):
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    for attempt in range(3):
        try:
            return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        except Exception as e:
            if attempt == 2:
                print(f"  [{ticker}] fetch failed: {e}", flush=True)
                return None
    return None


def build_matrix(raw, window_start):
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


def feature_cols(df):
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]


def fit_predict(Xtr, ytr, Xte, params):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**params)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    return gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]


def main():
    train_start = (pd.Timestamp(W6_START) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"{'='*66}\nexp240 ceiling CI — W6 {W6_START}..{W6_END}, train from {train_start}\n{'='*66}", flush=True)

    # cache per-ticker matrices once
    data = {}
    ref_cols = None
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
        cols = [c for c in ref_cols if c in cols]
        data[tk] = (df_tr, df_te, cols)
        print(f"  [{tk}] matrices ready ({len(cols)} feats, te n={len(df_te)})", flush=True)

    # ── Production (deterministic) GBM: pooled BUY@0.55 outcomes ──
    pooled_hits = []       # 0/1 outcome of each BUY@0.55 signal across tickers
    per_ticker_prod = {}
    for tk, (df_tr, df_te, cols) in data.items():
        ytr = df_tr["Target"].to_numpy(np.float64)
        yte = df_te["Target"].to_numpy(np.float64)
        if len(yte) < 20:
            continue
        p = fit_predict(df_tr[cols].to_numpy(np.float64), ytr, df_te[cols].to_numpy(np.float64), GBM_PARAMS)
        mask = p >= 0.55
        n55 = int(mask.sum())
        outc = yte[mask]
        pooled_hits.extend(outc.tolist())
        hit = float(outc.mean()) if n55 else None
        try:
            auc = round(float(roc_auc_score(yte, p)), 4)
        except ValueError:
            auc = None
        per_ticker_prod[tk] = {"buy_hit_55": round(hit, 4) if hit is not None else None,
                               "buy_n_55": n55, "auc": auc, "n_total": int(len(yte))}
        print(f"  [PROD {tk}] BUY@.55={per_ticker_prod[tk]['buy_hit_55']} (n={n55}) AUC={auc}", flush=True)

    pooled = np.asarray(pooled_hits, dtype=np.float64)
    n_signals = len(pooled)
    point_est = float(pooled.mean())

    # ── (A) Bootstrap CI over pooled BUY outcomes ──
    rng = np.random.default_rng(RANDOM_STATE)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n_signals, n_signals)
        boot[b] = pooled[idx].mean()
    boot_mean = float(boot.mean())
    boot_std = float(boot.std(ddof=1))
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    # analytic binomial SE for cross-check
    se_binom = float(np.sqrt(point_est * (1 - point_est) / n_signals))

    print(f"\n[A bootstrap] point={point_est:.4f}  n_signals={n_signals}", flush=True)
    print(f"   mean={boot_mean:.4f}  std={boot_std:.4f}  95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]"
          f"  (binom SE={se_binom:.4f})", flush=True)

    # ── (B) Model-stochasticity ensemble (subsample<1.0, N seeds) ──
    seed_vals = []
    for s in range(N_SEEDS):
        params = dict(GBM_PARAMS, subsample=SUBSAMPLE_STOCH, random_state=1000 + s)
        tc, tn = 0.0, 0
        for tk, (df_tr, df_te, cols) in data.items():
            ytr = df_tr["Target"].to_numpy(np.float64)
            yte = df_te["Target"].to_numpy(np.float64)
            if len(yte) < 20:
                continue
            p = fit_predict(df_tr[cols].to_numpy(np.float64), ytr, df_te[cols].to_numpy(np.float64), params)
            mask = p >= 0.55
            n55 = int(mask.sum())
            if n55:
                tc += float(yte[mask].sum()); tn += n55
        if tn:
            seed_vals.append(tc / tn)
    seed_arr = np.asarray(seed_vals)
    seed_mean = float(seed_arr.mean())
    seed_std = float(seed_arr.std(ddof=1))
    seed_lo, seed_hi = float(seed_arr.min()), float(seed_arr.max())
    print(f"\n[B seeds] subsample={SUBSAMPLE_STOCH} N={len(seed_vals)}  "
          f"mean={seed_mean:.4f} std={seed_std:.4f} range=[{seed_lo:.4f},{seed_hi:.4f}]", flush=True)

    # ── Which session NO-SHIP results fall inside the bootstrap 95% CI? ──
    within, outside = [], []
    for name, val in sorted(SESSION_RESULTS.items(), key=lambda kv: -kv[1]):
        inside = ci_lo <= val <= ci_hi
        z = (val - point_est) / se_binom if se_binom else 0.0
        rec = {"experiment": name, "w6_buy55": val,
               "within_95ci": bool(inside), "z_vs_point": round(z, 2)}
        (within if inside else outside).append(rec)
    n_within = len(within)

    results = {
        "experiment": "exp240_ceiling_ci",
        "tickers": TICKERS, "horizon": HORIZON, "lookback_years": LOOKBACK_YEARS,
        "w6_window": [W6_START, W6_END],
        "doc_baseline_w6_buy55": 0.589,
        "point_estimate_w6_buy55": round(point_est, 4),
        "n_buy_signals": n_signals,
        "bootstrap": {"n_boot": N_BOOT, "mean": round(boot_mean, 4), "std": round(boot_std, 4),
                      "ci95_low": round(ci_lo, 4), "ci95_high": round(ci_hi, 4),
                      "binomial_se": round(se_binom, 4),
                      "ci_width_pp": round((ci_hi - ci_lo) * 100, 2)},
        "model_seeds": {"n_seeds": len(seed_vals), "subsample": SUBSAMPLE_STOCH,
                        "mean": round(seed_mean, 4), "std": round(seed_std, 4),
                        "min": round(seed_lo, 4), "max": round(seed_hi, 4),
                        "values": [round(v, 4) for v in seed_vals]},
        "per_ticker_prod": per_ticker_prod,
        "session_results_within_ci": within,
        "session_results_outside_ci": outside,
        "n_session_within_ci": n_within,
        "n_session_total": len(SESSION_RESULTS),
    }
    (OUT / "exp240_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n{'='*66}", flush=True)
    print(f"[CEILING CI] point={point_est:.4f}  95% CI=[{ci_lo:.4f},{ci_hi:.4f}]  "
          f"width={(ci_hi-ci_lo)*100:.1f}pp  n={n_signals}", flush=True)
    print(f"  {n_within}/{len(SESSION_RESULTS)} session NO-SHIP results fall INSIDE the 95% CI:", flush=True)
    for r in within:
        print(f"     within: {r['experiment']:22s} {r['w6_buy55']:.3f}  z={r['z_vs_point']:+.2f}", flush=True)
    for r in outside:
        print(f"     OUTSIDE:{r['experiment']:22s} {r['w6_buy55']:.3f}  z={r['z_vs_point']:+.2f}", flush=True)
    print(f"{'='*66}\nWrote {OUT/'exp240_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
