"""
exp223 — Wavelet / spectral (frequency-domain) features vs GBM ceiling (58.9% W6 BUY@0.55)

Every production feature is time-domain (returns, RSI, ATR, momentum, vol). A
frequency-domain lens is a genuinely new feature class: it extracts multi-scale
cyclical structure that time-domain features cannot see — relative energy across
short vs long cycles (discrete wavelet transform), the dominant Fourier
frequency and its power, spectral entropy (concentrated cyclicality vs noise),
and the wavelet trend/detail split. If price has exploitable cyclicality, this
surfaces it.

──────────────────────────────────────────────────────────────────────────────
BOUNDARY-LEAKAGE GUARD (critical):
A full-series wavelet / FFT decomposition leaks future info — coefficients near
the end of the series are computed from observations on BOTH sides of t. We do
NOT do that. Every spectral feature at time t is computed over a CAUSAL TRAILING
WINDOW arr[t-L+1 .. t] of past log-returns only. Each window is an independent
transform; the warmup (14 months ≫ L) is consumed by the trailing window, so no
window ever sees data past its own t. This is the same causal discipline exp215
used for fixed-width frac-diff.
──────────────────────────────────────────────────────────────────────────────

Protocol mirrors exp215 / exp216 / exp72 so numbers are comparable:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback
  - per-ticker GBM, N-weighted BUY@0.55 hit-rate + AUC
  - in-experiment baseline GBM (no spectral) trained on identical samples so the
    +spectral comparison is apples-to-apples, not just vs the documented 58.9%.

OOS: re-validate on W3 (2019-04-01..2022-04-01).

DECISION: SHIP if +spectral beats baseline on W6 (Δ≥+0.01) AND holds on W3
(Δ≥-0.005); else NO-SHIP.

Run: .venv/Scripts/python.exe exp223_wavelet_spectral.py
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
import pywt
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

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

# Causal trailing window for all spectral features. 64 trading days ≈ 3 months,
# long enough for a level-3 db4 DWT (64→32→16→8) and a meaningful FFT, short
# enough to react to regime shifts. WARMUP (14mo ≈ 290 td) ≫ 64, so the leading
# NaN block is fully absorbed by warmup and never enters the holdout window.
SPEC_WIN = 64
WAVELET = "db4"
DWT_LEVEL = 3  # bands: cA3 (trend) + cD3 + cD2 + cD1 (highest freq) = 4 energy shares

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

SPEC_COLS = [
    "Spec_WavEnergy_cA",   # approximation (low-freq / trend) energy share
    "Spec_WavEnergy_cD3",  # coarse detail
    "Spec_WavEnergy_cD2",  # mid detail
    "Spec_WavEnergy_cD1",  # fine detail (highest freq) energy share
    "Spec_Entropy",        # normalized Shannon entropy of FFT power spectrum
    "Spec_DomFreq",        # dominant Fourier frequency (cycles/sample, ex-DC)
    "Spec_DomPower",       # relative power at the dominant frequency
    "Spec_Centroid",       # spectral centroid (center of mass of PSD)
]


# ── Causal spectral feature engineering ─────────────────────────────────────

def _wavelet_energy_shares(win: np.ndarray) -> tuple[float, float, float, float]:
    """Relative energy in [cA3, cD3, cD2, cD1] from a level-3 db4 DWT of `win`.

    `mode="periodization"` keeps the transform self-contained within the window
    (no padding that reaches outside it). Energy shares are scale-invariant.
    """
    try:
        coeffs = pywt.wavedec(win, WAVELET, level=DWT_LEVEL, mode="periodization")
    except Exception:
        return (np.nan, np.nan, np.nan, np.nan)
    # coeffs = [cA3, cD3, cD2, cD1]
    energies = np.array([float(np.sum(c.astype(np.float64) ** 2)) for c in coeffs])
    total = energies.sum()
    if total <= 0:
        return (np.nan, np.nan, np.nan, np.nan)
    shares = energies / total
    return tuple(float(s) for s in shares[:4])  # cA3, cD3, cD2, cD1


_HANN = np.hanning(SPEC_WIN)


def _fft_features(win: np.ndarray) -> tuple[float, float, float, float]:
    """(spectral_entropy, dominant_freq, dominant_power_share, spectral_centroid).

    Hann-windowed real FFT, DC term dropped. Entropy normalized to [0,1].
    """
    x = win - win.mean()
    xw = x * _HANN
    fft = np.fft.rfft(xw)
    psd = (np.abs(fft) ** 2)[1:]  # drop DC (index 0)
    if psd.size == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    total = psd.sum()
    if total <= 0:
        return (np.nan, np.nan, np.nan, np.nan)
    p = psd / total
    # spectral entropy (normalized)
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    # frequencies for rfft (cycles/sample), aligned to psd (DC dropped)
    freqs = np.fft.rfftfreq(len(win))[1:]
    peak = int(np.argmax(psd))
    dom_freq = float(freqs[peak])
    dom_power = float(p[peak])
    centroid = float((freqs * p).sum())
    return (entropy, dom_freq, dom_power, centroid)


def compute_spectral_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Causal rolling-window spectral features over log-returns, indexed to raw.

    For each t with a full trailing window, transforms ONLY arr[t-L+1 .. t].
    Rows before the first full window are NaN (absorbed by warmup downstream).
    """
    close = raw["Close"].to_numpy(np.float64)
    logret = np.diff(np.log(close), prepend=np.log(close[0]))
    logret[0] = 0.0
    n = len(logret)

    out = np.full((n, len(SPEC_COLS)), np.nan)
    for i in range(SPEC_WIN - 1, n):
        win = logret[i - SPEC_WIN + 1: i + 1]  # past+current only — causal
        cA, cD3, cD2, cD1 = _wavelet_energy_shares(win)
        ent, dfreq, dpow, cent = _fft_features(win)
        out[i] = (cA, cD3, cD2, cD1, ent, dfreq, dpow, cent)

    return pd.DataFrame(out, columns=SPEC_COLS, index=raw.index)


# ── Data helpers (mirror exp215) ────────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        return fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None


def build_matrix(raw: pd.DataFrame, window_start: str, include_spectral: bool) -> pd.DataFrame | None:
    """Baseline features + (optional) causal spectral columns, trimmed to window."""
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None

    if include_spectral:
        # computed on the FULL fetched raw (warmup+window) via causal trailing
        # windows — the warmup is consumed by the window, not leaked.
        spec = compute_spectral_frame(raw)
        feat = feat.join(spec, how="left")

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna()
    if len(feat) < 80:
        return None
    return feat


def feature_cols(df: pd.DataFrame, include_spectral: bool) -> list[str]:
    cols = [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")]
    if not include_spectral:
        cols = [c for c in cols if not c.startswith("Spec_")]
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

def run_window(win_start: str, win_end: str, label: str) -> dict:
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    per_ticker: dict[str, dict] = {}
    spec_importance_rows = []

    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, win_start)
        raw_te = _fetch_raw(tk, win_start, win_end)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (missing raw)", flush=True)
            continue

        df_tr = build_matrix(raw_tr, train_start, include_spectral=True)
        df_te = build_matrix(raw_te, win_start, include_spectral=True)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (missing matrix)", flush=True)
            continue

        cols_base = [c for c in feature_cols(df_tr, include_spectral=False) if c in df_te.columns]
        cols_spec = [c for c in feature_cols(df_tr, include_spectral=True) if c in df_te.columns]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        y_te = df_te["Target"].to_numpy(np.float64)
        if len(y_te) < 20:
            continue

        # ── baseline GBM (no spectral) ──
        Xtr_b = df_tr[cols_base].to_numpy(np.float64)
        Xte_b = df_te[cols_base].to_numpy(np.float64)
        p_b, _ = fit_gbm(Xtr_b, y_tr, Xte_b, cols_base)
        m_base = metrics(y_te, p_b)

        # ── +spectral GBM ──
        Xtr_s = df_tr[cols_spec].to_numpy(np.float64)
        Xte_s = df_te[cols_spec].to_numpy(np.float64)
        p_s, gbm_s = fit_gbm(Xtr_s, y_tr, Xte_s, cols_spec)
        m_spec = metrics(y_te, p_s)

        # spectral feature importance (share of total + best rank)
        imp = gbm_s.feature_importances_
        order = np.argsort(imp)[::-1]
        rank_of = {cols_spec[idx]: int(r) for r, idx in enumerate(order)}
        spec_imp = {c: float(imp[cols_spec.index(c)]) for c in cols_spec if c.startswith("Spec_")}
        spec_imp_share = round(sum(spec_imp.values()), 4)
        spec_best_rank = min((rank_of[c] for c in spec_imp), default=None)
        top_spec = max(spec_imp, key=spec_imp.get) if spec_imp else None
        spec_importance_rows.append((tk, spec_imp_share, spec_best_rank))

        per_ticker[tk] = {
            "baseline": m_base, "spectral": m_spec,
            "spec_importance_share": spec_imp_share,
            "spec_best_rank": spec_best_rank,
            "top_spec_feature": top_spec,
            "n_features_spec": len(cols_spec),
        }
        print(f"  [{tk}] base BUY@.55={m_base['buy_hit_55']}(n={m_base['buy_n_55']}) AUC={m_base['auc']}"
              f" | +SPEC={m_spec['buy_hit_55']}(n={m_spec['buy_n_55']}) AUC={m_spec['auc']}"
              f" | SPECimp={spec_imp_share} rank={spec_best_rank} top={top_spec}", flush=True)

    base_agg, base_n = agg_hit55(per_ticker, "baseline")
    spec_agg, spec_n = agg_hit55(per_ticker, "spectral")
    mean_spec_imp = round(float(np.mean([r[1] for r in spec_importance_rows])), 4) if spec_importance_rows else None

    # aggregate AUC (N-weighted by n_total)
    def agg_auc(key):
        tot, n = 0.0, 0
        for d in per_ticker.values():
            m = d.get(key)
            if m and m.get("auc") is not None:
                tot += m["auc"] * m["n_total"]; n += m["n_total"]
        return round(tot / n, 4) if n else None

    print(f"[{label}] BASELINE agg BUY@.55={round(base_agg,4) if base_agg else None} (n={base_n}) "
          f"AUC={agg_auc('baseline')} | +SPEC agg={round(spec_agg,4) if spec_agg else None} (n={spec_n}) "
          f"AUC={agg_auc('spectral')} | mean SPEC imp share={mean_spec_imp}", flush=True)

    return {
        "label": label,
        "window": [win_start, win_end],
        "train_start": train_start,
        "per_ticker": per_ticker,
        "baseline_agg": round(base_agg, 4) if base_agg else None,
        "baseline_n": base_n,
        "baseline_auc": agg_auc("baseline"),
        "spectral_agg": round(spec_agg, 4) if spec_agg else None,
        "spectral_n": spec_n,
        "spectral_auc": agg_auc("spectral"),
        "mean_spec_importance_share": mean_spec_imp,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    results = {"experiment": "exp223_wavelet_spectral", "horizon": HORIZON,
               "spec_window": SPEC_WIN, "wavelet": WAVELET, "dwt_level": DWT_LEVEL,
               "spectral_features": SPEC_COLS,
               "gbm_documented_baseline_w6_buy55": 0.589, "tickers": TICKERS,
               "leakage_guard": "causal trailing-window transforms only; warmup absorbs window"}

    w6 = run_window(W6_START, W6_END, "W6")
    results["W6"] = w6

    w3 = run_window(W3_START, W3_END, "W3")
    results["W3"] = w3

    base_w6 = w6["baseline_agg"] or 0
    spec_w6 = w6["spectral_agg"] or 0
    base_w3 = w3["baseline_agg"] or 0
    spec_w3 = w3["spectral_agg"] or 0

    delta_w6 = round(spec_w6 - base_w6, 4)
    delta_w3 = round(spec_w3 - base_w3, 4)

    # SHIP if spectral beats in-experiment baseline on W6 by a real margin AND
    # does not degrade OOS on W3 (reliability-first standard).
    beats_w6 = spec_w6 > base_w6 and delta_w6 >= 0.01
    holds_w3 = delta_w3 >= -0.005
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision,
        "baseline_w6": base_w6, "spectral_w6": spec_w6, "delta_w6": delta_w6,
        "baseline_w3": base_w3, "spectral_w3": spec_w3, "delta_w3": delta_w3,
        "beats_w6": beats_w6, "holds_w3": holds_w3,
        "doc_baseline_w6": 0.589,
    }
    print(f"\n{'='*64}\n[VERDICT] {decision}\n"
          f"  W6: base={base_w6:.4f} +SPEC={spec_w6:.4f} (Δ{delta_w6:+.4f})\n"
          f"  W3: base={base_w3:.4f} +SPEC={spec_w3:.4f} (Δ{delta_w3:+.4f})\n{'='*64}", flush=True)

    (OUT / "exp223_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp223_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
