"""
exp239 — Calibration-method comparison: isotonic vs Platt (sigmoid) vs beta.

Goal: confidence_pct must be a real probability for confidence-based position
sizing. Production calibrates the 20d champion GBM ensemble with IsotonicRegression
(ensemble.py:434). This experiment asks: is isotonic actually the best-calibrated
method on the champion's raw outputs, or would Platt/beta give lower Brier/ECE?

Method (per ticker, then pooled):
  - Build W6 feature matrix (2022-04-01 -> 2025-04-01), production 20d target.
  - Extract the RAW (uncalibrated) ensemble combined probability by replicating
    predict_ensemble() minus the final calibrator step.
  - OOF cross-validation with PurgedTimeSeriesSplit(n_splits=5, embargo=20):
    for each fold, fit isotonic / Platt / beta on the TRAIN-fold raw probs+labels,
    predict the TEST fold. Accumulate out-of-fold calibrated probs per method.
    "uncalibrated" = raw probs passed through unchanged (baseline).
  - Score each method on pooled OOF rows: Brier score + 10-bin ECE + reliability.

Calibrators:
  - isotonic : sklearn IsotonicRegression(out_of_bounds="clip") — production method.
  - platt    : LogisticRegression on the single raw-prob feature (sigmoid fit).
  - beta     : Kull et al. (2017) beta calibration — LogisticRegression on
               features [ln(p), -ln(1-p)] with intercept; sigmoid(a*ln p - b*ln(1-p) + c).

Caveat: base ensemble was trained on full history overlapping W6, so absolute
Brier/ECE are optimistic, but the RELATIVE ranking across calibration methods is
the trustworthy output (all methods see the same raw probs + labels).

Run: .venv/Scripts/python.exe exp239_calibration_compare.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from data_pipeline import build_feature_matrix
from model import PurgedTimeSeriesSplit
from persistence import load_ensemble

logging.basicConfig(level=logging.WARNING)
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

WINDOW_W6 = ("2022-04-01", "2025-04-01")
WARMUP_MONTHS = 14
FORWARD_HORIZON_20D = 20
TICKERS = ["NVDA", "MSFT", "AMZN", "AAPL", "GOOGL", "META", "JNJ"]
N_BINS = 10
EPS = 1e-6


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def _raw_combined_prob(ensemble, df: pd.DataFrame) -> np.ndarray:
    """Replicate predict_ensemble() WITHOUT the final isotonic calibrator —
    returns the raw weighted-average GBM/ensemble probability."""
    X = df[ensemble.feature_columns].values.astype(np.float64)
    if ensemble.winsor_lo is not None and ensemble.winsor_hi is not None:
        X = np.clip(X, ensemble.winsor_lo, ensemble.winsor_hi)
    X_scaled = ensemble.scaler.transform(X)
    combined = np.zeros(len(X))
    for result, weight in zip(ensemble.model_results, ensemble.weights):
        m = result.model
        if hasattr(m, "predict_proba"):
            combined += weight * m.predict_proba(X_scaled)[:, 1]
        else:
            # skip LSTM/keras legs (rare; production champion is GBM/RF)
            combined += weight * 0.5
    return combined.astype(np.float64)


# ---- calibrators: fit on (p_train, y_train), return predictor for p_test ----

def _fit_isotonic(p, y):
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(p, y)
    return lambda q: cal.predict(q)


def _fit_platt(p, y):
    clf = LogisticRegression(C=1e6, max_iter=2000)  # near-unregularized sigmoid fit
    clf.fit(p.reshape(-1, 1), y)
    return lambda q: clf.predict_proba(q.reshape(-1, 1))[:, 1]


def _fit_beta(p, y):
    """Kull et al. beta calibration: logistic on [ln(p), -ln(1-p)]."""
    pc = np.clip(p, EPS, 1 - EPS)
    feats = np.column_stack([np.log(pc), -np.log(1.0 - pc)])
    clf = LogisticRegression(C=1e6, max_iter=2000)
    clf.fit(feats, y)

    def predict(q):
        qc = np.clip(q, EPS, 1 - EPS)
        f = np.column_stack([np.log(qc), -np.log(1.0 - qc)])
        return clf.predict_proba(f)[:, 1]

    return predict


CALIBRATORS = {"isotonic": _fit_isotonic, "platt": _fit_platt, "beta": _fit_beta}


def _ece(p, y, n_bins=N_BINS):
    """Expected calibration error: weighted mean |confidence - accuracy| over bins."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    rows = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (n / len(p)) * abs(conf - acc)
        rows.append({"bin": b, "lo": round(bins[b], 2), "hi": round(bins[b + 1], 2),
                     "n": n, "conf": round(conf, 4), "acc": round(acc, 4)})
    return float(ece), rows


def collect_ticker(ticker: str):
    ws, we = WINDOW_W6
    fetch_start = _warmup_start(ws)
    print(f"\n[{ticker}] fetch={fetch_start} window={ws}..{we}", flush=True)
    try:
        feat = build_feature_matrix(ticker, fetch_start, we, use_cache=True,
                                    horizon=FORWARD_HORIZON_20D)
    except Exception as e:
        print(f"  [{ticker}] feature build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(ws)]
    if len(feat) > FORWARD_HORIZON_20D:
        feat = feat.iloc[:-FORWARD_HORIZON_20D]
    if len(feat) < 120:
        print(f"  [{ticker}] too few rows ({len(feat)})", flush=True)
        return None
    mp = Path("models") / ticker.replace("^", "IDX_") / "ensemble"
    if not mp.exists():
        print(f"  [{ticker}] no ensemble", flush=True)
        return None
    try:
        ens = load_ensemble(path=str(mp))
    except Exception as e:
        print(f"  [{ticker}] ensemble load failed: {e}", flush=True)
        return None
    missing = [c for c in ens.feature_columns if c not in feat.columns]
    if missing:
        print(f"  [{ticker}] missing feats {missing[:3]}", flush=True)
        return None
    raw = _raw_combined_prob(ens, feat)
    y = feat["Target"].to_numpy(dtype=np.float64)
    print(f"  [{ticker}] n={len(y)} base_rate={y.mean():.3f} "
          f"raw mean={raw.mean():.3f} std={raw.std():.3f}", flush=True)

    # OOF calibration: fit each method on train fold, predict test fold.
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=20)
    oof = {m: np.full(len(y), np.nan) for m in CALIBRATORS}
    oof["uncalibrated"] = np.full(len(y), np.nan)
    for tr, te in tscv.split(raw):
        if len(tr) < 40 or len(te) < 5 or len(np.unique(y[tr])) < 2:
            continue
        oof["uncalibrated"][te] = raw[te]
        for m, fitter in CALIBRATORS.items():
            try:
                pred = fitter(raw[tr], y[tr])
                oof[m][te] = pred(raw[te])
            except Exception as e:
                print(f"  [{ticker}] {m} fold failed: {e}", flush=True)
    return {"ticker": ticker, "y": y, "oof": oof}


def main():
    per = []
    for t in TICKERS:
        r = collect_ticker(t)
        if r is not None:
            per.append(r)
    if not per:
        print("No tickers collected; abort.", flush=True)
        return

    methods = ["uncalibrated"] + list(CALIBRATORS)
    pooled = {"results": {}, "tickers": [r["ticker"] for r in per],
              "window": WINDOW_W6, "n_bins": N_BINS}

    # ---- per-ticker metrics ----
    per_ticker_out = {}
    for r in per:
        t = r["ticker"]
        per_ticker_out[t] = {}
        for m in methods:
            p = r["oof"][m]
            valid = ~np.isnan(p)
            if valid.sum() < 50:
                continue
            pv, yv = p[valid], r["y"][valid]
            brier = float(brier_score_loss(yv, np.clip(pv, 0, 1)))
            ece, _ = _ece(pv, yv)
            per_ticker_out[t][m] = {"n": int(valid.sum()),
                                    "brier": round(brier, 5), "ece": round(ece, 5)}

    # ---- pooled metrics ----
    print("\n===== POOLED (all tickers, OOF rows) =====", flush=True)
    print(f"{'method':<14}{'n':>7}{'brier':>10}{'ece':>10}", flush=True)
    for m in methods:
        ps, ys = [], []
        for r in per:
            p = r["oof"][m]
            valid = ~np.isnan(p)
            ps.append(p[valid]); ys.append(r["y"][valid])
        pv = np.clip(np.concatenate(ps), 0, 1)
        yv = np.concatenate(ys)
        brier = float(brier_score_loss(yv, pv))
        ece, rel = _ece(pv, yv)
        pooled["results"][m] = {"n": int(len(yv)), "brier": round(brier, 5),
                                "ece": round(ece, 5), "mean_pred": round(float(pv.mean()), 4),
                                "base_rate": round(float(yv.mean()), 4),
                                "reliability": rel}
        print(f"{m:<14}{len(yv):>7}{brier:>10.5f}{ece:>10.5f}", flush=True)

    # ---- verdict ----
    cal_only = {m: pooled["results"][m] for m in CALIBRATORS}
    best_brier = min(cal_only, key=lambda m: cal_only[m]["brier"])
    best_ece = min(cal_only, key=lambda m: cal_only[m]["ece"])
    iso = pooled["results"]["isotonic"]
    pooled["verdict"] = {
        "best_by_brier": best_brier,
        "best_by_ece": best_ece,
        "isotonic_brier": iso["brier"],
        "isotonic_ece": iso["ece"],
        "best_ece_value": cal_only[best_ece]["ece"],
        "best_brier_value": cal_only[best_brier]["brier"],
    }
    pooled["per_ticker"] = per_ticker_out

    out = OUT_DIR / "exp239_results.json"
    out.write_text(json.dumps(pooled, indent=2))
    print(f"\nVERDICT best_by_brier={best_brier} best_by_ece={best_ece}", flush=True)
    print(f"isotonic brier={iso['brier']} ece={iso['ece']}", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
