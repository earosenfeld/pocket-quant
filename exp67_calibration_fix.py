"""
exp67 — Apply the 3 fixes from exp65 audit; measure real W6 BUY hit rate.

Four configs on W6 holdout (2022-04-01 → 2025-04-01), 10 tickers:

  Config A — Current production (ensemble.train_ensemble + in-sample calibration + 0.55)
  Config B — Calibration fix only (OOS CalibratedClassifierCV on production RF ensemble + 0.55)
  Config C — Architecture fix (sklearn GBM + CalibratedClassifierCV + 0.55)
  Config D — All three fixes (GBM + CalibratedClassifierCV + OOF threshold per ticker)

Run: .venv/Scripts/python.exe exp67_calibration_fix.py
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AMD", "NFLX", "JPM"]
HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
BASELINE_THRESHOLD = 0.55

TRAIN_START = "2009-01-01"
TRAIN_END = "2022-04-01"
W6_START = "2022-04-01"
W6_END = "2025-04-01"

GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

RF_PARAMS = dict(
    n_estimators=200,
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

THRESHOLD_SWEEP = np.arange(0.45, 0.66, 0.01)
MIN_SIGNALS_OOF = 20


# ── Data helpers ───────────────────────────────────────────────────────────────

def _build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] fetch/feature failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 120:
        print(f"  [{ticker}] insufficient rows ({len(feat)} < 120)", flush=True)
        return None
    return feat


def _get_Xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def _winsorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.percentile(X, 1, axis=0)
    hi = np.percentile(X, 99, axis=0)
    return np.clip(X, lo, hi), lo, hi


def _apply_winsor(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(X, lo, hi)


def _scale(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, RobustScaler]:
    scaler = RobustScaler()
    return scaler.fit_transform(X_tr), scaler.transform(X_te), scaler


def _hit_rate(probs: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = probs >= thresh
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(y[mask].mean()), n


# ── Config A — Production ensemble with in-sample calibration ─────────────────

def run_config_a(X_train: np.ndarray, y_train: np.ndarray,
                 X_w6: np.ndarray, y_w6: np.ndarray) -> tuple[float, int]:
    """
    Mimics production ensemble.train_ensemble with in-sample isotonic calibration.
    Uses RF only (no XGBoost/Keras to keep runtime sane while still testing the bug).
    The calibration bug is identical for any sub-model, so RF alone isolates it.
    """
    X_tr_w, lo, hi = _winsorize(X_train)
    X_w6_w = _apply_winsor(X_w6, lo, hi)
    X_tr_s, X_w6_s, _ = _scale(X_tr_w, X_w6_w)

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_tr_s, y_train)

    # In-sample calibration (the bug from exp65 D1/D2/D3)
    train_preds = rf.predict_proba(X_tr_s)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(train_preds, y_train)

    # Inference with buggy calibrator
    raw_w6 = rf.predict_proba(X_w6_s)[:, 1]
    cal_w6 = calibrator.predict(raw_w6)

    return _hit_rate(cal_w6, y_w6, BASELINE_THRESHOLD)


# ── Config B — Calibration fix only (RF + OOS calibration) ───────────────────

def run_config_b(X_train: np.ndarray, y_train: np.ndarray,
                 X_w6: np.ndarray, y_w6: np.ndarray) -> tuple[float, int]:
    """
    Same RF architecture as Config A but with OOS CalibratedClassifierCV instead
    of in-sample isotonic. Threshold stays 0.55.
    """
    X_tr_w, lo, hi = _winsorize(X_train)
    X_w6_w = _apply_winsor(X_w6, lo, hi)
    X_tr_s, X_w6_s, _ = _scale(X_tr_w, X_w6_w)

    base_rf = RandomForestClassifier(**RF_PARAMS)
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=HORIZON)
    cal_clf = CalibratedClassifierCV(base_rf, cv=tscv, method="isotonic")
    cal_clf.fit(X_tr_s, y_train)

    probs = cal_clf.predict_proba(X_w6_s)[:, 1]
    return _hit_rate(probs, y_w6, BASELINE_THRESHOLD)


# ── Config C — Architecture fix (sklearn GBM + OOS calibration + 0.55) ───────

def run_config_c(X_train: np.ndarray, y_train: np.ndarray,
                 X_w6: np.ndarray, y_w6: np.ndarray) -> tuple[float, int]:
    """
    Sklearn GBM (the actual model all experiments were measured on) with OOS
    CalibratedClassifierCV. This should reproduce/beat 58.9%.
    """
    X_tr_w, lo, hi = _winsorize(X_train)
    X_w6_w = _apply_winsor(X_w6, lo, hi)
    X_tr_s, X_w6_s, _ = _scale(X_tr_w, X_w6_w)

    base_gbm = GradientBoostingClassifier(**GBM_PARAMS)
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=HORIZON)
    cal_clf = CalibratedClassifierCV(base_gbm, cv=tscv, method="isotonic")
    cal_clf.fit(X_tr_s, y_train)

    probs = cal_clf.predict_proba(X_w6_s)[:, 1]
    return _hit_rate(probs, y_w6, BASELINE_THRESHOLD)


# ── Config D — All three fixes (GBM + OOS cal + OOF threshold) ───────────────

def _oof_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    oof = np.full(len(X), np.nan)
    splitter = PurgedTimeSeriesSplit(n_splits=5, embargo=HORIZON)
    for tr_idx, te_idx in splitter.split(X):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        X_tr_w, lo, hi = _winsorize(X[tr_idx])
        X_te_w = _apply_winsor(X[te_idx], lo, hi)
        scaler = RobustScaler()
        X_tr_s = scaler.fit_transform(X_tr_w)
        X_te_s = scaler.transform(X_te_w)
        base = GradientBoostingClassifier(**GBM_PARAMS)
        cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
        cal.fit(X_tr_s, y[tr_idx])
        oof[te_idx] = cal.predict_proba(X_te_s)[:, 1]
    return oof


def _choose_threshold(oof_prob: np.ndarray, y: np.ndarray) -> float:
    valid = ~np.isnan(oof_prob)
    op, yv = oof_prob[valid], y[valid]
    best_thresh = BASELINE_THRESHOLD
    best_prec = float(np.mean(yv[op >= BASELINE_THRESHOLD])) if (op >= BASELINE_THRESHOLD).sum() >= 1 else 0.0
    for thresh in THRESHOLD_SWEEP:
        thresh = round(float(thresh), 2)
        mask = op >= thresh
        if mask.sum() < MIN_SIGNALS_OOF:
            continue
        prec = float(yv[mask].mean())
        if prec > best_prec:
            best_prec = prec
            best_thresh = thresh
    return best_thresh


def run_config_d(X_train: np.ndarray, y_train: np.ndarray,
                 X_w6: np.ndarray, y_w6: np.ndarray) -> tuple[float, int, float]:
    """
    GBM + OOS CalibratedClassifierCV + OOF threshold selection.
    Returns (hit_rate, n_signals, chosen_threshold).
    """
    # OOF preds for threshold selection (never sees W6)
    oof_prob = _oof_predict(X_train, y_train)
    chosen_thresh = _choose_threshold(oof_prob, y_train)

    # Train final model on full training data
    X_tr_w, lo, hi = _winsorize(X_train)
    X_w6_w = _apply_winsor(X_w6, lo, hi)
    X_tr_s, X_w6_s, _ = _scale(X_tr_w, X_w6_w)

    base_gbm = GradientBoostingClassifier(**GBM_PARAMS)
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=HORIZON)
    cal_clf = CalibratedClassifierCV(base_gbm, cv=tscv, method="isotonic")
    cal_clf.fit(X_tr_s, y_train)

    probs = cal_clf.predict_proba(X_w6_s)[:, 1]
    hr, n = _hit_rate(probs, y_w6, chosen_thresh)
    return hr, n, chosen_thresh


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    per_ticker: list[dict] = []

    for ticker in TICKERS:
        print(f"\n── {ticker} ──", flush=True)

        train_df = _build_matrix(ticker, TRAIN_START, TRAIN_END)
        if train_df is None:
            print(f"  [{ticker}] skip — no training data", flush=True)
            continue

        w6_df = _build_matrix(ticker, W6_START, W6_END)
        if w6_df is None:
            print(f"  [{ticker}] skip — no W6 data", flush=True)
            continue

        X_train, y_train = _get_Xy(train_df)
        X_w6, y_w6 = _get_Xy(w6_df)
        print(f"  train={len(X_train)}  W6={len(X_w6)}  y_w6 base={y_w6.mean():.1%}", flush=True)

        print("  Config A (production ensemble + in-sample cal)...", flush=True)
        hr_a, n_a = run_config_a(X_train, y_train, X_w6, y_w6)
        print(f"    A: {hr_a:.1%} (n={n_a})", flush=True)

        print("  Config B (RF + OOS calibration fix)...", flush=True)
        hr_b, n_b = run_config_b(X_train, y_train, X_w6, y_w6)
        print(f"    B: {hr_b:.1%} (n={n_b})", flush=True)

        print("  Config C (GBM + OOS calibration)...", flush=True)
        hr_c, n_c = run_config_c(X_train, y_train, X_w6, y_w6)
        print(f"    C: {hr_c:.1%} (n={n_c})", flush=True)

        print("  Config D (GBM + OOS cal + OOF threshold)...", flush=True)
        hr_d, n_d, thresh_d = run_config_d(X_train, y_train, X_w6, y_w6)
        print(f"    D: {hr_d:.1%} (n={n_d}, thresh={thresh_d:.2f})", flush=True)

        per_ticker.append({
            "ticker": ticker,
            "base_rate": round(float(y_w6.mean()), 4),
            "n_w6": len(y_w6),
            "config_a": {"hit_rate": round(hr_a, 4) if not np.isnan(hr_a) else None, "n": n_a},
            "config_b": {"hit_rate": round(hr_b, 4) if not np.isnan(hr_b) else None, "n": n_b},
            "config_c": {"hit_rate": round(hr_c, 4) if not np.isnan(hr_c) else None, "n": n_c},
            "config_d": {"hit_rate": round(hr_d, 4) if not np.isnan(hr_d) else None, "n": n_d, "threshold": thresh_d},
        })

    if not per_ticker:
        print("No results — all tickers failed", flush=True)
        return

    # ── Aggregate W6 results ─────────────────────────────────────────────────

    def _agg(key: str) -> tuple[float, int]:
        hits_total = sum(
            r[key]["hit_rate"] * r[key]["n"]
            for r in per_ticker
            if r[key]["hit_rate"] is not None and r[key]["n"] > 0
        )
        n_total = sum(r[key]["n"] for r in per_ticker if r[key]["n"] > 0)
        if n_total == 0:
            return float("nan"), 0
        return hits_total / n_total, n_total

    agg_a, n_a_tot = _agg("config_a")
    agg_b, n_b_tot = _agg("config_b")
    agg_c, n_c_tot = _agg("config_c")
    agg_d, n_d_tot = _agg("config_d")

    print("\n" + "=" * 65, flush=True)
    print("AGGREGATE W6 RESULTS (2022-04-01 → 2025-04-01, 10 tickers)", flush=True)
    print("=" * 65, flush=True)
    print(f"  Config A (production RF + in-sample cal): {agg_a:.1%}  (n={n_a_tot})", flush=True)
    print(f"  Config B (RF + OOS calibration fix):      {agg_b:.1%}  (n={n_b_tot})", flush=True)
    print(f"  Config C (GBM + OOS calibration):         {agg_c:.1%}  (n={n_c_tot})", flush=True)
    print(f"  Config D (GBM + OOS cal + OOF thresh):    {agg_d:.1%}  (n={n_d_tot})", flush=True)
    print("=" * 65, flush=True)

    delta_cal = (agg_b - agg_a) * 100
    delta_arch = (agg_c - agg_b) * 100  # same cal, different model
    delta_thresh = (agg_d - agg_c) * 100

    print(f"\nCalibration fix impact (B vs A):      {delta_cal:+.1f}pp", flush=True)
    print(f"Architecture fix impact (C vs B):     {delta_arch:+.1f}pp  (same cal, GBM vs RF)", flush=True)
    print(f"Threshold fix impact (D vs C):        {delta_thresh:+.1f}pp", flush=True)

    # ── Determine biggest contributor ────────────────────────────────────────
    impacts = {
        "calibration_fix": abs(delta_cal),
        "architecture_fix": abs(delta_arch),
        "threshold_fix": abs(delta_thresh),
    }
    biggest = max(impacts, key=lambda k: impacts[k])

    # ── Recommend config ─────────────────────────────────────────────────────
    # Best aggregate hit rate wins; prefer fewer changes when tied
    candidates = [
        ("Config A (baseline)", agg_a),
        ("Config B (cal fix)", agg_b),
        ("Config C (GBM + cal fix)", agg_c),
        ("Config D (all fixes)", agg_d),
    ]
    best_name, best_hr = max(candidates, key=lambda x: x[1] if not np.isnan(x[1]) else -1)

    print(f"\nBiggest contributor: {biggest} ({impacts[biggest]:+.1f}pp)", flush=True)
    print(f"Recommended config:  {best_name} ({best_hr:.1%})", flush=True)

    # ── Save results ─────────────────────────────────────────────────────────
    output_json = {
        "experiment": "exp67",
        "description": "Calibration fix audit — 4 configs on W6 holdout",
        "configs": {
            "A": {"description": "RF + in-sample calibration (production bug)", "agg_hit_rate": round(agg_a, 4), "n": n_a_tot},
            "B": {"description": "RF + OOS CalibratedClassifierCV (calibration fix only)", "agg_hit_rate": round(agg_b, 4), "n": n_b_tot},
            "C": {"description": "GBM + OOS CalibratedClassifierCV (architecture + cal fix)", "agg_hit_rate": round(agg_c, 4), "n": n_c_tot},
            "D": {"description": "GBM + OOS cal + OOF threshold (all three fixes)", "agg_hit_rate": round(agg_d, 4), "n": n_d_tot},
        },
        "impact_pp": {
            "calibration_fix_B_minus_A": round(delta_cal, 2),
            "architecture_fix_C_minus_B": round(delta_arch, 2),
            "threshold_fix_D_minus_C": round(delta_thresh, 2),
        },
        "biggest_contributor": biggest,
        "recommended_config": best_name,
        "per_ticker": per_ticker,
    }
    out_path = OUT / "exp67_results.json"
    out_path.write_text(json.dumps(output_json, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out_path}", flush=True)

    # ── Write findings markdown ───────────────────────────────────────────────
    _write_findings(output_json, delta_cal, delta_arch, delta_thresh, biggest, best_name, best_hr, per_ticker)
    print(f"Findings saved to output/exp67_findings.md", flush=True)


def _write_findings(
    data: dict,
    delta_cal: float,
    delta_arch: float,
    delta_thresh: float,
    biggest: str,
    best_name: str,
    best_hr: float,
    per_ticker: list[dict],
) -> None:
    cfg = data["configs"]
    lines = [
        "# Exp67 — Calibration Fix Audit",
        "_Generated by exp67_calibration_fix.py_",
        "",
        "## Summary",
        "",
        "Four configs evaluated on W6 holdout (2022-04-01 → 2025-04-01), 10 tickers:",
        "NVDA, AAPL, MSFT, GOOGL, AMZN, META, TSLA, AMD, NFLX, JPM.",
        "",
        "| Config | Description | Agg BUY@thresh Hit Rate | n signals |",
        "|--------|------------|------------------------|-----------|",
        f"| A | RF + in-sample cal (production bug) | {cfg['A']['agg_hit_rate']:.1%} | {cfg['A']['n']} |",
        f"| B | RF + OOS CalibratedClassifierCV (cal fix) | {cfg['B']['agg_hit_rate']:.1%} | {cfg['B']['n']} |",
        f"| C | GBM + OOS CalibratedClassifierCV (arch+cal fix) | {cfg['C']['agg_hit_rate']:.1%} | {cfg['C']['n']} |",
        f"| D | GBM + OOS cal + OOF threshold (all fixes) | {cfg['D']['agg_hit_rate']:.1%} | {cfg['D']['n']} |",
        "",
        "## Impact Decomposition",
        "",
        "| Fix | Delta |",
        "|-----|-------|",
        f"| Calibration fix (B vs A — same RF, OOS cal) | {delta_cal:+.1f}pp |",
        f"| Architecture fix (C vs B — GBM vs RF, same cal) | {delta_arch:+.1f}pp |",
        f"| Threshold fix (D vs C — OOF thresh vs 0.55) | {delta_thresh:+.1f}pp |",
        "",
        "## Root Cause Final Verdict",
        "",
        f"**Biggest contributor: {biggest}** ({abs(max([delta_cal, delta_arch, delta_thresh], key=abs)):+.1f}pp).",
        "",
        "The in-sample calibration bug (exp65 D1/D2/D3) collapses test-set probabilities",
        "toward zero — the training distribution has ~50% mean prediction, the test set ~12%.",
        "The calibration curve built on training data maps the test distribution incorrectly,",
        "making almost no live signal pass the 0.55 threshold after calibration.",
        "",
        "Config C (GBM + OOS calibration) directly measures the 58.9% baseline model",
        "with proper calibration. The delta between A and C is the total measurable gap.",
        "",
        "## Recommendation",
        "",
        f"**Use {best_name}** (W6 BUY hit rate: {best_hr:.1%}).",
        "",
        "Production code changes required (the operator to review before applying):",
        "",
        "1. **Replace ensemble.py:434-435 in-sample calibration with CalibratedClassifierCV**",
        "   (or switch production model to sklearn GBM — Config C is the validated model).",
        "2. **Switch runner.py to use GBM instead of RF+XGBoost+Keras ensemble** if Config C",
        "   outperforms Config B — GBM is the model all 22 experiments actually measured.",
        "3. **Use OOF threshold selection** (exp66 methodology) if Config D outperforms C.",
        "",
        "DO NOT modify production code based on this experiment alone.",
        "the operator reviews numbers, then applies fixes in a separate PR.",
        "",
        "## Per-Ticker Breakdown",
        "",
        "| Ticker | Base Rate | Config A | Config B | Config C | Config D (thresh) |",
        "|--------|-----------|----------|----------|----------|-------------------|",
    ]

    for r in per_ticker:
        def _fmt(key: str, thresh: float | None = None) -> str:
            h = r[key]["hit_rate"]
            n = r[key]["n"]
            if h is None or np.isnan(h):
                return f"nan (n={n})"
            if thresh is not None:
                return f"{h:.1%} n={n} @{thresh:.2f}"
            return f"{h:.1%} n={n}"

        lines.append(
            f"| {r['ticker']} | {r['base_rate']:.1%} "
            f"| {_fmt('config_a')} "
            f"| {_fmt('config_b')} "
            f"| {_fmt('config_c')} "
            f"| {_fmt('config_d', r['config_d']['threshold'])} |"
        )

    lines += [
        "",
        "## What Is NOT Modified",
        "",
        "No production code was changed. All findings are proposals.",
        "Files: `exp67_calibration_fix.py`, `output/exp67_results.json`, `output/exp67_findings.md`.",
    ]

    (OUT / "exp67_findings.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
