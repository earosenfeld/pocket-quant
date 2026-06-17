"""
exp66 — Per-ticker optimal threshold calibration.

Hypothesis: A fixed 0.55 BUY threshold misaligns with each ticker's calibrated
probability distribution. Choosing per-ticker thresholds on out-of-fold
validation data (never touching the W6 holdout) may improve precision.

Method:
1. Train a calibrated GBM on pre-W6 data (2009 → 2022-04-01).
2. Generate out-of-fold (OOF) predictions via PurgedTimeSeriesSplit on the
   training set — these serve as the validation set for threshold selection.
3. Sweep thresholds 0.45–0.65 on OOF; pick the threshold that maximises
   precision while requiring n_signals >= 20 on validation (avoids 1-trade noise).
4. Retrain on the full training set with isotonic calibration.
5. Apply per-ticker thresholds to W6 (2022-04-01 → 2025-04-01).
6. Compare aggregate W6 BUY hit rate: per-ticker vs fixed 0.55 baseline.

Run: .venv/Scripts/python.exe exp66_per_ticker_threshold.py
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
from sklearn.ensemble import GradientBoostingClassifier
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
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
RANDOM_STATE = 42

TRAIN_START = "2009-01-01"
TRAIN_END = "2022-04-01"
W6_START = "2022-04-01"
W6_END = "2025-04-01"

THRESHOLD_SWEEP = np.arange(0.45, 0.66, 0.01)
MIN_SIGNALS = 20       # minimum BUY count on validation to accept a threshold
BASELINE_THRESHOLD = 0.55

GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _winsorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.percentile(X, 1, axis=0)
    hi = np.percentile(X, 99, axis=0)
    return np.clip(X, lo, hi), lo, hi


def _apply_winsor(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(X, lo, hi)


def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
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


def get_Xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cols = [c for c in get_feature_columns(df) if not c.startswith("cluster")]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def oof_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return out-of-fold calibrated probabilities for the training set."""
    oof = np.full(len(X), np.nan)
    splitter = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    for tr_idx, te_idx in splitter.split(X):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te = X[te_idx]
        X_tr_w, lo, hi = _winsorize(X_tr)
        X_te_w = _apply_winsor(X_te, lo, hi)
        scaler = RobustScaler()
        X_tr_s = scaler.fit_transform(X_tr_w)
        X_te_s = scaler.transform(X_te_w)
        base = GradientBoostingClassifier(**GBM_PARAMS)
        cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
        cal.fit(X_tr_s, y_tr)
        oof[te_idx] = cal.predict_proba(X_te_s)[:, 1]
    return oof


def train_final(X: np.ndarray, y: np.ndarray) -> tuple:
    """Train on full training set; return (calibrated_clf, scaler, lo, hi)."""
    X_w, lo, hi = _winsorize(X)
    scaler = RobustScaler()
    X_s = scaler.fit_transform(X_w)
    base = GradientBoostingClassifier(**GBM_PARAMS)
    cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
    cal.fit(X_s, y)
    return cal, scaler, lo, hi


def choose_threshold(oof_prob: np.ndarray, y_val: np.ndarray) -> tuple[float, float, int]:
    """
    Sweep thresholds on OOF predictions; return (best_threshold, best_precision, n_signals).
    Falls back to BASELINE_THRESHOLD if no threshold meets MIN_SIGNALS.
    """
    valid = ~np.isnan(oof_prob)
    oof_prob = oof_prob[valid]
    y_val = y_val[valid]

    best_thresh = BASELINE_THRESHOLD
    best_prec = float(np.mean(y_val[oof_prob >= BASELINE_THRESHOLD])) if (oof_prob >= BASELINE_THRESHOLD).sum() >= 1 else 0.0
    best_n = int((oof_prob >= BASELINE_THRESHOLD).sum())

    for thresh in THRESHOLD_SWEEP:
        thresh = round(float(thresh), 2)
        mask = oof_prob >= thresh
        n = int(mask.sum())
        if n < MIN_SIGNALS:
            continue
        prec = float(y_val[mask].mean())
        if prec > best_prec:
            best_prec = prec
            best_thresh = thresh
            best_n = n

    return best_thresh, best_prec, best_n


def hit_rate_at_threshold(prob: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = prob >= thresh
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    return float(y[mask].mean()), n


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    results = []
    per_ticker_thresholds: dict[str, float] = {}

    for ticker in TICKERS:
        print(f"\n── {ticker} ──", flush=True)

        # Build training matrix
        train_df = build_matrix(ticker, TRAIN_START, TRAIN_END)
        if train_df is None:
            print(f"  [{ticker}] skip — no training data", flush=True)
            continue

        # Build W6 holdout matrix
        w6_df = build_matrix(ticker, W6_START, W6_END)
        if w6_df is None:
            print(f"  [{ticker}] skip — no W6 data", flush=True)
            continue

        X_train, y_train = get_Xy(train_df)
        X_w6, y_w6 = get_Xy(w6_df)

        print(f"  train rows: {len(X_train)}  W6 rows: {len(X_w6)}", flush=True)

        # Step 1: OOF predictions on training set (validation for threshold selection)
        print("  computing OOF predictions...", flush=True)
        oof_prob = oof_predict(X_train, y_train)

        # Step 2: Choose threshold on OOF (never sees W6)
        chosen_thresh, val_prec, val_n = choose_threshold(oof_prob, y_train)
        print(f"  chosen threshold: {chosen_thresh:.2f}  val_prec: {val_prec:.1%}  val_n: {val_n}", flush=True)

        # Step 3: Train final model on full training set
        print("  training final model...", flush=True)
        clf, scaler, lo, hi = train_final(X_train, y_train)

        # Step 4: Predict on W6
        X_w6_w = _apply_winsor(X_w6, lo, hi)
        X_w6_s = scaler.transform(X_w6_w)
        w6_prob = clf.predict_proba(X_w6_s)[:, 1]

        # Step 5: W6 hit rate at chosen threshold vs baseline
        hr_chosen, n_chosen = hit_rate_at_threshold(w6_prob, y_w6, chosen_thresh)
        hr_baseline, n_baseline = hit_rate_at_threshold(w6_prob, y_w6, BASELINE_THRESHOLD)

        print(
            f"  W6 chosen({chosen_thresh:.2f}): {hr_chosen:.1%} (n={n_chosen})  "
            f"baseline(0.55): {hr_baseline:.1%} (n={n_baseline})",
            flush=True,
        )

        per_ticker_thresholds[ticker] = chosen_thresh
        results.append(
            {
                "ticker": ticker,
                "chosen_threshold": chosen_thresh,
                "val_prec_oof": round(val_prec, 4),
                "val_n_oof": val_n,
                "w6_hr_chosen": round(hr_chosen, 4) if not np.isnan(hr_chosen) else None,
                "w6_n_chosen": n_chosen,
                "w6_hr_baseline": round(hr_baseline, 4) if not np.isnan(hr_baseline) else None,
                "w6_n_baseline": n_baseline,
            }
        )

    # ── Aggregate W6 stats ────────────────────────────────────────────────────
    def aggregate(rows: list[dict], hr_key: str, n_key: str) -> tuple[float, int]:
        total_correct = 0
        total_signals = 0
        for r in rows:
            hr = r.get(hr_key)
            n = r.get(n_key, 0)
            if hr is None or np.isnan(hr) or n == 0:
                continue
            total_correct += hr * n
            total_signals += n
        if total_signals == 0:
            return float("nan"), 0
        return total_correct / total_signals, total_signals

    agg_chosen, n_chosen_total = aggregate(results, "w6_hr_chosen", "w6_n_chosen")
    agg_baseline, n_baseline_total = aggregate(results, "w6_hr_baseline", "w6_n_baseline")
    delta = (agg_chosen - agg_baseline) * 100 if not (np.isnan(agg_chosen) or np.isnan(agg_baseline)) else float("nan")

    # Threshold variation stats
    thresholds = [r["chosen_threshold"] for r in results]
    thresh_min = min(thresholds) if thresholds else float("nan")
    thresh_max = max(thresholds) if thresholds else float("nan")
    thresh_median = float(np.median(thresholds)) if thresholds else float("nan")

    print(f"\n{'='*60}")
    print(f"Aggregate W6 BUY hit rate:")
    print(f"  Per-ticker thresholds: {agg_chosen:.1%} (n={n_chosen_total})")
    print(f"  Fixed 0.55 baseline:   {agg_baseline:.1%} (n={n_baseline_total})")
    print(f"  Delta: {delta:+.2f}pp")
    print(f"Threshold range: min={thresh_min:.2f}  max={thresh_max:.2f}  median={thresh_median:.2f}")

    # ── Verdict ───────────────────────────────────────────────────────────────
    if np.isnan(agg_chosen):
        verdict = "NO-SHIP"
        verdict_reason = "insufficient W6 signals"
    elif agg_chosen > 0.600:
        verdict = "SHIP"
        verdict_reason = f"aggregate {agg_chosen:.1%} > 60.0% threshold"
    elif agg_chosen >= 0.590:
        verdict = "PARK"
        verdict_reason = f"aggregate {agg_chosen:.1%} in 59–60% zone"
    else:
        verdict = "NO-SHIP"
        verdict_reason = f"aggregate {agg_chosen:.1%} < 59%"

    print(f"VERDICT: {verdict} — {verdict_reason}")

    # ── Write findings ─────────────────────────────────────────────────────────
    md_lines = [
        "# Exp66 — Per-ticker Optimal Threshold Calibration",
        "",
        "## Setup",
        f"- Tickers: {', '.join(TICKERS)}",
        f"- Training: {TRAIN_START} → {TRAIN_END}",
        f"- W6 holdout: {W6_START} → {W6_END}",
        f"- Threshold sweep: 0.45 → 0.65 in 0.01 steps, min_signals={MIN_SIGNALS} on OOF validation",
        f"- Baseline: fixed {BASELINE_THRESHOLD}",
        "",
        "## Per-ticker results",
        "",
        "| Ticker | Chosen thresh | Val prec (OOF) | Val n | W6 HR chosen | W6 n chosen | W6 HR @0.55 | W6 n @0.55 |",
        "|--------|--------------|----------------|-------|--------------|-------------|-------------|-----------|",
    ]
    for r in results:
        hr_c = f"{r['w6_hr_chosen']:.1%}" if r["w6_hr_chosen"] is not None else "N/A"
        hr_b = f"{r['w6_hr_baseline']:.1%}" if r["w6_hr_baseline"] is not None else "N/A"
        md_lines.append(
            f"| {r['ticker']} | {r['chosen_threshold']:.2f} | {r['val_prec_oof']:.1%} | {r['val_n_oof']} "
            f"| {hr_c} | {r['w6_n_chosen']} | {hr_b} | {r['w6_n_baseline']} |"
        )

    md_lines += [
        "",
        "## Aggregate W6",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Per-ticker thresholds BUY hit rate | {agg_chosen:.1%} (n={n_chosen_total}) |",
        f"| Fixed 0.55 baseline BUY hit rate   | {agg_baseline:.1%} (n={n_baseline_total}) |",
        f"| Delta                               | {delta:+.2f}pp |",
        f"| Threshold min / median / max        | {thresh_min:.2f} / {thresh_median:.2f} / {thresh_max:.2f} |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {verdict_reason}",
        "",
        "> Note: Per-ticker thresholds are POLICY decisions — the operator reviews before integration.",
        "> Thresholds were chosen on OOF validation (never on W6 holdout) to avoid",
        "> threshold-selection bias.",
        "",
        "## Methodology note",
        "",
        "OOF predictions come from PurgedTimeSeriesSplit (5 folds, 20-day embargo) on the",
        "training data. This gives unbiased validation probabilities without touching W6.",
        "The final model is retrained on the full training set before W6 evaluation.",
    ]

    findings_path = OUT / "exp66_findings.md"
    findings_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nFindings written → {findings_path}")

    # ── Save thresholds (if SHIP or PARK) ────────────────────────────────────
    if verdict in ("SHIP", "PARK"):
        thresh_path = OUT / "per_ticker_thresholds.json"
        payload = {
            "exp": "exp66",
            "verdict": verdict,
            "agg_w6_hr_chosen": round(agg_chosen, 4),
            "agg_w6_hr_baseline": round(agg_baseline, 4),
            "delta_pp": round(delta, 2),
            "note": "the operator reviews before integration — do NOT auto-apply",
            "thresholds": per_ticker_thresholds,
        }
        thresh_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Thresholds saved → {thresh_path}")

    # ── Print summary for completion note ─────────────────────────────────────
    print(f"\n{'='*60}")
    print("COMPLETION SUMMARY")
    print(f"  Aggregate W6 BUY@chosen-thresholds: {agg_chosen:.1%}")
    print(f"  Aggregate W6 BUY@0.55 baseline:     {agg_baseline:.1%}")
    print(f"  Delta: {delta:+.2f}pp")
    print(f"  Threshold variation: min={thresh_min:.2f}  median={thresh_median:.2f}  max={thresh_max:.2f}")
    print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
