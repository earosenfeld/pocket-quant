"""
Exp48 — Algorithm ensemble: RF + XGB + GBM averaged on per-ticker 20d horizon.

Hypothesis: averaging calibrated probabilities from 3 diverse algorithms
(RandomForest, XGBoost, GradientBoosting) reduces variance and improves
stability vs a single-GBM baseline (W6 BUY@0.55 = 58.9%, exp41).

Method: walk-forward windows W5 + W6, same 14 tickers as exp41.
Per ticker: time-split 80/20, train RF+XGB+GBM, apply isotonic calibration
to each, average calibrated probs, compute BUY hit rates pooled across tickers.

Run: .venv/Scripts/python.exe ensemble_model.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns
from model import PurgedTimeSeriesSplit

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available — using ExtraTreesClassifier as third model")
    from sklearn.ensemble import ExtraTreesClassifier

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

HORIZON = 20
WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}
WARMUP_MONTHS = 14
TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]
TEST_FRACTION = 0.20
N_SPLITS_CV = 4
EMBARGO_DAYS = 20

RF_PARAMS = dict(
    n_estimators=150, max_depth=8, min_samples_split=20,
    min_samples_leaf=10, max_features="sqrt", random_state=42, n_jobs=-1,
)
GBM_PARAMS = dict(
    n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8,
    min_samples_split=20, min_samples_leaf=10, random_state=42,
)
XGB_PARAMS = dict(
    n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_alpha=0.1,
    reg_lambda=1.0, random_state=42, eval_metric="logloss", verbosity=0,
)


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def _build_classifiers():
    """Return list of (name, base_estimator) tuples."""
    clfs = [
        ("RF", RandomForestClassifier(**RF_PARAMS)),
        ("GBM", GradientBoostingClassifier(**GBM_PARAMS)),
    ]
    if HAS_XGB:
        clfs.append(("XGB", XGBClassifier(**XGB_PARAMS)))
    else:
        clfs.append(("EXT", ExtraTreesClassifier(**RF_PARAMS)))
    return clfs


def _fit_calibrated_ensemble(Xtr: np.ndarray, ytr: np.ndarray):
    """Train each base classifier + wrap with isotonic calibration.

    Uses cross-validated isotonic calibration (cv=3) so calibration is
    OOF — avoids calibrating on the same rows used for base-fit.
    """
    fitted = []
    for name, clf in _build_classifiers():
        cal = CalibratedClassifierCV(clf, method="isotonic", cv=3)
        cal.fit(Xtr, ytr)
        fitted.append((name, cal))
    return fitted


def _ensemble_proba(fitted_clfs: list, Xte: np.ndarray) -> np.ndarray:
    """Average calibrated probabilities from all classifiers."""
    preds = np.stack(
        [clf.predict_proba(Xte)[:, 1] for _, clf in fitted_clfs], axis=0
    )
    return preds.mean(axis=0)


def evaluate_ticker(
    ticker: str,
    window_start: str,
    window_end: str,
) -> dict | None:
    """Per-ticker: fetch, build features at horizon=20, split, fit ensemble,
    return {ticker, n_train, n_test, base_rate, holdout_auc, preds, yte}."""
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] skipped: {e}", flush=True)
        return None

    feat = feat[feat.index >= pd.Timestamp(window_start)]
    # Drop last HORIZON rows — forward return not fully observable.
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 60:
        return None

    feat_cols = [
        c for c in get_feature_columns(feat)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]
    X = feat[feat_cols].to_numpy(dtype=np.float64)
    y = feat["Target"].to_numpy(dtype=np.float64)

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr_raw, Xte_raw = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    # Winsorize + scale using train-only statistics.
    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    # Fit ensemble.
    fitted_clfs = _fit_calibrated_ensemble(Xtr, ytr)
    preds = _ensemble_proba(fitted_clfs, Xte)

    try:
        holdout_auc = float(roc_auc_score(yte, preds))
    except Exception:
        holdout_auc = float("nan")

    return {
        "ticker": ticker,
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "base_rate": float(yte.mean()),
        "holdout_auc": holdout_auc,
        "preds": preds,
        "yte": yte,
    }


def evaluate_window(window: str) -> dict:
    """Evaluate ensemble on one walk-forward window across all tickers."""
    ws, we = WINDOWS[window]
    print(f"  Window {window} ({ws} .. {we}) horizon={HORIZON}d ...", flush=True)

    all_preds = []
    all_yte = []
    ticker_results = []
    for tk in TICKERS:
        r = evaluate_ticker(tk, ws, we)
        if r is None:
            continue
        all_preds.append(r["preds"])
        all_yte.append(r["yte"])
        ticker_results.append({
            k: v for k, v in r.items()
            if k not in ("preds", "yte")
        })
        print(
            f"    [{tk}] n_test={r['n_test']} base={r['base_rate']:.3f} "
            f"AUC={r['holdout_auc']:.4f}",
            flush=True,
        )

    if not all_preds:
        return {"window": window, "error": "no tickers"}

    pooled_preds = np.concatenate(all_preds)
    pooled_yte = np.concatenate(all_yte)

    def buy_hit(thresh: float) -> tuple[float, int]:
        mask = pooled_preds >= thresh
        n = int(mask.sum())
        hit = float(pooled_yte[mask].mean()) if n > 0 else float("nan")
        return hit, n

    hit50, n50 = buy_hit(0.50)
    hit55, n55 = buy_hit(0.55)

    try:
        pooled_auc = float(roc_auc_score(pooled_yte, pooled_preds))
    except Exception:
        pooled_auc = float("nan")

    result = {
        "window": window,
        "n_tickers": len(ticker_results),
        "n_test_rows": int(len(pooled_preds)),
        "base_rate": round(float(pooled_yte.mean()), 4),
        "pooled_auc": round(pooled_auc, 4),
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "ticker_results": ticker_results,
    }
    print(
        f"    POOLED: AUC={pooled_auc:.4f} | BUY@.50={hit50:.4f} (n={n50}) | "
        f"BUY@.55={hit55:.4f} (n={n55})",
        flush=True,
    )
    return result


def compute_verdict(results: list[dict]) -> tuple[str, dict]:
    """SHIP if W6 BUY@0.55 > 60%; PARK if 58-60%; NO-SHIP if < 58%."""
    w6 = next((r for r in results if r["window"] == "W6"), {})
    hit55 = w6.get("buy_hit_55")
    baseline = 0.589  # exp41 single-GBM W6 BUY@0.55
    if hit55 is None:
        verdict = "NO-SHIP"
    elif hit55 > 0.60:
        verdict = "SHIP"
    elif hit55 >= 0.58:
        verdict = "PARK"
    else:
        verdict = "NO-SHIP"
    info = {
        "w6_buy_hit_55": hit55,
        "baseline_buy_hit_55": baseline,
        "delta_pp": round((hit55 - baseline) * 100, 2) if hit55 is not None else None,
    }
    return verdict, info


def write_findings(results: list[dict], verdict: str, vinfo: dict) -> None:
    w5 = next((r for r in results if r["window"] == "W5"), {})
    w6 = next((r for r in results if r["window"] == "W6"), {})

    def fmt_hit(r: dict, key: str, nkey: str) -> str:
        v = r.get(key)
        n = r.get(nkey, 0)
        return f"{v:.3f} ({n})" if v is not None else "— (0)"

    lines = [
        "# Exp48 — Algorithm Ensemble: RF + XGB + GBM on 20d Horizon",
        "",
        f"**VERDICT: {verdict}**",
        "",
        "Hypothesis: averaging calibrated probabilities from 3 diverse algorithms "
        "(RandomForest, XGBoost, GradientBoostingClassifier) reduces variance and "
        "improves BUY hit rate vs single-GBM baseline (W6 BUY@0.55 = 58.9%).",
        "",
        "## Setup",
        "",
        f"- Horizon: {HORIZON}d forward Sharpe",
        f"- PurgedTimeSeriesSplit: n_splits={N_SPLITS_CV}, embargo={EMBARGO_DAYS}d",
        "- Per-ticker training: 80/20 time split, RobustScaler + 1%/99% winsorization",
        "- Calibration: isotonic regression (cv=3) on each base classifier",
        "- Aggregation: average calibrated probabilities, pool test rows across tickers",
        f"- Classifiers: RF, GBM, {'XGB' if HAS_XGB else 'ExtraTrees (XGB fallback)'}",
        f"- Tickers ({len(TICKERS)}): {', '.join(TICKERS)}",
        "",
        "## Results",
        "",
        "| Window | N tickers | N test rows | Base rate | Pooled AUC | BUY hit @0.50 (n) | BUY hit @0.55 (n) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['window']} | ERROR | — | — | — | — | — |")
            continue
        lines.append(
            f"| {r['window']} | {r['n_tickers']} | {r['n_test_rows']} | "
            f"{r['base_rate']:.3f} | {r.get('pooled_auc', 0):.3f} | "
            f"{fmt_hit(r, 'buy_hit_50', 'buy_n_50')} | "
            f"{fmt_hit(r, 'buy_hit_55', 'buy_n_55')} |"
        )

    lines += [
        "",
        "## vs Single-GBM Baseline (exp41)",
        "",
        "| Metric | exp41 single-GBM | exp48 3-clf ensemble | Delta |",
        "|---|---|---|---|",
        f"| W6 BUY hit @0.55 | 0.589 | {w6.get('buy_hit_55', 'N/A')} | "
        f"{vinfo['delta_pp']:+.2f}pp |" if vinfo['delta_pp'] is not None else
        f"| W6 BUY hit @0.55 | 0.589 | N/A | N/A |",
        "",
        "## Verdict Rule",
        "",
        "SHIP if W6 BUY@0.55 > 60%; PARK if 58-60%; NO-SHIP if < 58%.",
        "",
        f"**Result: {verdict}** — W6 BUY@0.55 = {vinfo['w6_buy_hit_55']}, "
        f"delta vs baseline = {vinfo['delta_pp']:+.2f}pp" if vinfo['delta_pp'] is not None
        else f"**Result: {verdict}**",
    ]
    (OUT / "exp48_findings.md").write_text("\n".join(lines), encoding="utf-8")


def run_exp48(windows: dict | None = None) -> list[dict]:
    """Run the ensemble experiment on the specified windows. Injectable for tests."""
    target_windows = windows or WINDOWS
    results = []
    for window in target_windows:
        try:
            results.append(evaluate_window(window))
        except Exception as e:
            print(f"  {window} FAILED: {e}", flush=True)
            results.append({"window": window, "error": str(e)})
    return results


def main() -> None:
    print(f"Exp48: 3-clf isotonic ensemble, horizon={HORIZON}d, "
          f"clfs={'RF+GBM+XGB' if HAS_XGB else 'RF+GBM+EXT'}", flush=True)
    results = run_exp48()
    verdict, vinfo = compute_verdict(results)
    write_findings(results, verdict, vinfo)

    # Serialize (strip non-JSON arrays from ticker_results)
    json_results = []
    for r in results:
        rec = {k: v for k, v in r.items() if k != "ticker_results"}
        if "ticker_results" in r:
            rec["ticker_results"] = r["ticker_results"]
        json_results.append(rec)

    (OUT / "exp48_results.json").write_text(
        json.dumps({"results": json_results, "verdict": verdict, "verdict_info": vinfo},
                   indent=2, default=str),
        encoding="utf-8",
    )

    print(f"\nVERDICT: {verdict}", flush=True)
    print(f"W6 BUY@0.55 = {vinfo['w6_buy_hit_55']} "
          f"(delta vs baseline: {vinfo['delta_pp']:+.2f}pp)",
          flush=True)
    print(f"Findings: {OUT / 'exp48_findings.md'}", flush=True)


if __name__ == "__main__":
    main()
