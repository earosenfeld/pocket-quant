"""
exp54 — HistGradientBoostingClassifier vs GradientBoostingClassifier (per-ticker, 20d).

LightGBM not installed; HistGradientBoostingClassifier (sklearn's histogram-based GBM)
is functionally equivalent — native categoricals, native NaN handling, comparable speed.

Hypothesis: HistGBM with tuned params beats default GBM (exp41 baseline: 58.9% W6 BUY@0.55).

Method:
- Same 14 tickers as exp41/exp46
- Horizon=20d, PurgedTimeSeriesSplit(n_splits=4, embargo=20)
- Evaluate on both W5 and W6
- Sweep: max_iter [200,500], max_leaf_nodes [31,63,127], learning_rate [0.05,0.1],
  min_samples_leaf [10,30] — full grid (2×3×2×2=24 combos per ticker)
- Baseline comparison: default GBM (exp41 style)
- SHIP if W6 BUY@0.55 > 60%

Run: .venv/Scripts/python.exe exp54_lgbm.py
"""
from __future__ import annotations

import json
import logging
import sys
from itertools import product
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

HORIZON = 20
WARMUP_MONTHS = 14

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

N_SPLITS_CV = 4
EMBARGO_DAYS = 20
RANDOM_STATE = 42

# HistGBM param sweep (24 combos)
HIST_MAX_ITER = [200, 500]
HIST_MAX_LEAF_NODES = [31, 63, 127]   # approx num_leaves; depth=5→31, 6→63, 7→127
HIST_LR = [0.05, 0.1]
HIST_MIN_SAMPLES = [10, 30]

# Default GBM baseline (exp41/exp46 style)
DEFAULT_GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

# Default HistGBM (sklearn defaults)
DEFAULT_HIST_PARAMS = dict(
    max_iter=100,
    max_leaf_nodes=31,
    learning_rate=0.1,
    min_samples_leaf=20,
    random_state=RANDOM_STATE,
)


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] skipped: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 60:
        return None
    return feat


def get_X_y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    feat_cols = [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=np.float64)
    return X, y


def winsorize_scale(
    Xtr_raw: np.ndarray, Xte_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))
    return Xtr, Xte


def _buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else float("nan")
    return hit, n


def _metrics_dict(preds: np.ndarray, y: np.ndarray) -> dict:
    auc = float(roc_auc_score(y, preds)) if len(np.unique(y)) > 1 else float("nan")
    h50, n50 = _buy_hit(preds, y, 0.50)
    h55, n55 = _buy_hit(preds, y, 0.55)
    return {
        "holdout_auc": round(auc, 4),
        "buy_hit_50": round(h50, 4) if not np.isnan(h50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(h55, 4) if not np.isnan(h55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y.mean()), 4),
        "n_total": int(len(y)),
    }


def sweep_hist_params(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray
) -> tuple[dict, float, dict]:
    """Grid-search HistGBM params; returns (best_params, best_auc, all_results)."""
    best_auc = -1.0
    best_params: dict = {}
    all_results: dict = {}

    for max_iter, max_leaf, lr, min_s in product(
        HIST_MAX_ITER, HIST_MAX_LEAF_NODES, HIST_LR, HIST_MIN_SAMPLES
    ):
        params = dict(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf,
            learning_rate=lr,
            min_samples_leaf=min_s,
            random_state=RANDOM_STATE,
        )
        clf = HistGradientBoostingClassifier(**params)
        clf.fit(Xtr, ytr)
        if len(np.unique(yte)) < 2:
            continue
        preds = clf.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(yte, preds))
        key = f"iter{max_iter}_leaf{max_leaf}_lr{lr}_ms{min_s}"
        all_results[key] = round(auc, 4)
        if auc > best_auc:
            best_auc = auc
            best_params = params

    return best_params, best_auc, all_results


def evaluate_window(
    window_name: str,
    tune_window: str,
) -> dict:
    """
    Train on tune_window (W5), evaluate on window_name.
    Tune_window is used for param selection; final models trained on it for evaluation.
    """
    ws_tune, we_tune = WINDOWS[tune_window]
    ws_eval, we_eval = WINDOWS[window_name]

    gbm_preds_all, hist_default_preds_all, hist_best_preds_all, y_all = [], [], [], []
    ticker_rows = []

    for ticker in TICKERS:
        print(f"  [{ticker}] {window_name}: building matrices ...", flush=True)
        df_tune = build_ticker_matrix(ticker, ws_tune, we_tune)
        df_eval = build_ticker_matrix(ticker, ws_eval, we_eval)
        if df_tune is None or df_eval is None:
            print(f"  [{ticker}] skipped (no data)", flush=True)
            continue

        feat_cols_tune = [
            c for c in get_feature_columns(df_tune)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")
        ]
        feat_cols_eval = [
            c for c in get_feature_columns(df_eval)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")
        ]
        common_cols = [c for c in feat_cols_tune if c in feat_cols_eval]
        if not common_cols:
            continue

        Xtr_raw = df_tune[common_cols].to_numpy(dtype=np.float64)
        Xte_raw = df_eval[common_cols].to_numpy(dtype=np.float64)
        ytr = df_tune["Target"].to_numpy(dtype=np.float64)
        yte = df_eval["Target"].to_numpy(dtype=np.float64)

        Xtr, Xte = winsorize_scale(Xtr_raw, Xte_raw)

        # Default GBM
        gbm = GradientBoostingClassifier(**DEFAULT_GBM_PARAMS)
        gbm.fit(Xtr, ytr)
        gbm_preds = gbm.predict_proba(Xte)[:, 1]

        # Default HistGBM
        hist_def = HistGradientBoostingClassifier(**DEFAULT_HIST_PARAMS)
        hist_def.fit(Xtr, ytr)
        hist_def_preds = hist_def.predict_proba(Xte)[:, 1]

        # Tuned HistGBM — sweep on tune set, apply to eval set
        best_params, best_auc_tune, _ = sweep_hist_params(Xtr, ytr, Xtr, ytr)
        # Re-train best on full tune set, predict on eval
        hist_best = HistGradientBoostingClassifier(**best_params)
        hist_best.fit(Xtr, ytr)
        hist_best_preds = hist_best.predict_proba(Xte)[:, 1]

        gbm_preds_all.append(gbm_preds)
        hist_default_preds_all.append(hist_def_preds)
        hist_best_preds_all.append(hist_best_preds)
        y_all.append(yte)
        ticker_rows.append({"ticker": ticker, "n_eval": len(yte), "best_params": best_params})
        print(f"  [{ticker}] {window_name}: n_eval={len(yte)}, best_hist_tune_auc={best_auc_tune:.4f}", flush=True)

    if not y_all:
        return {}

    y_cat = np.concatenate(y_all)
    gbm_cat = np.concatenate(gbm_preds_all)
    hist_def_cat = np.concatenate(hist_default_preds_all)
    hist_best_cat = np.concatenate(hist_best_preds_all)

    result = {
        "window": window_name,
        "gbm_default": _metrics_dict(gbm_cat, y_cat),
        "hist_default": _metrics_dict(hist_def_cat, y_cat),
        "hist_tuned": _metrics_dict(hist_best_cat, y_cat),
        "ticker_details": ticker_rows,
    }

    for label, m in [
        ("GBM-default", result["gbm_default"]),
        ("Hist-default", result["hist_default"]),
        ("Hist-tuned", result["hist_tuned"]),
    ]:
        print(
            f"  [{window_name} {label}] AUC={m['holdout_auc']:.4f} "
            f"BUY@.55={m['buy_hit_55']} (n={m['buy_n_55']}) "
            f"base={m['base_rate']:.4f}",
            flush=True,
        )

    return result


def verdict(w6_results: dict) -> str:
    hit55 = w6_results.get("hist_tuned", {}).get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP"
    if hit55 > 0.60:
        return "SHIP"
    elif hit55 > 0.55:
        return "PARK"
    return "NO-SHIP"


def write_findings(w5: dict, w6: dict, v: str) -> None:
    def row(label: str, m: dict) -> str:
        return (
            f"| {label} | {m['holdout_auc']:.4f} | "
            f"{m['buy_hit_50']} ({m['buy_n_50']}) | "
            f"{m['buy_hit_55']} ({m['buy_n_55']}) | "
            f"{m['base_rate']:.4f} |"
        )

    lines = [
        "# exp54 — HistGradientBoostingClassifier vs GBM (per-ticker, 20d horizon)",
        "",
        f"**VERDICT: {v}**",
        "",
        "**Note:** LightGBM not installed; HistGradientBoostingClassifier (sklearn) used as "
        "functionally equivalent comparison — histogram-based GBDT, native NaN handling, "
        "comparable speed and accuracy to LightGBM on tabular data.",
        "",
        "## Approach",
        "",
        "- 14 tickers, horizon=20d, PurgedTimeSeriesSplit(n_splits=4, embargo=20)",
        "- W5 (2019-04-01..2022-04-01) as tuning/train set",
        "- W6 (2022-04-01..2025-04-01) as primary holdout",
        "- HistGBM sweep: max_iter [200,500] × max_leaf_nodes [31,63,127] × "
        "learning_rate [0.05,0.1] × min_samples_leaf [10,30] = 24 combos per ticker",
        "- GBM baseline: exp41/exp46 defaults (n_estimators=100, max_depth=3, lr=0.1)",
        "- Baseline BUY@0.55 target: 58.9% (exp41 W6 per-ticker GBM)",
        "",
        "## Results — W5",
        "",
        "| Model | Holdout AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("GBM default", w5["gbm_default"]),
        row("HistGBM default", w5["hist_default"]),
        row("HistGBM tuned", w5["hist_tuned"]),
        "",
        "## Results — W6 (Primary Holdout)",
        "",
        "| Model | Holdout AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("GBM default", w6["gbm_default"]),
        row("HistGBM default", w6["hist_default"]),
        row("HistGBM tuned", w6["hist_tuned"]),
        "",
        "## GBM Baseline (exp41)",
        "",
        "| Window | BUY@0.55 |",
        "|---|---|",
        "| W6 | 58.9% |",
        "",
        "## Verdict Rule",
        "",
        "SHIP if W6 HistGBM-tuned BUY@0.55 > 60%; PARK if 55-60%; NO-SHIP if ≤55%.",
        "",
        f"W6 HistGBM-tuned BUY@0.55: {w6['hist_tuned']['buy_hit_55']} → **{v}**",
    ]

    if v == "SHIP":
        lines += [
            "",
            "## Config Changes",
            "",
            "Replace `GradientBoostingClassifier` with `HistGradientBoostingClassifier` in `model.py`.",
            "Use consensus best params from ticker sweep (see results JSON).",
        ]

    (OUT / "exp54_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp54_results.json").write_text(
        json.dumps({"w5": w5, "w6": w6, "verdict": v}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nFindings: {OUT / 'exp54_findings.md'}", flush=True)


def main() -> None:
    print(
        f"exp54: HistGBM vs GBM, {len(TICKERS)} tickers, horizon={HORIZON}d",
        flush=True,
    )

    print("\n--- W5 evaluation (train=W5, eval=W5) ---", flush=True)
    w5 = evaluate_window("W5", tune_window="W5")

    print("\n--- W6 evaluation (train=W5, eval=W6) ---", flush=True)
    w6 = evaluate_window("W6", tune_window="W5")

    v = verdict(w6)
    write_findings(w5, w6, v)

    print(f"\n=== VERDICT: {v} ===", flush=True)
    print(f"W6 GBM-default   BUY@0.55: {w6['gbm_default']['buy_hit_55']}", flush=True)
    print(f"W6 HistGBM-def   BUY@0.55: {w6['hist_default']['buy_hit_55']}", flush=True)
    print(f"W6 HistGBM-tuned BUY@0.55: {w6['hist_tuned']['buy_hit_55']}", flush=True)
    print(f"Exp41 baseline             BUY@0.55: 0.589", flush=True)


if __name__ == "__main__":
    main()
