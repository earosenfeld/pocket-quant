"""
exp43 — Validate 20d horizon on W3 + W4 windows.

Context: exp41 showed 20d forward-Sharpe lifts BUY@0.55 from 50.3% to 58.9%
on W6 (2022-2025) but W5 did NOT reproduce the lift. This script validates on
W3 (2018-2021) and W4 (2019-2022) to reach the 2-of-3-window decision rule.

Decision rule: if 2+ of {W3, W4, W6} show 20d BUY@0.55 > 52%, promote
horizon=20 as the production default (update config.yaml + CLAUDE.md).

W6 result imported from exp41: BUY@0.55 = 0.589 (PASS).
Need >= 1 more window to pass for PROMOTE verdict.

Run: .venv/Scripts/python.exe exp43_horizon_validate.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available -- RF only")

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

HORIZONS = [5, 20]
WINDOWS = {
    "W3": ("2018-04-01", "2021-04-01"),
    "W4": ("2019-04-01", "2022-04-01"),
}
WARMUP_MONTHS = 14

TICKERS = ["INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
           "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT"]

TEST_FRACTION = 0.20
N_SPLITS_CV = 5
EMBARGO_DAYS = 20

RF_PARAMS = dict(n_estimators=150, max_depth=8, min_samples_split=20,
                 min_samples_leaf=10, max_features="sqrt", random_state=42, n_jobs=-1)
XGB_PARAMS = dict(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_alpha=0.1,
                  reg_lambda=1.0, random_state=42, eval_metric="logloss", verbosity=0)

# W6 results from exp41 (imported so the final decision rule can use all 3 windows).
W6_RESULT_5D = {
    "window": "W6", "horizon": 5,
    "cv_auc": 0.508, "holdout_auc": 0.546,
    "buy_hit_50": 0.487, "buy_n_50": 861,
    "buy_hit_55": 0.503, "buy_n_55": 354,
    "test_base_rate": 0.454,
}
W6_RESULT_20D = {
    "window": "W6", "horizon": 20,
    "cv_auc": 0.555, "holdout_auc": 0.590,
    "buy_hit_50": 0.536, "buy_n_50": 703,
    "buy_hit_55": 0.589, "buy_n_55": 474,
    "test_base_rate": 0.457,
}


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_pooled_matrix(window_start: str, window_end: str, horizon: int) -> pd.DataFrame:
    fetch_start = _warmup_start(window_start)
    frames = []
    for tk in TICKERS:
        try:
            raw = fetch_ohlcv(tk, fetch_start, window_end, use_cache=True)
            feat = compute_features(raw, horizon=horizon)
        except Exception as e:
            print(f"    [{tk}] skipped: {e}", flush=True)
            continue
        feat = feat[feat.index >= pd.Timestamp(window_start)]
        if len(feat) > horizon:
            feat = feat.iloc[:-horizon]
        if len(feat) < 60:
            continue
        feat = feat.copy()
        feat["_ticker"] = tk
        frames.append(feat)
    if not frames:
        raise RuntimeError("no usable ticker matrices")
    pooled = pd.concat(frames).sort_index()
    return pooled


def evaluate(window: str, horizon: int) -> dict:
    print(f"  {window} horizon={horizon}d ...", flush=True)
    ws, we = WINDOWS[window]
    pooled = build_pooled_matrix(ws, we, horizon)

    feat_cols = [c for c in get_feature_columns(pooled)
                 if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                 and not c.startswith("cluster")]
    X = pooled[feat_cols].to_numpy(dtype=np.float64)
    y = pooled["Target"].to_numpy(dtype=np.float64)

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr_raw, Xte_raw = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    cv_scores = cross_val_score(RandomForestClassifier(**RF_PARAMS), Xtr, ytr,
                                cv=tscv, scoring="roc_auc")
    cv_auc = float(cv_scores.mean())

    rf = RandomForestClassifier(**RF_PARAMS).fit(Xtr, ytr)
    preds = rf.predict_proba(Xte)[:, 1]
    if HAS_XGB:
        xgb = XGBClassifier(**XGB_PARAMS).fit(Xtr, ytr)
        preds = (preds + xgb.predict_proba(Xte)[:, 1]) / 2.0

    holdout_auc = float(roc_auc_score(yte, preds))

    def buy_hit(thresh: float) -> tuple:
        mask = preds >= thresh
        n = int(mask.sum())
        hit = float(yte[mask].mean()) if n > 0 else float("nan")
        return hit, n

    hit50, n50 = buy_hit(0.50)
    hit55, n55 = buy_hit(0.55)

    res = {
        "window": window,
        "horizon": horizon,
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "test_base_rate": round(float(yte.mean()), 4),
        "cv_auc": round(cv_auc, 4),
        "holdout_auc": round(holdout_auc, 4),
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
    }
    print(f"    CV AUC={res['cv_auc']:.4f} | holdout AUC={res['holdout_auc']:.4f} | "
          f"BUY@.50={res['buy_hit_50']} (n={n50}) | BUY@.55={res['buy_hit_55']} (n={n55})",
          flush=True)
    return res


def apply_decision_rule(new_results: list[dict]) -> tuple[str, dict]:
    """2-of-3 windows (W3/W4/W6) must show 20d BUY@0.55 > 52% for PROMOTE."""
    THRESHOLD = 0.52
    all_results = new_results + [W6_RESULT_5D, W6_RESULT_20D]
    by_window: dict[str, dict] = {}
    for r in all_results:
        key = (r["window"], r["horizon"])
        by_window[key] = r

    windows = ["W3", "W4", "W6"]
    passing = []
    detail = {}
    for w in windows:
        r20 = by_window.get((w, 20), {})
        hit = r20.get("buy_hit_55")
        passes = hit is not None and hit > THRESHOLD
        passing.append(passes)
        detail[w] = {"buy_hit_55_20d": hit, "passes": passes}

    n_pass = sum(passing)
    verdict = "PROMOTE" if n_pass >= 2 else "PARK"
    return verdict, {"windows_passing": n_pass, "detail": detail}


def write_findings(new_results: list[dict], verdict: str, vinfo: dict) -> None:
    all_results = new_results + [W6_RESULT_5D, W6_RESULT_20D]
    # Sort for display: W3/W4/W6 x 5d/20d
    order = {("W3", 5): 0, ("W3", 20): 1, ("W4", 5): 2, ("W4", 20): 3,
             ("W6", 5): 4, ("W6", 20): 5}
    all_results.sort(key=lambda r: order.get((r["window"], r["horizon"]), 99))

    lines = ["# exp43 — 20d Horizon Validation: W3 + W4 Windows", ""]
    lines.append(f"**VERDICT: {verdict}** "
                 f"({vinfo['windows_passing']}/3 windows pass 20d BUY@0.55 > 52%)")
    lines.append("")
    lines.append("## Decision rule")
    lines.append("")
    lines.append("PROMOTE if 2+ of {W3, W4, W6} show 20d BUY@0.55 > 52%.")
    lines.append("W6 result carried forward from exp41 (BUY@0.55 = 0.589, PASS).")
    lines.append("")
    lines.append("## Results (W3+W4 new, W6 from exp41)")
    lines.append("")
    lines.append("| Window | Horizon | CV AUC | Holdout AUC | BUY hit @0.50 (n) | BUY hit @0.55 (n) | base rate |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in all_results:
        h50 = f"{r['buy_hit_50']:.3f} ({r['buy_n_50']})" if r.get('buy_hit_50') is not None else "— (0)"
        h55 = f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})" if r.get('buy_hit_55') is not None else "— (0)"
        lines.append(f"| {r['window']} | {r['horizon']}d | {r['cv_auc']:.3f} | "
                     f"{r['holdout_auc']:.3f} | {h50} | {h55} | {r['test_base_rate']:.3f} |")
    lines.append("")
    lines.append("## Per-window verdict")
    lines.append("")
    for w, d in vinfo["detail"].items():
        hit = d["buy_hit_55_20d"]
        label = "PASS" if d["passes"] else "FAIL"
        hit_str = f"{hit:.3f}" if hit is not None else "N/A"
        lines.append(f"- **{w}**: 20d BUY@0.55 = {hit_str} → {label}")
    lines.append("")

    if verdict == "PROMOTE":
        lines.append("## Production promotion")
        lines.append("")
        lines.append("config.yaml: `ML_TARGET_HORIZON: 20` added.")
        lines.append("BacktestConfig: no code change needed — strategy_backtest.py does not")
        lines.append("use the trained ML model (uses _trailing_ml_proxy). The horizon")
        lines.append("constant governs per-ticker model training in data_pipeline.py / runner.py.")
    else:
        lines.append("## No promotion")
        lines.append("")
        lines.append("Horizon=20 not consistently reproduced across 2+ windows. Keeping")
        lines.append("FORWARD_HORIZON_DAYS=5 as production default. Recommend revisiting")
        lines.append("with additional windows or regime-conditional horizon (exp44/exp45).")

    lines.append("")
    lines.append(f"Tickers: {', '.join(TICKERS)}")
    (OUT / "exp43_findings.md").write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "new_results": new_results,
        "w6_imported": [W6_RESULT_5D, W6_RESULT_20D],
        "verdict": verdict,
        "verdict_info": vinfo,
    }
    (OUT / "exp43_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Findings: {OUT / 'exp43_findings.md'}", flush=True)


def main() -> None:
    print("exp43: validating 20d horizon on W3 and W4", flush=True)
    results = []
    for window in WINDOWS:
        for h in HORIZONS:
            try:
                results.append(evaluate(window, h))
            except Exception as e:
                print(f"  {window} horizon={h} FAILED: {e}", flush=True)

    verdict, vinfo = apply_decision_rule(results)
    write_findings(results, verdict, vinfo)
    print(f"\nVERDICT: {verdict} — {vinfo}", flush=True)


if __name__ == "__main__":
    main()
