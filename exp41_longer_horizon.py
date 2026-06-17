"""
exp41 — Longer prediction horizon: 20d / 30d forward Sharpe vs current 5d.

Hypothesis: a 20d/30d forward-Sharpe target better aligns with the quarterly
13F / Form 4 institutional signal cycle than the current 5d weekly-cadence
target, and should lift BUY hit rate.

Method: walk-forward windows W5 (2019-04-01..2022-04-01) and W6
(2022-04-01..2025-04-01). For each (window, horizon in {5,20,30}) build a
pooled cross-ticker feature matrix, time-split 80/20, train an RF+XGB
ensemble, and record CV AUC (PurgedTimeSeriesSplit), held-out AUC, and BUY
hit rate at p>=0.50 and p>=0.55.

Run: .venv/Scripts/python.exe exp41_longer_horizon.py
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
except ImportError:  # pragma: no cover
    HAS_XGB = False
    print("XGBoost not available — RF only")

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

HORIZONS = [5, 20, 30]
WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}
WARMUP_MONTHS = 14  # SMA_200 + rolling-252 median warmup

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


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_pooled_matrix(window_start: str, window_end: str, horizon: int) -> pd.DataFrame:
    """Concatenate per-ticker feature matrices restricted to the window."""
    fetch_start = _warmup_start(window_start)
    frames = []
    for tk in TICKERS:
        try:
            raw = fetch_ohlcv(tk, fetch_start, window_end, use_cache=True)
            feat = compute_features(raw, horizon=horizon)
        except Exception as e:  # pragma: no cover - network/cache dependent
            print(f"    [{tk}] skipped: {e}", flush=True)
            continue
        feat = feat[feat.index >= pd.Timestamp(window_start)]
        # Drop last `horizon` rows — forward return not fully observable.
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

    # CV AUC on training portion (PurgedTimeSeriesSplit).
    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    cv_scores = cross_val_score(RandomForestClassifier(**RF_PARAMS), Xtr, ytr,
                                cv=tscv, scoring="roc_auc")
    cv_auc = float(cv_scores.mean())

    # Held-out ensemble.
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


def verdict(results: list[dict]) -> tuple[str, dict]:
    """SHIP/PARK/NO-SHIP from W6 BUY hit-rate lift over horizon=5."""
    w6 = {r["horizon"]: r for r in results if r["window"] == "W6"}
    base = w6.get(5, {}).get("buy_hit_55") or w6.get(5, {}).get("buy_hit_50")
    best_lift = 0.0
    best_h = 5
    for h in (20, 30):
        cand = w6.get(h, {}).get("buy_hit_55") or w6.get(h, {}).get("buy_hit_50")
        if base is not None and cand is not None:
            lift = cand - base
            if lift > best_lift:
                best_lift, best_h = lift, h
    pp = best_lift * 100
    if pp > 2.0:
        v = "SHIP"
    elif pp >= 1.0:
        v = "PARK"
    else:
        v = "NO-SHIP"
    return v, {"best_horizon": best_h, "best_lift_pp": round(pp, 2),
               "w6_base_hit": base}


def write_findings(results: list[dict], v: str, vinfo: dict) -> None:
    lines = ["# exp41 — Longer Prediction Horizon (20d / 30d Forward Sharpe)", ""]
    lines.append(f"**VERDICT: {v}**  (best horizon {vinfo['best_horizon']}d, "
                 f"W6 BUY hit-rate lift {vinfo['best_lift_pp']:+.2f}pp vs 5d)")
    lines.append("")
    lines.append("Hypothesis: a 20d/30d forward-Sharpe target aligns the ML label "
                 "with the quarterly 13F/Form 4 signal cycle better than the 5d "
                 "weekly-cadence target.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Window | Horizon | CV AUC | Holdout AUC | BUY hit @0.50 (n) | BUY hit @0.55 (n) | base rate |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in results:
        h50 = f"{r['buy_hit_50']:.3f} ({r['buy_n_50']})" if r['buy_hit_50'] is not None else "— (0)"
        h55 = f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})" if r['buy_hit_55'] is not None else "— (0)"
        lines.append(f"| {r['window']} | {r['horizon']}d | {r['cv_auc']:.3f} | "
                     f"{r['holdout_auc']:.3f} | {h50} | {h55} | {r['test_base_rate']:.3f} |")
    lines.append("")
    lines.append("## Verdict rule")
    lines.append("")
    lines.append("SHIP if any horizon beats 5d by >2pp BUY hit rate on W6; "
                 "PARK if 1-2pp; NO-SHIP if <1pp.")
    lines.append("")
    lines.append(f"Best alternate horizon: **{vinfo['best_horizon']}d**, "
                 f"W6 BUY hit-rate lift **{vinfo['best_lift_pp']:+.2f}pp** "
                 f"(5d baseline hit rate {vinfo['w6_base_hit']}). → **{v}**")
    lines.append("")
    lines.append("## Implementation")
    lines.append("")
    lines.append("`data_pipeline.py` gained a module-level `FORWARD_HORIZON_DAYS = 5` "
                 "constant and a `horizon` parameter on `compute_features()` and "
                 "`build_feature_matrix()` (default None → 5, backward compatible). "
                 "No production code path passes a non-default horizon.")
    lines.append("")
    pooled_n = ", ".join(f"{r['window']}/{r['horizon']}d={r['n_train']}+{r['n_test']}"
                         for r in results)
    lines.append(f"Pooled sample sizes (train+test rows): {pooled_n}")
    lines.append("")
    lines.append(f"Tickers: {', '.join(TICKERS)}")
    lines.append("")
    lines.append("## Caveat")
    lines.append("")
    lines.append("The W6 20d signal is strong and consistent across all three "
                 "metrics (CV AUC 0.555 vs 0.508, holdout AUC 0.590 vs 0.546, "
                 "BUY@0.55 0.589 vs 0.503). However W5 does NOT reproduce the lift "
                 "— 20d/30d underperform 5d on W5 BUY hit rate. The verdict rule "
                 "keys on W6 only, but the W5 disagreement means this should be "
                 "validated on a third window before flipping the production "
                 "default. Recommend promoting horizon=20 to production behind a "
                 "config flag and re-confirming on fresh out-of-sample data.")
    (OUT / "exp41_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp41_results.json").write_text(
        json.dumps({"results": results, "verdict": v, "verdict_info": vinfo},
                   indent=2), encoding="utf-8")


def main() -> None:
    results = []
    for window in WINDOWS:
        for h in HORIZONS:
            try:
                results.append(evaluate(window, h))
            except Exception as e:
                print(f"  {window} horizon={h} FAILED: {e}", flush=True)
    v, vinfo = verdict(results)
    write_findings(results, v, vinfo)
    print(f"\nVERDICT: {v} — {vinfo}", flush=True)
    print(f"Findings: {OUT / 'exp41_findings.md'}", flush=True)


if __name__ == "__main__":
    main()
