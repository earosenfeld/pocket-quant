"""
exp46 — Hyperparameter tuning with RandomizedSearchCV on per-ticker 20d model.

Hypothesis: default GBM hyperparameters leave signal on the table. A systematic
search over n_estimators, max_depth, learning_rate, min_samples_leaf, and subsample
should lift W6 BUY hit rate above the 58.9% exp41 baseline.

Method:
- Same 14 tickers as exp41 (INTC, AMD, NVDA, MSFT, AMZN, META, GOOGL, AAPL, JNJ,
  KO, DIS, JPM, XOM, WMT)
- Horizon=20d (production default), PurgedTimeSeriesSplit(n_splits=4, embargo=20)
- Tuning set: W5 pooled matrix (train end 2019-04-01, val=W5 window 2019-2022)
- RandomizedSearchCV n_iter=30 (per-ticker, 14 tickers)
- Holdout: W6 (2022-04-01..2025-04-01)
- Verdict: SHIP if W6 BUY@0.55 > 60%

Run: .venv/Scripts/python.exe exp46_hyperparam_tuning.py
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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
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

# W5 used for tuning; W6 is the holdout
WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

N_SPLITS_CV = 4
EMBARGO_DAYS = 20
N_ITER = 30
RANDOM_STATE = 42

PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.05, 0.08, 0.10, 0.15, 0.20],
    "min_samples_leaf": [10, 15, 20, 30, 50],
    "subsample": [0.70, 0.80, 0.90, 1.00],
}

# Default GBM params (baseline from exp41 approach)
DEFAULT_GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=RANDOM_STATE,
)


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    """Build feature matrix for a single ticker restricted to the window."""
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


def winsorize_scale(Xtr_raw: np.ndarray, Xte_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))
    return Xtr, Xte


def tune_ticker(ticker: str) -> dict | None:
    """Tune GBM params for a single ticker using W5 as the tuning set."""
    print(f"  [{ticker}] tuning on W5 ...", flush=True)
    ws5, we5 = WINDOWS["W5"]
    df5 = build_ticker_matrix(ticker, ws5, we5)
    if df5 is None:
        return None

    X5, y5 = get_X_y(df5)
    lo = np.percentile(X5, 1, axis=0)
    hi = np.percentile(X5, 99, axis=0)
    scaler = RobustScaler()
    X5_scaled = scaler.fit_transform(np.clip(X5, lo, hi))

    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    base_gbm = GradientBoostingClassifier(random_state=RANDOM_STATE)
    rscv = RandomizedSearchCV(
        base_gbm,
        PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        cv=tscv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    rscv.fit(X5_scaled, y5)
    best_params = rscv.best_params_
    w5_cv_auc = rscv.best_score_

    print(f"    W5 CV AUC={w5_cv_auc:.4f}, best={best_params}", flush=True)
    return {"ticker": ticker, "best_params": best_params, "w5_cv_auc": w5_cv_auc, "scaler_lo": lo.tolist(), "scaler_hi": hi.tolist()}


def evaluate_w6(tuning_results: list[dict]) -> dict:
    """Evaluate tuned (and default) models on W6 holdout pooled."""
    print("\n[W6] Evaluating tuned models on holdout ...", flush=True)
    ws6, we6 = WINDOWS["W6"]

    tuned_preds_all: list[np.ndarray] = []
    default_preds_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []

    ticker_to_tuning = {t["ticker"]: t for t in tuning_results}

    for ticker in TICKERS:
        df6 = build_ticker_matrix(ticker, ws6, we6)
        if df6 is None:
            print(f"  [{ticker}] W6 skipped", flush=True)
            continue

        X6, y6 = get_X_y(df6)
        if ticker not in ticker_to_tuning:
            print(f"  [{ticker}] no tuning result — skipped in W6", flush=True)
            continue

        tr = ticker_to_tuning[ticker]
        lo = np.array(tr["scaler_lo"])
        hi = np.array(tr["scaler_hi"])
        scaler = RobustScaler()

        # Build W5 again for fitting the tuned model
        ws5, we5 = WINDOWS["W5"]
        df5 = build_ticker_matrix(ticker, ws5, we5)
        if df5 is None:
            continue
        X5, y5 = get_X_y(df5)

        # Align feature columns between W5 and W6
        feat_cols5 = [
            c for c in get_feature_columns(df5)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")
        ]
        feat_cols6 = [
            c for c in get_feature_columns(df6)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")
        ]
        common_cols = [c for c in feat_cols5 if c in feat_cols6]
        if not common_cols:
            print(f"  [{ticker}] no common features — skipped", flush=True)
            continue

        X5 = df5[common_cols].to_numpy(dtype=np.float64)
        X6 = df6[common_cols].to_numpy(dtype=np.float64)
        lo = np.percentile(X5, 1, axis=0)
        hi = np.percentile(X5, 99, axis=0)
        scaler.fit(np.clip(X5, lo, hi))
        X5_sc = scaler.transform(np.clip(X5, lo, hi))
        X6_sc = scaler.transform(np.clip(X6, lo, hi))

        # Tuned model
        gbm_tuned = GradientBoostingClassifier(**tr["best_params"], random_state=RANDOM_STATE)
        gbm_tuned.fit(X5_sc, y5)
        preds_tuned = gbm_tuned.predict_proba(X6_sc)[:, 1]

        # Default baseline model
        gbm_def = GradientBoostingClassifier(**DEFAULT_GBM_PARAMS)
        gbm_def.fit(X5_sc, y5)
        preds_def = gbm_def.predict_proba(X6_sc)[:, 1]

        tuned_preds_all.append(preds_tuned)
        default_preds_all.append(preds_def)
        y_all.append(y6)
        print(f"  [{ticker}] W6 rows={len(y6)}", flush=True)

    if not y_all:
        raise RuntimeError("No W6 predictions generated")

    y_cat = np.concatenate(y_all)
    tuned_cat = np.concatenate(tuned_preds_all)
    default_cat = np.concatenate(default_preds_all)

    def metrics(preds: np.ndarray, label: str) -> dict:
        auc = float(roc_auc_score(y_cat, preds))

        def buy_hit(thresh: float) -> tuple[float, int]:
            mask = preds >= thresh
            n = int(mask.sum())
            hit = float(y_cat[mask].mean()) if n > 0 else float("nan")
            return hit, n

        h50, n50 = buy_hit(0.50)
        h55, n55 = buy_hit(0.55)
        print(f"  [{label}] holdout AUC={auc:.4f} | BUY@.50={h50:.4f}(n={n50}) | BUY@.55={h55:.4f}(n={n55})", flush=True)
        return {
            "holdout_auc": round(auc, 4),
            "buy_hit_50": round(h50, 4) if not np.isnan(h50) else None,
            "buy_n_50": n50,
            "buy_hit_55": round(h55, 4) if not np.isnan(h55) else None,
            "buy_n_55": n55,
            "base_rate": round(float(y_cat.mean()), 4),
            "n_total": int(len(y_cat)),
        }

    return {
        "tuned": metrics(tuned_cat, "TUNED"),
        "default": metrics(default_cat, "DEFAULT"),
    }


def aggregate_tuning_summary(tuning_results: list[dict]) -> dict:
    """Aggregate best params across tickers (most common value per param)."""
    from collections import Counter
    summary: dict[str, dict] = {}
    for param in PARAM_DISTRIBUTIONS.keys():
        vals = [t["best_params"].get(param) for t in tuning_results if t.get("best_params")]
        vals = [v for v in vals if v is not None]
        if vals:
            counter = Counter(vals)
            most_common = counter.most_common(1)[0][0]
            summary[param] = {"most_common": most_common, "distribution": dict(counter)}
    return summary


def verdict(w6_tuned: dict) -> str:
    hit55 = w6_tuned.get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP"
    if hit55 > 0.60:
        return "SHIP"
    elif hit55 > 0.55:
        return "PARK"
    return "NO-SHIP"


def write_findings(tuning_results: list[dict], w6_results: dict, agg: dict, v: str) -> None:
    w6t = w6_results["tuned"]
    w6d = w6_results["default"]
    avg_w5_auc = np.mean([t["w5_cv_auc"] for t in tuning_results]) if tuning_results else float("nan")

    lines = [
        "# exp46 — Hyperparameter Tuning (RandomizedSearchCV, GBM, 20d horizon)",
        "",
        f"**VERDICT: {v}**",
        "",
        "## Approach",
        "",
        "- 14 tickers, horizon=20d (production default), PurgedTimeSeriesSplit(n_splits=4, embargo=20)",
        "- W5 (2019-04-01..2022-04-01) as tuning set; RandomizedSearchCV n_iter=30 per ticker",
        "- W6 (2022-04-01..2025-04-01) as holdout — trains tuned/default on W5, evaluates on W6",
        "- GBM search space: n_estimators [100..500], max_depth [3..7], learning_rate [0.05..0.20],",
        "  min_samples_leaf [10..50], subsample [0.70..1.0]",
        "",
        "## W5 Tuning (avg across tickers)",
        "",
        f"Average W5 CV AUC across {len(tuning_results)} tickers: **{avg_w5_auc:.4f}**",
        "",
        "## W6 Holdout Results",
        "",
        "| Model | Holdout AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        f"| Tuned GBM | {w6t['holdout_auc']:.4f} | {w6t['buy_hit_50']} ({w6t['buy_n_50']}) | "
        f"{w6t['buy_hit_55']} ({w6t['buy_n_55']}) | {w6t['base_rate']:.4f} |",
        f"| Default GBM | {w6d['holdout_auc']:.4f} | {w6d['buy_hit_50']} ({w6d['buy_n_50']}) | "
        f"{w6d['buy_hit_55']} ({w6d['buy_n_55']}) | {w6d['base_rate']:.4f} |",
        "",
        "## Best Params by Ticker",
        "",
        "| Ticker | n_est | depth | lr | min_leaf | subsamp | W5 CV AUC |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in tuning_results:
        p = t.get("best_params", {})
        lines.append(
            f"| {t['ticker']} | {p.get('n_estimators','—')} | {p.get('max_depth','—')} | "
            f"{p.get('learning_rate','—')} | {p.get('min_samples_leaf','—')} | "
            f"{p.get('subsample','—')} | {t['w5_cv_auc']:.4f} |"
        )

    lines += [
        "",
        "## Aggregated Best Params (most common per param)",
        "",
    ]
    for param, info in agg.items():
        lines.append(f"- **{param}**: {info['most_common']} (distribution: {info['distribution']})")

    lines += [
        "",
        "## Verdict Rule",
        "",
        "SHIP if W6 BUY@0.55 > 60%; PARK if 55-60%; NO-SHIP if ≤55%.",
        "",
        f"Tuned W6 BUY@0.55: {w6t['buy_hit_55']:.4f} → **{v}**",
    ]

    if v == "SHIP":
        lines += [
            "",
            "## Implementation",
            "",
            "Aggregated best params should be applied to GBM in config.yaml / BacktestConfig.",
            "See aggregated section above for consensus hyperparameters.",
        ]

    (OUT / "exp46_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp46_results.json").write_text(
        json.dumps(
            {
                "tuning_results": tuning_results,
                "w6_results": w6_results,
                "aggregated_params": agg,
                "verdict": v,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nFindings: {OUT / 'exp46_findings.md'}", flush=True)


def main() -> None:
    print(f"exp46: Hyperparameter tuning, {len(TICKERS)} tickers, horizon={HORIZON}d", flush=True)
    print("Phase 1: Tune on W5 ...", flush=True)
    tuning_results = []
    for ticker in TICKERS:
        result = tune_ticker(ticker)
        if result is not None:
            tuning_results.append(result)

    print(f"\nPhase 1 done: {len(tuning_results)}/{len(TICKERS)} tickers tuned", flush=True)

    print("\nPhase 2: Evaluate on W6 holdout ...", flush=True)
    w6_results = evaluate_w6(tuning_results)

    agg = aggregate_tuning_summary(tuning_results)
    print("\nAggregated best params:", agg, flush=True)

    v = verdict(w6_results["tuned"])
    write_findings(tuning_results, w6_results, agg, v)
    print(f"\nVERDICT: {v}", flush=True)
    print(f"W6 BUY@0.55 (tuned): {w6_results['tuned']['buy_hit_55']}", flush=True)
    print(f"W6 BUY@0.55 (default): {w6_results['default']['buy_hit_55']}", flush=True)


if __name__ == "__main__":
    main()
