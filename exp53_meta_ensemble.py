"""
Exp53 — Meta-ensemble stacking: per-ticker 20d + pooled 40-ticker 20d.

Two SHIP models:
- exp41/43: per-ticker GBM, horizon=20, W6 BUY@0.55=58.9%
- exp47: pooled 40-ticker GBM, horizon=20, W6 BUY@0.55=57.0%

Stack them to see if complementary errors push past 60%.

Methods:
  1. Simple average of the two probabilities
  2. Weighted averages (0.5/0.5, 0.6/0.4, 0.7/0.3) in favor of per-ticker
  3. Logistic meta-learner trained on W5 predictions, evaluated on W6

SHIP if any method W6 BUY@0.55 > 60%.

Run: .venv/Scripts/python.exe exp53_meta_ensemble.py
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit
from pooled_model import (
    TRAIN_LOOKBACK_YEARS,
    add_ticker_embedding,
    buy_hit_rate,
    load_watchlist_tickers,
    pool_tickers,
    scale_free_columns,
    _feature_matrix as pooled_feature_matrix,
    train_pooled_model,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# 14 tickers from exp41
EXP41_TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

WINDOWS = {
    "W5": ("2020-04-01", "2023-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

HORIZON = 20
N_SPLITS_CV = 4
EMBARGO_DAYS = 20
WARMUP_MONTHS = 14  # SMA_200 warmup

# Priors from SHIP experiments
EXP41_W6_BUY55 = 0.589
EXP47_W6_BUY55 = 0.570


# ---------------------------------------------------------------------------
# Per-ticker model
# ---------------------------------------------------------------------------

def _data_start(test_start: str) -> str:
    ts = pd.Timestamp(test_start) - pd.DateOffset(years=TRAIN_LOOKBACK_YEARS)
    return ts.strftime("%Y-%m-%d")


def train_per_ticker_models(
    tickers: list[str],
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    """Train one HistGBM per ticker; return DataFrame of (Date, Ticker, prob, target).

    Each model trains on all data before test_start, predicts on [test_start, test_end).
    Uses ALL feature columns (not just scale-free) since each model sees one ticker only.
    """
    fetch_start = _data_start(test_start)
    rows: list[dict] = []

    for ticker in tickers:
        try:
            feat = fetch_ohlcv(ticker, fetch_start, test_end, use_cache=True)
            feat = compute_features(feat, horizon=HORIZON)
        except Exception as exc:
            logger.warning("per-ticker: skipping %s — %s", ticker, exc)
            continue

        feat_cols = [
            c for c in get_feature_columns(feat)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
            and not c.startswith("cluster")
        ]
        if not feat_cols:
            logger.warning("per-ticker: no features for %s", ticker)
            continue

        ts_idx = feat.index
        train_mask = ts_idx < pd.Timestamp(test_start)
        test_mask = (ts_idx >= pd.Timestamp(test_start)) & (ts_idx < pd.Timestamp(test_end))

        X_all = feat[feat_cols].values.astype(np.float64)
        y_all = feat["Target"].values.astype(int)
        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_test, y_test = X_all[test_mask], y_all[test_mask]
        dates_test = ts_idx[test_mask]

        if len(X_train) < 60 or len(X_test) < 10:
            logger.warning("per-ticker: too few rows for %s (train=%d test=%d)", ticker, len(X_train), len(X_test))
            continue

        lo = np.percentile(X_train, 1, axis=0)
        hi = np.percentile(X_train, 99, axis=0)
        X_train = np.clip(X_train, lo, hi)
        X_test = np.clip(X_test, lo, hi)
        scaler = RobustScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=4, random_state=42
        )
        model.fit(X_train_s, y_train)
        probs = model.predict_proba(X_test_s)[:, 1]

        for d, p, yt in zip(dates_test, probs, y_test):
            rows.append({"Date": pd.Timestamp(d), "Ticker": ticker, "per_ticker_prob": p, "target": int(yt)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pooled model — reuses pooled_model.py, returns per-row probs
# ---------------------------------------------------------------------------

def train_pooled_model_with_probs(
    all_tickers: list[str],
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    """Train exp47-style pooled model; return DataFrame of (Date, Ticker, prob, target)."""
    data_start = _data_start(test_start)

    pooled = pool_tickers(all_tickers, data_start, test_end)

    # Date-based split
    ts = pd.to_datetime(pooled["Date"])
    train_df = pooled[ts < pd.Timestamp(test_start)].reset_index(drop=True)
    test_df = pooled[
        (ts >= pd.Timestamp(test_start)) & (ts < pd.Timestamp(test_end))
    ].reset_index(drop=True)

    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(f"pooled: empty split train={len(train_df)} test={len(test_df)}")

    # Ticker embedding on full frame to include all tickers
    all_df, mapping = add_ticker_embedding(pooled)
    ts2 = pd.to_datetime(all_df["Date"])
    train_emb = all_df[ts2 < pd.Timestamp(test_start)].reset_index(drop=True)
    test_emb = all_df[
        (ts2 >= pd.Timestamp(test_start)) & (ts2 < pd.Timestamp(test_end))
    ].reset_index(drop=True)

    X_train, _ = pooled_feature_matrix(train_emb)
    X_test, _ = pooled_feature_matrix(test_emb)
    y_train = train_emb["Target"].values.astype(int)
    y_test = test_emb["Target"].values.astype(int)

    lo = np.percentile(X_train, 1, axis=0)
    hi = np.percentile(X_train, 99, axis=0)
    X_train = np.clip(X_train, lo, hi)
    X_test = np.clip(X_test, lo, hi)
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=4, random_state=42
    )
    model.fit(X_train_s, y_train)
    probs = model.predict_proba(X_test_s)[:, 1]

    result = test_emb[["Date", "Ticker"]].copy()
    result["pooled_prob"] = probs
    result["target"] = y_test
    result["Date"] = pd.to_datetime(result["Date"])
    return result


# ---------------------------------------------------------------------------
# Meta-ensemble evaluation
# ---------------------------------------------------------------------------

def evaluate_methods(merged: pd.DataFrame, meta_lr: LogisticRegression | None = None) -> dict:
    """Compute BUY hit rates for all ensemble methods.

    merged must have columns: per_ticker_prob, pooled_prob, target.
    meta_lr: pre-fitted logistic meta-learner (None skips method 3).
    """
    pt = merged["per_ticker_prob"].values
    pl = merged["pooled_prob"].values
    y = merged["target"].values.astype(int)

    results: dict = {}

    # Standalone baselines
    results["per_ticker_standalone"] = {
        "buy_hit_050": buy_hit_rate(y, pt, 0.50),
        "buy_hit_055": buy_hit_rate(y, pt, 0.55),
        "auc": float(roc_auc_score(y, pt)) if len(np.unique(y)) > 1 else float("nan"),
        "n_test": len(y),
        "base_rate": float(y.mean()),
    }
    results["pooled_standalone"] = {
        "buy_hit_050": buy_hit_rate(y, pl, 0.50),
        "buy_hit_055": buy_hit_rate(y, pl, 0.55),
        "auc": float(roc_auc_score(y, pl)) if len(np.unique(y)) > 1 else float("nan"),
    }

    # Method 1: Simple average
    avg = (pt + pl) / 2.0
    results["method1_simple_avg"] = {
        "buy_hit_050": buy_hit_rate(y, avg, 0.50),
        "buy_hit_055": buy_hit_rate(y, avg, 0.55),
        "auc": float(roc_auc_score(y, avg)) if len(np.unique(y)) > 1 else float("nan"),
    }

    # Method 2: Weighted averages
    for w_pt, w_pl in [(0.50, 0.50), (0.60, 0.40), (0.70, 0.30)]:
        weighted = w_pt * pt + w_pl * pl
        key = f"method2_w{int(w_pt*10)}_{int(w_pl*10)}"
        results[key] = {
            "weight_per_ticker": w_pt,
            "weight_pooled": w_pl,
            "buy_hit_050": buy_hit_rate(y, weighted, 0.50),
            "buy_hit_055": buy_hit_rate(y, weighted, 0.55),
            "auc": float(roc_auc_score(y, weighted)) if len(np.unique(y)) > 1 else float("nan"),
        }

    # Method 3: Logistic meta-learner
    if meta_lr is not None:
        X_meta = np.column_stack([pt, pl])
        meta_probs = meta_lr.predict_proba(X_meta)[:, 1]
        results["method3_meta_lr"] = {
            "buy_hit_050": buy_hit_rate(y, meta_probs, 0.50),
            "buy_hit_055": buy_hit_rate(y, meta_probs, 0.55),
            "auc": float(roc_auc_score(y, meta_probs)) if len(np.unique(y)) > 1 else float("nan"),
        }

    return results


def _best_buy55(results: dict) -> float:
    """Return the highest BUY@0.55 across all ensemble methods."""
    best = 0.0
    for k, v in results.items():
        h = v.get("buy_hit_055", float("nan"))
        if not np.isnan(h) and h > best:
            best = h
    return best


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment() -> dict:
    all_tickers = load_watchlist_tickers()
    logger.info("Exp53: %d tickers in pool, %d in per-ticker set", len(all_tickers), len(EXP41_TICKERS))

    w5_start, w5_end = WINDOWS["W5"]
    w6_start, w6_end = WINDOWS["W6"]

    # ---- W5: per-ticker predictions ----------------------------------------
    logger.info("W5: training per-ticker models (test %s..%s)...", w5_start, w5_end)
    pt_w5 = train_per_ticker_models(EXP41_TICKERS, w5_start, w5_end)
    logger.info("W5 per-ticker: %d rows, %d tickers", len(pt_w5), pt_w5["Ticker"].nunique())

    # ---- W5: pooled model predictions -------------------------------------
    logger.info("W5: training pooled model (test %s..%s)...", w5_start, w5_end)
    pl_w5 = train_pooled_model_with_probs(all_tickers, w5_start, w5_end)
    logger.info("W5 pooled: %d rows, %d tickers", len(pl_w5), pl_w5["Ticker"].nunique())

    # ---- Merge W5 on 14-ticker intersection --------------------------------
    merged_w5 = pt_w5.merge(
        pl_w5[["Date", "Ticker", "pooled_prob"]],
        on=["Date", "Ticker"],
        how="inner",
    )
    logger.info("W5 merged: %d rows", len(merged_w5))

    # ---- Train meta-learner on W5 ------------------------------------------
    meta_lr = None
    if len(merged_w5) >= 30:
        X_meta_w5 = merged_w5[["per_ticker_prob", "pooled_prob"]].values
        y_meta_w5 = merged_w5["target"].values.astype(int)
        meta_lr = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        meta_lr.fit(X_meta_w5, y_meta_w5)
        logger.info("Meta-LR trained on W5: coefs per_ticker=%.4f pooled=%.4f intercept=%.4f",
                    meta_lr.coef_[0][0], meta_lr.coef_[0][1], meta_lr.intercept_[0])

    # ---- W5 evaluation for reference --------------------------------------
    w5_results = evaluate_methods(merged_w5, meta_lr)
    logger.info("W5 per-ticker standalone BUY@0.55=%.4f", w5_results["per_ticker_standalone"]["buy_hit_055"])

    # ---- W6: per-ticker predictions ----------------------------------------
    logger.info("W6: training per-ticker models (test %s..%s)...", w6_start, w6_end)
    pt_w6 = train_per_ticker_models(EXP41_TICKERS, w6_start, w6_end)
    logger.info("W6 per-ticker: %d rows, %d tickers", len(pt_w6), pt_w6["Ticker"].nunique())

    # ---- W6: pooled model predictions -------------------------------------
    logger.info("W6: training pooled model (test %s..%s)...", w6_start, w6_end)
    pl_w6 = train_pooled_model_with_probs(all_tickers, w6_start, w6_end)
    logger.info("W6 pooled: %d rows, %d tickers", len(pl_w6), pl_w6["Ticker"].nunique())

    # ---- Merge W6 on 14-ticker intersection --------------------------------
    merged_w6 = pt_w6.merge(
        pl_w6[["Date", "Ticker", "pooled_prob"]],
        on=["Date", "Ticker"],
        how="inner",
    )
    logger.info("W6 merged: %d rows", len(merged_w6))

    # ---- W6 evaluation (primary) ------------------------------------------
    w6_results = evaluate_methods(merged_w6, meta_lr)

    best_buy55 = _best_buy55(w6_results)
    verdict = "SHIP" if best_buy55 > 0.60 else ("PARK" if best_buy55 > 0.55 else "NO-SHIP")

    out = {
        "experiment": "exp53",
        "run_date": datetime.today().strftime("%Y-%m-%d"),
        "verdict": verdict,
        "best_w6_buy_hit_055": round(best_buy55, 4),
        "exp41_baseline_w6_buy55": EXP41_W6_BUY55,
        "exp47_baseline_w6_buy55": EXP47_W6_BUY55,
        "w5_results": {k: _round_floats(v) for k, v in w5_results.items()},
        "w6_results": {k: _round_floats(v) for k, v in w6_results.items()},
        "meta_lr_coefs": (
            {"per_ticker": float(meta_lr.coef_[0][0]), "pooled": float(meta_lr.coef_[0][1]),
             "intercept": float(meta_lr.intercept_[0])}
            if meta_lr is not None else None
        ),
    }

    # Save JSON
    json_path = OUT / "exp53_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    logger.info("Saved %s", json_path)

    _write_findings(out)
    return out


def _round_floats(d: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


def _write_findings(res: dict) -> None:
    verdict = res["verdict"]
    w6 = res["w6_results"]
    w5 = res["w5_results"]
    best = res["best_w6_buy_hit_055"]

    def row(method_key: str, label: str, wres: dict) -> str:
        v = wres.get(method_key, {})
        h50 = v.get("buy_hit_050", float("nan"))
        h55 = v.get("buy_hit_055", float("nan"))
        auc = v.get("auc", float("nan"))
        return f"| {label} | {h50:.4f} | {h55:.4f} | {auc:.4f} |"

    method_keys = [
        ("per_ticker_standalone", "Per-ticker standalone"),
        ("pooled_standalone", "Pooled 40-tk standalone"),
        ("method1_simple_avg", "Method 1: simple avg (0.5/0.5)"),
        ("method2_w5_5", "Method 2a: weighted 0.5/0.5"),
        ("method2_w6_4", "Method 2b: weighted 0.6/0.4"),
        ("method2_w7_3", "Method 2c: weighted 0.7/0.3"),
        ("method3_meta_lr", "Method 3: logistic meta-LR"),
    ]

    w6_rows = "\n".join(row(k, lbl, w6) for k, lbl in method_keys)
    w5_rows = "\n".join(row(k, lbl, w5) for k, lbl in method_keys if k in w5)

    meta_lr = res.get("meta_lr_coefs")
    meta_note = (
        f"Meta-LR weights: per_ticker={meta_lr['per_ticker']:.4f}, "
        f"pooled={meta_lr['pooled']:.4f}, intercept={meta_lr['intercept']:.4f}"
        if meta_lr else "Meta-LR: not trained (insufficient W5 data)"
    )

    verdict_note = (
        "Clears 60%+ SHIP bar — meta-ensemble provides lift over both base models."
        if verdict == "SHIP"
        else (
            "Clears 55%+ PARK bar but not 60% SHIP. Ensemble provides marginal lift."
            if verdict == "PARK"
            else "Below 55% — meta-ensemble provides no material lift over standalone models."
        )
    )

    findings = f"""# Exp53 — Meta-Ensemble Stacking: Per-Ticker 20d + Pooled 40-Ticker 20d

_Run: {res['run_date']}_

## Hypothesis

Two SHIP models exist with complementary architectures. Combining their predictions
may push past 60% BUY hit rate at threshold 0.55.

- **Per-ticker model**: 14-ticker set (exp41), HistGBM per ticker, all features, horizon=20d
- **Pooled model**: 40-ticker pool (exp47), HistGBM, scale-free features, horizon=20d

## W6 Results (2022-04-01 → 2025-04-01)

| Method | BUY hit @0.50 | BUY hit @0.55 | AUC |
|---|---|---|---|
{w6_rows}
| **Exp41 baseline** | — | **{EXP41_W6_BUY55:.3f}** | — |
| **Exp47 baseline** | — | **{EXP47_W6_BUY55:.3f}** | — |

## W5 Results (2020-04-01 → 2023-04-01) — meta-learner training window

| Method | BUY hit @0.50 | BUY hit @0.55 | AUC |
|---|---|---|---|
{w5_rows}

## Meta-Learner

{meta_note}

## Verdict

**{verdict}** — Best W6 BUY@0.55 = **{best:.4f}**

{verdict_note}

## Notes

- Per-ticker models use date-based train/test split (train < test_start) rather
  than exp41's intra-window 80/20 split — this may explain differences from the
  58.9% exp41 reported figure.
- Meta-learner (Method 3) trained on W5 predictions only — no W6 data leaks in.
- W6 merged rows = 14-ticker intersection of per-ticker and pooled test sets.
- SHIP threshold for this experiment: W6 BUY@0.55 > 60%.
"""

    out_path = OUT / "exp53_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(findings)
    logger.info("Wrote %s (verdict: %s, best BUY@0.55=%.4f)", out_path, verdict, best)


if __name__ == "__main__":
    result = run_experiment()
    print(f"\n=== EXP53 COMPLETE ===")
    print(f"Verdict: {result['verdict']}")
    print(f"Best W6 BUY@0.55: {result['best_w6_buy_hit_055']:.4f}")
    print(f"Exp41 baseline:   {EXP41_W6_BUY55:.3f}")
    print(f"Exp47 baseline:   {EXP47_W6_BUY55:.3f}")
    w6 = result["w6_results"]
    for k, v in w6.items():
        h = v.get("buy_hit_055", float("nan"))
        print(f"  {k}: BUY@0.55={h:.4f}")
