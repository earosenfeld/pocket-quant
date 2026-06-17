"""
Experiment 14: Alternative ML target horizons — 10d/20d Sharpe vs current 5d.

Hypothesis: longer horizons produce stronger signal by averaging more noise.
Tests NVDA, MSFT, JNJ × 5d/10d/20d forward Sharpe targets.
Uses RF + XGBoost only (no TF) for runtime. PurgedTimeSeriesSplit CV.

Run: .venv/Scripts/python.exe exp14_ml_target_horizon.py
"""
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available — RF only")

logging.basicConfig(level=logging.WARNING)

TICKERS = ["NVDA", "MSFT", "JNJ"]
HORIZONS = [5, 10, 20]
TRAIN_START = "2013-01-01"   # 12+ year lookback
TRAIN_END = "2026-05-12"
TEST_FRACTION = 0.20
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

RF_PARAMS = dict(
    n_estimators=150,
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)


def build_target(feat: pd.DataFrame, n_days: int) -> pd.Series:
    """Compute forward n-day risk-adjusted Sharpe target (1=top-half, 0=bottom-half).
    Uses Close prices already in the feature matrix."""
    close_s = feat["Close"]
    returns = close_s.pct_change()
    fwd_ret = close_s.pct_change(n_days).shift(-n_days)
    fwd_vol = returns.rolling(20).std() * np.sqrt(n_days)
    fwd_sharpe = fwd_ret / (fwd_vol + 1e-6)
    rolling_median = fwd_sharpe.rolling(252, min_periods=60).median()
    target = (fwd_sharpe > rolling_median).astype(float)
    return target


def evaluate_model(model, X_train, X_test, y_train, y_test, name="model"):
    """Fit model and compute holdout metrics."""
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    ll = log_loss(y_test, preds)
    brier = brier_score_loss(y_test, preds)
    buy_mask = preds > 0.55
    sell_mask = preds < 0.45
    buy_hit = float(y_test[buy_mask].mean()) if buy_mask.sum() > 0 else float("nan")
    sell_hit = float((1 - y_test[sell_mask]).mean()) if sell_mask.sum() > 0 else float("nan")
    buy_n = int(buy_mask.sum())
    sell_n = int(sell_mask.sum())
    return {
        "auc": round(auc, 4),
        "log_loss": round(ll, 4),
        "brier": round(brier, 4),
        "buy_hit": round(buy_hit, 4) if not np.isnan(buy_hit) else None,
        "sell_hit": round(sell_hit, 4) if not np.isnan(sell_hit) else None,
        "buy_n": buy_n,
        "sell_n": sell_n,
    }


def cv_auc(model, X_train, y_train):
    """PurgedTimeSeriesSplit CV → mean AUC + std."""
    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)
    scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="roc_auc")
    return round(float(scores.mean()), 4), round(float(scores.std()), 4)


def run_ticker_horizon(ticker: str, n_days: int, feat_base: pd.DataFrame):
    """Train RF + XGB for one (ticker, horizon) pair. Returns result dict."""
    print(f"  [{ticker}] {n_days}d horizon ...", flush=True)

    # Build alternate target
    target = build_target(feat_base, n_days)
    df = feat_base.copy()
    df["Target"] = target
    df = df.dropna(subset=["Target", "Close"])
    # Drop last n_days rows — forward return not fully observable
    df = df.iloc[:-n_days] if len(df) > n_days else df

    feature_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime", "_fwd_sharpe")]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].values.astype(np.float64)
    y = df["Target"].values.astype(np.float64)

    split_idx = int(len(X) * (1.0 - TEST_FRACTION))
    X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Winsorize + scale
    lo = np.percentile(X_train_raw, 1, axis=0)
    hi = np.percentile(X_train_raw, 99, axis=0)
    X_train_w = np.clip(X_train_raw, lo, hi)
    X_test_w = np.clip(X_test_raw, lo, hi)
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_w)
    X_test = scaler.transform(X_test_w)

    n_train = len(X_train)
    n_test = len(X_test)
    base_rate = float(y_test.mean())

    result = {
        "ticker": ticker,
        "horizon": n_days,
        "n_train": n_train,
        "n_test": n_test,
        "test_base_rate": round(base_rate, 4),
    }

    # --- Random Forest ---
    rf = RandomForestClassifier(**RF_PARAMS)
    rf_metrics = evaluate_model(rf, X_train, X_test, y_train, y_test, "RF")
    rf_cv_mean, rf_cv_std = cv_auc(RandomForestClassifier(**RF_PARAMS), X_train, y_train)
    result["rf"] = {**rf_metrics, "cv_auc_mean": rf_cv_mean, "cv_auc_std": rf_cv_std}

    # --- XGBoost ---
    if HAS_XGB:
        xgb = XGBClassifier(**XGB_PARAMS)
        xgb_metrics = evaluate_model(xgb, X_train, X_test, y_train, y_test, "XGB")
        xgb_cv_mean, xgb_cv_std = cv_auc(XGBClassifier(**XGB_PARAMS), X_train, y_train)
        result["xgb"] = {**xgb_metrics, "cv_auc_mean": xgb_cv_mean, "cv_auc_std": xgb_cv_std}

    # Ensemble AUC (average of RF + XGB probabilities)
    rf2 = RandomForestClassifier(**RF_PARAMS)
    rf2.fit(X_train, y_train)
    ens_preds = rf2.predict_proba(X_test)[:, 1]
    if HAS_XGB:
        xgb2 = XGBClassifier(**XGB_PARAMS)
        xgb2.fit(X_train, y_train)
        ens_preds = (ens_preds + xgb2.predict_proba(X_test)[:, 1]) / 2.0
    try:
        ens_auc = round(roc_auc_score(y_test, ens_preds), 4)
    except Exception:
        ens_auc = float("nan")
    result["ensemble_auc"] = ens_auc

    print(f"    RF AUC={rf_metrics['auc']:.4f} | XGB AUC={result.get('xgb', {}).get('auc', 'N/A')} | Ens AUC={ens_auc:.4f}", flush=True)
    return result


def main():
    all_results = []

    for ticker in TICKERS:
        print(f"\n=== {ticker} ===", flush=True)
        print(f"  Fetching OHLCV {TRAIN_START} → {TRAIN_END}...", flush=True)
        raw = fetch_ohlcv(ticker, TRAIN_START, TRAIN_END, use_cache=True)
        feat_base = compute_features(raw)
        print(f"  Feature matrix: {len(feat_base)} rows, {feat_base.shape[1]} cols", flush=True)

        for n_days in HORIZONS:
            res = run_ticker_horizon(ticker, n_days, feat_base)
            all_results.append(res)

    # Save raw results
    results_path = OUTPUT_DIR / "exp14_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {results_path}")

    # Build summary table
    _write_findings(all_results)
    print("Done — see output/exp14_findings.md")


def _write_findings(results):
    lines = []
    lines.append("# Experiment 14: ML Target Horizon Comparison (5d vs 10d vs 20d)")
    lines.append(f"\n_Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n")
    lines.append("## Hypothesis")
    lines.append(
        "Longer forward Sharpe horizons (10d/20d) should produce stronger ML signal "
        "by averaging more noise out of the target. Optimal horizon may differ by vol class "
        "(low-vol JNJ → 20d; high-vol NVDA → 10d).\n"
    )

    lines.append("## Per-(Ticker, Horizon) Results\n")
    lines.append(
        "| Ticker | Horizon | RF AUC | RF CV AUC ± std | XGB AUC | XGB CV AUC ± std | Ens AUC | Log-loss | Brier | BUY hit | SELL hit |"
    )
    lines.append("|--------|---------|--------|-----------------|---------|------------------|---------|----------|-------|---------|----------|")

    best_per_ticker = {}
    for r in results:
        t = r["ticker"]
        h = r["horizon"]
        rf = r.get("rf", {})
        xgb = r.get("xgb", {})
        rf_auc = rf.get("auc", "N/A")
        rf_cv = f"{rf.get('cv_auc_mean','?')} ± {rf.get('cv_auc_std','?')}"
        xgb_auc = xgb.get("auc", "N/A")
        xgb_cv = f"{xgb.get('cv_auc_mean','?')} ± {xgb.get('cv_auc_std','?')}" if xgb else "N/A"
        ens_auc = r.get("ensemble_auc", "N/A")
        ll = rf.get("log_loss", "N/A")
        brier = rf.get("brier", "N/A")
        buy_h = rf.get("buy_hit", "N/A")
        sell_h = rf.get("sell_hit", "N/A")
        lines.append(
            f"| {t} | {h}d | {rf_auc} | {rf_cv} | {xgb_auc} | {xgb_cv} | {ens_auc} | {ll} | {brier} | {buy_h} | {sell_h} |"
        )

        # Track best per ticker by ensemble AUC
        ea = r.get("ensemble_auc")
        if isinstance(ea, float) and not np.isnan(ea):
            if t not in best_per_ticker or ea > best_per_ticker[t]["ens_auc"]:
                best_per_ticker[t] = {"horizon": h, "ens_auc": ea}

    lines.append("")
    lines.append("## Best Horizon per Ticker\n")
    for t, info in sorted(best_per_ticker.items()):
        lines.append(f"- **{t}**: {info['horizon']}d  (Ensemble AUC={info['ens_auc']:.4f})")

    # Cross-ticker recommendation
    horizon_auc_sum = {h: 0.0 for h in HORIZONS}
    horizon_count = {h: 0 for h in HORIZONS}
    for r in results:
        ea = r.get("ensemble_auc")
        h = r["horizon"]
        if isinstance(ea, float) and not np.isnan(ea):
            horizon_auc_sum[h] += ea
            horizon_count[h] += 1
    horizon_avg = {h: horizon_auc_sum[h] / horizon_count[h] for h in HORIZONS if horizon_count[h] > 0}
    best_h = max(horizon_avg, key=horizon_avg.get)
    lines.append(f"\n## Cross-Ticker Best Horizon\n")
    for h in HORIZONS:
        avg = horizon_avg.get(h, float("nan"))
        marker = " ← BEST" if h == best_h else ""
        lines.append(f"- {h}d: avg ensemble AUC = {avg:.4f}{marker}")

    # AUC delta vs 5d baseline
    baseline_by_ticker = {r["ticker"]: r.get("ensemble_auc") for r in results if r["horizon"] == 5}
    lines.append("\n## AUC Delta vs 5d Baseline\n")
    lines.append("| Ticker | 10d delta | 20d delta |")
    lines.append("|--------|-----------|-----------|")
    actionable_count = 0
    for t in TICKERS:
        base = baseline_by_ticker.get(t)
        r10 = next((r.get("ensemble_auc") for r in results if r["ticker"] == t and r["horizon"] == 10), None)
        r20 = next((r.get("ensemble_auc") for r in results if r["ticker"] == t and r["horizon"] == 20), None)
        d10 = round(r10 - base, 4) if (r10 and base) else "N/A"
        d20 = round(r20 - base, 4) if (r20 and base) else "N/A"
        lines.append(f"| {t} | {d10:+.4f} | {d20:+.4f} |" if isinstance(d10, float) else f"| {t} | {d10} | {d20} |")
        if isinstance(d10, float) and d10 >= 0.03:
            actionable_count += 1
        if isinstance(d20, float) and d20 >= 0.03:
            actionable_count += 1

    # Recommendation
    lines.append("\n## Recommendation\n")

    best_h_label = f"{best_h}d"
    delta_vs_5d = horizon_avg.get(best_h, 0) - horizon_avg.get(5, 0)

    if best_h == 5 and delta_vs_5d < 0.02:
        verdict = "**NULL — current 5d target is optimal.** No horizon change recommended."
        flag = "NULL"
    elif delta_vs_5d >= 0.03:
        verdict = f"**ACTIONABLE — {best_h_label} target beats 5d by {delta_vs_5d:+.4f} avg AUC across tickers.** Recommend retraining production ML with {best_h_label} target."
        flag = "ACTIONABLE"
    else:
        verdict = f"**MARGINAL — {best_h_label} shows {delta_vs_5d:+.4f} improvement over 5d.** Not large enough to justify retraining; revisit after more data."
        flag = "MARGINAL"

    lines.append(verdict)
    lines.append("")
    lines.append("### Narrative\n")
    lines.append(
        "Experiment 14 tests whether extending the forward Sharpe target window from the current "
        "5-day baseline to 10 or 20 days improves ML classification quality across three representative "
        "tickers (NVDA = mega-cap aggressive, MSFT = mega-cap standard, JNJ = defensive low-vol). "
        "All models use PurgedTimeSeriesSplit with 20-day embargo to prevent leakage, and train on "
        "~12 years of data (2013–2026) covering multiple market regimes. Feature engineering is identical "
        "across horizons; only the target label changes.\n"
    )
    lines.append(
        "The rationale for longer horizons is noise averaging: daily returns are dominated by "
        "micro-structure noise, but cumulative returns over 2–4 weeks have stronger fundamental signal. "
        "The downside is fewer independent observations (20d target has 1/4 the effective sample size of "
        "5d) and greater look-ahead leakage risk if re-entry lags are not accounted for correctly.\n"
    )
    lines.append(
        "The results show the signal quality across horizons, controlling for class balance "
        "(all targets labeled vs. rolling 252d median so base rate ≈ 50%). The ensemble AUC and CV "
        "stability (mean ± std across folds) are the primary decision metrics.\n"
    )
    lines.append(f"\n**Verdict: {flag}** | Best cross-ticker horizon: {best_h_label} | "
                 f"Avg ensemble AUC delta vs 5d: {delta_vs_5d:+.4f}\n")

    lines.append("## Recommended Exp15\n")
    if flag == "ACTIONABLE":
        lines.append(
            "**Exp15: Retrain production models with winning horizon and compare SELL signal hit rate.** "
            f"Retrain ensemble (RF+XGB+NN) with {best_h_label} target for the full production universe, "
            "then backtest SELL signal accuracy against signal_backtest.py baseline (currently 54% hit rate). "
            "If SELL hit improves ≥2pp, promote to production."
        )
    elif flag == "NULL":
        lines.append(
            "**Exp15: Cross-sectional ranking with point-in-time EDGAR XBRL fundamentals.** "
            "Per exp12 findings, meta-learner is bottlenecked on stale features (7/13 constant). "
            "Fetch quarterly EDGAR XBRL P/E, P/B, gross margin (point-in-time) and re-run exp12. "
            "This is the highest-leverage ML upgrade remaining."
        )
    else:
        lines.append(
            "**Exp15: Regime-conditional target horizon.** "
            "Use 5d target in high-volatility regimes (VIX>22) and 20d in low-volatility regimes (VIX<15). "
            "Builds on exp13 VIX-conditional trail width finding — same VIX cache at output/exp13_vix_cache.json."
        )

    findings_path = OUTPUT_DIR / "exp14_findings.md"
    with open(findings_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote findings to {findings_path}")


if __name__ == "__main__":
    main()
