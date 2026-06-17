"""
Experiment 20b: Regime-conditional ML target horizon.

Hypothesis: optimal ML prediction horizon is VIX-regime-dependent.
  HIGH_VOL (VIX 5d-avg > 22) -> 5d targets
  LOW_VOL  (VIX 5d-avg < 15) -> 20d targets
  NORMAL   (otherwise)        -> 10d targets

Run: .venv/Scripts/python.exe exp20b_regime_ml_horizon.py
"""
import sys
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available - RF only")

logging.basicConfig(level=logging.WARNING)

TICKERS = ["NVDA", "MSFT", "JNJ"]
HORIZONS = [5, 10, 20]
TRAIN_START = "2013-01-01"
TRAIN_END = "2026-05-12"
TEST_FRACTION = 0.20
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

VIX_EXP20_CACHE = OUTPUT_DIR / "exp20_vix_cache.json"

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

REGIME_RULE = {
    "HIGH_VOL": 5,
    "NORMAL": 10,
    "LOW_VOL": 20,
}


def build_vix_regime_map() -> dict:
    """
    Returns {date_str: regime_str} for 2013-2026.
    Fetches fresh VIX data regardless of exp13 cache (exp13 cache ends 2025-04-29,
    which misses last ~12 months of test period).
    """
    if VIX_EXP20_CACHE.exists():
        try:
            data = json.loads(VIX_EXP20_CACHE.read_text(encoding="utf-8"))
            if len(data) > 100:
                print(f"Loaded VIX regime map from cache: {len(data)} days")
                return data
        except Exception:
            pass

    print("Fetching ^VIX for 2013-2026...")
    start_pad = "2012-12-01"  # extra padding for 5d rolling
    df = yf.download("^VIX", start=start_pad, end=TRAIN_END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].rename(columns={"Close": "vix"}).dropna()

    # tz-normalize to avoid VIX (America/Chicago) vs equity (America/New_York) mismatch
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df["vix_5d"] = df["vix"].rolling(5, min_periods=3).mean()

    def _regime(v):
        if pd.isna(v):
            return "NORMAL"
        if v > 22:
            return "HIGH_VOL"
        if v < 15:
            return "LOW_VOL"
        return "NORMAL"

    df["regime"] = df["vix_5d"].apply(_regime)
    regime_map = {str(idx.date()): row["regime"] for idx, row in df.iterrows()}
    VIX_EXP20_CACHE.write_text(json.dumps(regime_map), encoding="utf-8")
    print(f"  Fetched {len(df)} VIX rows, saved to {VIX_EXP20_CACHE}")

    counts = defaultdict(int)
    for v in regime_map.values():
        counts[v] += 1
    print(f"  Full-period regime counts: {dict(counts)}")
    return regime_map


def build_target(feat: pd.DataFrame, n_days: int) -> pd.Series:
    close_s = feat["Close"]
    returns = close_s.pct_change()
    fwd_ret = close_s.pct_change(n_days).shift(-n_days)
    fwd_vol = returns.rolling(20).std() * np.sqrt(n_days)
    fwd_sharpe = fwd_ret / (fwd_vol + 1e-6)
    rolling_median = fwd_sharpe.rolling(252, min_periods=60).median()
    target = (fwd_sharpe > rolling_median).astype(float)
    return target


def safe_auc(y_true, y_score):
    """Returns AUC or None if insufficient samples/classes."""
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    if len(y_true) < 5:
        return None
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return round(float(roc_auc_score(y_true, y_score)), 4)
    except Exception:
        return None


def hit_rate_at_threshold(y_true, y_score, threshold=0.55):
    """Fraction of predictions above threshold that are correct (class=1)."""
    mask = np.array(y_score) > threshold
    if mask.sum() == 0:
        return None, 0
    hits = np.array(y_true)[mask].mean()
    return round(float(hits), 4), int(mask.sum())


def run_ticker_horizon(ticker: str, n_days: int, feat_base: pd.DataFrame, regime_map: dict):
    """
    Train on 80% train set; return per-date predictions on 20% test set
    with regime labels from VIX cache.
    Returns dict with per-regime metrics.
    """
    print(f"  [{ticker}] {n_days}d horizon ...", flush=True)

    target = build_target(feat_base, n_days)
    df = feat_base.copy()
    df["Target"] = target
    df = df.dropna(subset=["Target", "Close"])
    df = df.iloc[:-n_days] if len(df) > n_days else df

    feature_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime", "_fwd_sharpe")]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X_all = df[feature_cols].values.astype(np.float64)
    y_all = df["Target"].values.astype(np.float64)
    dates_all = [str(d.date()) if hasattr(d, 'date') else str(d)[:10] for d in df.index]

    split_idx = int(len(X_all) * (1.0 - TEST_FRACTION))
    X_train_raw, X_test_raw = X_all[:split_idx], X_all[split_idx:]
    y_train, y_test = y_all[:split_idx], y_all[split_idx:]
    test_dates = dates_all[split_idx:]

    # Winsorize + scale
    lo = np.percentile(X_train_raw, 1, axis=0)
    hi = np.percentile(X_train_raw, 99, axis=0)
    X_train = RobustScaler().fit_transform(np.clip(X_train_raw, lo, hi))
    scaler2 = RobustScaler().fit(np.clip(X_train_raw, lo, hi))
    X_test = scaler2.transform(np.clip(X_test_raw, lo, hi))

    # Train RF + XGB, average predictions
    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train)
    ens_preds = rf.predict_proba(X_test)[:, 1]

    if HAS_XGB:
        xgb = XGBClassifier(**XGB_PARAMS)
        xgb.fit(X_train, y_train)
        ens_preds = (ens_preds + xgb.predict_proba(X_test)[:, 1]) / 2.0

    # Attach regimes
    regimes = [regime_map.get(d, "NORMAL") for d in test_dates]

    # Overall AUC
    overall_auc = safe_auc(y_test, ens_preds)
    print(f"    Overall AUC={overall_auc} | n_test={len(y_test)}", flush=True)

    # Per-regime metrics
    regime_metrics = {}
    for reg in ["HIGH_VOL", "NORMAL", "LOW_VOL"]:
        mask = [r == reg for r in regimes]
        idx = [i for i, m in enumerate(mask) if m]
        if len(idx) < 5:
            regime_metrics[reg] = {
                "auc": None, "hit_rate": None, "n": len(idx),
                "note": "insufficient_samples"
            }
            continue
        y_reg = y_test[idx]
        p_reg = ens_preds[idx]
        auc = safe_auc(y_reg, p_reg)
        hit, n_above_thresh = hit_rate_at_threshold(y_reg, p_reg)
        regime_metrics[reg] = {
            "auc": auc,
            "hit_rate": hit,
            "n": len(idx),
            "n_above_threshold": n_above_thresh,
        }
        print(f"    {reg}: n={len(idx)}, AUC={auc}, hit_rate={hit}", flush=True)

    return {
        "ticker": ticker,
        "horizon": n_days,
        "n_test": len(y_test),
        "overall_auc": overall_auc,
        "regime_metrics": regime_metrics,
        "test_data": {
            "y_true": y_test.tolist(),
            "y_score": ens_preds.tolist(),
            "regimes": regimes,
            "dates": test_dates,
        },
    }


def compute_regime_conditional_auc(all_results: list) -> dict:
    """
    Rule: for each test row, use prediction from model trained with
    the regime-appropriate horizon (HIGH->5d, NORMAL->10d, LOW->20d).
    Compare vs fixed-best horizon per ticker.
    """
    print("\nComputing regime-conditional vs fixed-best AUC ...", flush=True)
    output = {}

    for ticker in TICKERS:
        ticker_results = {r["horizon"]: r for r in all_results if r["ticker"] == ticker}
        if not all(h in ticker_results for h in HORIZONS):
            print(f"  {ticker}: missing some horizons, skipping conditional rule")
            continue

        # Build common test date index (shortest horizon's test set)
        # All horizons have nearly same test dates; use 5d as reference
        ref = ticker_results[5]
        ref_dates = ref["test_data"]["dates"]
        n_ref = len(ref_dates)

        # For each test date, pick predictions from the right horizon model
        conditional_y_true = []
        conditional_y_score = []
        fixed_best_y_true = []
        fixed_best_y_score = []

        # Find fixed best horizon by overall AUC
        best_h = max(HORIZONS, key=lambda h: ticker_results[h]["overall_auc"] or 0.0)
        best_result = ticker_results[best_h]

        for i, d in enumerate(ref_dates):
            regime = ref["test_data"]["regimes"][i]
            target_h = REGIME_RULE[regime]

            # Get prediction from the target-horizon model for this date
            h_result = ticker_results[target_h]
            h_dates = h_result["test_data"]["dates"]
            # Find closest date match in the target horizon's test data
            try:
                j = h_dates.index(d)
            except ValueError:
                # Date not in this horizon's test set (edge trim differs by a few days)
                continue

            y_true_val = h_result["test_data"]["y_true"][j]
            y_score_val = h_result["test_data"]["y_score"][j]
            conditional_y_true.append(y_true_val)
            conditional_y_score.append(y_score_val)

            # Fixed best
            if i < len(best_result["test_data"]["y_true"]):
                fixed_best_y_true.append(best_result["test_data"]["y_true"][i])
                fixed_best_y_score.append(best_result["test_data"]["y_score"][i])

        cond_auc = safe_auc(conditional_y_true, conditional_y_score)
        fixed_auc = safe_auc(fixed_best_y_true, fixed_best_y_score)
        delta = round(cond_auc - fixed_auc, 4) if (cond_auc and fixed_auc) else None

        print(f"  {ticker}: conditional AUC={cond_auc}, fixed-best ({best_h}d) AUC={fixed_auc}, delta={delta}")

        output[ticker] = {
            "conditional_auc": cond_auc,
            "fixed_best_horizon": best_h,
            "fixed_best_auc": fixed_auc,
            "delta_vs_fixed": delta,
            "n_matched": len(conditional_y_true),
        }

    return output


def write_findings(all_results: list, conditional: dict):
    lines = []
    lines.append("# Experiment 20b: Regime-Conditional ML Target Horizon")
    lines.append(f"\n_Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n")

    lines.append("## Hypothesis")
    lines.append(
        "VIX regime determines the optimal ML prediction horizon: HIGH_VOL (VIX>22) -> 5d, "
        "LOW_VOL (VIX<15) -> 20d, NORMAL -> 10d. Based on exp14 finding that per-ticker optimal "
        "horizon differs (NVDA=5d, MSFT=20d, JNJ=20d) and exp13 VIX-regime signal.\n"
    )

    # 27-cell table: ticker x regime x horizon
    lines.append("## 27-Cell Result Table (Ticker x Regime x Horizon)\n")
    lines.append("| Ticker | Regime | Horizon | Ens AUC | Hit Rate | N (test days) |")
    lines.append("|--------|--------|---------|---------|----------|---------------|")

    for ticker in TICKERS:
        for reg in ["HIGH_VOL", "NORMAL", "LOW_VOL"]:
            for h in HORIZONS:
                r = next((x for x in all_results if x["ticker"] == ticker and x["horizon"] == h), None)
                if r is None:
                    lines.append(f"| {ticker} | {reg} | {h}d | N/A | N/A | N/A |")
                    continue
                rm = r["regime_metrics"].get(reg, {})
                auc = rm.get("auc", "N/A")
                hit = rm.get("hit_rate", "N/A")
                n = rm.get("n", 0)
                note = rm.get("note", "")
                auc_s = f"{auc:.4f}" if isinstance(auc, float) else str(auc)
                hit_s = f"{hit:.4f}" if isinstance(hit, float) else str(hit)
                note_s = f" *{note}*" if note else ""
                lines.append(f"| {ticker} | {reg} | {h}d | {auc_s} | {hit_s} | {n}{note_s} |")

    # Regime sample sizes
    lines.append("\n## Regime Sample Sizes (test set)\n")
    ref = next((r for r in all_results if r["ticker"] == "NVDA" and r["horizon"] == 5), None)
    if ref:
        counts = defaultdict(int)
        for reg in ref["test_data"]["regimes"]:
            counts[reg] += 1
        for reg, cnt in sorted(counts.items()):
            pct = 100.0 * cnt / len(ref["test_data"]["regimes"])
            lines.append(f"- **{reg}**: {cnt} days ({pct:.1f}%)")
    lines.append("")

    # Regime-conditional rule vs fixed best
    lines.append("## Regime-Conditional Rule vs Fixed-Best Horizon\n")
    lines.append("Rule: HIGH_VOL->5d, NORMAL->10d, LOW_VOL->20d\n")
    lines.append("| Ticker | Conditional AUC | Fixed-Best Horizon | Fixed AUC | Delta |")
    lines.append("|--------|----------------|-------------------|-----------|-------|")

    deltas = []
    for ticker in TICKERS:
        c = conditional.get(ticker, {})
        cond_auc = c.get("conditional_auc", "N/A")
        fbh = c.get("fixed_best_horizon", "N/A")
        fb_auc = c.get("fixed_best_auc", "N/A")
        delta = c.get("delta_vs_fixed", "N/A")
        cond_s = f"{cond_auc:.4f}" if isinstance(cond_auc, float) else str(cond_auc)
        fb_s = f"{fb_auc:.4f}" if isinstance(fb_auc, float) else str(fb_auc)
        d_s = f"{delta:+.4f}" if isinstance(delta, float) else str(delta)
        lines.append(f"| {ticker} | {cond_s} | {fbh}d | {fb_s} | {d_s} |")
        if isinstance(delta, float):
            deltas.append(delta)

    mean_delta = round(float(np.mean(deltas)), 4) if deltas else None
    lines.append(f"\nMean delta across tickers: **{mean_delta:+.4f}**\n" if mean_delta is not None else "\nMean delta: N/A\n")

    # Overall verdict
    lines.append("## Verdict\n")
    if mean_delta is not None and mean_delta >= 0.010:
        verdict = "**ACTIONABLE**"
        narrative = (
            f"Regime-conditional horizon selection improves mean AUC by {mean_delta:+.4f} vs fixed-best. "
            "Recommend wiring VIX-regime-conditional horizon selection into production ML training."
        )
    elif mean_delta is not None and mean_delta >= 0.003:
        verdict = "**MARGINAL**"
        narrative = (
            f"Regime-conditional horizon improves mean AUC by {mean_delta:+.4f} but below ACTIONABLE threshold (0.010). "
            "Effect is too small to justify added complexity."
        )
    else:
        verdict = "**NULL**"
        narrative = (
            f"Regime-conditional horizon selection shows delta={mean_delta} vs fixed-best. "
            "VIX regime does not meaningfully interact with optimal ML horizon. "
            "Per-ticker fixed horizon (5d NVDA, 20d MSFT/JNJ from exp14) remains the best simple rule."
        )

    lines.append(f"{verdict}: {narrative}\n")

    # Per-ticker best regime-horizon pairs
    lines.append("## Per-Ticker Best (Regime, Horizon) by AUC\n")
    for ticker in TICKERS:
        lines.append(f"### {ticker}")
        for reg in ["HIGH_VOL", "NORMAL", "LOW_VOL"]:
            best_auc = None
            best_h = None
            for h in HORIZONS:
                r = next((x for x in all_results if x["ticker"] == ticker and x["horizon"] == h), None)
                if r is None:
                    continue
                rm = r["regime_metrics"].get(reg, {})
                auc = rm.get("auc")
                if isinstance(auc, float) and (best_auc is None or auc > best_auc):
                    best_auc = auc
                    best_h = h
            lines.append(f"- {reg}: best horizon = {best_h}d (AUC={best_auc})")
        lines.append("")

    findings_path = OUTPUT_DIR / "exp20_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote findings to {findings_path}")
    return findings_path


def main():
    print("=== Experiment 20b: Regime-Conditional ML Target Horizon ===", flush=True)

    # 1. Build VIX regime map (full 2013-2026 period)
    regime_map = build_vix_regime_map()

    full_period_counts = defaultdict(int)
    for v in regime_map.values():
        full_period_counts[v] += 1
    print(f"Regime distribution (full period): {dict(full_period_counts)}")

    # 2. For each ticker x horizon, train + get dated test predictions
    all_results = []
    for ticker in TICKERS:
        print(f"\n=== {ticker} ===", flush=True)
        print(f"  Fetching OHLCV {TRAIN_START} -> {TRAIN_END}...", flush=True)
        raw = fetch_ohlcv(ticker, TRAIN_START, TRAIN_END, use_cache=True)
        feat_base = compute_features(raw)
        print(f"  Features: {len(feat_base)} rows, {feat_base.shape[1]} cols", flush=True)

        for n_days in HORIZONS:
            res = run_ticker_horizon(ticker, n_days, feat_base, regime_map)
            all_results.append(res)

    # 3. Compute regime-conditional rule vs fixed-best
    conditional = compute_regime_conditional_auc(all_results)

    # 4. Save raw results (strip test_data to keep file small)
    results_slim = []
    for r in all_results:
        r_slim = {k: v for k, v in r.items() if k != "test_data"}
        results_slim.append(r_slim)

    results_path = OUTPUT_DIR / "exp20_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"per_cell": results_slim, "conditional": conditional}, f, indent=2)
    print(f"\nSaved results to {results_path}")

    # 5. Write findings
    write_findings(all_results, conditional)

    # 6. Summary print
    print("\n=== SUMMARY ===", flush=True)
    print(f"{'Ticker':<8} {'Horizon':<10} {'HIGH_VOL AUC':<16} {'NORMAL AUC':<14} {'LOW_VOL AUC':<14} {'Overall AUC'}", flush=True)
    for ticker in TICKERS:
        for h in HORIZONS:
            r = next((x for x in all_results if x["ticker"] == ticker and x["horizon"] == h), None)
            if r is None:
                continue
            rm = r["regime_metrics"]
            hv = rm.get("HIGH_VOL", {}).get("auc", "N/A")
            nv = rm.get("NORMAL", {}).get("auc", "N/A")
            lv = rm.get("LOW_VOL", {}).get("auc", "N/A")
            ov = r.get("overall_auc", "N/A")
            hv_s = f"{hv:.4f}" if isinstance(hv, float) else str(hv)
            nv_s = f"{nv:.4f}" if isinstance(nv, float) else str(nv)
            lv_s = f"{lv:.4f}" if isinstance(lv, float) else str(lv)
            ov_s = f"{ov:.4f}" if isinstance(ov, float) else str(ov)
            print(f"{ticker:<8} {h}d        {hv_s:<16} {nv_s:<14} {lv_s:<14} {ov_s}", flush=True)

    print("\nConditional rule results:", flush=True)
    for ticker, c in conditional.items():
        print(f"  {ticker}: conditional={c.get('conditional_auc')}, fixed-best={c.get('fixed_best_auc')} ({c.get('fixed_best_horizon')}d), delta={c.get('delta_vs_fixed')}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
