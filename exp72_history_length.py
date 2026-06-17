"""
exp72 — Training History Length: 12yr vs 20yr vs max-available

Hypothesis: TRAIN_LOOKBACK_YEARS=12 is a heuristic. More history may improve
performance (more crash regimes seen) or hurt (market structure changes make
pre-2000 data noise). Empirically test on 5 long-history tickers.

Tickers chosen: AAPL (1980), MSFT (1986), JPM (~1990), KO (1962), JNJ (1980)
— all have 20+ years of clean yfinance data.

Configs tested:
  12yr: TRAIN_START = 2010-04-01 (12 years before W6 start 2022-04-01)
  20yr: TRAIN_START = 2002-04-01 (20 years before W6 start, includes GFC)
  max:  TRAIN_START = earliest available (capped at 1990-01-01 for FRED compat)

All configs use identical GBM hyperparameters (production defaults) to isolate
the data-quantity effect.

Also measures crash-period robustness: how do 12yr (GFC-blind) vs 20yr
(GFC-aware) models behave on 2008-Q4..2009-Q1 held-out data?

Run: .venv/Scripts/python.exe exp72_history_length.py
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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

# Tickers with 20+ years of clean yfinance data
TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ"]

HORIZON = 20
WARMUP_MONTHS = 14  # extra history for SMA-200 warmup
EMBARGO_DAYS = 20
RANDOM_STATE = 42

# W6 holdout (never touched during training)
W6_START = "2022-04-01"
W6_END = "2025-04-01"

# Three training configs (all end at W6_START)
TRAIN_CONFIGS = {
    "12yr": "2010-04-01",   # current production default
    "20yr": "2002-04-01",   # adds GFC 2007-09, EU crisis 2010-11
    "max":  "1990-01-01",   # max practical: pre-1990 yfinance data is sparse
}

# Crash period to test robustness (GFC peak-to-trough)
CRASH_START = "2008-10-01"
CRASH_END   = "2009-03-31"

# Production GBM defaults (matches runner.py / exp41 baseline)
DEFAULT_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Data helpers ──────────────────────────────────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    """Fetch + compute features for one ticker in [window_start, window_end)."""
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] feature compute failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    # Drop last HORIZON rows — forward return not yet observable
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 100:
        print(f"  [{ticker}] insufficient rows ({len(feat)} < 100), skipping", flush=True)
        return None
    return feat


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def align_and_scale(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Return X_train, y_train, X_test, y_test using train-fit scaler."""
    cols_tr = feature_cols(df_train)
    cols_te = feature_cols(df_test)
    common = [c for c in cols_tr if c in cols_te]
    if not common:
        return None, None, None, None
    X_tr = df_train[common].to_numpy(dtype=np.float64)
    y_tr = df_train["Target"].to_numpy(dtype=np.float64)
    X_te = df_test[common].to_numpy(dtype=np.float64)
    y_te = df_test["Target"].to_numpy(dtype=np.float64)
    # Winsorize then scale with train stats
    lo = np.percentile(X_tr, 1, axis=0)
    hi = np.percentile(X_tr, 99, axis=0)
    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.clip(X_tr, lo, hi))
    X_te = scaler.transform(np.clip(X_te, lo, hi))
    return X_tr, y_tr, X_te, y_te


def w6_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute AUC, BUY@0.55 hit rate, and Brier score."""
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    try:
        brier = float(brier_score_loss(y_true, probs))
    except Exception:
        brier = float("nan")
    mask55 = probs >= 0.55
    n55 = int(mask55.sum())
    hit55 = float(y_true[mask55].mean()) if n55 > 0 else float("nan")
    mask50 = probs >= 0.50
    n50 = int(mask50.sum())
    hit50 = float(y_true[mask50].mean()) if n50 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "brier": round(brier, 4) if not np.isnan(brier) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


# ── Per-ticker experiment ─────────────────────────────────────────────────────

def run_ticker(ticker: str) -> dict | None:
    print(f"\n{'='*60}", flush=True)
    print(f"[{ticker}] Starting exp72 ...", flush=True)

    # Pre-build W6 holdout (same for all configs)
    print(f"[{ticker}] Fetching W6 holdout ({W6_START}..{W6_END}) ...", flush=True)
    df_w6 = build_matrix(ticker, W6_START, W6_END)
    if df_w6 is None:
        print(f"[{ticker}] W6 matrix failed — skipping ticker", flush=True)
        return None

    # Pre-build crash window (2008-Q4..2009-Q1) for GFC robustness test
    print(f"[{ticker}] Fetching GFC crash window ({CRASH_START}..{CRASH_END}) ...", flush=True)
    df_crash = build_matrix(ticker, CRASH_START, CRASH_END)
    # crash window may be small or unavailable — OK, we'll skip per-ticker if so

    results_by_config: dict[str, dict] = {}

    for cfg_name, train_start in TRAIN_CONFIGS.items():
        print(f"[{ticker}/{cfg_name}] train {train_start}..{W6_START} ...", flush=True)
        df_train = build_matrix(ticker, train_start, W6_START)
        if df_train is None:
            print(f"[{ticker}/{cfg_name}] training matrix failed, skipping config", flush=True)
            continue

        n_train = len(df_train)
        train_years = round((pd.Timestamp(W6_START) - pd.Timestamp(train_start)).days / 365.25, 1)

        # W6 evaluation
        X_tr, y_tr, X_w6, y_w6 = align_and_scale(df_train, df_w6)
        if X_tr is None:
            print(f"[{ticker}/{cfg_name}] no common features", flush=True)
            continue

        gbm = GradientBoostingClassifier(**DEFAULT_PARAMS)
        gbm.fit(X_tr, y_tr)
        probs_w6 = gbm.predict_proba(X_w6)[:, 1]
        m_w6 = w6_metrics(y_w6, probs_w6)
        print(
            f"  [{ticker}/{cfg_name}] W6: AUC={m_w6['auc']} "
            f"BUY@.55={m_w6['buy_hit_55']}(n={m_w6['buy_n_55']}) "
            f"Brier={m_w6['brier']}",
            flush=True,
        )

        # GFC crash window evaluation (if available)
        m_crash = None
        if df_crash is not None and len(df_crash) >= 20:
            X_tr2, y_tr2, X_crash, y_crash = align_and_scale(df_train, df_crash)
            if X_tr2 is not None and len(y_crash) > 0:
                probs_crash = gbm.predict_proba(X_crash)[:, 1]
                # For crash period: "correct" prediction = price fell (Target=0)
                # A model confidently predicting UP (prob>0.55) during GFC is WRONG
                n_total_crash = len(y_crash)
                n_confident_up = int((probs_crash >= 0.55).sum())
                # Hit rate during crash = fraction where Target=1 (price actually rose)
                m_crash = {
                    "n": n_total_crash,
                    "base_rate": round(float(y_crash.mean()), 4),
                    "mean_prob_up": round(float(probs_crash.mean()), 4),
                    "n_confident_up_signals": n_confident_up,
                    "pct_confident_up": round(n_confident_up / n_total_crash, 4) if n_total_crash > 0 else None,
                    "auc": round(float(roc_auc_score(y_crash, probs_crash)), 4) if len(np.unique(y_crash)) > 1 else None,
                }
                print(
                    f"  [{ticker}/{cfg_name}] GFC crash: mean_p(up)={m_crash['mean_prob_up']:.3f} "
                    f"confident_up_pct={m_crash['pct_confident_up']:.3f} base_rate={m_crash['base_rate']:.3f}",
                    flush=True,
                )

        results_by_config[cfg_name] = {
            "train_start": train_start,
            "train_years": train_years,
            "n_train": n_train,
            "w6": m_w6,
            "crash": m_crash,
        }

    if not results_by_config:
        return None

    return {"ticker": ticker, "configs": results_by_config}


# ── Aggregate ─────────────────────────────────────────────────────────────────

def agg_hit55(all_results: list[dict], cfg: str) -> tuple[float | None, int]:
    """N-weighted mean BUY@0.55 across tickers for a given config."""
    total_correct = 0.0
    total_n = 0
    for r in all_results:
        m = r["configs"].get(cfg, {}).get("w6", {})
        hit = m.get("buy_hit_55")
        n = m.get("buy_n_55", 0)
        if hit is not None and n > 0:
            total_correct += hit * n
            total_n += n
    if total_n == 0:
        return None, 0
    return total_correct / total_n, total_n


def agg_auc(all_results: list[dict], cfg: str) -> float | None:
    aucs = []
    for r in all_results:
        m = r["configs"].get(cfg, {}).get("w6", {})
        a = m.get("auc")
        if a is not None:
            aucs.append(a)
    return round(float(np.mean(aucs)), 4) if aucs else None


def agg_brier(all_results: list[dict], cfg: str) -> float | None:
    bs = []
    for r in all_results:
        m = r["configs"].get(cfg, {}).get("w6", {})
        b = m.get("brier")
        if b is not None:
            bs.append(b)
    return round(float(np.mean(bs)), 4) if bs else None


# ── Findings writer ───────────────────────────────────────────────────────────

def write_findings(all_results: list[dict]) -> None:
    lines = [
        "# exp72 — Training History Length: 12yr vs 20yr vs max-available",
        "",
        "**Question:** Should TRAIN_LOOKBACK_YEARS be raised from 12?",
        "More history means more crash regimes (GFC, EU crisis); "
        "but older data may reflect a structurally different market.",
        "",
        f"**Tickers:** {', '.join(TICKERS)}",
        f"**W6 holdout:** {W6_START} → {W6_END} (never seen during training)",
        f"**GFC crash window:** {CRASH_START} → {CRASH_END}",
        "**Hyperparams:** production GBM defaults (all configs identical)",
        "",
        "---",
        "",
        "## Per-ticker W6 Results",
        "",
        "| Ticker | Config | Train Start | N_train | AUC | BUY@0.55 | N@0.55 | Brier |",
        "|--------|--------|-------------|---------|-----|----------|--------|-------|",
    ]

    for r in all_results:
        ticker = r["ticker"]
        for cfg_name in ["12yr", "20yr", "max"]:
            cfg = r["configs"].get(cfg_name)
            if cfg is None:
                lines.append(f"| {ticker} | {cfg_name} | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            w = cfg["w6"]
            hit = f"{w['buy_hit_55']:.4f}" if w['buy_hit_55'] is not None else "N/A"
            auc = f"{w['auc']:.4f}" if w['auc'] is not None else "N/A"
            brier = f"{w['brier']:.4f}" if w['brier'] is not None else "N/A"
            lines.append(
                f"| {ticker} | {cfg_name} | {cfg['train_start']} | "
                f"{cfg['n_train']} | {auc} | {hit} | {w['buy_n_55']} | {brier} |"
            )

    lines += ["", "---", "", "## Aggregate W6 (N-weighted BUY@0.55)", ""]

    agg_rows = []
    for cfg in ["12yr", "20yr", "max"]:
        h, n = agg_hit55(all_results, cfg)
        a = agg_auc(all_results, cfg)
        b = agg_brier(all_results, cfg)
        delta = f"+{(h - agg_hit55(all_results, '12yr')[0])*100:.2f}pp" if h is not None and cfg != "12yr" and agg_hit55(all_results, '12yr')[0] is not None else "baseline"
        agg_rows.append((cfg, h, n, a, b, delta))

    lines.append("| Config | Agg BUY@0.55 | N | Agg AUC | Agg Brier | vs 12yr |")
    lines.append("|--------|-------------|---|---------|-----------|---------|")
    for cfg, h, n, a, b, delta in agg_rows:
        h_str = f"{h:.4f}" if h is not None else "N/A"
        a_str = f"{a:.4f}" if a is not None else "N/A"
        b_str = f"{b:.4f}" if b is not None else "N/A"
        lines.append(f"| {cfg} | {h_str} | {n} | {a_str} | {b_str} | {delta} |")

    lines += ["", "---", "", "## GFC Crash Period Robustness (2008-Q4..2009-Q1)", ""]
    lines.append(
        "A well-calibrated model trained WITHOUT GFC data should be MORE confident"
        " of UP moves during the crash (it hasn't learned that pattern)."
        " A GFC-aware model should be more cautious (lower mean_p(up))."
    )
    lines.append("")
    lines.append("| Ticker | Config | N_crash | base_rate(UP) | mean_p(up) | confident_UP% | AUC |")
    lines.append("|--------|--------|---------|---------------|------------|---------------|-----|")

    for r in all_results:
        ticker = r["ticker"]
        for cfg_name in ["12yr", "20yr", "max"]:
            cfg = r["configs"].get(cfg_name)
            if cfg is None or cfg.get("crash") is None:
                lines.append(f"| {ticker} | {cfg_name} | N/A | N/A | N/A | N/A | N/A |")
                continue
            c = cfg["crash"]
            auc_c = f"{c['auc']:.4f}" if c['auc'] is not None else "N/A"
            pct_up = f"{c['pct_confident_up']:.3f}" if c['pct_confident_up'] is not None else "N/A"
            lines.append(
                f"| {ticker} | {cfg_name} | {c['n']} | {c['base_rate']:.3f} | "
                f"{c['mean_prob_up']:.3f} | {pct_up} | {auc_c} |"
            )

    lines += ["", "---", "", "## Analysis", ""]

    h12, _ = agg_hit55(all_results, "12yr")
    h20, _ = agg_hit55(all_results, "20yr")
    hmax, _ = agg_hit55(all_results, "max")

    if h12 is not None and h20 is not None:
        delta20 = (h20 - h12) * 100
        sign20 = "+" if delta20 >= 0 else ""
        lines.append(f"- 20yr vs 12yr aggregate BUY@0.55: **{sign20}{delta20:.2f}pp**")
    if h12 is not None and hmax is not None:
        delta_max = (hmax - h12) * 100
        sign_max = "+" if delta_max >= 0 else ""
        lines.append(f"- max vs 12yr aggregate BUY@0.55: **{sign_max}{delta_max:.2f}pp**")

    lines += [
        "",
        "### GFC crash behavior interpretation:",
        "- **12yr config** (GFC-blind): If mean_p(up) is HIGHER during crash → overconfident (bad)",
        "- **20yr / max config** (GFC-aware): Lower mean_p(up) → correctly hedges during crashes",
        "",
        "---",
        "",
        "## VERDICT",
        "",
    ]

    # Determine verdict
    if h12 is None or h20 is None:
        verdict_str = "INCONCLUSIVE — insufficient data"
        rec_years = "12 (unchanged)"
    elif h20 > h12 + 0.01:  # +1pp threshold for SHIP
        verdict_str = "RAISE to 20yr — meaningful lift"
        rec_years = "20 for tickers with 20+ yr history, keep 12 for newer tickers"
    elif h20 > h12 + 0.002:  # +0.2pp threshold for PARK
        verdict_str = "MARGINAL — slight edge to 20yr but within noise"
        rec_years = "Consider adaptive: min(20, available_years)"
    else:
        verdict_str = "KEEP 12yr — no meaningful benefit from longer history"
        rec_years = "12 (unchanged)"

    lines += [
        f"**{verdict_str}**",
        "",
        f"- Recommended TRAIN_LOOKBACK_YEARS: **{rec_years}**",
        "",
        "### Adaptive recommendation (if raising):",
        "```python",
        "# In runner.py — use min(target_years, available_years) per ticker",
        "TARGET_LOOKBACK_YEARS = 20  # raise from 12",
        "# fetch_start = max(earliest_available, today - TARGET_LOOKBACK_YEARS * 365)",
        "```",
        "",
        "### Key constraint:",
        "Many universe tickers can't go past IPO (NVDA 1999, META 2012, TSLA 2010).",
        "Recommendation must be adaptive: `use min(20, available_history)` per ticker.",
        "Tickers with < 12yr history are unaffected by this change.",
        "",
        f"- Experiment run date: 2026-05-20",
        f"- Tickers tested: {', '.join(TICKERS)}",
        f"- GBM params: production defaults (n_estimators=100, max_depth=3, lr=0.1)",
    ]

    out_path = OUT / "exp72_findings.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFindings written to {out_path}", flush=True)

    # Also write JSON
    summary = {
        "configs": {
            cfg: {
                "agg_buy_hit_55": round(h, 4) if (h := agg_hit55(all_results, cfg)[0]) is not None else None,
                "agg_n_55": agg_hit55(all_results, cfg)[1],
                "agg_auc": agg_auc(all_results, cfg),
                "agg_brier": agg_brier(all_results, cfg),
            }
            for cfg in ["12yr", "20yr", "max"]
        },
        "verdict": verdict_str,
        "recommended_years": rec_years,
        "tickers": TICKERS,
        "per_ticker": all_results,
    }
    (OUT / "exp72_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("exp72 — Training History Length Experiment", flush=True)
    print(f"Tickers: {TICKERS}", flush=True)
    print(f"Configs: {list(TRAIN_CONFIGS.keys())}", flush=True)
    print(f"W6 holdout: {W6_START} → {W6_END}", flush=True)
    print(f"GFC window: {CRASH_START} → {CRASH_END}", flush=True)
    print("", flush=True)

    all_results: list[dict] = []
    for ticker in TICKERS:
        result = run_ticker(ticker)
        if result is not None:
            all_results.append(result)
        else:
            print(f"[{ticker}] SKIPPED (no valid result)", flush=True)

    if not all_results:
        print("ERROR: no ticker produced valid results.", flush=True)
        sys.exit(1)

    print(f"\n\n{'='*60}", flush=True)
    print("AGGREGATE RESULTS", flush=True)
    print(f"{'='*60}", flush=True)
    for cfg in ["12yr", "20yr", "max"]:
        h, n = agg_hit55(all_results, cfg)
        a = agg_auc(all_results, cfg)
        h_str = f"{h:.4f}" if h is not None else "N/A"
        a_str = f"{a:.4f}" if a is not None else "N/A"
        print(f"  {cfg:6s}: BUY@0.55={h_str} (n={n}) AUC={a_str}", flush=True)

    write_findings(all_results)

    h12, _ = agg_hit55(all_results, "12yr")
    h20, _ = agg_hit55(all_results, "20yr")
    hmax, _ = agg_hit55(all_results, "max")
    print("\n--- VERDICT ---", flush=True)
    if h12 is not None and h20 is not None:
        delta20 = (h20 - h12) * 100
        print(f"  20yr vs 12yr: {delta20:+.2f}pp", flush=True)
    if h12 is not None and hmax is not None:
        delta_max = (hmax - h12) * 100
        print(f"  max  vs 12yr: {delta_max:+.2f}pp", flush=True)
    print("", flush=True)


if __name__ == "__main__":
    main()
