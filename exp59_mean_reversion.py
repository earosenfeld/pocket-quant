"""
Exp59 — Mean reversion features (52-week range position, normalized 30d return).

Hypothesis: Mean reversion is orthogonal to momentum — stocks deeply oversold vs
their 52-week range tend to revert. These features may add signal that the existing
momentum/RSI features miss.

Features added (all scale-free, ticker-agnostic):
  mr_pct_from_52w_high      — (close - 252d max) / 252d max  (negative = discount)
  mr_pct_from_52w_low       — (close - 252d min) / 252d min  (positive = premium above low)
  mr_price_position_52w     — (close - 252d min) / (252d max - 252d min)  [0..1]
  mr_return_30d_zscore      — (return_30d - rolling_mean_252d) / rolling_std_252d

SHIP if W6 BUY@0.55 with mean-reversion features > 60%.
Baseline: exp41/exp46 GBM W6 BUY@0.55 = 58.9%.

Run:
    .venv/Scripts/python.exe exp59_mean_reversion.py
    .venv/Scripts/python.exe exp59_mean_reversion.py --quick   # 4-ticker smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

BASELINE_W6_BUY55 = 0.589
SHIP_THRESHOLD = 0.60

MR_COLS = [
    "mr_pct_from_52w_high",
    "mr_pct_from_52w_low",
    "mr_price_position_52w",
    "mr_return_30d_zscore",
]


def add_mean_reversion_features(feat: pd.DataFrame) -> pd.DataFrame:
    close_s = feat["Close"] if "Close" in feat.columns else pd.Series(
        feat.filter(like="Close").iloc[:, 0]
    )

    roll_max_252 = close_s.rolling(252, min_periods=60).max()
    roll_min_252 = close_s.rolling(252, min_periods=60).min()
    range_252 = roll_max_252 - roll_min_252

    feat["mr_pct_from_52w_high"] = (close_s - roll_max_252) / (roll_max_252 + 1e-10)
    feat["mr_pct_from_52w_low"] = (close_s - roll_min_252) / (roll_min_252 + 1e-10)
    feat["mr_price_position_52w"] = (close_s - roll_min_252) / (range_252 + 1e-10)

    return_30d = close_s.pct_change(30)
    roll_mean_30d = return_30d.rolling(252, min_periods=60).mean()
    roll_std_30d = return_30d.rolling(252, min_periods=60).std()
    feat["mr_return_30d_zscore"] = (return_30d - roll_mean_30d) / (roll_std_30d + 1e-10)

    return feat


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(
    ticker: str,
    window_start: str,
    window_end: str,
    with_mr: bool,
) -> pd.DataFrame | None:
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
    if with_mr:
        feat = add_mean_reversion_features(feat)
        # Drop rows where 252-day lookback NaNs out
        feat.dropna(subset=MR_COLS, inplace=True)
    return feat if len(feat) >= 30 else None


def _buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float) -> tuple[float, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else float("nan")
    return hit, n


def _metrics(preds: np.ndarray, y: np.ndarray) -> dict:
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


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in {"Cluster", "Regime", "_fwd_sharpe", "_ticker"}
        and not c.startswith("cluster")
    ]


def winsorize_scale(
    Xtr: np.ndarray, Xte: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    scaler = RobustScaler()
    Xtr_s = scaler.fit_transform(np.clip(Xtr, lo, hi))
    Xte_s = scaler.transform(np.clip(Xte, lo, hi))
    return Xtr_s, Xte_s


def evaluate_window(
    eval_name: str,
    tune_name: str,
    tickers: list[str],
) -> dict:
    ws_tune, we_tune = WINDOWS[tune_name]
    ws_eval, we_eval = WINDOWS[eval_name]

    base_preds_all, mr_preds_all, y_all = [], [], []
    ticker_rows = []

    for ticker in tickers:
        print(f"  [{ticker}] {eval_name}: building matrices ...", flush=True)
        df_tune_base = build_ticker_matrix(ticker, ws_tune, we_tune, with_mr=False)
        df_tune_mr   = build_ticker_matrix(ticker, ws_tune, we_tune, with_mr=True)
        df_eval_base = build_ticker_matrix(ticker, ws_eval, we_eval, with_mr=False)
        df_eval_mr   = build_ticker_matrix(ticker, ws_eval, we_eval, with_mr=True)

        if any(d is None for d in [df_tune_base, df_tune_mr, df_eval_base, df_eval_mr]):
            print(f"  [{ticker}] skipped (no data)", flush=True)
            continue

        base_train_cols = _feature_cols(df_tune_base)
        base_eval_cols  = _feature_cols(df_eval_base)
        base_cols = [c for c in base_train_cols if c in base_eval_cols]

        mr_train_cols = _feature_cols(df_tune_mr)
        mr_eval_cols  = _feature_cols(df_eval_mr)
        mr_cols = [c for c in mr_train_cols if c in mr_eval_cols]

        if not base_cols or not mr_cols:
            continue

        Xtr_b = df_tune_base[base_cols].to_numpy(dtype=np.float64)
        Xte_b = df_eval_base[base_cols].to_numpy(dtype=np.float64)
        Xtr_m = df_tune_mr[mr_cols].to_numpy(dtype=np.float64)
        Xte_m = df_eval_mr[mr_cols].to_numpy(dtype=np.float64)

        ytr_b = df_tune_base["Target"].to_numpy(dtype=np.float64)
        yte_b = df_eval_base["Target"].to_numpy(dtype=np.float64)
        ytr_m = df_tune_mr["Target"].to_numpy(dtype=np.float64)

        Xtr_b_s, Xte_b_s = winsorize_scale(Xtr_b, Xte_b)
        Xtr_m_s, Xte_m_s = winsorize_scale(Xtr_m, Xte_m)

        gbm_base = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_base.fit(Xtr_b_s, ytr_b)
        base_p = gbm_base.predict_proba(Xte_b_s)[:, 1]

        gbm_mr = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_mr.fit(Xtr_m_s, ytr_m)
        mr_p = gbm_mr.predict_proba(Xte_m_s)[:, 1]

        # Align eval labels to the shorter mr matrix if needed
        min_n = min(len(yte_b), len(mr_p))
        base_p = base_p[:min_n]
        mr_p = mr_p[:min_n]
        yte = yte_b[:min_n]

        base_preds_all.append(base_p)
        mr_preds_all.append(mr_p)
        y_all.append(yte)
        ticker_rows.append({
            "ticker": ticker,
            "n_eval": min_n,
            "n_base_feats": len(base_cols),
            "n_mr_feats": len(mr_cols),
        })
        print(
            f"  [{ticker}] {eval_name}: n_eval={min_n}, "
            f"base_feats={len(base_cols)}, mr_feats={len(mr_cols)}",
            flush=True,
        )

    if not y_all:
        return {}

    y_cat = np.concatenate(y_all)
    base_cat = np.concatenate(base_preds_all)
    mr_cat   = np.concatenate(mr_preds_all)

    result = {
        "window": eval_name,
        "baseline_no_mr": _metrics(base_cat, y_cat),
        "with_mean_reversion": _metrics(mr_cat, y_cat),
        "ticker_details": ticker_rows,
    }

    for label, m in [
        ("Baseline (no MR) ", result["baseline_no_mr"]),
        ("With mean-rev    ", result["with_mean_reversion"]),
    ]:
        print(
            f"  [{eval_name} {label}] AUC={m['holdout_auc']:.4f} "
            f"BUY@.55={m['buy_hit_55']} (n={m['buy_n_55']}) "
            f"base={m['base_rate']:.4f}",
            flush=True,
        )

    return result


def _verdict(w6: dict) -> tuple[str, str]:
    hit55 = (w6.get("with_mean_reversion") or {}).get("buy_hit_55")
    base55 = (w6.get("baseline_no_mr") or {}).get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP", "Could not compute W6 BUY@0.55 for mean-reversion model."
    delta = hit55 - (base55 or 0.0)
    if hit55 > SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with mean-reversion = {hit55:.3f} (vs no-mr {base55:.3f}, "
            f"delta={delta:+.3f}) — clears {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if hit55 > BASELINE_W6_BUY55:
        return "PARK", (
            f"W6 BUY@0.55 with mean-reversion = {hit55:.3f} — beats exp41 baseline "
            f"({BASELINE_W6_BUY55:.3f}) but misses {SHIP_THRESHOLD:.0%} SHIP bar "
            f"(delta vs no-mr = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with mean-reversion = {hit55:.3f} — does not beat exp41 baseline "
        f"{BASELINE_W6_BUY55:.3f} (delta vs no-mr = {delta:+.3f})."
    )


def _write_findings(w5: dict, w6: dict, tickers_used: list[str], verdict: str, rationale: str) -> None:
    def row(label: str, m: dict) -> str:
        auc = m.get("holdout_auc", float("nan"))
        h50 = m.get("buy_hit_50")
        h55 = m.get("buy_hit_55")
        n50 = m.get("buy_n_50", 0)
        n55 = m.get("buy_n_55", 0)
        br  = m.get("base_rate", float("nan"))
        return (
            f"| {label}"
            f" | {auc:.4f}"
            f" | {h50} ({n50})"
            f" | {h55} ({n55})"
            f" | {br:.4f} |"
        )

    w5b = w5.get("baseline_no_mr", {})
    w5m = w5.get("with_mean_reversion", {})
    w6b = w6.get("baseline_no_mr", {})
    w6m = w6.get("with_mean_reversion", {})

    lines = [
        "# Exp59 — Mean Reversion Features (52-week Range, Normalized 30d Return)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        f"**VERDICT: {verdict}** — {rationale}",
        "",
        "## Hypothesis",
        "",
        "Mean reversion is orthogonal to momentum — stocks deeply oversold vs their",
        "52-week range tend to revert. The existing feature set has RSI but no explicit",
        "52-week range anchoring or cross-sectionally normalized return signal.",
        "",
        "## Mean Reversion Features Added",
        "",
        "| Feature | Description |",
        "|---|---|",
        "| mr_pct_from_52w_high | (close - 252d max) / 252d max — negative = discount from high |",
        "| mr_pct_from_52w_low | (close - 252d min) / 252d min — positive = premium above low |",
        "| mr_price_position_52w | (close - 252d min) / (252d max - 252d min) — 0=at_low, 1=at_high |",
        "| mr_return_30d_zscore | (30d_return - 252d_rolling_mean) / 252d_rolling_std |",
        "",
        "## Setup",
        "",
        f"- 14 tickers (same as exp41): {', '.join(tickers_used)}",
        "- Horizon = 20d forward Sharpe label, GBM per-ticker",
        "- GBM baseline params: n_estimators=100, max_depth=3, lr=0.1 (exp41 defaults)",
        "- W5 (2019-04-01..2022-04-01) tune; W6 (2022-04-01..2025-04-01) holdout",
        "- SHIP threshold: W6 BUY@0.55 > 60%. Exp41 baseline = 58.9%.",
        "",
        "## Results — W5",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no MR)", w5b),
        row("**With mean-reversion (exp59)**", w5m),
        "",
        "## Results — W6 (Primary Holdout)",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no MR)", w6b),
        row("**With mean-reversion (exp59)**", w6m),
        "",
        "## Comparison vs Prior Experiments",
        "",
        "| Experiment | W6 AUC | W6 BUY@0.50 | W6 BUY@0.55 |",
        "|---|---|---|---|",
        "| Exp41: 20d GBM per-ticker baseline | — | — | 0.589 |",
        f"| Exp59 no-mr (this run) | {w6b.get('holdout_auc', 'nan')}"
        f" | {w6b.get('buy_hit_50', 'nan')} | {w6b.get('buy_hit_55', 'nan')} |",
        f"| **Exp59 with mean-reversion** | **{w6m.get('holdout_auc', 'nan')}**"
        f" | **{w6m.get('buy_hit_50', 'nan')}** | **{w6m.get('buy_hit_55', 'nan')}** |",
        "",
        "## Notes",
        "",
        "- 252-day rolling lookback requires ~1yr of history; min_periods=60 allows partial warmup.",
        "- mr_price_position_52w is the Stochastic-like metric but over a 1-year window.",
        "- mr_return_30d_zscore captures whether the recent 30d return is unusually large/small",
        "  relative to the ticker's own historical return distribution.",
        "- All features are scale-free and suitable for SCALE_FREE_FEATURES in pooled_model.py.",
        "- If SHIP: add mean_reversion features to data_pipeline.compute_features() and",
        "  add [mr_pct_from_52w_high, mr_pct_from_52w_low, mr_price_position_52w,",
        "  mr_return_30d_zscore] to SCALE_FREE_FEATURES in pooled_model.py.",
    ]

    out_path = OUT / "exp59_findings.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFindings: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp59: mean reversion features in per-ticker GBM")
    parser.add_argument("--quick", action="store_true", help="4-ticker smoke test")
    args = parser.parse_args()

    tickers = TICKERS[:4] if args.quick else TICKERS
    print(
        f"Exp59: mean reversion features, {len(tickers)} tickers, horizon={HORIZON}d",
        flush=True,
    )

    print("\n--- W5 evaluation (train=W5, eval=W5) ---", flush=True)
    w5 = evaluate_window("W5", "W5", tickers)

    print("\n--- W6 evaluation (train=W5, eval=W6) ---", flush=True)
    w6 = evaluate_window("W6", "W5", tickers)

    verdict, rationale = _verdict(w6)
    tickers_used = [r["ticker"] for r in w6.get("ticker_details", [])]

    _write_findings(w5, w6, tickers_used, verdict, rationale)

    json_path = OUT / "exp59_results.json"
    json_path.write_text(
        json.dumps(
            {"w5": w5, "w6": w6, "verdict": verdict, "rationale": rationale},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Results JSON: {json_path}", flush=True)

    w6m = (w6.get("with_mean_reversion") or {})
    w6b = (w6.get("baseline_no_mr") or {})
    print(f"\nExp59 VERDICT: {verdict}")
    print(f"  W6 BUY@0.55 baseline (no MR):        {w6b.get('buy_hit_55', 'nan')}")
    print(f"  W6 BUY@0.55 with mean-reversion:     {w6m.get('buy_hit_55', 'nan')}")
    delta = (w6m.get("buy_hit_55") or 0) - (w6b.get("buy_hit_55") or 0)
    print(f"  Delta (mr - no_mr):                  {delta:+.4f}")
    print(f"  W6 holdout AUC with mean-reversion:  {w6m.get('holdout_auc', 'nan')}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
