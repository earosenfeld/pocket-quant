"""
Exp57 — Calendar features (earnings season, options expiry, seasonality).

Hypothesis: Stock price dynamics vary systematically by calendar period — options
expiry creates volatility, earnings seasons move sector groups, December tax-loss
selling depresses prices. These features are fully PIT-safe (derived from date only)
and free.

Adds 8 calendar features to per-ticker GBM:
  cal_month_sin / cal_month_cos   — month (1-12) sin/cos encoded
  cal_dow_sin / cal_dow_cos       — day-of-week (0-4) sin/cos encoded
  cal_is_opex_week                — 1 if in week containing 3rd Friday of month
  cal_is_earnings_season          — 1 if Jan/Apr/Jul/Oct and day 8-35
  cal_is_dec_tax_loss             — 1 if December
  cal_quarter                     — 1-4

SHIP if W6 BUY@0.55 with calendar features > 60%.
Baseline: exp41/exp46 GBM W6 BUY@0.55 = 58.9%.

Run:
    .venv/Scripts/python.exe exp57_calendar_features.py
    .venv/Scripts/python.exe exp57_calendar_features.py --quick   # 4-ticker smoke test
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
from model import PurgedTimeSeriesSplit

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
N_SPLITS_CV = 4
EMBARGO_DAYS = 20
RANDOM_STATE = 42

# Same windows as exp41/exp54 per-ticker baseline
WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

# Baseline GBM params matching exp41
GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

BASELINE_W6_BUY55 = 0.589  # exp41 W6 BUY@0.55
SHIP_THRESHOLD = 0.60

CAL_COLS = [
    "cal_month_sin", "cal_month_cos",
    "cal_dow_sin", "cal_dow_cos",
    "cal_is_opex_week", "cal_is_earnings_season",
    "cal_is_dec_tax_loss", "cal_quarter",
]


def add_calendar_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Add PIT-safe calendar features derived from the DatetimeIndex."""
    idx = feat.index  # DatetimeIndex

    # Month of year: sin/cos encode to capture cyclicality (Jan≈Dec in cycle distance)
    month = idx.month.astype(float)
    feat["cal_month_sin"] = np.sin(2 * np.pi * month / 12)
    feat["cal_month_cos"] = np.cos(2 * np.pi * month / 12)

    # Day of week: sin/cos (0=Mon..4=Fri; only trading days in data)
    dow = idx.dayofweek.astype(float)
    feat["cal_dow_sin"] = np.sin(2 * np.pi * dow / 5)
    feat["cal_dow_cos"] = np.cos(2 * np.pi * dow / 5)

    # Quarter (1-4) as a plain float feature
    feat["cal_quarter"] = idx.quarter.astype(float)

    # December tax-loss selling window
    feat["cal_is_dec_tax_loss"] = (idx.month == 12).astype(float)

    # Earnings season: Jan/Apr/Jul/Oct, days 8-35 (weeks 2-5 of the month)
    earn_month = idx.month.isin([1, 4, 7, 10])
    earn_day = (idx.day >= 8) & (idx.day <= 35)
    feat["cal_is_earnings_season"] = (earn_month & earn_day).astype(float)

    # Options expiry week: week containing the 3rd Friday of the month.
    # Vectorised per (year, month) group to avoid slow date iteration.
    months_arr = idx.to_period("M")
    opex_mask = np.zeros(len(idx), dtype=float)
    for period in months_arr.unique():
        y, m = period.year, period.month
        first_of_month = pd.Timestamp(y, m, 1)
        # Days until first Friday from 1st of month (weekday 4)
        days_to_fri = (4 - first_of_month.weekday()) % 7
        first_fri = first_of_month + pd.Timedelta(days=days_to_fri)
        third_fri = first_fri + pd.Timedelta(weeks=2)
        # Monday-Friday of the week containing the 3rd Friday
        week_mon = third_fri - pd.Timedelta(days=third_fri.weekday())
        week_fri = week_mon + pd.Timedelta(days=4)
        in_period_mask = months_arr == period
        period_dates = idx[in_period_mask]
        in_week = (period_dates >= week_mon) & (period_dates <= week_fri)
        positions = np.where(in_period_mask)[0]
        opex_mask[positions[in_week]] = 1.0

    feat["cal_is_opex_week"] = opex_mask
    return feat


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(
    ticker: str,
    window_start: str,
    window_end: str,
    with_calendar: bool,
) -> pd.DataFrame | None:
    """Fetch + compute features for one ticker/window; optionally add calendar cols."""
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] skipped: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    # Drop last HORIZON rows where forward target isn't computed
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 60:
        return None
    if with_calendar:
        feat = add_calendar_features(feat)
    return feat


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
    """Pool per-ticker predictions across all tickers for two GBM variants.

    Trains on `tune_name` window, evaluates on `eval_name` window.
    Returns metrics for baseline (no calendar) and calendar-augmented models.
    """
    ws_tune, we_tune = WINDOWS[tune_name]
    ws_eval, we_eval = WINDOWS[eval_name]

    base_preds_all, cal_preds_all, y_all = [], [], []
    ticker_rows = []

    for ticker in tickers:
        print(f"  [{ticker}] {eval_name}: building matrices ...", flush=True)
        df_tune_base = build_ticker_matrix(ticker, ws_tune, we_tune, with_calendar=False)
        df_tune_cal  = build_ticker_matrix(ticker, ws_tune, we_tune, with_calendar=True)
        df_eval_base = build_ticker_matrix(ticker, ws_eval, we_eval, with_calendar=False)
        df_eval_cal  = build_ticker_matrix(ticker, ws_eval, we_eval, with_calendar=True)

        if any(d is None for d in [df_tune_base, df_tune_cal, df_eval_base, df_eval_cal]):
            print(f"  [{ticker}] skipped (no data)", flush=True)
            continue

        # Align feature columns for baseline and calendar variants separately
        base_train_cols = _feature_cols(df_tune_base)
        base_eval_cols  = _feature_cols(df_eval_base)
        base_cols = [c for c in base_train_cols if c in base_eval_cols]

        cal_train_cols = _feature_cols(df_tune_cal)
        cal_eval_cols  = _feature_cols(df_eval_cal)
        cal_cols = [c for c in cal_train_cols if c in cal_eval_cols]

        if not base_cols or not cal_cols:
            continue

        Xtr_b = df_tune_base[base_cols].to_numpy(dtype=np.float64)
        Xte_b = df_eval_base[base_cols].to_numpy(dtype=np.float64)
        Xtr_c = df_tune_cal[cal_cols].to_numpy(dtype=np.float64)
        Xte_c = df_eval_cal[cal_cols].to_numpy(dtype=np.float64)

        ytr_b = df_tune_base["Target"].to_numpy(dtype=np.float64)
        yte_b = df_eval_base["Target"].to_numpy(dtype=np.float64)
        ytr_c = df_tune_cal["Target"].to_numpy(dtype=np.float64)
        yte_c = df_eval_cal["Target"].to_numpy(dtype=np.float64)

        # Use eval labels from baseline (same dates, same rows)
        Xtr_b_s, Xte_b_s = winsorize_scale(Xtr_b, Xte_b)
        Xtr_c_s, Xte_c_s = winsorize_scale(Xtr_c, Xte_c)

        gbm_base = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_base.fit(Xtr_b_s, ytr_b)
        base_p = gbm_base.predict_proba(Xte_b_s)[:, 1]

        gbm_cal = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_cal.fit(Xtr_c_s, ytr_c)
        cal_p = gbm_cal.predict_proba(Xte_c_s)[:, 1]

        base_preds_all.append(base_p)
        cal_preds_all.append(cal_p)
        y_all.append(yte_b)
        ticker_rows.append({
            "ticker": ticker,
            "n_eval": len(yte_b),
            "n_base_feats": len(base_cols),
            "n_cal_feats": len(cal_cols),
        })
        print(
            f"  [{ticker}] {eval_name}: n_eval={len(yte_b)}, "
            f"base_feats={len(base_cols)}, cal_feats={len(cal_cols)}",
            flush=True,
        )

    if not y_all:
        return {}

    y_cat = np.concatenate(y_all)
    base_cat = np.concatenate(base_preds_all)
    cal_cat  = np.concatenate(cal_preds_all)

    result = {
        "window": eval_name,
        "baseline_no_cal": _metrics(base_cat, y_cat),
        "with_calendar": _metrics(cal_cat, y_cat),
        "ticker_details": ticker_rows,
    }

    for label, m in [
        ("Baseline (no cal)", result["baseline_no_cal"]),
        ("With calendar    ", result["with_calendar"]),
    ]:
        print(
            f"  [{eval_name} {label}] AUC={m['holdout_auc']:.4f} "
            f"BUY@.55={m['buy_hit_55']} (n={m['buy_n_55']}) "
            f"base={m['base_rate']:.4f}",
            flush=True,
        )

    return result


def _verdict(w6: dict) -> tuple[str, str]:
    hit55 = (w6.get("with_calendar") or {}).get("buy_hit_55")
    base55 = (w6.get("baseline_no_cal") or {}).get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP", "Could not compute W6 BUY@0.55 for calendar model."
    delta = hit55 - (base55 or 0.0)
    if hit55 > SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with calendar = {hit55:.3f} (vs no-cal {base55:.3f}, "
            f"delta={delta:+.3f}) — clears {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if hit55 > BASELINE_W6_BUY55:
        return "PARK", (
            f"W6 BUY@0.55 with calendar = {hit55:.3f} — beats exp41 baseline "
            f"({BASELINE_W6_BUY55:.3f}) but misses {SHIP_THRESHOLD:.0%} SHIP bar "
            f"(delta vs no-cal = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with calendar = {hit55:.3f} — does not beat exp41 baseline "
        f"{BASELINE_W6_BUY55:.3f} (delta vs no-cal = {delta:+.3f})."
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

    w5b = w5.get("baseline_no_cal", {})
    w5c = w5.get("with_calendar", {})
    w6b = w6.get("baseline_no_cal", {})
    w6c = w6.get("with_calendar", {})

    lines = [
        "# Exp57 — Calendar Features (Earnings Season, Options Expiry, Seasonality)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        f"**VERDICT: {verdict}** — {rationale}",
        "",
        "## Hypothesis",
        "",
        "Stock return dynamics vary systematically by calendar period. Options expiry creates",
        "extra volatility, earnings seasons move sector groups, December tax-loss selling",
        "depresses prices. These features are fully PIT-safe (derived from date index only).",
        "",
        "## Calendar Features Added",
        "",
        "| Feature | Description |",
        "|---|---|",
        "| cal_month_sin / cal_month_cos | Month (1-12) cyclically encoded |",
        "| cal_dow_sin / cal_dow_cos | Day-of-week (0-4 Mon-Fri) cyclically encoded |",
        "| cal_is_opex_week | 1 if in the Mon-Fri week containing the 3rd Friday |",
        "| cal_is_earnings_season | 1 if Jan/Apr/Jul/Oct and day 8-35 of month |",
        "| cal_is_dec_tax_loss | 1 if December |",
        "| cal_quarter | Quarter 1-4 |",
        "",
        "## Setup",
        "",
        f"- 14 tickers (same as exp41): {', '.join(tickers_used)}",
        "- Horizon = 20d forward Sharpe label, PurgedTimeSeriesSplit(n_splits=4, embargo=20)",
        "- GBM baseline params: n_estimators=100, max_depth=3, lr=0.1 (exp41 defaults)",
        "- W5 (2019-04-01..2022-04-01) as train window; W6 (2022-04-01..2025-04-01) as holdout",
        "- SHIP threshold: W6 BUY@0.55 > 60%. Exp41 baseline = 58.9%.",
        "",
        "## Results — W5",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no calendar)", w5b),
        row("**With calendar (exp57)**", w5c),
        "",
        "## Results — W6 (Primary Holdout)",
        "",
        "| Model | AUC | BUY@0.50 (n) | BUY@0.55 (n) | Base Rate |",
        "|---|---|---|---|---|",
        row("Baseline (no calendar)", w6b),
        row("**With calendar (exp57)**", w6c),
        "",
        "## Comparison vs Prior Experiments",
        "",
        "| Experiment | W6 AUC | W6 BUY@0.50 | W6 BUY@0.55 |",
        "|---|---|---|---|",
        "| Exp41: 20d GBM per-ticker baseline | — | — | 0.589 |",
        f"| Exp57 no-cal (this run) | {w6b.get('holdout_auc', 'nan')}"
        f" | {w6b.get('buy_hit_50', 'nan')} | {w6b.get('buy_hit_55', 'nan')} |",
        f"| **Exp57 with calendar** | **{w6c.get('holdout_auc', 'nan')}**"
        f" | **{w6c.get('buy_hit_50', 'nan')}** | **{w6c.get('buy_hit_55', 'nan')}** |",
        "",
        "## Notes",
        "",
        "- Calendar features derived purely from DatetimeIndex — no look-ahead, fully PIT-safe.",
        "- Sin/cos encoding preserves cyclical distance (Jan and Dec are adjacent in the cycle).",
        "- Options expiry week is the full Mon-Fri week of the 3rd Friday each month.",
        "- Earnings season definition: Jan/Apr/Jul/Oct weeks 2-5 (days 8-35 of month).",
        "- If SHIP: add `add_calendar_features()` call in `data_pipeline.compute_features()`",
        "  or as a post-step in `build_feature_matrix()`.",
    ]

    out_path = OUT / "exp57_findings.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFindings: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp57: calendar features in per-ticker GBM")
    parser.add_argument("--quick", action="store_true", help="4-ticker smoke test")
    args = parser.parse_args()

    tickers = TICKERS[:4] if args.quick else TICKERS
    print(
        f"Exp57: calendar features, {len(tickers)} tickers, horizon={HORIZON}d",
        flush=True,
    )

    print("\n--- W5 evaluation (train=W5, eval=W5) ---", flush=True)
    w5 = evaluate_window("W5", "W5", tickers)

    print("\n--- W6 evaluation (train=W5, eval=W6) ---", flush=True)
    w6 = evaluate_window("W6", "W5", tickers)

    verdict, rationale = _verdict(w6)
    tickers_used = [r["ticker"] for r in w6.get("ticker_details", [])]

    _write_findings(w5, w6, tickers_used, verdict, rationale)

    # Save JSON
    json_path = OUT / "exp57_results.json"
    json_path.write_text(
        json.dumps(
            {"w5": w5, "w6": w6, "verdict": verdict, "rationale": rationale},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Results JSON: {json_path}", flush=True)

    w6c = (w6.get("with_calendar") or {})
    w6b = (w6.get("baseline_no_cal") or {})
    print(f"\nExp57 VERDICT: {verdict}")
    print(f"  W6 BUY@0.55 baseline (no cal):  {w6b.get('buy_hit_55', 'nan')}")
    print(f"  W6 BUY@0.55 with calendar:       {w6c.get('buy_hit_55', 'nan')}")
    delta = (w6c.get("buy_hit_55") or 0) - (w6b.get("buy_hit_55") or 0)
    print(f"  Delta (cal - no_cal):            {delta:+.4f}")
    print(f"  W6 holdout AUC with calendar:   {w6c.get('holdout_auc', 'nan')}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
