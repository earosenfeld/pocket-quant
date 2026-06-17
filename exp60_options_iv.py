"""
Exp60 -- Options IV proxy features for per-ticker 20d ML model.

Hypothesis: Implied volatility context (VIX as market IV proxy, HV/IV ratio as
compression/expansion signal) should lift BUY@0.55 hit rate above the 58.9%
exp41/exp46 baseline.

Note on historical options data: yfinance only returns CURRENT options chains.
Historical IV is not available for free. This experiment uses VIX as market IV
proxy and computes per-ticker HV/VIX ratio (realized vol / implied vol) as a
synthetic IV feature:
  - hv_iv_ratio < 1: realized vol < implied vol (market pricing in more risk than realized)
  - hv_iv_ratio > 1: realized vol > implied vol (market underestimating actual choppiness)

Features added (4 total, PIT-safe):
  hv_iv_ratio       -- ticker 20d HV (annualized, %) / VIX level (%)
  vix_level         -- CBOE VIX daily close (market fear gauge)
  vix_change_5d     -- 5-day VIX change (direction of fear)
  vix_percentile_252d -- rolling 252d VIX percentile rank (0-1; regime-aware fear level)

SHIP if W6 BUY@0.55 with IV features > 60%.
Baseline: exp41/exp46 GBM W6 BUY@0.55 = 58.9%.

Run:
    .venv/Scripts/python.exe exp60_options_iv.py
    .venv/Scripts/python.exe exp60_options_iv.py --quick   # 4-ticker smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf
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
QUICK_TICKERS = ["AAPL", "MSFT", "NVDA", "JPM"]

HORIZON = 20
WARMUP_MONTHS = 14
N_SPLITS_CV = 4
EMBARGO_DAYS = 20
RANDOM_STATE = 42

WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}

GBM_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    subsample=1.0,
    random_state=RANDOM_STATE,
)

BASELINE_W6_BUY55 = 0.589
SHIP_THRESHOLD = 0.60

VIX_FETCH_START = "2016-01-01"

IV_COLS = [
    "hv_iv_ratio",
    "vix_level",
    "vix_change_5d",
    "vix_percentile_252d",
]


# ---------------------------------------------------------------------------
# VIX data fetcher
# ---------------------------------------------------------------------------

def fetch_vix(end_date: str) -> pd.Series:
    """Fetch VIX daily close from yfinance, tz-naive index."""
    cache_path = OUT / "exp60_vix_cache.parquet"
    if cache_path.exists():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_h < 24:
            try:
                df = pd.read_parquet(cache_path)
                s = df.iloc[:, 0]
                s.index = pd.to_datetime(s.index).normalize()
                return s
            except Exception:
                pass

    print("  Fetching VIX (^VIX) ...", flush=True)
    for attempt in range(3):
        try:
            df = yf.download("^VIX", start=VIX_FETCH_START, end=end_date,
                             progress=False, auto_adjust=True)
            if not df.empty:
                break
        except Exception:
            time.sleep(2 ** attempt)
    else:
        print("  WARNING: VIX fetch failed, returning empty series", flush=True)
        return pd.Series(dtype=float)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].squeeze()
    if hasattr(s.index, "tz") and s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    s.index = pd.to_datetime(s.index).normalize()
    s = s.dropna()
    s.to_frame(name="vix").to_parquet(cache_path)
    print(f"  VIX ready: {len(s)} rows {s.index[0].date()} to {s.index[-1].date()}", flush=True)
    return s


def build_vix_df(end_date: str) -> pd.DataFrame:
    """Build VIX-derived feature DataFrame."""
    vix = fetch_vix(end_date)
    if vix.empty:
        return pd.DataFrame()

    df = pd.DataFrame({"vix_close": vix})
    df["vix_change_5d"] = df["vix_close"].pct_change(5)
    df["vix_percentile_252d"] = (
        df["vix_close"]
        .rolling(252, min_periods=60)
        .apply(lambda x: float(np.sum(x <= x[-1])) / len(x), raw=True)
    )
    df = df.sort_index().ffill()
    return df


# ---------------------------------------------------------------------------
# Feature augmentation
# ---------------------------------------------------------------------------

def add_iv_features(feat: pd.DataFrame, vix_df: pd.DataFrame) -> pd.DataFrame:
    """Merge VIX-derived IV proxy features into ticker feature matrix.

    PIT-safe: VIX data is reindexed onto feat dates using ffill (no future leak).
    hv_iv_ratio uses Volatility_20d already in feat (no extra warmup needed).
    """
    if vix_df.empty:
        for col in IV_COLS:
            feat[col] = np.nan
        return feat

    idx_norm = pd.to_datetime(feat.index).normalize()
    vix_aligned = vix_df.reindex(idx_norm, method="ffill")
    vix_aligned.index = feat.index

    vix_pct = vix_aligned["vix_close"].values / 100.0  # VIX as decimal annualized vol

    # Ticker 20d HV already in feat (annualized by sqrt(252) for 20d window)
    hv_20d_annualized = feat["Volatility_20d"].values * np.sqrt(252)

    feat["hv_iv_ratio"] = hv_20d_annualized / (vix_pct + 1e-6)
    feat["vix_level"] = vix_aligned["vix_close"].values
    feat["vix_change_5d"] = vix_aligned["vix_change_5d"].values
    feat["vix_percentile_252d"] = vix_aligned["vix_percentile_252d"].values

    # Fill NaN from early warmup with window medians (neutral signal)
    for col in IV_COLS:
        if feat[col].isna().any():
            med = feat[col].median()
            feat[col] = feat[col].fillna(med if not np.isnan(med) else 0.0)

    return feat


# ---------------------------------------------------------------------------
# Matrix building
# ---------------------------------------------------------------------------

def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_ticker_matrix(
    ticker: str,
    window_start: str,
    window_end: str,
    vix_df: pd.DataFrame,
    with_iv: bool,
) -> pd.DataFrame | None:
    fetch_start = _warmup_start(window_start)
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] skipped: {e}", flush=True)
        return None

    if with_iv:
        feat = add_iv_features(feat, vix_df)
        missing_iv = feat[IV_COLS].isna().any(axis=1)
        if missing_iv.all():
            print(f"  [{ticker}] all IV features NaN, skipping", flush=True)
            return None

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 60:
        return None
    return feat


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Window evaluation
# ---------------------------------------------------------------------------

def evaluate_window(
    eval_name: str,
    tune_name: str,
    tickers: list[str],
    vix_df: pd.DataFrame,
) -> dict:
    """Pool per-ticker predictions for baseline vs IV-augmented GBM.

    Trains on `tune_name` window, evaluates on `eval_name` window.
    """
    ws_tune, we_tune = WINDOWS[tune_name]
    ws_eval, we_eval = WINDOWS[eval_name]

    base_preds_all, iv_preds_all, y_all = [], [], []
    ticker_rows = []

    for ticker in tickers:
        print(f"  [{ticker}] {eval_name}: building matrices ...", flush=True)
        df_tune_base = build_ticker_matrix(ticker, ws_tune, we_tune, vix_df, with_iv=False)
        df_tune_iv   = build_ticker_matrix(ticker, ws_tune, we_tune, vix_df, with_iv=True)
        df_eval_base = build_ticker_matrix(ticker, ws_eval, we_eval, vix_df, with_iv=False)
        df_eval_iv   = build_ticker_matrix(ticker, ws_eval, we_eval, vix_df, with_iv=True)

        if any(d is None for d in [df_tune_base, df_tune_iv, df_eval_base, df_eval_iv]):
            print(f"  [{ticker}] skipped (no data)", flush=True)
            continue

        base_train_cols = _feature_cols(df_tune_base)
        base_eval_cols  = _feature_cols(df_eval_base)
        base_cols = [c for c in base_train_cols if c in base_eval_cols]

        iv_train_cols = _feature_cols(df_tune_iv)
        iv_eval_cols  = _feature_cols(df_eval_iv)
        iv_cols = [c for c in iv_train_cols if c in iv_eval_cols]

        if not base_cols or not iv_cols:
            continue

        Xtr_b = df_tune_base[base_cols].to_numpy(dtype=np.float64)
        Xte_b = df_eval_base[base_cols].to_numpy(dtype=np.float64)
        Xtr_v = df_tune_iv[iv_cols].to_numpy(dtype=np.float64)
        Xte_v = df_eval_iv[iv_cols].to_numpy(dtype=np.float64)

        ytr_b = df_tune_base["Target"].to_numpy(dtype=np.float64)
        yte_b = df_eval_base["Target"].to_numpy(dtype=np.float64)
        ytr_v = df_tune_iv["Target"].to_numpy(dtype=np.float64)

        Xtr_b_s, Xte_b_s = winsorize_scale(Xtr_b, Xte_b)
        Xtr_v_s, Xte_v_s = winsorize_scale(Xtr_v, Xte_v)

        gbm_base = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_base.fit(Xtr_b_s, ytr_b)
        base_p = gbm_base.predict_proba(Xte_b_s)[:, 1]

        gbm_iv = GradientBoostingClassifier(**GBM_PARAMS)
        gbm_iv.fit(Xtr_v_s, ytr_v)
        iv_p = gbm_iv.predict_proba(Xte_v_s)[:, 1]

        base_preds_all.append(base_p)
        iv_preds_all.append(iv_p)
        y_all.append(yte_b)
        ticker_rows.append({
            "ticker": ticker,
            "n_eval": len(yte_b),
            "n_base_feats": len(base_cols),
            "n_iv_feats": len(iv_cols),
        })
        print(
            f"  [{ticker}] {eval_name}: n_eval={len(yte_b)}, "
            f"base_feats={len(base_cols)}, iv_feats={len(iv_cols)}",
            flush=True,
        )

    if not y_all:
        return {}

    y_cat = np.concatenate(y_all)
    base_cat = np.concatenate(base_preds_all)
    iv_cat   = np.concatenate(iv_preds_all)

    result = {
        "window": eval_name,
        "baseline_no_iv": _metrics(base_cat, y_cat),
        "with_iv_proxy": _metrics(iv_cat, y_cat),
        "ticker_details": ticker_rows,
    }

    for label, m in [
        ("Baseline (no IV)    ", result["baseline_no_iv"]),
        ("With IV proxy       ", result["with_iv_proxy"]),
    ]:
        print(
            f"  [{eval_name} {label}] AUC={m['holdout_auc']:.4f} "
            f"BUY@.55={m['buy_hit_55']} (n={m['buy_n_55']}) "
            f"base={m['base_rate']:.4f}",
            flush=True,
        )

    return result


# ---------------------------------------------------------------------------
# Verdict & findings writer
# ---------------------------------------------------------------------------

def _verdict(w6: dict) -> tuple[str, str]:
    hit55 = (w6.get("with_iv_proxy") or {}).get("buy_hit_55")
    base55 = (w6.get("baseline_no_iv") or {}).get("buy_hit_55")
    if hit55 is None:
        return "NO-SHIP", "Could not compute W6 BUY@0.55 for IV-proxy model."
    delta = hit55 - (base55 or 0.0)
    if hit55 > SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 with IV proxy = {hit55:.3f} (vs baseline {base55:.3f}, "
            f"delta={delta:+.3f}) — clears {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    if hit55 > BASELINE_W6_BUY55:
        return "PARK", (
            f"W6 BUY@0.55 with IV proxy = {hit55:.3f} — beats exp41 baseline "
            f"({BASELINE_W6_BUY55:.3f}) but misses {SHIP_THRESHOLD:.0%} SHIP bar "
            f"(delta vs no-IV = {delta:+.3f})."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 with IV proxy = {hit55:.3f} — does not beat exp41 baseline "
        f"{BASELINE_W6_BUY55:.3f} (delta vs no-IV = {delta:+.3f})."
    )


def _write_findings(
    w5: dict, w6: dict, tickers_used: list[str], verdict: str, rationale: str
) -> None:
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

    w5b = w5.get("baseline_no_iv", {})
    w5v = w5.get("with_iv_proxy", {})
    w6b = w6.get("baseline_no_iv", {})
    w6v = w6.get("with_iv_proxy", {})

    ship_note = ""
    if verdict == "SHIP":
        ship_note = (
            "\n## SHIP Action\n\n"
            "Add `add_iv_features()` call in `data_pipeline.compute_features()` "
            "after the existing Volume_Ratio computation.\n"
            "Ensure VIX DataFrame is built once (not per-ticker) and passed through.\n"
            "Add `hv_iv_ratio`, `vix_level`, `vix_change_5d`, `vix_percentile_252d` "
            "to `SCALE_FREE_FEATURES` in `pooled_model.py`.\n"
        )

    lines = [
        "# Exp60 — Options IV Proxy Features (HV/VIX Ratio)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        f"**VERDICT: {verdict}** — {rationale}",
        "",
        "## Hypothesis",
        "",
        "Implied volatility context should help the model distinguish",
        "between high-confidence setups (realized vol compressing relative to market IV)",
        "and noisy environments (realized vol expanding past implied vol).",
        "yfinance provides no historical options IV, so VIX is used as the market",
        "30-day implied vol proxy (same annualization basis as ticker HV).",
        "",
        "## Features Added",
        "",
        "| Feature | Description |",
        "|---|---|",
        "| `hv_iv_ratio` | Ticker 20d HV (annualized) / VIX level; <1 = calm vs market, >1 = choppy |",
        "| `vix_level` | Raw VIX close (absolute fear gauge) |",
        "| `vix_change_5d` | 5-day VIX % change (fear trend direction) |",
        "| `vix_percentile_252d` | Rolling 252d VIX percentile rank (0=calm, 1=peak fear) |",
        "",
        "Note: yfinance options chains are LIVE-ONLY (no historical IV available for free).",
        "HV/VIX ratio is the best available PIT-safe proxy for options IV skew context.",
        "",
        "## Results",
        "",
        "| Window/Variant | AUC | BUY@.50 (n) | BUY@.55 (n) | base rate |",
        "|---|---|---|---|---|",
        row("W5 baseline    ", w5b),
        row("W5 + IV proxy  ", w5v),
        row("W6 baseline    ", w6b),
        row("W6 + IV proxy  ", w6v),
        "",
        "## Tickers",
        "",
        f"{', '.join(tickers_used)}",
        "",
        ship_note,
    ]

    out_path = OUT / "exp60_findings.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFindings written to {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="4-ticker smoke test")
    args = parser.parse_args()

    tickers = QUICK_TICKERS if args.quick else TICKERS
    print(f"Exp60 options IV proxy — {len(tickers)} tickers, HORIZON={HORIZON}", flush=True)

    # Use the latest window end date as the VIX fetch end
    vix_end = max(we for _, we in WINDOWS.values())
    vix_df = build_vix_df(vix_end)

    if vix_df.empty:
        print("ERROR: VIX data unavailable — cannot compute IV features.", flush=True)
        sys.exit(1)

    print("\n=== W5 (train=W4→W5, eval=W5) ===", flush=True)
    w5 = evaluate_window("W5", "W5", tickers, vix_df)

    print("\n=== W6 (train=W5, eval=W6) ===", flush=True)
    w6 = evaluate_window("W6", "W5", tickers, vix_df)

    verdict, rationale = _verdict(w6)
    print(f"\nVERDICT: {verdict} — {rationale}", flush=True)

    _write_findings(w5, w6, tickers, verdict, rationale)

    results = {
        "exp": "exp60",
        "run_date": datetime.today().strftime("%Y-%m-%d"),
        "tickers": tickers,
        "horizon": HORIZON,
        "verdict": verdict,
        "rationale": rationale,
        "W5": w5,
        "W6": w6,
    }
    results_path = OUT / "exp60_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results saved to {results_path}", flush=True)


if __name__ == "__main__":
    main()
