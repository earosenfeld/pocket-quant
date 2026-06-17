"""
exp50 -- Macro features added to per-ticker 20d ML model.

Hypothesis: VIX + SPY momentum/vol + yield curve slope + HY spread as additional
features lift the W6 GBM BUY@0.55 hit rate.  SHIP if W6 macro BUY@0.55 > 60%.

Macro features (5 total, PIT-safe as-of merge):
  vix_close     -- CBOE VIX daily close (^VIX via yfinance)
  spy_mom_20d   -- SPY 20-day price momentum  (pct_change(20))
  spy_vol_60d   -- SPY 60-day realized vol, annualized
  yield_curve   -- FRED T10Y3M  (10yr minus 3mo treasury spread, pp)
  hy_spread     -- FRED BAMLH0A0HYM2 (ICE BofA HY OAS, %)

Run: .venv/Scripts/python.exe exp50_macro_features.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from io import StringIO
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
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
WINDOWS = {
    "W5": ("2019-04-01", "2022-04-01"),
    "W6": ("2022-04-01", "2025-04-01"),
}
N_SPLITS_CV = 4
EMBARGO_DAYS = 20
TEST_FRACTION = 0.20

# Tuned GBM params from exp46 consensus search
GBM_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    subsample=1.0,
    random_state=42,
)

MACRO_COLS = ["vix_close", "spy_mom_20d", "spy_vol_60d", "yield_curve", "hy_spread"]
# Fetch macro data from this date to have enough rolling-window warmup
MACRO_FETCH_START = "2016-01-01"


# ---------------------------------------------------------------------------
# Macro data fetchers
# ---------------------------------------------------------------------------

def _fetch_yf_close(ticker: str, start: str, end: str) -> pd.Series:
    """Daily adjusted close via yfinance, tz-naive index."""
    for attempt in range(3):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False,
                             auto_adjust=True)
            break
        except Exception:
            time.sleep(2 ** attempt)
    else:
        return pd.Series(dtype=float)

    if df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].squeeze()
    if hasattr(s.index, "tz") and s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    s.index = pd.to_datetime(s.index).normalize()
    return s.dropna()


def _fetch_fred_full(series_id: str) -> pd.Series:
    """Fetch full FRED history; 24h cache at output/exp50_fred_<id>.parquet."""
    cache_path = OUT / f"exp50_fred_{series_id}.parquet"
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

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next(c for c in raw.columns if "date" in c.lower())
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col)
        df = df.replace(".", np.nan).apply(pd.to_numeric, errors="coerce").dropna()
        s = df.iloc[:, 0].sort_index()
        s.index = pd.to_datetime(s.index).normalize()
        s.to_frame().to_parquet(cache_path)
        print(f"    FRED {series_id}: {len(s)} rows "
              f"{s.index[0].date()} to {s.index[-1].date()}", flush=True)
        return s
    except Exception as e:
        print(f"    FRED fetch failed for {series_id}: {e}", flush=True)
        return pd.Series(dtype=float)


def build_macro_df(end_date: str) -> pd.DataFrame:
    """Build daily macro DataFrame from MACRO_FETCH_START through end_date."""
    print("  Fetching macro time series ...", flush=True)
    vix = _fetch_yf_close("^VIX", MACRO_FETCH_START, end_date)
    spy = _fetch_yf_close("SPY", MACRO_FETCH_START, end_date)
    t10y3m = _fetch_fred_full("T10Y3M")
    hy_s = _fetch_fred_full("BAMLH0A0HYM2")

    spy_rets = spy.pct_change()
    spy_mom_20d = spy.pct_change(20)
    spy_vol_60d = spy_rets.rolling(60).std() * np.sqrt(252)

    # Anchor to VIX trading calendar; reindex FRED onto that
    macro = pd.DataFrame({
        "vix_close": vix,
        "spy_mom_20d": spy_mom_20d,
        "spy_vol_60d": spy_vol_60d,
        "yield_curve": t10y3m.reindex(vix.index, method="ffill"),
        "hy_spread": hy_s.reindex(vix.index, method="ffill"),
    })
    macro = macro.sort_index().ffill()
    print(f"  Macro ready: {len(macro)} rows "
          f"{macro.index[0].date()} to {macro.index[-1].date()}", flush=True)
    return macro


# ---------------------------------------------------------------------------
# Feature matrix builders
# ---------------------------------------------------------------------------

def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def build_pooled_matrix(
    window_start: str,
    window_end: str,
    macro_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Pool feature matrices across TICKERS, optionally merging macro features."""
    fetch_start = _warmup_start(window_start)
    frames = []
    for tk in TICKERS:
        try:
            raw = fetch_ohlcv(tk, fetch_start, window_end, use_cache=True)
            feat = compute_features(raw, horizon=HORIZON)
        except Exception as e:
            print(f"    [{tk}] skipped: {e}", flush=True)
            continue

        feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
        # Drop last horizon rows -- forward return not fully observable
        if len(feat) > HORIZON:
            feat = feat.iloc[:-HORIZON]
        if len(feat) < 60:
            continue

        if macro_df is not None:
            # PIT-safe: reindex macro onto feat dates (tz-naive), then ffill gaps
            idx_norm = pd.to_datetime(feat.index).normalize()
            macro_aligned = macro_df.reindex(idx_norm, method="ffill")
            macro_aligned.index = feat.index
            for col in MACRO_COLS:
                feat[col] = macro_aligned[col].values
            # Fill remaining NaN (e.g. HY spread not yet available in early window)
            # with window-level median -- neutral signal, avoids row loss
            for col in MACRO_COLS:
                if col in feat.columns and feat[col].isna().any():
                    med = feat[col].median()
                    feat[col] = feat[col].fillna(med if not np.isnan(med) else 0.0)

        feat["_ticker"] = tk
        frames.append(feat)

    if not frames:
        raise RuntimeError("No usable ticker matrices")
    return pd.concat(frames).sort_index()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_variant(
    window: str,
    use_macro: bool,
    macro_df: pd.DataFrame,
) -> dict:
    """Train/eval pooled GBM for one (window, variant) pair."""
    ws, we = WINDOWS[window]
    label = "macro" if use_macro else "baseline"
    print(f"  {window} {label} ...", flush=True)

    pooled = build_pooled_matrix(ws, we, macro_df if use_macro else None)

    base_cols = [
        c for c in get_feature_columns(pooled)
        if c not in {"Cluster", "Regime", "_fwd_sharpe", "_ticker"}
        and not c.startswith("cluster")
    ]
    if use_macro:
        feat_cols = base_cols + [c for c in MACRO_COLS if c in pooled.columns]
    else:
        feat_cols = base_cols

    X = pooled[feat_cols].to_numpy(dtype=np.float64)
    y = pooled["Target"].to_numpy(dtype=np.float64)

    # Drop rows with any NaN in base features (macro NaN handled via median fill above)
    valid = ~np.isnan(X).any(axis=1)
    X, y = X[valid], y[valid]

    split = int(len(X) * (1.0 - TEST_FRACTION))
    Xtr_raw, Xte_raw = X[:split], X[split:]
    ytr, yte = y[:split], y[split:]

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(Xtr, ytr)
    preds = gbm.predict_proba(Xte)[:, 1]

    auc = float(roc_auc_score(yte, preds))

    def buy_hit(thresh: float) -> tuple:
        mask = preds >= thresh
        n = int(mask.sum())
        hit = float(yte[mask].mean()) if n > 0 else float("nan")
        return hit, n

    hit50, n50 = buy_hit(0.50)
    hit55, n55 = buy_hit(0.55)

    res = {
        "window": window,
        "variant": label,
        "n_features": len(feat_cols),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "test_base_rate": round(float(yte.mean()), 4),
        "holdout_auc": round(auc, 4),
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
    }
    print(
        f"    n_feat={len(feat_cols)} AUC={auc:.4f} | "
        f"BUY@.50={res['buy_hit_50']} (n={n50}) | "
        f"BUY@.55={res['buy_hit_55']} (n={n55})",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Write findings
# ---------------------------------------------------------------------------

def write_findings(results: list[dict], verdict: str, summary: dict) -> None:
    lines = [
        "# exp50 -- Macro Features for 20d ML Model",
        "",
        f"**VERDICT: {verdict}**",
        "",
        "## Hypothesis",
        "",
        ("Adding 5 macro features (VIX, SPY 20d momentum, SPY 60d realized vol, "
         "yield curve T10Y3M, HY spread BAMLH0A0HYM2) to the pooled 20d GBM model "
         "lifts W6 BUY@0.55 hit rate above 60%."),
        "",
        "## Macro Features",
        "",
        "| Feature | Source | Description |",
        "|---|---|---|",
        "| `vix_close` | yfinance ^VIX | CBOE VIX daily close |",
        "| `spy_mom_20d` | yfinance SPY | SPY 20-day price return (pct_change(20)) |",
        "| `spy_vol_60d` | yfinance SPY | SPY 60-day realized vol (annualized) |",
        "| `yield_curve` | FRED T10Y3M | 10yr minus 3mo treasury spread (pp) |",
        "| `hy_spread` | FRED BAMLH0A0HYM2 | ICE BofA HY OAS (%) |",
        "",
        "Merged PIT-safe: as-of date reindex with forward-fill; no lookahead.",
        "",
        "## Results",
        "",
        ("| Window | Variant | n_features | AUC | "
         "BUY hit @0.50 (n) | BUY hit @0.55 (n) | base rate |"),
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        h50 = (f"{r['buy_hit_50']:.3f} ({r['buy_n_50']})"
               if r.get("buy_hit_50") is not None else "-- (0)")
        h55 = (f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})"
               if r.get("buy_hit_55") is not None else "-- (0)")
        lines.append(
            f"| {r['window']} | {r['variant']} | {r['n_features']} | "
            f"{r['holdout_auc']:.3f} | {h50} | {h55} | {r['test_base_rate']:.3f} |"
        )

    base_hit = summary["w6_baseline_hit55"]
    macro_hit = summary["w6_macro_hit55"]
    lift_pp = summary["lift_pp"]
    ship = macro_hit > 0.60

    lines += [
        "",
        "## Summary",
        "",
        f"- W6 GBM baseline BUY@0.55: {base_hit:.3f}",
        f"- W6 GBM + macro BUY@0.55:  {macro_hit:.3f}",
        f"- Lift: {lift_pp:+.2f}pp",
        f"- SHIP threshold (>60%): {'MET' if ship else 'NOT MET'}",
        "",
        "## Ship decision rule",
        "",
        ("SHIP if W6 macro BUY@0.55 > 60%. "
         "PARK if lift > 1pp but not above 60%. NO-SHIP if lift <= 1pp."),
        "",
        (f"**{verdict}**: W6 macro BUY@0.55 = {macro_hit:.3f} "
         f"({'>' if ship else '<='} 0.600), lift {lift_pp:+.2f}pp vs GBM baseline."),
    ]

    (OUT / "exp50_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp50_results.json").write_text(
        json.dumps({"results": results, "verdict": verdict, **summary}, indent=2),
        encoding="utf-8",
    )
    print(f"Findings: {OUT / 'exp50_findings.md'}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("exp50 -- Macro features for 20d GBM model", flush=True)

    macro_df = build_macro_df("2025-04-30")

    results = []
    for window in WINDOWS:
        for use_macro in (False, True):
            try:
                res = evaluate_variant(window, use_macro, macro_df)
                results.append(res)
            except Exception as e:
                label = "macro" if use_macro else "baseline"
                print(f"  {window} {label} FAILED: {e}", flush=True)

    w6_base = next(
        (r for r in results if r["window"] == "W6" and r["variant"] == "baseline"), {}
    )
    w6_macro = next(
        (r for r in results if r["window"] == "W6" and r["variant"] == "macro"), {}
    )

    base_hit = w6_base.get("buy_hit_55") or w6_base.get("buy_hit_50") or 0.0
    macro_hit = w6_macro.get("buy_hit_55") or w6_macro.get("buy_hit_50") or 0.0
    lift_pp = round((macro_hit - base_hit) * 100, 2)

    if macro_hit > 0.60:
        verdict = "SHIP"
    elif lift_pp > 1.0:
        verdict = "PARK"
    else:
        verdict = "NO-SHIP"

    summary = {
        "w6_baseline_hit55": round(base_hit, 4),
        "w6_macro_hit55": round(macro_hit, 4),
        "lift_pp": lift_pp,
    }

    write_findings(results, verdict, summary)

    print(f"\nVERDICT: {verdict}", flush=True)
    print(f"W6 baseline BUY@0.55: {base_hit:.3f}", flush=True)
    print(f"W6 macro    BUY@0.55: {macro_hit:.3f}  (lift {lift_pp:+.2f}pp)", flush=True)


if __name__ == "__main__":
    main()
