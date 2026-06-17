"""
Exp62 — Regime conditioning on 106-ticker pooled model.

Hypothesis: Cross-sectional momentum patterns are regime-dependent. Adding 3
macro regime features (VIX level, yield curve shape, HY spread band) to the
pooled HistGBM should help it condition on market state and lift BUY precision
beyond exp61's W6 BUY@0.55 = 57.9%.

Regime features (ordinal-encoded, PIT-safe):
  vix_regime  : HIGH (VIX>22)=2, NORMAL (15-22)=1, LOW (<15)=0
  yc_regime   : INVERTED (T10Y3M<0)=0, FLAT (0-0.5)=1, NORMAL (>0.5)=2
  hy_regime   : TIGHT (spread<3.5)=2, NORMAL (3.5-6)=1, WIDE (>6)=0

SHIP threshold: W6 BUY@0.55 > 58.5% (vs exp61 baseline 57.9%).

Usage:
    .venv/Scripts/python.exe exp62_regime_conditioning.py
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8")

import logging
import os
from datetime import datetime, timedelta
from functools import partial
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import pooled_model
from pooled_model import (
    TRAIN_LOOKBACK_YEARS,
    load_watchlist_tickers,
    pool_tickers,
    train_pooled_model,
)
from data_pipeline import build_feature_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXP62_WINDOWS = [
    ("W5", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

EXP61_W6_HIT55 = 0.579   # exp61 baseline
SHIP_THRESHOLD = 0.585

REGIME_COLS = ["vix_regime", "yc_regime", "hy_regime"]

# Exp62-specific cache dir — avoids corrupting market_health 500d caches.
CACHE_DIR = Path("output")
CACHE_DIR.mkdir(exist_ok=True)

HISTORY_START = "2012-01-01"


# ---------------------------------------------------------------------------
# Regime data fetch (self-contained, separate from market_health caches)
# ---------------------------------------------------------------------------

def _fetch_vix_series(start: str = HISTORY_START) -> pd.Series:
    """Fetch daily VIX close from yfinance. Returns pd.Series indexed by date."""
    cache_path = CACHE_DIR / "exp62_vix_cache.parquet"
    if cache_path.exists():
        age_h = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age_h < 24:
            s = pd.read_parquet(cache_path).iloc[:, 0]
            s.index = pd.to_datetime(s.index)
            logger.info("VIX: cache hit (%d obs)", len(s))
            return s

    end = datetime.today().strftime("%Y-%m-%d")
    try:
        df = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            logger.warning("VIX: empty download")
            return pd.Series(dtype=float)
        s = df["Close"].squeeze()
        s.index = pd.to_datetime(s.index)
        s = s.sort_index().dropna()
        s.to_frame().to_parquet(cache_path)
        logger.info("VIX: fetched %d obs (%s → %s)", len(s), s.index[0].date(), s.index[-1].date())
        return s
    except Exception as exc:
        logger.warning("VIX fetch failed: %s", exc)
        return pd.Series(dtype=float)


def _fetch_fred_full(series_id: str, start: str = HISTORY_START) -> pd.Series:
    """Fetch a FRED daily series from `start` to today. Uses exp62-specific cache."""
    cache_path = CACHE_DIR / f"exp62_fred_{series_id}.parquet"
    if cache_path.exists():
        age_h = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age_h < 24:
            s = pd.read_parquet(cache_path).iloc[:, 0]
            s.index = pd.to_datetime(s.index)
            logger.info("FRED %s: cache hit (%d obs)", series_id, len(s))
            return s

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next((c for c in raw.columns if "date" in c.lower()), None)
        if not date_col:
            raise ValueError(f"No date column in FRED response for {series_id}")
        raw[date_col] = pd.to_datetime(raw[date_col])
        df = raw.set_index(date_col)
        df = df.replace(".", np.nan).apply(pd.to_numeric, errors="coerce").dropna()
        s = df.iloc[:, 0]
        s.index = pd.to_datetime(s.index)
        s = s.sort_index()
        cutoff = pd.Timestamp(start)
        s = s[s.index >= cutoff]
        s.to_frame().to_parquet(cache_path)
        logger.info("FRED %s: fetched %d obs (%s → %s)", series_id, len(s), s.index[0].date(), s.index[-1].date())
        return s
    except Exception as exc:
        logger.warning("FRED %s fetch failed: %s", series_id, exc)
        return pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# Regime feature computation
# ---------------------------------------------------------------------------

def build_regime_frame() -> pd.DataFrame:
    """Return a DataFrame indexed by date with vix_regime, yc_regime, hy_regime.

    All values are ordinal-encoded integers. Dates with missing source values
    are forward-filled (PIT-safe: yesterday's regime is used until today's
    observation arrives). HY spread has limited FRED history (~2023 onwards);
    rows without HY data default to hy_regime=1 (NORMAL) — the neutral regime.
    """
    vix = _fetch_vix_series()
    t10y3m = _fetch_fred_full("T10Y3M")
    hy = _fetch_fred_full("BAMLH0A0HYM2")

    if vix.empty or t10y3m.empty:
        raise RuntimeError("Regime data fetch failed — VIX or T10Y3M is empty")

    # Align on a common date range (union of all available series)
    idx = vix.index.union(t10y3m.index)
    if not hy.empty:
        idx = idx.union(hy.index)
    idx = idx.sort_values()

    regime = pd.DataFrame(index=idx)
    regime["vix"] = vix.reindex(idx).ffill()
    regime["t10y3m"] = t10y3m.reindex(idx).ffill()
    if not hy.empty:
        regime["hy_spread"] = hy.reindex(idx).ffill()
    else:
        regime["hy_spread"] = np.nan

    # Drop only rows where VIX or T10Y3M is missing (HY can be NaN — filled to NORMAL below)
    regime = regime.dropna(subset=["vix", "t10y3m"])

    # Ordinal encoding
    regime["vix_regime"] = np.where(
        regime["vix"] > 22, 2,
        np.where(regime["vix"] >= 15, 1, 0)
    ).astype(np.float64)

    regime["yc_regime"] = np.where(
        regime["t10y3m"] < 0, 0,
        np.where(regime["t10y3m"] <= 0.5, 1, 2)
    ).astype(np.float64)

    # HY regime: TIGHT (spread<3.5)=2, NORMAL (3.5-6)=1, WIDE (>6)=0
    # Where HY data is unavailable (before ~2023), default to 1 (NORMAL)
    hy_present = regime["hy_spread"].notna()
    regime["hy_regime"] = 1.0  # default NORMAL
    regime.loc[hy_present & (regime["hy_spread"] < 3.5), "hy_regime"] = 2.0
    regime.loc[hy_present & (regime["hy_spread"] > 6.0), "hy_regime"] = 0.0
    regime["hy_regime"] = regime["hy_regime"].astype(np.float64)

    result = regime[["vix_regime", "yc_regime", "hy_regime"]].copy()
    hy_cov = hy_present.sum()
    logger.info(
        "Regime frame: %d dates (%s → %s), HY coverage: %d/%d rows (%.0f%%)",
        len(result), result.index[0].date(), result.index[-1].date(),
        hy_cov, len(result), 100 * hy_cov / len(result) if len(result) else 0,
    )
    return result


def merge_regime(pooled: pd.DataFrame, regime_df: pd.DataFrame) -> pd.DataFrame:
    """Merge regime features into pooled frame by date (PIT-safe as-of merge).

    Uses pd.merge_asof on sorted Date so that each pooled row gets the most
    recent regime observation <= its date — no lookahead.
    """
    pooled_sorted = pooled.copy()
    pooled_sorted["Date"] = pd.to_datetime(pooled_sorted["Date"])
    pooled_sorted = pooled_sorted.sort_values("Date").reset_index(drop=True)

    regime_reset = regime_df.reset_index().rename(columns={"index": "Date"})
    regime_reset["Date"] = pd.to_datetime(regime_reset["Date"])
    regime_reset = regime_reset.sort_values("Date").reset_index(drop=True)

    # Normalize datetime units to avoid merge_asof dtype mismatch (ns vs us vs s)
    pooled_sorted["Date"] = pooled_sorted["Date"].astype("datetime64[us]")
    regime_reset["Date"] = regime_reset["Date"].astype("datetime64[us]")

    merged = pd.merge_asof(
        pooled_sorted,
        regime_reset,
        on="Date",
        direction="backward",
    )
    # Drop rows where regime is still NaN (dates before regime history starts)
    before = len(merged)
    merged = merged.dropna(subset=REGIME_COLS).reset_index(drop=True)
    dropped = before - len(merged)
    if dropped:
        logger.info("merge_regime: dropped %d rows with no regime coverage", dropped)
    return merged


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _train_window(pooled: pd.DataFrame, test_start: str, test_end: str,
                  extra_cols: list[str] | None = None) -> dict:
    """Train pooled model, optionally with extra regime columns.

    Temporarily injects extra_cols into pooled_model.SIGNAL_FEATURE_COLUMNS
    so that _feature_matrix() picks them up — cleaned up after training.
    """
    orig = list(pooled_model.SIGNAL_FEATURE_COLUMNS)
    try:
        if extra_cols:
            pooled_model.SIGNAL_FEATURE_COLUMNS = orig + [c for c in extra_cols if c not in orig]
        return train_pooled_model(pooled, test_start=test_start, test_end=test_end)
    finally:
        pooled_model.SIGNAL_FEATURE_COLUMNS = orig


# ---------------------------------------------------------------------------
# Results / findings
# ---------------------------------------------------------------------------

def _verdict(w6_with: dict, w6_without: dict) -> tuple[str, str]:
    hit_with = w6_with.get("buy_hit_rate_055", float("nan"))
    hit_without = w6_without.get("buy_hit_rate_055", float("nan"))
    delta = hit_with - hit_without if not (np.isnan(hit_with) or np.isnan(hit_without)) else float("nan")

    if not np.isnan(hit_with) and hit_with >= SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 WITH regime = {hit_with:.3f} — clears {SHIP_THRESHOLD:.1%} bar "
            f"(delta vs without: {delta:+.3f}, delta vs exp61: {hit_with - EXP61_W6_HIT55:+.3f})."
        )
    if not np.isnan(delta) and delta > 0.002:
        return "PARK", (
            f"W6 BUY@0.55 WITH = {hit_with:.3f}, WITHOUT = {hit_without:.3f} (delta {delta:+.3f}). "
            f"Positive regime signal but misses {SHIP_THRESHOLD:.1%} SHIP bar."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 WITH = {hit_with:.3f}, WITHOUT = {hit_without:.3f} (delta {delta:+.3f}). "
        "Regime features provide no material lift."
    )


def _write_findings(
    results: dict[str, tuple[dict, dict]],
    regime_coverage: dict,
) -> None:
    w5_with, w5_without = results.get("W5", ({}, {}))
    w6_with, w6_without = results.get("W6", ({}, {}))
    verdict, rationale = _verdict(w6_with, w6_without)

    def fmt_row(label: str, res: dict) -> str:
        if not res:
            return f"| {label} | — | — | — | — | — |"
        return (
            f"| {label}"
            f" | {res['cv_auc_mean']:.3f} ± {res['cv_auc_std']:.3f}"
            f" | {res['w6_test_auc']:.3f}"
            f" | {res['buy_hit_rate_050']:.3f}"
            f" | {res['buy_hit_rate_055']:.3f}"
            f" | {res['n_train_rows']:,} |"
        )

    lines = [
        "# Exp62 — Regime Conditioning on 106-Ticker Pooled Model",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        "## Setup",
        "",
        "- Base: exp61 pooled 106-ticker 20d HistGBM (W6 BUY@0.55 = 57.9%).",
        "- Added 3 macro regime features (PIT-safe, ordinal-encoded):",
        "  - `vix_regime`: HIGH (VIX>22)=2, NORMAL (15-22)=1, LOW (<15)=0",
        "  - `yc_regime`: INVERTED (T10Y3M<0)=0, FLAT (0-0.5)=1, NORMAL (>0.5)=2",
        "  - `hy_regime`: TIGHT (spread<3.5)=2, NORMAL (3.5-6)=1, WIDE (>6)=0",
        "- Merge: `pd.merge_asof` (backward) — no lookahead into future regime.",
        f"- Regime coverage: VIX {regime_coverage.get('vix_start','?')} → {regime_coverage.get('vix_end','?')}, "
        f"T10Y3M {regime_coverage.get('yc_start','?')} → {regime_coverage.get('yc_end','?')}, "
        f"HY {regime_coverage.get('hy_start','?')} → {regime_coverage.get('hy_end','?')}.",
        "- CV: PurgedTimeSeriesSplit(n_splits=5, embargo=20) on training portion.",
        "- SHIP: W6 BUY@0.55 WITH regime > 58.5%.",
        "",
        "## Results — W5 (2020-04 → 2023-04)",
        "",
        "| Variant | CV AUC | Holdout AUC | BUY@0.50 | BUY@0.55 | n_train |",
        "|---|---|---|---|---|---|",
        fmt_row("WITH regime", w5_with),
        fmt_row("WITHOUT regime (baseline)", w5_without),
        "",
        "## Results — W6 (2022-04 → 2025-04)",
        "",
        "| Variant | CV AUC | Holdout AUC | BUY@0.50 | BUY@0.55 | n_train |",
        "|---|---|---|---|---|---|",
        fmt_row("WITH regime", w6_with),
        fmt_row("WITHOUT regime (baseline)", w6_without),
        "",
        "## Comparison vs prior experiments",
        "",
        "| Model | W6 AUC | W6 BUY@0.50 | W6 BUY@0.55 |",
        "|---|---|---|---|",
        "| Exp41: per-ticker 20d champion | 0.590 | 0.536 | 0.589 |",
        "| Exp61: pooled 20d (106-tk) | 0.590 | 0.543 | 0.579 |",
        f"| **Exp62: pooled 20d + regime (106-tk)** | **{w6_with.get('w6_test_auc', float('nan')):.3f}**"
        f" | **{w6_with.get('buy_hit_rate_050', float('nan')):.3f}**"
        f" | **{w6_with.get('buy_hit_rate_055', float('nan')):.3f}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- VIX from yfinance `^VIX` daily close; T10Y3M and BAMLH0A0HYM2 from FRED daily CSV.",
        "- Regime features are macro state, not ticker-level — same value for all tickers on a date.",
        "- W5 covers COVID recovery + rate-shock; W6 covers post-rate-hike bull market.",
        "- Regime thresholds (VIX 15/22, T10Y3M 0/0.5, HY 3.5/6) match standard market definitions.",
    ]

    out_path = "output/exp62_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)
    return verdict


def main() -> None:
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    # --- Step 1: Build regime feature frame ---
    logger.info("Exp62: fetching regime data (VIX, T10Y3M, BAMLH0A0HYM2) from %s", HISTORY_START)
    regime_df = build_regime_frame()

    vix_s = _fetch_vix_series()
    yc_s = _fetch_fred_full("T10Y3M")
    hy_s = _fetch_fred_full("BAMLH0A0HYM2")
    regime_coverage = {
        "vix_start": str(vix_s.index[0].date()) if not vix_s.empty else "?",
        "vix_end": str(vix_s.index[-1].date()) if not vix_s.empty else "?",
        "yc_start": str(yc_s.index[0].date()) if not yc_s.empty else "?",
        "yc_end": str(yc_s.index[-1].date()) if not yc_s.empty else "?",
        "hy_start": str(hy_s.index[0].date()) if not hy_s.empty else "?",
        "hy_end": str(hy_s.index[-1].date()) if not hy_s.empty else "?",
    }
    logger.info("Regime coverage: %s", regime_coverage)

    # Log regime distribution
    logger.info(
        "VIX regime dist: LOW=%d NORMAL=%d HIGH=%d",
        (regime_df["vix_regime"] == 0).sum(),
        (regime_df["vix_regime"] == 1).sum(),
        (regime_df["vix_regime"] == 2).sum(),
    )
    logger.info(
        "YC regime dist: INVERTED=%d FLAT=%d NORMAL=%d",
        (regime_df["yc_regime"] == 0).sum(),
        (regime_df["yc_regime"] == 1).sum(),
        (regime_df["yc_regime"] == 2).sum(),
    )
    logger.info(
        "HY regime dist: TIGHT=%d NORMAL=%d WIDE=%d",
        (regime_df["hy_regime"] == 2).sum(),
        (regime_df["hy_regime"] == 1).sum(),
        (regime_df["hy_regime"] == 0).sum(),
    )

    # --- Step 2: Build pooled frame (106 tickers, 20d horizon) ---
    tickers = load_watchlist_tickers()
    logger.info("Exp62: pooling %d tickers, horizon=20d, %s → %s", len(tickers), start, end)
    feature_fn_20d = partial(build_feature_matrix, horizon=20)
    pooled_base = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    logger.info("Pooled frame: %d rows, %d tickers", len(pooled_base), pooled_base["Ticker"].nunique())

    # --- Step 3: Merge regime features ---
    pooled_with_regime = merge_regime(pooled_base, regime_df)
    logger.info(
        "Pooled WITH regime: %d rows (dropped %d for no regime coverage)",
        len(pooled_with_regime),
        len(pooled_base) - len(pooled_with_regime),
    )

    # --- Step 4: Train on W5 and W6, with and without regime features ---
    results: dict[str, tuple[dict, dict]] = {}
    for window_name, test_start, test_end in EXP62_WINDOWS:
        logger.info("Exp62 %s: training WITHOUT regime features", window_name)
        res_without = _train_window(pooled_with_regime, test_start, test_end, extra_cols=None)
        logger.info(
            "Exp62 %s WITHOUT — AUC %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f",
            window_name, res_without["w6_test_auc"],
            res_without["buy_hit_rate_050"], res_without["buy_hit_rate_055"],
        )

        logger.info("Exp62 %s: training WITH regime features", window_name)
        res_with = _train_window(pooled_with_regime, test_start, test_end, extra_cols=REGIME_COLS)
        logger.info(
            "Exp62 %s WITH regime — AUC %.4f | BUY@0.50 %.4f | BUY@0.55 %.4f",
            window_name, res_with["w6_test_auc"],
            res_with["buy_hit_rate_050"], res_with["buy_hit_rate_055"],
        )

        results[window_name] = (res_with, res_without)

    # --- Step 5: Write findings ---
    verdict = _write_findings(results, regime_coverage)

    # --- Step 6 (conditional): Wire into pooled_model.py if SHIP ---
    w6_with = results.get("W6", ({}, {}))[0]
    hit55 = w6_with.get("buy_hit_rate_055", float("nan"))
    if not np.isnan(hit55) and hit55 >= SHIP_THRESHOLD:
        logger.info("SHIP verdict — see output/exp62_findings.md for wiring instructions.")
        logger.info(
            "To enable: add build_regime_frame()+merge_regime() to pooled_model.pool_tickers() "
            "as opt-in `add_regime_features=True` parameter."
        )

    logger.info(
        "Exp62 done — W6 WITH BUY@0.55=%.3f vs WITHOUT=%.3f (exp61 baseline=%.3f) — verdict: %s",
        w6_with.get("buy_hit_rate_055", float("nan")),
        results.get("W6", ({}, {}))[1].get("buy_hit_rate_055", float("nan")),
        EXP61_W6_HIT55,
        verdict,
    )


if __name__ == "__main__":
    main()
