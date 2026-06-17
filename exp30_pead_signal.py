#!/usr/bin/env python3
"""
Experiment 30: Post-Earnings Announcement Drift (PEAD) signal.

PEAD is one of the most robust market anomalies (Ball-Brown 1968, Bernard-Thomas
1989). After positive EPS surprise (actual > estimate), stocks drift up 30-60d.
After negative surprise, they drift down. Not yet in pocket-quant.

Steps:
  1. Fetch earnings_dates via yfinance for ~100 S&P 500 tickers (cache to disk)
  2. Compute PEAD score per (ticker, week): +1→0 linear decay for positive
     surprise >+5% within 60d; -1→0 for negative <-5%; 0 otherwise
  3. IC = Spearman(pead_score, fwd_4w_return) averaged across weekly cross-sections
  4. Bootstrap 95% CI + t-stat
  5. Decile portfolio Sharpe + long-short Sharpe
  6. Independence: Spearman(pead_score, momentum_63d) -- proxy for composite
  7. Write output/exp30_findings.md + output/exp30_results.json

Verdict criteria:
  ADD_TO_COMPOSITE: IC > 0.05, t > 2.0, corr_vs_momentum < 0.3
  WEAK_SIGNAL:      IC > 0.02, t in [1.0, 2.0]
  NULL:             IC < 0.02 or t < 1.0
"""
from __future__ import annotations

import json
import sys
import time
import warnings
import logging
from pathlib import Path
from datetime import datetime, timedelta, timezone

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd
from scipy import stats

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

EARNINGS_CACHE = OUTPUT / "exp30_earnings_cache.json"
PRICE_CACHE    = OUTPUT / "exp30_price_cache.parquet"

# ── Backtest window ────────────────────────────────────────────────────────────
PRICE_START = "2021-01-01"   # need warm-up for 63d momentum + earnings history
PRICE_END   = "2025-06-01"
BT_START    = "2022-04-01"   # start after 60d warm-up for earnings
BT_END      = "2025-04-01"

FWD_WEEKS       = 4          # forward return horizon
SURPRISE_THRESH = 5.0        # % EPS surprise to classify as POS/NEG (5%)
PEAD_DECAY_DAYS = 60         # days over which PEAD signal decays to 0
N_BOOTSTRAP     = 1000       # bootstrap resamples for CI
TC_BPS          = 5          # one-way transaction cost bps (not applied to IC)

# ── Universe: ~100 S&P 500 tickers across sectors ────────────────────────────
# Excludes known foreign ADRs and IFRS filers (no US GAAP earnings estimates)
UNIVERSE = sorted({
    # Mega-cap tech
    "AAPL", "MSFT", "NVDA", "AMD", "INTC", "QCOM", "AVGO", "ORCL", "IBM",
    "CSCO", "ACN", "CRM", "NOW", "INTU", "ADBE", "AMAT", "KLAC", "LRCX",
    "ADI", "SNPS", "CDNS", "ANET", "PLTR", "PYPL",
    # Communications
    "GOOGL", "META", "DIS", "NFLX", "VZ", "CMCSA", "TMUS", "CHTR",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TGT", "BKNG",
    "RCL", "F", "GM", "CMG", "YUM",
    # Consumer Staples
    "KO", "PEP", "WMT", "COST", "PG", "CL", "KMB", "GIS", "MO", "MDLZ",
    "HSY", "TSN", "DG", "CLX",
    # Healthcare
    "JNJ", "UNH", "LLY", "ABBV", "PFE", "MRK", "TMO", "ABT", "DHR",
    "AMGN", "GILD", "REGN", "VRTX", "ISRG", "BSX", "SYK", "ZTS",
    "HCA", "CVS", "CI", "HUM",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "AXP", "V", "MA", "BLK", "SCHW",
    "COF", "USB", "PNC", "TFC", "CME", "ICE",
    "MET", "PRU", "AFL", "ALL", "PGR", "CB",
    # Industrials
    "CAT", "HON", "UPS", "GE", "RTX", "LMT", "NOC", "EMR", "ETN", "DE",
    "FDX", "UNP", "NSC", "CSX", "FAST", "PCAR", "MMM",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "PSX", "VLO", "MPC",
    # Materials / Utilities / REIT
    "LIN", "APD", "ECL", "SHW", "NEE", "DUK", "SO", "AEP", "AMT", "PLD",
})


# ── Earnings data ──────────────────────────────────────────────────────────────

def fetch_earnings(tickers: list[str]) -> dict[str, list[dict]]:
    """
    Fetch earnings_dates for each ticker via yfinance. Returns dict:
      {ticker: [{date_str, eps_actual, eps_estimate, surprise_pct}, ...]}
    Caches to EARNINGS_CACHE.
    """
    import yfinance as yf

    if EARNINGS_CACHE.exists():
        print(f"  Loading earnings cache ({EARNINGS_CACHE.stat().st_size // 1024} KB)...")
        with open(EARNINGS_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        # Check coverage: if >80% of tickers present, use cache
        covered = sum(1 for t in tickers if t in cached and cached[t])
        if covered >= len(tickers) * 0.8:
            print(f"  Cache hit: {covered}/{len(tickers)} tickers with earnings data")
            return cached

    print(f"  Fetching earnings_dates for {len(tickers)} tickers via yfinance...")
    earnings: dict[str, list[dict]] = {}
    for i, ticker in enumerate(tickers):
        try:
            t = yf.Ticker(ticker)
            ed = t.earnings_dates
            if ed is None or ed.empty:
                earnings[ticker] = []
                continue
            rows = []
            for dt_idx, row in ed.iterrows():
                # dt_idx is tz-aware Timestamp; normalize to date string
                try:
                    date_str = pd.Timestamp(dt_idx).tz_localize(None).strftime("%Y-%m-%d")
                except Exception:
                    date_str = str(dt_idx)[:10]
                eps_actual   = row.get("Reported EPS")
                eps_estimate = row.get("EPS Estimate")
                surprise_pct = row.get("Surprise(%)")
                # Only include rows where we have actual EPS reported (not future)
                if pd.isna(eps_actual):
                    continue
                rows.append({
                    "date": date_str,
                    "eps_actual":   float(eps_actual)   if not pd.isna(eps_actual)   else None,
                    "eps_estimate": float(eps_estimate) if not pd.isna(eps_estimate) else None,
                    "surprise_pct": float(surprise_pct) if not pd.isna(surprise_pct) else None,
                })
            earnings[ticker] = rows
            if (i + 1) % 20 == 0:
                print(f"    {i+1}/{len(tickers)} done...")
            time.sleep(0.05)
        except Exception as e:
            print(f"    {ticker}: earnings fetch failed — {e}")
            earnings[ticker] = []

    with open(EARNINGS_CACHE, "w", encoding="utf-8") as f:
        json.dump(earnings, f, indent=2)
    covered = sum(1 for t in tickers if earnings.get(t))
    print(f"  Cached: {covered}/{len(tickers)} tickers with earnings history")
    return earnings


# ── Price data ─────────────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str]) -> pd.DataFrame:
    """Return DataFrame of daily Close prices, index=date, columns=tickers."""
    import yfinance as yf

    if PRICE_CACHE.exists():
        print(f"  Loading price cache ({PRICE_CACHE.stat().st_size // 1024} KB)...")
        df = pd.read_parquet(PRICE_CACHE)
        covered = sum(1 for t in tickers if t in df.columns and df[t].notna().sum() > 100)
        if covered >= len(tickers) * 0.8:
            print(f"  Price cache hit: {covered}/{len(tickers)} tickers")
            return df

    print(f"  Downloading prices for {len(tickers)} tickers ({PRICE_START} to {PRICE_END})...")
    try:
        raw = yf.download(
            tickers, start=PRICE_START, end=PRICE_END,
            auto_adjust=True, progress=False, threads=True
        )
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = raw.columns.get_level_values(0).unique().tolist()
            if "Close" in lvl0:
                close_df = raw["Close"]
            else:
                close_df = raw.xs("Close", axis=1, level=1, drop_level=True)
        else:
            close_df = raw
        # Normalize index to tz-naive date
        close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
        close_df.to_parquet(PRICE_CACHE)
        print(f"  Downloaded: {close_df.shape[1]} tickers, {len(close_df)} days")
        return close_df
    except Exception as e:
        print(f"  Batch download failed: {e}. Falling back to individual...")
        prices_dict = {}
        for ticker in tickers:
            try:
                df = yf.Ticker(ticker).history(
                    start=PRICE_START, end=PRICE_END, auto_adjust=True
                )
                if not df.empty:
                    prices_dict[ticker] = df["Close"]
                time.sleep(0.1)
            except Exception:
                pass
        close_df = pd.DataFrame(prices_dict)
        close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
        close_df.to_parquet(PRICE_CACHE)
        return close_df


# ── PEAD signal computation ────────────────────────────────────────────────────

def build_pead_panel(
    earnings: dict[str, list[dict]],
    weekly_dates: list[pd.Timestamp],
    prices: pd.DataFrame,
    decay_days: int = PEAD_DECAY_DAYS,
    surprise_thresh: float = SURPRISE_THRESH,
) -> pd.DataFrame:
    """
    Build cross-sectional PEAD panel.

    Returns DataFrame with columns:
      date, ticker, pead_score, pead_raw, fwd_4w_return, momentum_63d
      days_since_pos, days_since_neg
    """
    rows = []
    fwd_cal_days = FWD_WEEKS * 7 + 3   # ~31 calendar days buffer

    for ticker in prices.columns:
        ticker_earnings = earnings.get(ticker, [])
        if not ticker_earnings:
            continue

        # Convert earnings to list of (date, surprise_pct) sorted ascending
        ann_list: list[tuple[pd.Timestamp, float]] = []
        for e in ticker_earnings:
            if e.get("surprise_pct") is None:
                continue
            try:
                ann_list.append((pd.Timestamp(e["date"]), float(e["surprise_pct"])))
            except Exception:
                continue
        ann_list.sort()

        price_series = prices[ticker].dropna()
        if len(price_series) < 100:
            continue

        for as_of in weekly_dates:
            # Forward return: 4 weeks (20 trading days) ahead
            fwd_start = as_of + pd.Timedelta(days=1)
            fwd_end   = as_of + pd.Timedelta(days=fwd_cal_days)

            fwd_slice = price_series.loc[
                (price_series.index > as_of) &
                (price_series.index <= fwd_end)
            ]
            if len(fwd_slice) < 15:
                continue

            p0 = price_series.loc[price_series.index <= as_of]
            if p0.empty:
                continue
            price_as_of = float(p0.iloc[-1])
            if price_as_of <= 0:
                continue

            fwd_return = float(fwd_slice.iloc[-1]) / price_as_of - 1.0

            # Momentum (63-day return as of as_of)
            p63 = price_series.loc[
                (price_series.index <= as_of) &
                (price_series.index >= as_of - pd.Timedelta(days=100))
            ]
            if len(p63) < 30:
                momentum_63d = float("nan")
            else:
                momentum_63d = float(p63.iloc[-1]) / float(p63.iloc[0]) - 1.0

            # Find most recent positive and negative surprises within decay_days
            days_since_pos = 9999
            days_since_neg = 9999
            last_pos_surp  = 0.0
            last_neg_surp  = 0.0

            for ann_date, surp_pct in ann_list:
                if ann_date > as_of:
                    break
                days_ago = (as_of - ann_date).days
                if days_ago > decay_days:
                    continue
                if surp_pct >= surprise_thresh:
                    if days_ago < days_since_pos:
                        days_since_pos = days_ago
                        last_pos_surp  = surp_pct
                elif surp_pct <= -surprise_thresh:
                    if days_ago < days_since_neg:
                        days_since_neg = days_ago
                        last_neg_surp  = surp_pct

            # Compute PEAD score with linear decay
            if days_since_pos <= decay_days and days_since_neg <= decay_days:
                # Both: use the more recent one
                if days_since_pos <= days_since_neg:
                    pead_raw   = 1.0 * (1.0 - days_since_pos / decay_days)
                else:
                    pead_raw   = -1.0 * (1.0 - days_since_neg / decay_days)
            elif days_since_pos <= decay_days:
                pead_raw = 1.0 * (1.0 - days_since_pos / decay_days)
            elif days_since_neg <= decay_days:
                pead_raw = -1.0 * (1.0 - days_since_neg / decay_days)
            else:
                pead_raw = 0.0

            # Discrete version: +1 / -1 / 0 (no decay) for robustness check
            if days_since_pos <= decay_days and days_since_neg <= decay_days:
                pead_score = 1 if days_since_pos <= days_since_neg else -1
            elif days_since_pos <= decay_days:
                pead_score = 1
            elif days_since_neg <= decay_days:
                pead_score = -1
            else:
                pead_score = 0

            rows.append({
                "date":         as_of,
                "ticker":       ticker,
                "pead_raw":     pead_raw,
                "pead_score":   pead_score,
                "fwd_4w_ret":   fwd_return,
                "momentum_63d": momentum_63d,
                "days_since_pos": days_since_pos if days_since_pos < 9999 else -1,
                "days_since_neg": days_since_neg if days_since_neg < 9999 else -1,
                "last_pos_surp": last_pos_surp,
                "last_neg_surp": last_neg_surp,
            })

    df = pd.DataFrame(rows)
    return df


# ── IC computation ─────────────────────────────────────────────────────────────

def compute_ic_series(panel: pd.DataFrame, signal_col: str = "pead_raw") -> pd.Series:
    """Return series of cross-sectional Spearman IC per week."""
    ics = {}
    for date, group in panel.groupby("date"):
        g = group[[signal_col, "fwd_4w_ret"]].dropna()
        if len(g) < 5:
            continue
        rho, _ = stats.spearmanr(g[signal_col], g["fwd_4w_ret"])
        if not np.isnan(rho):
            ics[date] = rho
    return pd.Series(ics).sort_index()


def bootstrap_ic(ic_series: pd.Series, n: int = N_BOOTSTRAP, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean_ic, ci_low, ci_high) via bootstrap resampling."""
    rng  = np.random.default_rng(seed)
    vals = ic_series.values
    boot_means = np.array([
        rng.choice(vals, size=len(vals), replace=True).mean()
        for _ in range(n)
    ])
    return float(vals.mean()), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def t_stat(ic_series: pd.Series) -> float:
    n    = len(ic_series)
    mean = ic_series.mean()
    std  = ic_series.std(ddof=1)
    if std == 0 or n < 2:
        return 0.0
    return float(mean / (std / np.sqrt(n)))


# ── Portfolio simulation ────────────────────────────────────────────────────────

def simulate_portfolio(
    panel: pd.DataFrame,
    mode: str = "long_only_top30pct",   # or "long_short"
) -> dict:
    """
    Simulate weekly-rebalanced portfolio.

    mode="long_only_top30pct": long tickers with pead_score > 0
    mode="long_short": long pead_score>0, short pead_score<0

    Returns Sharpe, CAGR, MDD for each mode.
    """
    weekly_returns: list[float] = []
    dates_used: list[pd.Timestamp] = []

    for date, group in panel.groupby("date"):
        g = group.dropna(subset=["fwd_4w_ret"])
        if len(g) < 3:
            continue

        if mode == "long_only_top30pct":
            longs  = g[g["pead_score"] > 0]
            if longs.empty:
                continue
            ret = float(longs["fwd_4w_ret"].mean())
        elif mode == "long_short":
            longs  = g[g["pead_score"] > 0]
            shorts = g[g["pead_score"] < 0]
            if longs.empty or shorts.empty:
                continue
            ret = float(longs["fwd_4w_ret"].mean()) - float(shorts["fwd_4w_ret"].mean())
        else:
            raise ValueError(f"Unknown mode: {mode}")

        weekly_returns.append(ret)
        dates_used.append(date)

    if len(weekly_returns) < 4:
        return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0, "n_periods": 0}

    rets = np.array(weekly_returns)
    # 4-week periods: ~13 per year
    periods_per_year = 52.0 / FWD_WEEKS
    mean_r  = rets.mean()
    std_r   = rets.std(ddof=1)
    sharpe  = float(mean_r / std_r * np.sqrt(periods_per_year)) if std_r > 0 else 0.0

    # CAGR: compound (1 + r) over periods
    cum  = float(np.prod(1.0 + rets))
    n_yr = len(rets) / periods_per_year
    cagr = float(cum ** (1.0 / n_yr) - 1.0) if n_yr > 0 else 0.0

    # Max drawdown
    equity = np.cumprod(1.0 + rets)
    peak   = np.maximum.accumulate(equity)
    dd     = (equity - peak) / peak
    mdd    = float(dd.min())

    return {
        "sharpe": round(sharpe, 4),
        "cagr":   round(cagr, 4),
        "mdd":    round(mdd, 4),
        "n_periods": len(rets),
    }


def simulate_equal_weight(panel: pd.DataFrame) -> dict:
    """Equal-weight long baseline across all tickers with non-null fwd return."""
    weekly_returns: list[float] = []
    for date, group in panel.groupby("date"):
        g = group.dropna(subset=["fwd_4w_ret"])
        if len(g) < 3:
            continue
        weekly_returns.append(float(g["fwd_4w_ret"].mean()))

    if not weekly_returns:
        return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0}

    rets = np.array(weekly_returns)
    periods_per_year = 52.0 / FWD_WEEKS
    std_r  = rets.std(ddof=1)
    sharpe = float(rets.mean() / std_r * np.sqrt(periods_per_year)) if std_r > 0 else 0.0
    cum    = float(np.prod(1.0 + rets))
    n_yr   = len(rets) / periods_per_year
    cagr   = float(cum ** (1.0 / n_yr) - 1.0) if n_yr > 0 else 0.0
    equity = np.cumprod(1.0 + rets)
    peak   = np.maximum.accumulate(equity)
    mdd    = float(((equity - peak) / peak).min())
    return {"sharpe": round(sharpe, 4), "cagr": round(cagr, 4), "mdd": round(mdd, 4)}


# ── Coverage stats ─────────────────────────────────────────────────────────────

def coverage_stats(earnings: dict[str, list[dict]], tickers: list[str]) -> dict:
    n_with_data = sum(1 for t in tickers if earnings.get(t))
    all_ann: list[dict] = []
    for t in tickers:
        for e in earnings.get(t, []):
            all_ann.append(e)
    by_year: dict[str, int] = {}
    for e in all_ann:
        if e.get("date") and len(e["date"]) >= 4:
            y = e["date"][:4]
            by_year[y] = by_year.get(y, 0) + 1
    return {
        "n_tickers_total":    len(tickers),
        "n_tickers_with_data": n_with_data,
        "n_announcements":     len(all_ann),
        "announcements_by_year": dict(sorted(by_year.items())),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n=== EXP30: Post-Earnings Announcement Drift (PEAD) Signal ===\n")
    tickers = UNIVERSE

    # 1. Earnings data
    print("Step 1: Earnings data...")
    earnings = fetch_earnings(tickers)
    cov = coverage_stats(earnings, tickers)
    print(f"  Coverage: {cov['n_tickers_with_data']}/{cov['n_tickers_total']} tickers, "
          f"{cov['n_announcements']} announcements")
    for yr, cnt in sorted(cov["announcements_by_year"].items()):
        print(f"    {yr}: {cnt} announcements")

    # 2. Prices
    print("\nStep 2: Prices...")
    prices = fetch_prices(tickers)
    # Normalize index
    prices.index = pd.to_datetime(prices.index).tz_localize(None)

    # Build weekly cross-section dates (Fridays within BT window)
    all_fridays = pd.date_range(start=BT_START, end=BT_END, freq="W-FRI")
    # Filter to dates in price data
    price_dates = set(prices.index.normalize())
    valid_weeks = [d for d in all_fridays if d in price_dates or
                   (d - pd.Timedelta(days=1)) in price_dates or
                   (d - pd.Timedelta(days=2)) in price_dates]
    # Snap to nearest available price date
    snapped_weeks = []
    for d in valid_weeks:
        candidates = [d, d - pd.Timedelta(days=1), d - pd.Timedelta(days=2)]
        for c in candidates:
            if c in price_dates:
                snapped_weeks.append(c)
                break
    snapped_weeks = sorted(set(snapped_weeks))
    print(f"  Price dates: {len(prices)} days | Weekly grid: {len(snapped_weeks)} weeks "
          f"({snapped_weeks[0].date()} to {snapped_weeks[-1].date()})")

    # Filter prices to tickers with sufficient data
    valid_tickers = [t for t in tickers
                     if t in prices.columns and prices[t].notna().sum() >= 200]
    prices_filt = prices[valid_tickers]
    print(f"  Valid tickers (>=200 price days): {len(valid_tickers)}")

    # 3. Build PEAD panel
    print("\nStep 3: Building PEAD panel...")
    panel = build_pead_panel(earnings, snapped_weeks, prices_filt)
    if panel.empty:
        print("  ERROR: panel is empty — check earnings and price data")
        return

    # Coverage in panel
    n_obs        = len(panel)
    n_tickers_in = panel["ticker"].nunique()
    n_weeks      = panel["date"].nunique()
    pos_signals  = (panel["pead_score"] == 1).sum()
    neg_signals  = (panel["pead_score"] == -1).sum()
    neu_signals  = (panel["pead_score"] == 0).sum()
    print(f"  Panel: {n_obs} obs | {n_tickers_in} tickers | {n_weeks} weeks")
    print(f"  PEAD signals: +1={pos_signals} ({pos_signals/n_obs*100:.1f}%), "
          f"-1={neg_signals} ({neg_signals/n_obs*100:.1f}%), "
          f"0={neu_signals} ({neu_signals/n_obs*100:.1f}%)")

    # 4. IC analysis
    print("\nStep 4: IC analysis...")

    # IC on raw (decayed) pead_raw
    ic_raw    = compute_ic_series(panel, signal_col="pead_raw")
    ic_disc   = compute_ic_series(panel, signal_col="pead_score")

    mean_raw, ci_low_raw, ci_hi_raw = bootstrap_ic(ic_raw)
    mean_disc, ci_low_disc, ci_hi_disc = bootstrap_ic(ic_disc)

    t_raw  = t_stat(ic_raw)
    t_disc = t_stat(ic_disc)

    print(f"  IC (decayed pead_raw): mean={mean_raw:.4f}  "
          f"95% CI=[{ci_low_raw:.4f}, {ci_hi_raw:.4f}]  t={t_raw:.2f}  n={len(ic_raw)} weeks")
    print(f"  IC (discrete pead_score): mean={mean_disc:.4f}  "
          f"95% CI=[{ci_low_disc:.4f}, {ci_hi_disc:.4f}]  t={t_disc:.2f}  n={len(ic_disc)} weeks")

    # Best IC (use higher IC of the two)
    use_raw = abs(mean_raw) >= abs(mean_disc)
    best_ic     = mean_raw   if use_raw else mean_disc
    best_ci_lo  = ci_low_raw  if use_raw else ci_low_disc
    best_ci_hi  = ci_hi_raw   if use_raw else ci_hi_disc
    best_t      = t_raw       if use_raw else t_disc
    best_signal = "pead_raw"  if use_raw else "pead_score"

    print(f"  Best signal: {best_signal}  IC={best_ic:.4f}  t={best_t:.2f}")

    # 5. Portfolio simulation
    print("\nStep 5: Portfolio simulation...")
    lo_metrics  = simulate_portfolio(panel, mode="long_only_top30pct")
    ls_metrics  = simulate_portfolio(panel, mode="long_short")
    ew_metrics  = simulate_equal_weight(panel)
    print(f"  Long-only (positive surp): Sharpe={lo_metrics['sharpe']:.3f}  "
          f"CAGR={lo_metrics['cagr']*100:.1f}%  MDD={lo_metrics['mdd']*100:.1f}%  "
          f"n={lo_metrics['n_periods']} periods")
    print(f"  Long-short:                Sharpe={ls_metrics['sharpe']:.3f}  "
          f"CAGR={ls_metrics['cagr']*100:.1f}%  MDD={ls_metrics['mdd']*100:.1f}%  "
          f"n={ls_metrics['n_periods']} periods")
    print(f"  Equal-weight baseline:     Sharpe={ew_metrics['sharpe']:.3f}  "
          f"CAGR={ew_metrics['cagr']*100:.1f}%  MDD={ew_metrics['mdd']*100:.1f}%")

    # 6. Independence check
    print("\nStep 6: Independence check (vs momentum_63d)...")
    panel_nonzero = panel[panel["pead_raw"] != 0].dropna(subset=["pead_raw", "momentum_63d"])
    if len(panel_nonzero) >= 20:
        rho_mom, p_mom = stats.spearmanr(panel_nonzero["pead_raw"], panel_nonzero["momentum_63d"])
        print(f"  Spearman(pead_raw, momentum_63d) = {rho_mom:.4f}  p={p_mom:.4f}  "
              f"n={len(panel_nonzero)}")
        indep_check = "INDEPENDENT" if abs(rho_mom) < 0.30 else "CORRELATED"
        print(f"  Independence verdict: {indep_check} (threshold |rho| < 0.30)")
    else:
        rho_mom, p_mom = float("nan"), float("nan")
        indep_check    = "INSUFFICIENT_DATA"
        print("  Insufficient non-zero pead_raw data for independence check")

    # 7. Verdict
    print("\nStep 7: Verdict...")
    if abs(best_ic) >= 0.05 and abs(best_t) >= 2.0 and (np.isnan(rho_mom) or abs(rho_mom) < 0.30):
        verdict = "ADD_TO_COMPOSITE"
    elif abs(best_ic) >= 0.02 and abs(best_t) >= 1.0:
        verdict = "WEAK_SIGNAL"
    else:
        verdict = "NULL"
    print(f"  VERDICT: {verdict}")

    # Proposed weight if actionable
    if verdict == "ADD_TO_COMPOSITE":
        proposed_weight = 0.08
        proposed_note   = "Add as Smart Money sub-component (0.08 weight). " \
                          "PEAD is orthogonal to momentum. Replace or reduce Earn=0 slot."
    elif verdict == "WEAK_SIGNAL":
        proposed_weight = 0.0
        proposed_note   = "Do not add to composite; IC below threshold. " \
                          "Monitor with more data or wider universe."
    else:
        proposed_weight = 0.0
        proposed_note   = "No evidence of edge. Do not add to composite."

    # 8. Write results JSON
    results = {
        "experiment": "exp30_pead",
        "run_date":   datetime.now().strftime("%Y-%m-%d"),
        "universe_n": len(tickers),
        "coverage":   cov,
        "panel_stats": {
            "n_obs": n_obs, "n_tickers": n_tickers_in, "n_weeks": n_weeks,
            "pct_positive": round(pos_signals / n_obs * 100, 1),
            "pct_negative": round(neg_signals / n_obs * 100, 1),
            "pct_neutral":  round(neu_signals / n_obs * 100, 1),
        },
        "ic_raw": {
            "mean": round(mean_raw, 4), "ci_low": round(ci_low_raw, 4),
            "ci_high": round(ci_hi_raw, 4), "t_stat": round(t_raw, 3), "n_weeks": len(ic_raw),
        },
        "ic_discrete": {
            "mean": round(mean_disc, 4), "ci_low": round(ci_low_disc, 4),
            "ci_high": round(ci_hi_disc, 4), "t_stat": round(t_disc, 3), "n_weeks": len(ic_disc),
        },
        "best_signal": best_signal,
        "best_ic": round(best_ic, 4), "best_t": round(best_t, 3),
        "best_ci": [round(best_ci_lo, 4), round(best_ci_hi, 4)],
        "portfolio": {
            "long_only": lo_metrics,
            "long_short": ls_metrics,
            "equal_weight_baseline": ew_metrics,
        },
        "independence": {
            "rho_vs_momentum": round(rho_mom, 4) if not np.isnan(rho_mom) else None,
            "p_val": round(p_mom, 4) if not np.isnan(p_mom) else None,
            "verdict": indep_check,
        },
        "verdict":          verdict,
        "proposed_weight":  proposed_weight,
        "proposed_note":    proposed_note,
    }

    results_path = OUTPUT / "exp30_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {results_path}")

    # 9. Write findings markdown
    write_findings(results, ic_raw, ic_disc)

    print("\n=== EXP30 COMPLETE ===")


def write_findings(results: dict, ic_raw: pd.Series, ic_disc: pd.Series) -> None:
    cov   = results["coverage"]
    pstats = results["panel_stats"]
    ir    = results["ic_raw"]
    id_   = results["ic_discrete"]
    port  = results["portfolio"]
    ind   = results["independence"]

    ew = port["equal_weight_baseline"]
    lo = port["long_only"]
    ls = port["long_short"]

    verdict = results["verdict"]

    ic_sign = "positive" if results["best_ic"] > 0 else "negative"
    if verdict == "ADD_TO_COMPOSITE":
        verdict_line = (
            f"**ADD_TO_COMPOSITE** — IC={results['best_ic']:.4f} ({ic_sign}), "
            f"t={results['best_t']:.2f} > 2.0, corr_vs_momentum={ind['rho_vs_momentum']:.3f} (independent). "
            f"Proposed weight: {results['proposed_weight']:.2f} added to Smart Money sub-component."
        )
    elif verdict == "WEAK_SIGNAL":
        verdict_line = (
            f"**WEAK_SIGNAL** — IC={results['best_ic']:.4f}, t={results['best_t']:.2f} "
            f"(below t>2.0 threshold). Directionally promising but insufficient for production."
        )
    else:
        verdict_line = (
            f"**NULL** — IC={results['best_ic']:.4f}, t={results['best_t']:.2f}. "
            f"No significant PEAD edge detected in this universe/window."
        )

    by_year_lines = "\n".join(
        f"  - {yr}: {cnt}" for yr, cnt in cov["announcements_by_year"].items()
    )

    text = f"""# Experiment 30: PEAD Signal — Findings

**Date:** {results['run_date']}
**Status:** {verdict}

## Hypothesis

Post-Earnings Announcement Drift (PEAD) — stocks with positive EPS surprise (>+5%) drift up
30-60 days post-announcement; negative surprises (<-5%) drift down. One of the most robust
market anomalies in academic literature. Not currently in pocket-quant.

## Earnings Data Coverage

- Universe: {cov['n_tickers_total']} tickers
- Tickers with earnings history: {cov['n_tickers_with_data']} ({cov['n_tickers_with_data']/cov['n_tickers_total']*100:.0f}%)
- Total announcements (with reported EPS): {cov['n_announcements']}
- Announcements per year:
{by_year_lines}

## Panel Statistics

Backtest window: {BT_START} to {BT_END}

| Metric | Value |
|--------|-------|
| Total observations | {pstats['n_obs']} |
| Tickers in panel | {pstats['n_tickers']} |
| Weekly cross-sections | {pstats['n_weeks']} |
| % with positive PEAD signal | {pstats['pct_positive']:.1f}% |
| % with negative PEAD signal | {pstats['pct_negative']:.1f}% |
| % neutral (no signal) | {pstats['pct_neutral']:.1f}% |

## IC Results

Signal thresholds: surprise >+{SURPRISE_THRESH}% = positive, <-{SURPRISE_THRESH}% = negative.
PEAD decay window: {PEAD_DECAY_DAYS} days linear decay to zero.
Forward return horizon: {FWD_WEEKS} weeks.

| Signal | Mean IC | 95% CI | t-stat | n_weeks |
|--------|---------|--------|--------|---------|
| pead_raw (decayed) | {ir['mean']:.4f} | [{ir['ci_low']:.4f}, {ir['ci_high']:.4f}] | {ir['t_stat']:.2f} | {ir['n_weeks']} |
| pead_score (discrete) | {id_['mean']:.4f} | [{id_['ci_low']:.4f}, {id_['ci_high']:.4f}] | {id_['t_stat']:.2f} | {id_['n_weeks']} |

**Best signal:** `{results['best_signal']}` — IC={results['best_ic']:.4f}, 95% CI=[{results['best_ci'][0]:.4f}, {results['best_ci'][1]:.4f}], t={results['best_t']:.2f}

## Portfolio Simulation

| Portfolio | Sharpe | CAGR | MDD | n_periods |
|-----------|--------|------|-----|-----------|
| Long-only (positive surprises) | {lo['sharpe']:.3f} | {lo['cagr']*100:.1f}% | {lo['mdd']*100:.1f}% | {lo.get('n_periods','?')} |
| Long-Short (pos - neg) | {ls['sharpe']:.3f} | {ls['cagr']*100:.1f}% | {ls['mdd']*100:.1f}% | {ls.get('n_periods','?')} |
| Equal-weight baseline | {ew['sharpe']:.3f} | {ew['cagr']*100:.1f}% | {ew['mdd']*100:.1f}% | — |

## Independence Check (vs Momentum)

Proxy: 63-day trailing return (the time-varying component of composite_score).

| Metric | Value |
|--------|-------|
| Spearman rho (pead_raw vs momentum_63d) | {ind['rho_vs_momentum'] if ind['rho_vs_momentum'] is not None else 'N/A'} |
| p-value | {ind['p_val'] if ind['p_val'] is not None else 'N/A'} |
| Verdict | {ind['verdict']} (threshold: |rho| < 0.30) |

Note: Full composite_score correlation not computed (requires fundamentals fetch). Momentum_63d
is the dominant time-varying component (~15-20% weight in C9 composite).

## Verdict

{verdict_line}

## Proposed Integration (if actionable)

{results['proposed_note']}

## Recommended Experiment 31

- **If ADD_TO_COMPOSITE:** Exp31 should test sector-conditional PEAD decay (tech earnings
  drift faster; financials drift slower). Also validate surprise threshold (5% vs 3% vs 10%).
- **If WEAK_SIGNAL or NULL:** Exp31 should expand to quarterly rebalancing + use analyst
  revision momentum (SUE score, Standardized Unexpected Earnings) from EDGAR filings instead
  of yfinance's 25-quarter history. Or pivot to VIX term-structure (exp31 already planned).

## Caveats

1. yfinance `earnings_dates` provides ~25 quarters (~6 years) of history — adequate but not ideal.
2. Earnings date is announcement date, not fiscal quarter end. PEAD onset is immediate.
3. No transaction costs applied to IC calculation (TC bias: PEAD stocks are higher-beta,
   bid-ask wider). Portfolio Sharpe uses continuous equal-weight (no TC).
4. Independence check uses momentum proxy, not full composite. Full check needed before production.
"""

    md_path = OUTPUT / "exp30_findings.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  Saved: {md_path}")


if __name__ == "__main__":
    main()
