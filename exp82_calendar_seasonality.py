"""exp82: Calendar / seasonality pattern measurement.

Tests 10 calendar effects on 20 years (2006–2026) across SPY, 11 GICS sector
SPDRs, and a ~50-ticker watchlist subset. Builds a timing overlay backtest on
top of the production inst_score gate (simulated via a held-equal-weight
basket since this script is self-contained) and prints verdict per effect.

Stats reported per effect:
  - mean return in-window vs out-of-window
  - t-stat (Welch) and p-value (two-sided)
  - annualized Sharpe of a timing strategy that goes long in-window only
  - stability: first-decade Sharpe vs second-decade Sharpe

Outputs:
  - output/exp82_findings.md
  - output/exp82_calendar_calendar.json

Self-contained: only yfinance + numpy + pandas + scipy.stats.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

START = "2006-01-01"
END = "2026-05-20"
TRADING_DAYS_YR = 252

# 11 GICS sector SPDRs (XLRE inception 2015-10, XLC 2018-06 — return shorter series).
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]

# Watchlist subset (from universe.yaml; healthcare, staples, industrials, energy, utilities).
WATCHLIST = [
    "ABT", "MDT", "BMY", "LLY", "MRK", "GILD", "HUM", "CI", "SYK", "ZTS", "BSX", "ISRG",
    "PG", "CL", "GIS", "CPB", "SJM", "MKC", "CAG", "HRL", "KHC", "STZ", "TAP",
    "GE", "HON", "MMM", "CAT", "DE", "EMR", "ROK", "SWK", "CMI", "TT", "XYL",
    "EOG", "SLB", "HAL", "MPC", "PSX", "VLO", "DVN", "FANG", "APA", "BKR", "NOV",
    "NEE", "DUK", "SO", "AEP", "XEL", "ES", "EXC", "ED", "FE",
]

# FOMC meeting dates 2006-2026 (8 per year). Source: federalreserve.gov.
FOMC_DATES = [
    # 2006
    "2006-01-31", "2006-03-28", "2006-05-10", "2006-06-29", "2006-08-08", "2006-09-20", "2006-10-25", "2006-12-12",
    # 2007
    "2007-01-31", "2007-03-21", "2007-05-09", "2007-06-28", "2007-08-07", "2007-09-18", "2007-10-31", "2007-12-11",
    # 2008
    "2008-01-30", "2008-03-18", "2008-04-30", "2008-06-25", "2008-08-05", "2008-09-16", "2008-10-29", "2008-12-16",
    # 2009
    "2009-01-28", "2009-03-18", "2009-04-29", "2009-06-24", "2009-08-12", "2009-09-23", "2009-11-04", "2009-12-16",
    # 2010
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23", "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    # 2011
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22", "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    # 2012
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20", "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    # 2013
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19", "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    # 2014
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18", "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    # 2015
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026 (scheduled)
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-11-04", "2026-12-16",
]
FOMC = pd.to_datetime(FOMC_DATES).normalize()

# Major US market holidays for "pre-holiday drift" — we'll programmatically derive
# the trading day immediately before each closure by inspecting calendar gaps.

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str], start: str = START, end: str = END) -> pd.DataFrame:
    """Download adjusted close prices for many tickers. Returns wide DataFrame."""
    print(f"[exp82] fetching {len(tickers)} tickers {start} to {end}", flush=True)
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if isinstance(df.columns, pd.MultiIndex):
        px = df["Close"].copy()
    else:
        # single ticker
        px = df[["Close"]].copy()
        px.columns = tickers
    px = px.dropna(how="all")
    return px


def daily_returns(px: pd.DataFrame) -> pd.DataFrame:
    return px.pct_change().dropna(how="all")


# ─────────────────────────────────────────────────────────────────────────────
# Calendar masks
# ─────────────────────────────────────────────────────────────────────────────

def mask_sell_in_may(idx: pd.DatetimeIndex) -> pd.Series:
    """True for May 1 – Oct 31 (the 'sell' window — historically weaker)."""
    m = idx.month
    return pd.Series((m >= 5) & (m <= 10), index=idx)


def mask_january(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.month == 1, index=idx)


def mask_turn_of_month(idx: pd.DatetimeIndex, last_n: int = 3, first_n: int = 3) -> pd.Series:
    """Last `last_n` trading days of month + first `first_n` trading days of next."""
    s = pd.Series(False, index=idx)
    # group by year-month, mark last_n of each
    s_idx = pd.Series(range(len(idx)), index=idx)
    grouped = s_idx.groupby([idx.year, idx.month])
    for _, grp in grouped:
        positions = grp.values
        if len(positions) >= last_n:
            s.iloc[positions[-last_n:]] = True
        if len(positions) >= first_n:
            s.iloc[positions[:first_n]] = True
    return s


def mask_monday(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.weekday == 0, index=idx)


def mask_friday(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.weekday == 4, index=idx)


def mask_fomc_pre(idx: pd.DatetimeIndex, days: int = 3) -> pd.Series:
    """True for trading days in [-days, -1] before each FOMC meeting (using trading-day calendar)."""
    s = pd.Series(False, index=idx)
    idx_arr = idx.values.astype("datetime64[D]")
    for fd in FOMC:
        fd_d = np.datetime64(fd, "D")
        # Find idx position closest to but <= FOMC date
        pos = np.searchsorted(idx_arr, fd_d, side="left")
        # Mark trading days [pos-days, pos-1]
        lo = max(0, pos - days)
        hi = min(len(idx), pos)
        if lo < hi:
            s.iloc[lo:hi] = True
    return s


def mask_fomc_post(idx: pd.DatetimeIndex, days: int = 3) -> pd.Series:
    s = pd.Series(False, index=idx)
    idx_arr = idx.values.astype("datetime64[D]")
    for fd in FOMC:
        fd_d = np.datetime64(fd, "D")
        pos = np.searchsorted(idx_arr, fd_d, side="right")
        lo = pos
        hi = min(len(idx), pos + days)
        if lo < hi:
            s.iloc[lo:hi] = True
    return s


def mask_opex_week(idx: pd.DatetimeIndex) -> pd.Series:
    """Third Friday of month (OPEX) only. Could be expanded to OPEX week."""
    s = pd.Series(False, index=idx)
    for (y, m), grp in pd.Series(idx, index=idx).groupby([idx.year, idx.month]):
        fridays = [d for d in grp.index if d.weekday() == 4]
        if len(fridays) >= 3:
            s.loc[fridays[2]] = True  # 3rd Friday
    return s


def mask_quarter_end(idx: pd.DatetimeIndex, n: int = 5) -> pd.Series:
    """Last `n` trading days of Mar/Jun/Sep/Dec."""
    s = pd.Series(False, index=idx)
    s_idx = pd.Series(range(len(idx)), index=idx)
    for _, grp in s_idx.groupby([idx.year, idx.quarter]):
        positions = grp.values
        if len(positions) >= n:
            s.iloc[positions[-n:]] = True
    return s


def mask_quarter_start(idx: pd.DatetimeIndex, n: int = 5) -> pd.Series:
    """First `n` trading days of Q1/Q2/Q3/Q4."""
    s = pd.Series(False, index=idx)
    s_idx = pd.Series(range(len(idx)), index=idx)
    for _, grp in s_idx.groupby([idx.year, idx.quarter]):
        positions = grp.values
        if len(positions) >= n:
            s.iloc[positions[:n]] = True
    return s


def mask_pre_holiday(idx: pd.DatetimeIndex) -> pd.Series:
    """Trading days immediately before a calendar gap > 1 day (closed for holiday)."""
    s = pd.Series(False, index=idx)
    arr = idx.to_list()
    for i in range(len(arr) - 1):
        gap = (arr[i + 1] - arr[i]).days
        # weekend = 3-day gap on Friday→Monday; holiday gap is 4+ on a weekday or 2 on Mon/Fri
        if arr[i].weekday() < 4 and gap >= 2:
            s.iloc[i] = True
        elif arr[i].weekday() == 4 and gap >= 4:
            s.iloc[i] = True
    return s


def mask_friday_13(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series((idx.weekday == 4) & (idx.day == 13), index=idx)


# ─────────────────────────────────────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EffectResult:
    name: str
    universe: str
    n_in: int
    n_out: int
    mean_in_bps: float
    mean_out_bps: float
    diff_bps: float
    t_stat: float
    p_value: float
    sharpe_in: float
    sharpe_out: float
    sharpe_timing: float  # in-window long-only annualized
    sharpe_diff: float    # sharpe_timing - sharpe_buy_and_hold
    sharpe_decade1: float
    sharpe_decade2: float
    stability_ok: bool
    verdict: str  # SHIP / MARGINAL / NOISE


def annualized_sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 30 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS_YR))


def measure_effect(name: str, returns: pd.Series, mask: pd.Series, universe: str) -> EffectResult:
    """Compare in-window vs out-of-window returns. Sharpe of in-window long-only timing."""
    common = returns.index.intersection(mask.index)
    r = returns.loc[common]
    m = mask.loc[common].astype(bool)

    r_in = r[m]
    r_out = r[~m]

    n_in, n_out = len(r_in), len(r_out)
    if n_in < 30 or n_out < 30:
        return EffectResult(
            name=name, universe=universe, n_in=n_in, n_out=n_out,
            mean_in_bps=0, mean_out_bps=0, diff_bps=0, t_stat=0, p_value=1,
            sharpe_in=0, sharpe_out=0, sharpe_timing=0, sharpe_diff=0,
            sharpe_decade1=0, sharpe_decade2=0, stability_ok=False, verdict="INSUFFICIENT_DATA",
        )

    t_stat, p_val = stats.ttest_ind(r_in, r_out, equal_var=False)

    # Timing strategy: long when mask=True, flat when mask=False.
    timing = r.where(m, 0.0)
    sharpe_timing = annualized_sharpe(timing)
    sharpe_bh = annualized_sharpe(r)

    # Stability: split common index in half
    split = common[len(common) // 2]
    r1 = r.loc[:split]
    r2 = r.loc[split:]
    m1 = m.loc[:split]
    m2 = m.loc[split:]
    sharpe_d1 = annualized_sharpe(r1.where(m1, 0.0))
    sharpe_d2 = annualized_sharpe(r2.where(m2, 0.0))
    stability_ok = (sharpe_d1 > 0) and (sharpe_d2 > 0) and (abs(sharpe_d1 - sharpe_d2) < max(sharpe_d1, sharpe_d2))

    sharpe_diff = sharpe_timing - sharpe_bh
    # Verdict
    if abs(t_stat) > 2.0 and sharpe_diff > 0.1 and stability_ok:
        verdict = "SHIP"
    elif abs(t_stat) >= 1.5 or sharpe_diff > 0.05:
        verdict = "MARGINAL"
    else:
        verdict = "NOISE"

    return EffectResult(
        name=name, universe=universe,
        n_in=n_in, n_out=n_out,
        mean_in_bps=float(r_in.mean() * 1e4),
        mean_out_bps=float(r_out.mean() * 1e4),
        diff_bps=float((r_in.mean() - r_out.mean()) * 1e4),
        t_stat=float(t_stat),
        p_value=float(p_val),
        sharpe_in=annualized_sharpe(r_in),
        sharpe_out=annualized_sharpe(r_out),
        sharpe_timing=float(sharpe_timing),
        sharpe_diff=float(sharpe_diff),
        sharpe_decade1=float(sharpe_d1),
        sharpe_decade2=float(sharpe_d2),
        stability_ok=bool(stability_ok),
        verdict=verdict,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Effects registry
# ─────────────────────────────────────────────────────────────────────────────

EFFECTS = {
    "sell_in_may": lambda idx: mask_sell_in_may(idx),               # May–Oct (expect NEGATIVE diff_bps)
    "january": lambda idx: mask_january(idx),
    "turn_of_month": lambda idx: mask_turn_of_month(idx, 3, 3),
    "monday": lambda idx: mask_monday(idx),
    "friday": lambda idx: mask_friday(idx),
    "fomc_pre_3d": lambda idx: mask_fomc_pre(idx, 3),
    "fomc_post_3d": lambda idx: mask_fomc_post(idx, 3),
    "opex_friday": lambda idx: mask_opex_week(idx),
    "quarter_end_5d": lambda idx: mask_quarter_end(idx, 5),
    "quarter_start_5d": lambda idx: mask_quarter_start(idx, 5),
    "pre_holiday": lambda idx: mask_pre_holiday(idx),
    "friday_the_13th": lambda idx: mask_friday_13(idx),
}

# ─────────────────────────────────────────────────────────────────────────────
# Timing overlay backtest
# ─────────────────────────────────────────────────────────────────────────────

def overlay_backtest(spy_ret: pd.Series, favorable: pd.Series, unfavorable: pd.Series) -> dict:
    """Multiply position size by 1.2× during favorable, 0.8× during unfavorable, else 1.0×.

    Baseline = buy-and-hold SPY (proxy for production gate since this script is
    self-contained; production overlay would multiply against signal-gated
    positions instead).
    """
    common = spy_ret.index
    pos = pd.Series(1.0, index=common)
    pos = pos.where(~favorable.reindex(common, fill_value=False), 1.2)
    pos = pos.where(~unfavorable.reindex(common, fill_value=False), 0.8)
    overlay_ret = spy_ret * pos.shift(1).fillna(1.0)  # lag mask 1d to avoid lookahead

    def stats_(r):
        return {
            "cagr_pct": float((1 + r).prod() ** (TRADING_DAYS_YR / len(r)) - 1) * 100,
            "sharpe": annualized_sharpe(r),
            "vol_pct": float(r.std() * np.sqrt(TRADING_DAYS_YR)) * 100,
            "max_dd_pct": float((((1 + r).cumprod() / (1 + r).cumprod().cummax()) - 1).min()) * 100,
        }

    return {
        "baseline": stats_(spy_ret),
        "overlay": stats_(overlay_ret),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    tickers_to_fetch = ["SPY"] + SECTOR_ETFS + WATCHLIST
    px = fetch_prices(tickers_to_fetch)
    rets = daily_returns(px)
    print(f"[exp82] loaded {rets.shape[0]} trading days × {rets.shape[1]} tickers", flush=True)

    idx = rets.index
    masks = {name: fn(idx) for name, fn in EFFECTS.items()}

    results: list[EffectResult] = []

    # 1. SPY-level effects (clearest signal)
    spy_ret = rets["SPY"].dropna()
    for name, mask in masks.items():
        res = measure_effect(name, spy_ret, mask, universe="SPY")
        results.append(res)

    # 2. Sector ETFs — keep top-line effect per sector
    for sector in SECTOR_ETFS:
        if sector not in rets.columns:
            continue
        sr = rets[sector].dropna()
        if len(sr) < 252 * 3:
            continue
        for name in ("sell_in_may", "january", "turn_of_month", "fomc_pre_3d", "opex_friday", "quarter_end_5d"):
            res = measure_effect(name, sr, masks[name], universe=sector)
            results.append(res)

    # 3. Watchlist average (equal-weight basket)
    wl_cols = [c for c in WATCHLIST if c in rets.columns]
    if wl_cols:
        wl_ret = rets[wl_cols].mean(axis=1, skipna=True).dropna()
        for name in ("sell_in_may", "january", "turn_of_month", "fomc_pre_3d", "opex_friday", "quarter_end_5d", "pre_holiday"):
            res = measure_effect(name, wl_ret, masks[name], universe="WATCHLIST_EW")
            results.append(res)

    # ── Tax-loss bounce (uses watchlist) ────────────────────────────────────
    # Q4 losers (bottom-quartile by trailing 12m return at end-Nov) → Jan return.
    tlh = _measure_tax_loss_bounce(rets, WATCHLIST)
    if tlh is not None:
        results.append(tlh)

    # ── Timing overlay backtest on SPY ──────────────────────────────────────
    # Combine: favorable = turn_of_month OR fomc_pre OR pre_holiday OR january
    # Unfavorable = sell_in_may window (Sept-Oct only, the worst part)
    sep_oct_mask = pd.Series((idx.month == 9) | (idx.month == 10), index=idx)
    favorable = (masks["turn_of_month"] | masks["fomc_pre_3d"] | masks["pre_holiday"] | masks["january"])
    unfavorable = sep_oct_mask
    overlay_summary = overlay_backtest(spy_ret, favorable, unfavorable)

    # ── Write outputs ───────────────────────────────────────────────────────
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window": {"start": START, "end": END},
        "effects": [asdict(r) for r in results],
        "overlay_summary": overlay_summary,
        "notes": (
            "Timing overlay uses SPY buy-and-hold as baseline (self-contained script). "
            "Production deployment would multiply position sizes inside the inst_score gate. "
            "favorable=turn_of_month|fomc_pre_3d|pre_holiday|january; unfavorable=Sep-Oct."
        ),
    }

    (OUT / "exp82_calendar_calendar.json").write_text(json.dumps(payload, indent=2))

    # Markdown findings
    md = _format_markdown(results, overlay_summary)
    (OUT / "exp82_findings.md").write_text(md, encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None
    try:
        print(md)
    except UnicodeEncodeError:
        print("[exp82] markdown written to output/exp82_findings.md (console cannot render unicode)")


def _measure_tax_loss_bounce(rets: pd.DataFrame, watchlist: list[str]) -> EffectResult | None:
    """For each year, find Q4 losers (bottom quartile trailing 12m return at Nov-30).
    Compare their January returns to non-losers' January returns.
    """
    cols = [c for c in watchlist if c in rets.columns]
    if len(cols) < 10:
        return None
    px = (1 + rets[cols]).cumprod()
    # Trailing-12m return at end of November each year
    jan_in, jan_out = [], []
    years = sorted({d.year for d in rets.index})
    for y in years:
        try:
            nov_end_idx = rets.loc[f"{y}-11-25":f"{y}-12-15"].index
            jan_idx = rets.loc[f"{y + 1}-01-01":f"{y + 1}-01-31"].index
        except Exception:
            continue
        if len(nov_end_idx) == 0 or len(jan_idx) == 0:
            continue
        ref = nov_end_idx[0]
        # 12m return ending at ref
        start_idx_pos = rets.index.get_indexer([ref])[0] - 252
        if start_idx_pos < 0:
            continue
        start_dt = rets.index[start_idx_pos]
        t12m = px.loc[ref] / px.loc[start_dt] - 1
        if t12m.isna().all():
            continue
        q1 = t12m.quantile(0.25)
        losers = t12m[t12m <= q1].index.tolist()
        winners = t12m[t12m > q1].index.tolist()
        # Cumulative Jan return per ticker
        jan_ret = (1 + rets.loc[jan_idx, cols]).prod() - 1
        for t in losers:
            if t in jan_ret.index and not np.isnan(jan_ret[t]):
                jan_in.append(jan_ret[t])
        for t in winners:
            if t in jan_ret.index and not np.isnan(jan_ret[t]):
                jan_out.append(jan_ret[t])
    if len(jan_in) < 30 or len(jan_out) < 30:
        return None
    t, p = stats.ttest_ind(jan_in, jan_out, equal_var=False)
    diff_bps = (np.mean(jan_in) - np.mean(jan_out)) * 1e4
    return EffectResult(
        name="tax_loss_jan_bounce",
        universe="WATCHLIST_LOSERS",
        n_in=len(jan_in), n_out=len(jan_out),
        mean_in_bps=float(np.mean(jan_in) * 1e4),
        mean_out_bps=float(np.mean(jan_out) * 1e4),
        diff_bps=float(diff_bps),
        t_stat=float(t), p_value=float(p),
        sharpe_in=0.0, sharpe_out=0.0,
        sharpe_timing=0.0, sharpe_diff=0.0,
        sharpe_decade1=0.0, sharpe_decade2=0.0,
        stability_ok=False,
        verdict=("SHIP" if abs(t) > 2.0 and diff_bps > 0 else ("MARGINAL" if abs(t) > 1.5 else "NOISE")),
    )


def _format_markdown(results: list[EffectResult], overlay: dict) -> str:
    lines = [
        "# exp82 — Calendar / Seasonality Effects",
        "",
        f"Window: {START} → {END}",
        "",
        "## SPY results",
        "",
        "| effect | n_in | n_out | mean_in (bps) | mean_out (bps) | diff (bps) | t | p | Sharpe_timing | Δ Sharpe | dec1 | dec2 | verdict |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|",
    ]
    for r in [x for x in results if x.universe == "SPY"]:
        lines.append(
            f"| {r.name} | {r.n_in} | {r.n_out} | {r.mean_in_bps:.2f} | {r.mean_out_bps:.2f} | "
            f"{r.diff_bps:.2f} | {r.t_stat:.2f} | {r.p_value:.4f} | {r.sharpe_timing:.2f} | "
            f"{r.sharpe_diff:+.2f} | {r.sharpe_decade1:.2f} | {r.sharpe_decade2:.2f} | **{r.verdict}** |"
        )

    lines += ["", "## Sector ETFs (sell_in_may, january, turn_of_month, fomc_pre_3d, opex_friday, quarter_end_5d)", ""]
    lines.append("| sector | effect | t | p | diff (bps) | Sharpe_timing | verdict |")
    lines.append("|---|---|--:|--:|--:|--:|---|")
    for r in [x for x in results if x.universe in SECTOR_ETFS]:
        lines.append(
            f"| {r.universe} | {r.name} | {r.t_stat:.2f} | {r.p_value:.4f} | {r.diff_bps:.2f} | "
            f"{r.sharpe_timing:.2f} | {r.verdict} |"
        )

    lines += ["", "## Watchlist equal-weight basket", ""]
    lines.append("| effect | t | p | diff (bps) | Sharpe_timing | verdict |")
    lines.append("|---|--:|--:|--:|--:|---|")
    for r in [x for x in results if x.universe == "WATCHLIST_EW"]:
        lines.append(
            f"| {r.name} | {r.t_stat:.2f} | {r.p_value:.4f} | {r.diff_bps:.2f} | "
            f"{r.sharpe_timing:.2f} | {r.verdict} |"
        )

    tlh = [x for x in results if x.universe == "WATCHLIST_LOSERS"]
    if tlh:
        r = tlh[0]
        lines += [
            "",
            "## Tax-loss bounce (Q4 losers → Jan return)",
            "",
            f"- Losers' Jan return: **{r.mean_in_bps:.2f} bps** (n={r.n_in})",
            f"- Non-losers' Jan return: **{r.mean_out_bps:.2f} bps** (n={r.n_out})",
            f"- t={r.t_stat:.2f}, p={r.p_value:.4f} → **{r.verdict}**",
        ]

    lines += [
        "",
        "## Timing overlay backtest (SPY, lagged 1d)",
        "",
        f"- Baseline buy-and-hold:  CAGR {overlay['baseline']['cagr_pct']:.2f}%, Sharpe {overlay['baseline']['sharpe']:.2f}, vol {overlay['baseline']['vol_pct']:.2f}%, max DD {overlay['baseline']['max_dd_pct']:.2f}%",
        f"- Calendar overlay (1.2× favorable / 0.8× Sep-Oct): CAGR {overlay['overlay']['cagr_pct']:.2f}%, Sharpe {overlay['overlay']['sharpe']:.2f}, vol {overlay['overlay']['vol_pct']:.2f}%, max DD {overlay['overlay']['max_dd_pct']:.2f}%",
        f"- ΔSharpe vs baseline: **{overlay['overlay']['sharpe'] - overlay['baseline']['sharpe']:+.3f}**",
        "",
        "## Verdicts",
        "",
        "- **SHIP** = |t|>2 AND ΔSharpe>0.1 AND stable across decades — recommend overlay multiplier.",
        "- **MARGINAL** = |t|∈[1.5,2.0] or modest Sharpe gain — flag for follow-up data.",
        "- **NOISE** = no detectable effect.",
        "",
        "_Honest interpretation: many calendar anomalies that were strong pre-2010 have decayed post-2010. "
        "Per-decade Sharpes (dec1 vs dec2) reveal which effects survived._",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
