#!/usr/bin/env python3
"""
Experiment 7: Cross-sectional decile-spread backtest.

Tests whether composite_score (multi_factor.py) ranks winners vs losers.
Hypothesis: if decile-1 (highest score) outperforms decile-10 (lowest) on
forward returns, the composite_score has ranking edge — validating STRATEGY_V2
Step 1's proposal to replace ML-gate with ranking.

Key limitation: quality/value/earnings/smart_money use current yfinance snapshot
(not point-in-time historical). Only momentum (20% weight) varies by week via
price history. Results have upward bias; real edge would be lower.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import time
import warnings
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Universe: all individual stocks from universe.yaml ─────────────────────────
# ETFs excluded: QQQ, VGT, SCHG, VOO, VTI, SCHD, BND, EEM, PRVMF, ARKK, EDV
# CVRs excluded: 000CVR000, 111CVR111
UNIVERSE = sorted({
    "AMZN", "AMD", "BABA", "BAC", "BA", "BAYRY", "CVS", "DG", "DIS",
    "EDIT", "GOOGL", "ILMN", "INO", "INTC", "INTL", "JD", "JNJ",
    "META", "MMM", "MSFT", "NIO", "NVDA", "PATH", "PINS", "PLTR",
    "POET", "PTON", "PYPL", "SHOP", "SMTC", "SYRE", "T", "TDOC",
    "TSLA", "TSN", "USB", "WBD", "XYZ", "ZM",
})

PRICE_START = "2022-01-01"     # warm-up for 200MA + price history
PRICE_END   = "2025-05-01"
BT_START    = "2023-04-07"     # first Friday on/after 2023-04-01
BT_END      = "2025-04-04"     # last Friday before 2025-04-05
TC_BPS      = 5                # round-trip transaction cost per rebalance (bps)
MIN_HISTORY_DAYS = 756         # ~3 years of trading days

PRICE_CACHE = OUTPUT / "exp7_price_cache.parquet"
FUND_CACHE  = OUTPUT / "exp7_fundamentals.json"


# ── Helpers ────────────────────────────────────────────────────────────────────

def normalize(val, low, high, invert=False):
    if val is None:
        return 50.0
    try:
        val = float(val)
    except (TypeError, ValueError):
        return 50.0
    if np.isnan(val) or np.isinf(val):
        return 50.0
    if high == low:
        return 50.0
    pct = (val - low) / (high - low) * 100.0
    pct = max(0.0, min(100.0, pct))
    return 100.0 - pct if invert else pct


# ── Factor scoring (fixed snapshot, not backdated) ─────────────────────────────

def _f(v):
    """Safely convert to float, return None on failure."""
    if v is None:
        return None
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def score_quality(info: dict) -> float:
    roe    = _f(info.get("returnOnEquity"))
    de     = _f(info.get("debtToEquity"))
    margin = _f(info.get("profitMargins"))
    cr     = _f(info.get("currentRatio"))
    roe_s  = normalize(roe * 100 if roe is not None else None, 0, 30)
    de_s   = normalize(de, 0, 200, invert=True)
    mar_s  = normalize(margin * 100 if margin is not None else None, 0, 25)
    cr_s   = normalize(cr, 0.5, 3)
    return roe_s * 0.40 + de_s * 0.25 + mar_s * 0.25 + cr_s * 0.10


def score_value(info: dict) -> float:
    fwd_pe    = _f(info.get("forwardPE"))
    peg       = _f(info.get("pegRatio")) or _f(info.get("trailingPegRatio"))
    ev_ebitda = _f(info.get("enterpriseToEbitda"))
    pb        = _f(info.get("priceToBook"))
    pe_s  = normalize(fwd_pe, 5, 60, invert=True)
    peg_s = normalize(peg, 0, 4, invert=True)
    ev_s  = normalize(ev_ebitda, 5, 40, invert=True)
    pb_s  = normalize(pb, 0.5, 15, invert=True)
    return pe_s * 0.35 + peg_s * 0.30 + ev_s * 0.20 + pb_s * 0.15


def score_earnings(info: dict) -> float:
    rg = _f(info.get("revenueGrowth"))
    eg = _f(info.get("earningsGrowth"))
    rg_s = normalize(rg * 100 if rg is not None else None, -5, 25)
    eg_s = normalize(eg * 100 if eg is not None else None, -10, 40)
    return rg_s * 0.50 + eg_s * 0.50


def score_smart_money(ticker: str, info: dict, inst_dict: dict) -> float:
    inst_data  = inst_dict.get(ticker, {})
    inst_val   = _f(inst_data.get("score", 0.0)) or 0.0
    inst_norm  = normalize(inst_val, -0.3, 0.3)
    pol_norm   = 50.0   # congressional not backdated → neutral
    rec        = _f(info.get("recommendationMean"))
    n_analysts = info.get("numberOfAnalystOpinions", 0) or 0
    analyst_n  = normalize(rec, 1, 5, invert=True) if (rec is not None and n_analysts >= 3) else 50.0
    return inst_norm * 0.60 + pol_norm * 0.25 + analyst_n * 0.15


# ── Momentum (price-derived, varies by week) ───────────────────────────────────

def precompute_momentum_ts(prices_dict: dict) -> dict:
    """Pre-compute rolling momentum features for all tickers once."""
    ts = {}
    for ticker, df in prices_dict.items():
        close = df["Close"].astype(float)
        ma200 = close.rolling(200, min_periods=50).mean()
        pct_above = (close - ma200) / ma200 * 100.0

        ret21 = close.pct_change(21) * 100.0
        ret63 = close.pct_change(63) * 100.0

        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-10)
        rsi   = 100.0 - 100.0 / (1.0 + rs)

        ts[ticker] = pd.DataFrame({
            "pct_above": pct_above,
            "ret21":     ret21,
            "ret63":     ret63,
            "rsi":       rsi,
        })
    return ts


def get_momentum_score(ts_df: pd.DataFrame, as_of: pd.Timestamp) -> float:
    subset = ts_df.loc[:as_of]
    if subset.empty:
        return 50.0
    row = subset.iloc[-1]
    pct = float(row["pct_above"]) if not np.isnan(row["pct_above"]) else 0.0
    r21 = float(row["ret21"])     if not np.isnan(row["ret21"])     else 0.0
    r63 = float(row["ret63"])     if not np.isnan(row["ret63"])     else 0.0
    rsi = float(row["rsi"])       if not np.isnan(row["rsi"])       else 50.0

    ma_s  = normalize(pct, -10, 30)
    r21_s = normalize(r21, -10, 15)
    r63_s = normalize(r63, -15, 30)
    rsi_s = max(0.0, min(100.0, 100.0 - abs(rsi - 50.0) * 1.5))
    sec_s = 50.0  # sector momentum not backdated

    return ma_s * 0.30 + r21_s * 0.20 + r63_s * 0.20 + rsi_s * 0.15 + sec_s * 0.15


def composite(q, v, m, sm, e):
    return sm * 0.30 + q * 0.20 + m * 0.20 + v * 0.15 + e * 0.15


# ── Data fetching ──────────────────────────────────────────────────────────────

def fetch_prices(tickers: list) -> dict:
    import yfinance as yf

    if PRICE_CACHE.exists():
        print("  Loading price cache...")
        cached = pd.read_parquet(PRICE_CACHE)
        prices = {}
        for t in tickers:
            if t in cached.columns:
                s = cached[t].dropna()
                if len(s) > 0:
                    prices[t] = pd.DataFrame({"Close": s})
        if len(prices) >= len(tickers) * 0.8:
            print(f"  Loaded {len(prices)} tickers from cache")
            return prices

    print("  Downloading prices via yfinance batch...")
    try:
        raw = yf.download(
            tickers, start=PRICE_START, end=PRICE_END,
            auto_adjust=True, progress=False, threads=True
        )
        # Handle MultiIndex: yfinance returns (Price, Ticker) or (Ticker, Price)
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = raw.columns.get_level_values(0).unique().tolist()
            if "Close" in lvl0:
                close_df = raw["Close"]
            elif "close" in lvl0:
                close_df = raw["close"]
            else:
                # Try level 1
                close_df = raw.xs("Close", axis=1, level=1, drop_level=True)
        else:
            close_df = raw

        close_df.to_parquet(PRICE_CACHE)

        prices = {}
        for t in tickers:
            if t in close_df.columns:
                s = close_df[t].dropna()
                if len(s) > 0:
                    prices[t] = pd.DataFrame({"Close": s})
        return prices

    except Exception as e:
        print(f"  Batch download failed ({e}), downloading individually...")
        prices = {}
        for t in tickers:
            try:
                df = yf.Ticker(t).history(start=PRICE_START, end=PRICE_END, auto_adjust=True)
                if not df.empty:
                    prices[t] = df[["Close"]]
                time.sleep(0.1)
            except Exception as e2:
                print(f"    {t}: {e2}")

        # Build cache from individual downloads
        all_close = pd.DataFrame({t: df["Close"] for t, df in prices.items()})
        all_close.to_parquet(PRICE_CACHE)
        return prices


def fetch_fundamentals(tickers: list) -> dict:
    import yfinance as yf

    if FUND_CACHE.exists():
        print("  Loading fundamentals cache...")
        with open(FUND_CACHE) as f:
            return json.load(f)

    print("  Fetching yfinance.info (current snapshot — lookahead acknowledged)...")
    infos = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            if info:
                # Keep only the fields we need to avoid huge JSON
                keep = [
                    "returnOnEquity", "debtToEquity", "profitMargins", "currentRatio",
                    "forwardPE", "pegRatio", "trailingPegRatio", "enterpriseToEbitda",
                    "priceToBook", "revenueGrowth", "earningsGrowth",
                    "recommendationMean", "numberOfAnalystOpinions", "quoteType",
                    "sector", "regularMarketPrice",
                ]
                infos[t] = {k: info.get(k) for k in keep}
            time.sleep(0.1)
        except Exception as e:
            print(f"    {t}: {e}")

    with open(FUND_CACHE, "w") as f:
        json.dump(infos, f, indent=2)
    return infos


# ── Feature matrix ─────────────────────────────────────────────────────────────

def build_feature_matrix(prices_dict, fundamentals, inst_dict, weeks):
    """Build (week, ticker) feature + forward return matrix."""
    mom_ts = precompute_momentum_ts(prices_dict)

    # Precompute fixed factors once
    fixed = {}
    for t in prices_dict:
        if t not in fundamentals:
            continue
        info = fundamentals[t]
        fixed[t] = {
            "quality":     score_quality(info),
            "value":       score_value(info),
            "earnings":    score_earnings(info),
            "smart_money": score_smart_money(t, info, inst_dict),
        }

    records = []
    n_weeks = len(weeks)
    for i, week_ts in enumerate(weeks):
        if i % 20 == 0:
            print(f"  Week {i+1}/{n_weeks}: {week_ts.date()}")
        week_str = week_ts.strftime("%Y-%m-%d")

        fwd_1w_ts  = week_ts + pd.Timedelta(weeks=1)
        fwd_4w_ts  = week_ts + pd.Timedelta(weeks=4)
        fwd_12w_ts = week_ts + pd.Timedelta(weeks=12)

        for ticker, df in prices_dict.items():
            if ticker not in fixed:
                continue

            close = df["Close"]

            # Current price (at week end)
            hist = close.loc[:week_str]
            if hist.empty or len(hist) < 50:
                continue
            price_now = float(hist.iloc[-1])

            # Forward returns
            def fwd_ret(fwd_ts):
                fwd_str = fwd_ts.strftime("%Y-%m-%d")
                window = close.loc[week_str:fwd_str]
                if len(window) < 2:
                    return np.nan
                return float(window.iloc[-1]) / price_now - 1.0

            r1w  = fwd_ret(fwd_1w_ts)
            r4w  = fwd_ret(fwd_4w_ts)
            r12w = fwd_ret(fwd_12w_ts)

            if np.isnan(r1w):
                continue

            mom = get_momentum_score(mom_ts[ticker], week_ts)
            f   = fixed[ticker]
            comp = composite(f["quality"], f["value"], mom, f["smart_money"], f["earnings"])

            records.append({
                "week":        week_str,
                "ticker":      ticker,
                "composite":   comp,
                "momentum":    mom,
                "quality":     f["quality"],
                "value":       f["value"],
                "smart_money": f["smart_money"],
                "earnings":    f["earnings"],
                "fwd_1w":      r1w,
                "fwd_4w":      r4w,
                "fwd_12w":     r12w,
            })

    return pd.DataFrame(records)


def assign_deciles(df: pd.DataFrame) -> pd.DataFrame:
    """Assign decile rank (1=top score, 10=bottom score) within each week."""
    df = df.copy()
    df["decile"] = 5  # default

    for week, idx in df.groupby("week").groups.items():
        g = df.loc[idx]
        n = len(g)
        if n < 3:
            continue
        bins = min(n, 10)
        # Rank ascending: higher score → higher rank number
        ranks = g["composite"].rank(ascending=True, method="first")
        # Cut into bins (0-indexed label)
        raw_decile = pd.cut(ranks, bins=bins, labels=False) + 1
        # Flip so decile 1 = highest score
        flipped = (bins + 1 - raw_decile).clip(1, 10).astype(int)
        df.loc[idx, "decile"] = flipped.values

    return df


# ── Portfolio simulation ───────────────────────────────────────────────────────

def sim_portfolio(df: pd.DataFrame, decile_mask_fn, tc_bps=TC_BPS) -> pd.Series:
    tc = tc_bps / 10_000.0
    weeks = sorted(df["week"].unique())
    rets = {}
    for w in weeks:
        g = df[df["week"] == w]
        sel = g[g["decile"].apply(decile_mask_fn)]
        if sel.empty:
            rets[w] = 0.0
        else:
            rets[w] = float(sel["fwd_1w"].mean()) - tc
    return pd.Series(rets)


def sim_long_short(df: pd.DataFrame, tc_bps=TC_BPS) -> pd.Series:
    tc = tc_bps / 10_000.0
    weeks = sorted(df["week"].unique())
    rets = {}
    for w in weeks:
        g = df[df["week"] == w]
        long_  = g[g["decile"] == 1]
        short_ = g[g["decile"] == 10]
        if long_.empty or short_.empty:
            rets[w] = 0.0
        else:
            long_ret  = float(long_["fwd_1w"].mean())  - tc
            short_ret = float(short_["fwd_1w"].mean()) - tc
            rets[w] = long_ret - short_ret  # long-short spread
    return pd.Series(rets)


def sim_spy(spy_close: pd.Series, weeks: list) -> pd.Series:
    rets = {}
    for w in weeks:
        w_ts  = pd.Timestamp(w)
        f_ts  = w_ts + pd.Timedelta(weeks=1)
        hist  = spy_close.loc[:w]
        if hist.empty:
            continue
        fwd   = spy_close.loc[w:f_ts.strftime("%Y-%m-%d")]
        if len(fwd) < 2:
            continue
        rets[w] = float(fwd.iloc[-1]) / float(hist.iloc[-1]) - 1.0
    return pd.Series(rets)


def portfolio_metrics(rets: pd.Series, freq: int = 52) -> dict:
    r = rets.dropna()
    if len(r) == 0:
        return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0, "total_return": 0.0}
    cum = (1.0 + r).cumprod()
    total = float(cum.iloc[-1]) - 1.0
    n_years = len(r) / freq
    cagr    = (1.0 + total) ** (1.0 / max(n_years, 0.01)) - 1.0
    sharpe  = float(r.mean()) / (float(r.std()) + 1e-10) * (freq ** 0.5)
    roll_max = cum.cummax()
    mdd = float(((cum - roll_max) / roll_max).min())
    return {
        "sharpe":       round(sharpe, 3),
        "cagr":         round(cagr, 4),
        "mdd":          round(mdd, 4),
        "total_return": round(total, 4),
    }


# ── IC calculation ─────────────────────────────────────────────────────────────

def compute_ic(df: pd.DataFrame, col: str = "fwd_1w") -> tuple:
    ics = []
    for w, g in df.groupby("week"):
        if len(g) < 5:
            continue
        corr = g["composite"].rank().corr(g[col].rank(), method="spearman")
        if not np.isnan(corr):
            ics.append(corr)
    ics_arr = np.array(ics)
    n       = len(ics_arr)
    mean_ic = float(np.nanmean(ics_arr))
    std_ic  = float(np.nanstd(ics_arr))
    t_stat  = mean_ic / (std_ic / np.sqrt(n) + 1e-10)
    return ics_arr, mean_ic, std_ic, t_stat, n


def bootstrap_ci(ics: np.ndarray, n_boot: int = 1000, ci: float = 0.95) -> tuple:
    np.random.seed(42)
    means = [np.mean(np.random.choice(ics, len(ics), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def decile_summary(df: pd.DataFrame, col: str = "fwd_1w") -> list:
    rows = []
    for d in range(1, 11):
        data = df[df["decile"] == d][col].dropna()
        rows.append({
            "decile": d,
            "mean_return": round(float(data.mean()) if len(data) else 0.0, 6),
            "std_return":  round(float(data.std())  if len(data) else 0.0, 6),
            "n_obs":       int(len(data)),
        })
    return rows


# ── Findings report ────────────────────────────────────────────────────────────

def write_findings(results: dict):
    m    = results["portfolio_metrics"]
    ic1  = results["ic"]["1w"]
    ic4  = results["ic"]["4w"]
    ic12 = results["ic"]["12w"]
    d_rows = results["decile_1w"]
    n_tickers = results["n_tickers"]
    n_weeks   = results["n_weeks"]
    period    = results["backtest_period"]

    d1_ret  = d_rows[0]["mean_return"] if d_rows else 0.0
    d10_ret = d_rows[-1]["mean_return"] if len(d_rows) >= 10 else 0.0
    spread  = d1_ret - d10_ret

    ic_mean  = ic1["ic_mean"]
    t_stat   = ic1["t_stat"]
    ci_lo    = ic1["ci_95_lo"]
    ci_hi    = ic1["ci_95_hi"]

    if ic_mean > 0.05 and t_stat > 2.0:
        verdict = "VALIDATED — IC > 0.05 with t > 2. Composite_score has detectable ranking edge."
        strat_v2 = "YES — empirically supported (with caveats)."
    elif ic_mean > 0.02 and ci_lo > 0:
        verdict = "WEAK — 0.02 < IC < 0.05, CI > 0. Detectable but sub-publishable edge."
        strat_v2 = "CONDITIONAL — weak support. Layer ranking on top of ML gate; don't replace it yet."
    elif ci_lo <= 0:
        verdict = "NO EDGE — 95% CI includes zero. Cannot reject null of no ranking signal."
        strat_v2 = "NOT VALIDATED — composite_score lacks proven ranking edge. Point-in-time data needed first."
    else:
        verdict = "MARGINAL — IC barely positive, CI just above zero."
        strat_v2 = "CONDITIONAL — proceed cautiously with point-in-time data validation."

    md = f"""# Experiment 7: Cross-sectional Decile Spread Backtest

**Date:** {datetime.now().strftime('%Y-%m-%d')}
**Period:** {period} ({n_weeks} weeks)
**Universe:** {n_tickers} individual stocks (universe.yaml holdings + watchlist, ETFs excluded)

---

## Portfolio Performance Summary

| Portfolio | Total Return | CAGR | Sharpe | MDD |
|-----------|-------------|------|--------|-----|
| P1 (top decile, long-only) | {m['P1']['total_return']*100:.1f}% | {m['P1']['cagr']*100:.1f}% | {m['P1']['sharpe']:.3f} | {m['P1']['mdd']*100:.1f}% |
| P5 (top quintile, long-only) | {m['P5']['total_return']*100:.1f}% | {m['P5']['cagr']*100:.1f}% | {m['P5']['sharpe']:.3f} | {m['P5']['mdd']*100:.1f}% |
| P_LS (long-short spread) | {m['P_LS']['total_return']*100:.1f}% | {m['P_LS']['cagr']*100:.1f}% | {m['P_LS']['sharpe']:.3f} | {m['P_LS']['mdd']*100:.1f}% |
| BMK (equal-weight all) | {m['BMK']['total_return']*100:.1f}% | {m['BMK']['cagr']*100:.1f}% | {m['BMK']['sharpe']:.3f} | {m['BMK']['mdd']*100:.1f}% |
| SPY (buy-and-hold) | {m['SPY']['total_return']*100:.1f}% | {m['SPY']['cagr']*100:.1f}% | {m['SPY']['sharpe']:.3f} | {m['SPY']['mdd']*100:.1f}% |

P1 hit rate vs BMK: {results['p1_hit_rate_vs_bmk']*100:.1f}% of weeks beat equal-weight benchmark

---

## Information Coefficient (IC)

Spearman correlation between composite_score rank and forward return, averaged across {n_weeks} weeks.

| Horizon | IC Mean | IC Std | t-statistic | 95% CI |
|---------|---------|--------|-------------|--------|
| 1-week | {ic1['ic_mean']:.4f} | {ic1['ic_std']:.4f} | {ic1['t_stat']:.3f} | [{ic1['ci_95_lo']:.4f}, {ic1['ci_95_hi']:.4f}] |
| 4-week | {ic4['ic_mean']:.4f} | {ic4['ic_std']:.4f} | {ic4['t_stat']:.3f} | [{ic4['ci_95_lo']:.4f}, {ic4['ci_95_hi']:.4f}] |
| 12-week | {ic12['ic_mean']:.4f} | {ic12['ic_std']:.4f} | {ic12['t_stat']:.3f} | [{ic12['ci_95_lo']:.4f}, {ic12['ci_95_hi']:.4f}] |

**Verdict: {verdict}**

Benchmarks: IC > 0.05 with t > 2 = publishable; IC > 0.02 = detectable; CI includes 0 = no edge.

---

## Decile Return Profile (1-week forward returns)

| Decile | Label | Mean Return | Std | N obs |
|--------|-------|-------------|-----|-------|
"""
    for d in d_rows:
        label = "Highest score" if d["decile"] == 1 else ("Lowest score" if d["decile"] == 10 else "")
        md += f"| {d['decile']} | {label} | {d['mean_return']*100:.3f}% | {d['std_return']*100:.3f}% | {d['n_obs']} |\n"

    md += f"""
Decile 1 vs Decile 10 spread: **{spread*100:.3f}%/week** ({spread*52*100:.1f}% annualized)

---

## Analysis

### Does composite_score rank winners?

"""
    if spread > 0:
        md += (
            f"Decile 1 (top-scored) returned {d1_ret*100:.3f}%/week vs "
            f"Decile 10 (bottom-scored) at {d10_ret*100:.3f}%/week — "
            f"a spread of {spread*100:.3f}% per week ({spread*52*100:.1f}% annualized). "
        )
        if spread > 0.002:
            md += "This positive spread suggests the composite_score carries some ranking information. "
        else:
            md += "However, the spread is small relative to noise and transaction costs. "
    else:
        md += (
            f"Decile 1 underperformed Decile 10 ({d1_ret*100:.3f}% vs {d10_ret*100:.3f}%/week). "
            f"The composite_score ranks inversely to forward returns in this window — "
            f"likely because the momentum component picks up recent winners that mean-revert. "
        )

    md += f"""
The IC is the cleanest signal: **{verdict}** The 1-week IC is {ic_mean:.4f} (t={t_stat:.2f}), """
    if ci_lo > 0:
        md += f"with the 95% CI entirely above zero [{ci_lo:.4f}, {ci_hi:.4f}], "
        md += "statistically rejecting the null of no edge."
    else:
        md += f"but the 95% CI [{ci_lo:.4f}, {ci_hi:.4f}] crosses zero, "
        md += "meaning we cannot reject the null of no ranking edge at 95% confidence."

    md += f"""

**Important caveat:** 80% of the composite_score (quality 20%, value 15%, earnings 15%,
smart_money 30%) uses the current yfinance snapshot, not point-in-time data. These components
are *constant* across all {n_weeks} weeks. The IC is therefore primarily measuring the momentum
component (20% weight). A high IC here means momentum ranks well, not that the full composite
has unique ranking power.

### Is the long-short spread profitable after costs?

P_LS (long top decile, short bottom decile, 5bps round-trip) achieved **Sharpe {m['P_LS']['sharpe']:.3f}**
with CAGR {m['P_LS']['cagr']*100:.1f}%. """

    if m['P_LS']['sharpe'] > 0.5:
        md += "Sharpe > 0.5 is suggestive of real edge, but must be discounted for lookahead bias (80% of score is fixed fundamentals)."
    elif m['P_LS']['sharpe'] > 0:
        md += "Positive but below the 0.5 threshold typically considered actionable. After discounting for lookahead bias, real edge is likely near zero."
    else:
        md += "Negative Sharpe: the spread reverses after costs. The composite_score's bottom decile actually outperformed the top in this window — the ranking is directionally wrong or noisy."

    md += f"""

### Does this validate STRATEGY_V2 Step 1 (composite_score as ranker)?

**{strat_v2}**

"""
    if ic_mean > 0.05 and t_stat > 2.0:
        md += (
            f"IC {ic_mean:.4f} (t={t_stat:.2f}) meets the publishable threshold. "
            "Replacing the ML BUY gate with a ranking approach using composite_score is conditionally supported. "
            "However, with 80% lookahead bias, this must be replicated with point-in-time data "
            "(SEC EDGAR XBRL API, quarterly rebalancing) before production deployment."
        )
    elif ic_mean > 0.02:
        md += (
            f"IC {ic_mean:.4f} is detectable but weak. The ranking signal exists but needs augmentation "
            "(point-in-time fundamentals, regime conditioning) to be reliable. "
            "Do not replace the ML gate entirely — layer ranking on top."
        )
    else:
        md += (
            f"IC {ic_mean:.4f} with CI including zero means the composite_score "
            "does not demonstrably rank winners over this 2-year bull window. "
            "Key structural reasons: (a) 80% of the score is a fixed snapshot — rankings barely move week to week; "
            "(b) the 20% momentum component is already captured by simple price benchmarks; "
            "(c) the universe is only {n_tickers} stocks — decile portfolios have only ~{n_tickers//10} stocks each, "
            "making IC very noisy. "
            "**STRATEGY_V2 Step 1 requires point-in-time fundamental data before it can be empirically validated.**"
        )

    md += f"""

---

## Recommended Experiment 8

"""
    if ic_mean > 0.02:
        md += """**Exp8: Point-in-time fundamental ranking via SEC EDGAR XBRL + quarterly rebalancing**

The dominant weakness of Exp7 is that 80% of the composite_score uses current-snapshot fundamentals.
Exp8 should:
1. Replace yfinance.info with quarterly metrics from SEC EDGAR XBRL API (free) — use 10-Q/10-K filing
   dates as event dates, not reporting period end (avoids look-ahead on the filing itself)
2. Update 13F institutional component quarterly using lagged filing data (already in inst_score_lookup.py)
3. Rebalance monthly (not weekly — fundamental revisions are quarterly, weekly is too frequent)
4. Re-run the decile framework on the same universe with proper point-in-time data
5. Compare IC before/after: if IC improves, the ranking approach has structural merit.
   If IC stays near zero, composite_score has no ranking edge at any horizon and STRATEGY_V2
   Step 1 should pivot to a pure momentum factor instead."""
    else:
        md += """**Exp8: Momentum-only ranker vs composite_score ranker — isolate the real signal**

Since Exp7 shows the composite_score has weak or no ranking edge, Exp8 should determine whether
this is because (a) the fundamental components add noise, or (b) the universe is too small/period too short.

1. Test pure momentum ranking: 6-month prior return (standard cross-sectional factor) vs composite_score
2. Test 12-1 month momentum (industry standard: 12-month return excluding last month)
3. Test on the same universe + same period — if pure momentum IC > composite IC, the quality/value/
   earnings/smart_money components are subtracting from ranking power (noise dominates signal)
4. If momentum IC is also near zero, the universe is too small (only ~{} stocks, ~{} per decile)
   and the real fix is expanding to 200+ tickers before drawing conclusions about the ranking approach

This Exp8 answers: is the problem with the composite_score design, or with the universe size?""".format(
    n_tickers, max(1, n_tickers // 10)
)

    md += f"""

---

## Caveats

1. **Lookahead bias (major)**: quality (20%), value (15%), earnings (15%), smart_money (30%) use
   current yfinance.info — not point-in-time. These are constant across all {n_weeks} weeks.
   The IC primarily reflects the momentum component (20%).
2. **Survivorship bias**: universe consists of today's tickers. Delisted stocks are missing.
   All portfolio returns are biased upward.
3. **Small universe**: {n_tickers} stocks → only ~{max(1, n_tickers//10)} stocks per decile.
   IC is noisy at this scale; real factor research uses 300-500+ stocks.
4. **Short bull-market window**: 2023-2025 is a risk-on, AI-driven bull. Results may not generalize
   to bear markets or sector rotations (Exp5 showed significant regime dependence).
5. **Transaction cost**: 5bps/rebalance is an optimistic estimate for small portfolios.
6. **Discount results 50%+ vs production** due to biases 1-2.
"""

    findings_path = OUTPUT / "exp7_findings.md"
    with open(findings_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  Wrote {findings_path}")
    return verdict, ic_mean, t_stat, ci_lo, ci_hi


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import yfinance as yf

    print("=" * 70)
    print("Experiment 7: Cross-sectional Decile Spread Backtest")
    print("=" * 70)

    # Step 1 — Prices
    print("\n[1/7] Fetching price data...")
    prices_all = fetch_prices(UNIVERSE)

    # Filter by ≥3yr history
    prices = {}
    dropped = []
    for t, df in prices_all.items():
        if len(df) >= MIN_HISTORY_DAYS:
            prices[t] = df
        else:
            dropped.append(f"{t}({len(df)}d)")
    if dropped:
        print(f"  Dropped <3yr: {', '.join(dropped)}")
    valid_tickers = sorted(prices.keys())
    print(f"  Valid universe: {len(valid_tickers)} tickers — {valid_tickers}")

    # Step 2 — SPY
    print("\n[2/7] Fetching SPY...")
    spy_df = yf.Ticker("SPY").history(start=PRICE_START, end=PRICE_END, auto_adjust=True)
    spy_close = spy_df["Close"]

    # Step 3 — Fundamentals
    print("\n[3/7] Fundamentals...")
    fundamentals = fetch_fundamentals(valid_tickers)
    print(f"  Got fundamentals for {len(fundamentals)} tickers")

    # Step 4 — Institutional data
    print("\n[4/7] Institutional data...")
    inst_dict = {}
    inst_cache = OUTPUT / "institutional_cache.json"
    if inst_cache.exists():
        try:
            inst_dict = json.load(open(inst_cache)).get("ticker_sentiment", {})
            print(f"  Loaded institutional sentiment for {len(inst_dict)} tickers")
        except Exception as e:
            print(f"  Could not load institutional cache: {e}")

    # Step 5 — Weekly schedule
    print("\n[5/7] Building weekly schedule...")
    weeks = pd.date_range(start=BT_START, end=BT_END, freq="W-FRI")
    print(f"  {len(weeks)} weeks: {weeks[0].date()} → {weeks[-1].date()}")

    # Step 6 — Feature matrix
    feat_cache = OUTPUT / "exp7_features.parquet"
    if feat_cache.exists():
        print("\n[6/7] Loading cached feature matrix...")
        scored_df = pd.read_parquet(feat_cache)
    else:
        print("\n[6/7] Building feature matrix...")
        scored_df = build_feature_matrix(prices, fundamentals, inst_dict, weeks)
        scored_df.to_parquet(feat_cache, index=False)
    print(f"  {len(scored_df)} rows, {scored_df['ticker'].nunique()} tickers, {scored_df['week'].nunique()} weeks")

    # Assign deciles
    print("  Assigning deciles...")
    scored_df = assign_deciles(scored_df)
    n_tickers = int(scored_df["ticker"].nunique())
    n_weeks   = int(scored_df["week"].nunique())

    # Step 7 — Portfolios + metrics
    print("\n[7/7] Simulating portfolios...")
    p1_rets  = sim_portfolio(scored_df, lambda d: d == 1)
    p5_rets  = sim_portfolio(scored_df, lambda d: d <= 2)
    pls_rets = sim_long_short(scored_df)
    bmk_rets = sim_portfolio(scored_df, lambda d: True)  # all tickers
    spy_rets = sim_spy(spy_close, sorted(scored_df["week"].unique()))

    metrics = {
        "P1":  portfolio_metrics(p1_rets),
        "P5":  portfolio_metrics(p5_rets),
        "P_LS": portfolio_metrics(pls_rets),
        "BMK": portfolio_metrics(bmk_rets),
        "SPY": portfolio_metrics(spy_rets),
    }

    # Hit rate P1 vs BMK
    common_idx = p1_rets.index.intersection(bmk_rets.index)
    hit_rate = float((p1_rets[common_idx] > bmk_rets[common_idx]).mean()) if len(common_idx) > 0 else 0.0

    # IC
    print("  Computing IC...")
    ics1,  m1,  s1,  t1,  n1  = compute_ic(scored_df, "fwd_1w")
    ics4,  m4,  s4,  t4,  n4  = compute_ic(scored_df, "fwd_4w")
    ics12, m12, s12, t12, n12 = compute_ic(scored_df, "fwd_12w")
    lo1, hi1   = bootstrap_ci(ics1)
    lo4, hi4   = bootstrap_ci(ics4)
    lo12, hi12 = bootstrap_ci(ics12)

    ic_results = {
        "1w":  {"ic_mean": round(m1,4),  "ic_std": round(s1,4),  "t_stat": round(t1,3),  "ci_95_lo": round(lo1,4),  "ci_95_hi": round(hi1,4),  "n_weeks": n1},
        "4w":  {"ic_mean": round(m4,4),  "ic_std": round(s4,4),  "t_stat": round(t4,3),  "ci_95_lo": round(lo4,4),  "ci_95_hi": round(hi4,4),  "n_weeks": n4},
        "12w": {"ic_mean": round(m12,4), "ic_std": round(s12,4), "t_stat": round(t12,3), "ci_95_lo": round(lo12,4), "ci_95_hi": round(hi12,4), "n_weeks": n12},
    }

    decile_1w = decile_summary(scored_df, "fwd_1w")
    decile_4w = decile_summary(scored_df, "fwd_4w")

    results = {
        "experiment":         "exp7_xs_decile",
        "generated":          datetime.now().isoformat(timespec="seconds"),
        "backtest_period":    f"{BT_START} to {BT_END}",
        "n_tickers":          n_tickers,
        "n_weeks":            n_weeks,
        "valid_tickers":      valid_tickers,
        "dropped_tickers":    dropped,
        "portfolio_metrics":  metrics,
        "p1_hit_rate_vs_bmk": round(hit_rate, 4),
        "ic":                 ic_results,
        "decile_1w":          decile_1w,
        "decile_4w":          decile_4w,
        "transaction_cost_bps": TC_BPS,
        "limitations": [
            "quality/value/earnings/smart_money use current yfinance snapshot (lookahead; 80% of score fixed)",
            "only momentum (20%) varies historically via price data",
            "survivorship bias: today's tickers only, delisted missing",
            "small universe (~35 stocks): ~3 per decile, high IC noise",
            "2023-2025 bull window only — regime-dependent",
        ],
    }

    with open(OUTPUT / "exp7_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Wrote output/exp7_results.json")

    verdict, ic_mean, t_stat, ci_lo, ci_hi = write_findings(results)

    # ── Print summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Universe: {n_tickers} tickers, {n_weeks} weeks")
    print()
    print(f"{'Portfolio':<20} {'Sharpe':>8} {'CAGR':>8} {'MDD':>8} {'TotalRet':>10}")
    print("-" * 55)
    for name, m in metrics.items():
        print(f"{name:<20} {m['sharpe']:>8.3f} {m['cagr']*100:>7.1f}% {m['mdd']*100:>7.1f}% {m['total_return']*100:>9.1f}%")
    print()
    print(f"IC (1w): {m1:.4f}  t={t1:.3f}  95%CI=[{lo1:.4f}, {hi1:.4f}]  n={n1} weeks")
    print(f"IC (4w): {m4:.4f}  t={t4:.3f}  95%CI=[{lo4:.4f}, {hi4:.4f}]")
    print(f"IC (12w):{m12:.4f}  t={t12:.3f}  95%CI=[{lo12:.4f}, {hi12:.4f}]")
    print()
    d1  = decile_1w[0]["mean_return"]  if decile_1w else 0
    d10 = decile_1w[-1]["mean_return"] if len(decile_1w) >= 10 else 0
    print(f"Decile spread D1-D10: {(d1-d10)*100:.3f}%/wk ({(d1-d10)*52*100:.1f}% ann)")
    print()
    print(f"VERDICT: {verdict}")
    print()
    print("Output: output/exp7_results.json, output/exp7_findings.md")

    return results


if __name__ == "__main__":
    main()
