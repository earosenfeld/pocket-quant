"""
exp123: exp96 V4 (VIX-conditional beta-neutral) extended to 2010-2025.

W6 (2022-04 → 2025-04) ran 3.07 Sharpe. exp116 confirmed across W1–W6.
This pushes the test to 15 years through GFC tail (2010 bounce), Euro
crisis (2011), taper tantrum (2013), China/EM scare (2015-16), Vol-mageddon
(2018), COVID crash (2020), and rate-hike cycle (2022-23). If V4 stays
Sharpe-positive across every calendar year, the strategy is regime-robust.

Logic mirrors exp96_beta_neutral.py V4_vix_cond:
  long sleeve = equal-weight tickers with ≥1 tracked institution
  INCREASING in most-recent 13F filing prior to rebalance;
  hedge = SPY-return overlay sized by rolling 60-day beta;
  hedge_ratio = 1.0 when VIX>22 else 0.5.

Data note: 13F filings cache starts 2015-12-31 (earliest Burry). For
rebalance dates before the first visible filing, the long sleeve falls
back to equal-weight over the available universe (exp96's existing
fallback). This means 2010-01 → ~2016-06 is effectively an
equal-weight long sleeve + V4 hedge — a strictly weaker variant. If V4
still holds up across that stretch, the SHIP case strengthens.

Tickers are filtered dynamically: only included on a rebalance date
once they have at least 60 trading days of price history.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp123")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2010-01-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2009-01-01"  # buffer for 60-day beta window at TEST_START
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
MIN_HISTORY_DAYS = 60  # need this many days of returns before including a ticker

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

NAME_TO_TICKER = {
    "NVIDIA": "NVDA", "MICROSOFT": "MSFT", "APPLE": "AAPL", "ALPHABET": "GOOGL",
    "GOOGLE": "GOOGL", "META PLATFORMS": "META", "AMAZON": "AMZN",
    "ADVANCED MICRO": "AMD", "BROADCOM": "AVGO", "TESLA": "TSLA", "NETFLIX": "NFLX",
    "JPMORGAN": "JPM", "BANK OF AMERICA": "BAC", "GOLDMAN SACHS": "GS",
    "MASTERCARD": "MA", "VISA INC": "V",
    "JOHNSON & JOHNSON": "JNJ", "UNITEDHEALTH": "UNH", "PFIZER": "PFE",
    "MERCK": "MRK", "ELI LILLY": "LLY", "LILLY ELI": "LLY",
    "WALMART": "WMT", "HOME DEPOT": "HD", "COSTCO": "COST",
    "COCA-COLA": "KO", "COCA COLA": "KO", "PEPSICO": "PEP", "MCDONALD": "MCD",
    "EXXON": "XOM", "CHEVRON": "CVX",
    "BOEING": "BA", "WALT DISNEY": "DIS", "DISNEY": "DIS",
}


# ──────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────
def load_filings_cache() -> dict:
    return json.loads((OUT / "exp69_filings_cache.json").read_text())


def institution_holdings_by_period(cache: dict) -> dict:
    out: dict = {}
    for inst_name, blob in cache.items():
        if not blob.get("filings"):
            continue
        per_period: dict = {}
        for filing in blob["filings"]:
            period = filing["period"]
            agg: dict = {}
            for h in filing.get("holdings", []):
                name = h.get("nameOfIssuer", "").upper()
                ticker = None
                for frag, tk in NAME_TO_TICKER.items():
                    if frag in name:
                        ticker = tk
                        break
                if ticker is None or ticker not in UNIVERSE:
                    continue
                agg[ticker] = agg.get(ticker, 0) + int(h.get("shares", 0))
            per_period[period] = agg
        out[inst_name] = per_period
    return out


def buy_signals_for_rebalance(holdings: dict, rb: pd.Timestamp) -> list[str]:
    cutoff = rb - pd.Timedelta(days=45)
    increased = set()
    for periods in holdings.values():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                increased.add(tk)
    return sorted(increased)


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + ["SPY", "^VIX"]
    log.info("Fetching prices: %d tickers (%s → 2025-04-15)", len(tickers), DATA_START)
    df = yf.download(
        tickers, start=DATA_START, end="2025-04-15",
        auto_adjust=True, progress=False,
    )["Close"]
    # Don't forward-fill across pre-IPO gaps; just drop columns entirely missing.
    df = df.dropna(axis=1, how="all")
    return df


# ──────────────────────────────────────────────────────────────────────
# Long sleeve construction (with dynamic IPO filtering)
# ──────────────────────────────────────────────────────────────────────
def tickers_with_history(prices: pd.DataFrame, rb: pd.Timestamp,
                          candidates: list[str]) -> list[str]:
    """Keep only candidates with ≥MIN_HISTORY_DAYS prior price observations."""
    out = []
    for t in candidates:
        if t not in prices.columns:
            continue
        col = prices[t].loc[:rb].dropna()
        if len(col) >= MIN_HISTORY_DAYS:
            out.append(t)
    return out


def build_long_sleeve_returns(prices: pd.DataFrame, holdings: dict) -> tuple[pd.Series, list[dict]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []

    for i, rb in enumerate(rebal):
        eligible = tickers_with_history(prices, rb, universe)
        signal_tickers = buy_signals_for_rebalance(holdings, rb)
        tickers = [t for t in signal_tickers if t in eligible]
        used_fallback = False
        if not tickers:
            tickers = eligible
            used_fallback = True
        if not tickers:
            continue
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        weight_history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "n": len(tickers),
            "fallback_equal_weight": used_fallback,
            "turnover": float(turnover),
        })
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history


# ──────────────────────────────────────────────────────────────────────
# Beta + V4 hedge
# ──────────────────────────────────────────────────────────────────────
def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series) -> tuple[pd.Series, pd.Series, dict]:
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > 22, 1.0, 0.5), index=port.index)
    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    hedged = port + hedge_ret
    days_hedged_high = int((h > 0.99).sum())
    days_total = int(len(h))
    diag = {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "days_hedged_high_pct": days_hedged_high / max(days_total, 1) * 100.0,
        "days_total": days_total,
    }
    return hedged, h, diag


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────
def metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def yearly_breakdown(s: pd.Series) -> list[dict]:
    rows = []
    s = s.dropna()
    for year, grp in s.groupby(s.index.year):
        if len(grp) < 20:
            continue
        nav = (1 + grp).cumprod()
        sharpe = float(grp.mean() / grp.std() * np.sqrt(TRADING_DAYS)) if grp.std() > 0 else 0.0
        ret = float(nav.iloc[-1] - 1)
        dd = float((nav / nav.cummax() - 1).min())
        rows.append({
            "year": int(year),
            "n_days": int(len(grp)),
            "sharpe": sharpe,
            "return": ret,
            "max_dd": dd,
        })
    return rows


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp123 exp96 V4 over 2010-2025 ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d rows × %d cols", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))
    n_fallback = sum(1 for w in weight_hist if w["fallback_equal_weight"])
    log.info("Rebalances using fallback (no 13F signal): %d / %d", n_fallback, len(weight_hist))

    hedged, h_series, diag = apply_v4_hedge(port, spy_ret, vix)
    log.info("V4 diagnostics: avg_h=%.2f avg_beta=%.2f days_hedged_high=%.1f%%",
             diag["avg_hedge_ratio"], diag["avg_beta"], diag["days_hedged_high_pct"])

    full = metrics(hedged, "V4_full_period")
    unhedged = metrics(port, "long_sleeve_unhedged")
    spy_period = metrics(spy_ret.loc[TEST_START:TEST_END].dropna(), "SPY_buy_and_hold")
    yearly = yearly_breakdown(hedged)
    yearly_unhedged = yearly_breakdown(port)
    yearly_spy = yearly_breakdown(spy_ret.loc[TEST_START:TEST_END].dropna())

    log.info("Full-period V4: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%%",
             full["sharpe"], full["cagr"] * 100, full["max_dd"] * 100)

    # Verdict
    sharpes_yr = [y["sharpe"] for y in yearly]
    worst = min(sharpes_yr) if sharpes_yr else 0.0
    best = max(sharpes_yr) if sharpes_yr else 0.0
    n_pos = sum(1 for x in sharpes_yr if x > 0)
    n_above_half = sum(1 for x in sharpes_yr if x > 0.5)
    n_years = len(sharpes_yr)

    if n_pos == n_years and n_years >= 10:
        verdict = "ROBUST"
    elif worst < -0.5:
        verdict = f"REGIME-DEPENDENT (worst year Sharpe {worst:.2f})"
    elif n_above_half >= max(int(n_years * 0.6), 1):
        verdict = "SHIP"
    else:
        verdict = "MIXED"

    log.info("Yearly Sharpe range: [%.2f, %.2f] | %d/%d years positive | verdict=%s",
             worst, best, n_pos, n_years, verdict)

    blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "data_start": DATA_START,
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "min_history_days": MIN_HISTORY_DAYS,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
            "filings_cache_earliest": "2015-12-31",
        },
        "long_sleeve_n_rebalances": len(weight_hist),
        "long_sleeve_n_fallback_equalweight": n_fallback,
        "v4_diagnostics": diag,
        "full_period": full,
        "long_sleeve_unhedged": unhedged,
        "spy_buy_and_hold": spy_period,
        "yearly_v4": yearly,
        "yearly_unhedged": yearly_unhedged,
        "yearly_spy": yearly_spy,
        "verdict": verdict,
        "worst_year_sharpe": worst,
        "best_year_sharpe": best,
        "years_positive": n_pos,
        "years_total": n_years,
    }

    (OUT / "exp123_results.json").write_text(
        json.dumps(blob, indent=2, default=str), encoding="utf-8"
    )
    log.info("Wrote %s", OUT / "exp123_results.json")

    # Findings markdown
    by_year = {y["year"]: y for y in yearly}
    by_year_u = {y["year"]: y for y in yearly_unhedged}
    by_year_s = {y["year"]: y for y in yearly_spy}
    yrs = sorted(by_year.keys())
    rows = []
    for y in yrs:
        v = by_year[y]
        u = by_year_u.get(y, {})
        sp = by_year_s.get(y, {})
        rows.append(
            f"| {y} | {v['sharpe']:.2f} | {v['return']*100:+.1f}% | {v['max_dd']*100:.1f}% | "
            f"{u.get('sharpe', float('nan')):.2f} | {sp.get('sharpe', float('nan')):.2f} |"
        )

    fdoc = f"""# exp123 — exp96 V4 over 2010-2025 (15 years)

**Generated**: {blob['generated']}
**Verdict**: **{verdict}**

## Headline
- Full-period Sharpe: **{full['sharpe']:.2f}**
- CAGR: **{full['cagr']*100:.1f}%**
- Max drawdown: **{full['max_dd']*100:.1f}%**
- Days hedged high (VIX>22): **{diag['days_hedged_high_pct']:.1f}%**
- Years positive Sharpe: **{n_pos}/{n_years}**
- Worst year: **Sharpe {worst:.2f}**  |  Best year: **Sharpe {best:.2f}**

## Configuration
- Window: {TEST_START.date()} → {TEST_END.date()} (~15 years)
- Universe: {blob['config']['universe_size']} large-caps; tickers filtered
  dynamically (≥{MIN_HISTORY_DAYS} trading days of history before inclusion)
- Long sleeve = equal-weight tickers with ≥1 tracked institution INCREASING
  in most-recent 13F filing prior to rebalance; equal-weight fallback when
  no signal is available (which happens pre-2016 — see caveat below)
- Hedge: SPY-return overlay sized by rolling 60-day beta; ratio = 1.0 when
  VIX>22 else 0.5
- Slippage: {SLIPPAGE_BPS} bps/side at long-sleeve rebalance
- Rebalances total: **{len(weight_hist)}**  |  using fallback (no 13F signal):
  **{n_fallback}** ({n_fallback / max(len(weight_hist),1) * 100:.0f}%)

## Pre-2016 caveat
The 13F filings cache (`exp69_filings_cache.json`) begins 2015-12-31
(earliest Burry filing). All rebalances before ~mid-2016 therefore use the
equal-weight fallback. The first ~6 years of this backtest is essentially a
**SPY-hedged equal-weight 30-large-cap sleeve** rather than the inst_score
signal. If V4 stays robust across that stretch too, the SHIP case
strengthens — but the per-year breakdown for 2010-2016 reflects the
fallback, not the institutional gate.

## Per-calendar-year Sharpe

| Year | V4 Sharpe | V4 Return | V4 MaxDD | Long-only Sharpe | SPY Sharpe |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Comparison vs alternatives (full period)

| Strategy | Sharpe | CAGR | MaxDD |
|---|---:|---:|---:|
| **V4 (this exp)** | **{full['sharpe']:.2f}** | **{full['cagr']*100:.1f}%** | **{full['max_dd']*100:.1f}%** |
| Long sleeve unhedged | {unhedged['sharpe']:.2f} | {unhedged['cagr']*100:.1f}% | {unhedged['max_dd']*100:.1f}% |
| SPY buy-and-hold | {spy_period['sharpe']:.2f} | {spy_period['cagr']*100:.1f}% | {spy_period['max_dd']*100:.1f}% |

## Verdict reasoning
- ROBUST = all calendar years Sharpe > 0
- SHIP = ≥60% of years Sharpe > 0.5
- REGIME-DEPENDENT = any year Sharpe < -0.5

Observed: {n_pos}/{n_years} years positive, {n_above_half}/{n_years} years
Sharpe > 0.5. Worst year Sharpe {worst:.2f}, best {best:.2f}.

**Final**: {verdict}
"""
    (OUT / "exp123_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp123_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Full-period V4: Sharpe={full['sharpe']:.2f} CAGR={full['cagr']*100:.1f}% DD={full['max_dd']*100:.1f}%")
    print(f"Years positive: {n_pos}/{n_years}  |  worst Sharpe={worst:.2f}  best={best:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
