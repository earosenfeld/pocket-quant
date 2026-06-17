"""
exp145 — Re-run exp123 (2010-2025 V4) and exp130 (2008 GFC stress) with
exp141's regime-conditioned transaction cost model.

Both prior experiments used a fixed 3 bps/side slippage and ignored
commissions. Per exp141:
  - 2006-2011 regime: 3 bps slippage + 7 bps spread + $5 commission/trade
  - 2011-2019 regime: 3 bps slippage + 4 bps spread + $4 commission/trade
  - 2019-10+:         1 bps slippage + 3 bps spread + $0 commission/trade

For exp130 (2008 GFC), entire window sits in the 2006-2011 regime →
materially wider spreads than the original test assumed.

For exp123 (2010-2025), the window spans 3 regimes; weighted average
per-side cost ≈ 5-6 bps + small per-trade commissions early on.

This file uses bespoke return-stream simulation (mirrors exp123/exp130
internals) since those scripts don't use BacktestConfig. Cost lookup
calls get_cost_regime() from strategy_backtest.

Outputs:
  output/exp145_results.json
  output/exp145_findings.md
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from strategy_backtest import get_cost_regime

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp145")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
TRADING_DAYS = 252
BETA_WINDOW = 60
INITIAL_CAPITAL = 100_000.0  # for commission-as-fraction calculations


# ──────────────────────────────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────────────────────────────
def yf_download_with_retry(tickers, start, end, max_attempts=3):
    delays = [30, 60, 120]
    for attempt in range(max_attempts):
        try:
            df = yf.download(tickers, start=start, end=end,
                             auto_adjust=True, progress=False)["Close"]
            return df
        except Exception as e:
            log.warning("yfinance attempt %d/%d failed: %s",
                        attempt + 1, max_attempts, e)
            if attempt < max_attempts - 1:
                time.sleep(delays[attempt])
    raise RuntimeError("yfinance failed after retries")


def regime_per_side_bps(date: pd.Timestamp) -> tuple[float, float]:
    """Returns (per_side_bps, commission_per_trade) at trade date."""
    r = get_cost_regime(date)
    per_side = r["slippage_bps"] + r["spread_bps"]
    return per_side, r["commission_per_trade"]


def metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    dd = (nav / nav.cummax() - 1)
    max_dd = float(dd.min())
    max_dd_date = dd.idxmin().strftime("%Y-%m-%d") if len(dd) else None
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_date": max_dd_date,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


# ──────────────────────────────────────────────────────────────────────
# exp123 replica with regime-conditioned costs
# ──────────────────────────────────────────────────────────────────────
EXP123_TEST_START = pd.Timestamp("2010-01-01")
EXP123_TEST_END = pd.Timestamp("2025-04-01")
EXP123_DATA_START = "2009-01-01"
MIN_HISTORY_DAYS = 60

EXP123_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX", "BA", "DIS",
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
                if ticker is None or ticker not in EXP123_UNIVERSE:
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
        for tk in EXP123_UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                increased.add(tk)
    return sorted(increased)


def tickers_with_history(prices, rb, candidates):
    out = []
    for t in candidates:
        if t not in prices.columns:
            continue
        col = prices[t].loc[:rb].dropna()
        if len(col) >= MIN_HISTORY_DAYS:
            out.append(t)
    return out


def build_long_sleeve_regime(prices, holdings, test_start, test_end,
                              capital=INITIAL_CAPITAL):
    """Long-sleeve daily-return series with regime-conditioned costs.
    Costs at each rebalance:
      - turnover × (slippage+spread)/10000 per side
      - n_trades × commission / portfolio_value
    Portfolio value tracked via NAV.
    """
    universe = [t for t in EXP123_UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[test_start:test_end]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []
    nav = capital
    weight_history = []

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
        all_tk = set(list(w) + list(prev_w))
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in all_tk)
        n_trades = sum(1 for t in all_tk
                       if abs(w.get(t, 0) - prev_w.get(t, 0)) > 1e-9)
        per_side_bps, commission = regime_per_side_bps(rb)
        # turnover already counts BOTH legs (buy and sell side) since each
        # changed weight contributes |Δw| once per direction; matches existing
        # exp123/130 convention where per-side bps × turnover models round-trip.
        spread_drag = turnover * per_side_bps / 10000.0
        comm_drag = (n_trades * commission) / nav if nav > 0 else 0.0
        weight_history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "n": len(tickers),
            "fallback_equal_weight": used_fallback,
            "turnover": float(turnover),
            "n_trades": int(n_trades),
            "per_side_bps": float(per_side_bps),
            "commission": float(commission),
            "nav_at_rebal": float(nav),
            "spread_drag": float(spread_drag),
            "comm_drag": float(comm_drag),
        })

        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if (spread_drag + comm_drag) > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= (spread_drag + comm_drag)
        for d, r in zip(period.index, port_rets):
            nav *= (1 + r)
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history


def apply_v4_hedge_regime(port, spy, vix, capital=INITIAL_CAPITAL,
                           hedge_hi=1.0, hedge_lo=0.5, vix_thresh=22.0):
    """V4 hedge with regime-conditioned costs on month-start hedge adjustments."""
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > vix_thresh, hedge_hi, hedge_lo),
                  index=port.index)
    h_beta = h * monthly_beta
    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h_beta * spy_aligned

    # Cost per day = |Δh_beta| × per_side_bps/10000 + (commission/nav if changed).
    # Track NAV approximately from unhedged port. (Approximation: real V4 NAV
    # includes hedge_ret too, but commission impact is small; using port-only
    # NAV keeps it simple.)
    dh = h_beta.diff().abs().fillna(0)
    per_side = pd.Series(index=port.index, dtype=float)
    commission_series = pd.Series(index=port.index, dtype=float)
    for d in port.index:
        ps, cm = regime_per_side_bps(d)
        per_side.loc[d] = ps
        commission_series.loc[d] = cm

    spread_slippage = dh * (per_side / 10000.0)
    nav_proxy = (1 + port.fillna(0)).cumprod() * capital
    comm_drag = pd.Series(0.0, index=port.index)
    changed_mask = dh > 1e-9
    comm_drag.loc[changed_mask] = (
        commission_series.loc[changed_mask] / nav_proxy.loc[changed_mask]
    )

    hedged = port + hedge_ret - spread_slippage - comm_drag

    diag = {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "days_hedged_high_pct": float((h > 0.99).sum() / max(len(h), 1) * 100.0),
        "days_total": int(len(h)),
        "total_spread_slippage_drag_bps": float(spread_slippage.sum() * 10000),
        "total_commission_drag_bps": float(comm_drag.sum() * 10000),
    }
    return hedged, h, diag


def yearly_breakdown(s):
    rows = []
    s = s.dropna()
    for year, grp in s.groupby(s.index.year):
        if len(grp) < 20:
            continue
        nav = (1 + grp).cumprod()
        sharpe = float(grp.mean() / grp.std() * np.sqrt(TRADING_DAYS)) if grp.std() > 0 else 0.0
        ret = float(nav.iloc[-1] - 1)
        dd = float((nav / nav.cummax() - 1).min())
        rows.append({"year": int(year), "n_days": int(len(grp)),
                     "sharpe": sharpe, "return": ret, "max_dd": dd})
    return rows


def run_exp123_regime():
    log.info("=== exp123 replica with regime-conditioned costs ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    tickers = EXP123_UNIVERSE + ["SPY", "^VIX"]
    prices = yf_download_with_retry(tickers, EXP123_DATA_START, "2025-04-15")
    prices = prices.dropna(axis=1, how="all")
    log.info("Price coverage: %d rows × %d cols", *prices.shape)

    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, wh = build_long_sleeve_regime(prices, holdings,
                                         EXP123_TEST_START, EXP123_TEST_END)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(wh))

    hedged, h_series, diag = apply_v4_hedge_regime(port, spy_ret, vix)
    log.info("V4: avg_h=%.2f avg_beta=%.2f hedge_drag_spread=%.0fbps comm=%.0fbps",
             diag["avg_hedge_ratio"], diag["avg_beta"],
             diag["total_spread_slippage_drag_bps"],
             diag["total_commission_drag_bps"])

    full = metrics(hedged, "V4_full_period")
    unhedged = metrics(port, "long_sleeve_unhedged")
    spy_period = metrics(spy_ret.loc[EXP123_TEST_START:EXP123_TEST_END].dropna(),
                          "SPY_buy_and_hold")
    yearly = yearly_breakdown(hedged)

    sharpes = [y["sharpe"] for y in yearly]
    worst = min(sharpes) if sharpes else 0.0
    best = max(sharpes) if sharpes else 0.0
    n_pos = sum(1 for x in sharpes if x > 0)
    n_above_half = sum(1 for x in sharpes if x > 0.5)
    n_yr = len(sharpes)
    if n_pos == n_yr and n_yr >= 10:
        verdict = "ROBUST"
    elif worst < -0.5:
        verdict = f"REGIME-DEPENDENT (worst year Sharpe {worst:.2f})"
    elif n_above_half >= max(int(n_yr * 0.6), 1):
        verdict = "SHIP"
    else:
        verdict = "MIXED"

    log.info("exp123 regime-cost verdict: %s (Sharpe %.2f, %d/%d yr+)",
             verdict, full["sharpe"], n_pos, n_yr)
    return {
        "v4_full": full,
        "long_unhedged_full": unhedged,
        "spy_full": spy_period,
        "yearly_v4": yearly,
        "diagnostics": diag,
        "verdict": verdict,
        "worst_year_sharpe": worst,
        "best_year_sharpe": best,
        "years_positive": n_pos,
        "years_total": n_yr,
        "n_rebalances": len(wh),
    }


# ──────────────────────────────────────────────────────────────────────
# exp130 replica with regime-conditioned costs
# ──────────────────────────────────────────────────────────────────────
EXP130_START = pd.Timestamp("2007-10-01")
EXP130_END = pd.Timestamp("2009-06-30")
EXP130_DATA_START = "2006-06-01"
VIX_THRESH = 22.0
HEDGE_HI = 1.0
HEDGE_LO = 0.5
EXP130_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "AMD", "NFLX",
    "JPM", "BAC", "GS", "MA",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX", "BA", "DIS",
]
SUB_WINDOWS = [
    ("pre_lehman",       "2007-10-01", "2008-09-12"),
    ("lehman_to_yearend", "2008-09-15", "2008-12-31"),
    ("capitulation",     "2009-01-02", "2009-03-09"),
    ("early_recovery",   "2009-03-10", "2009-06-30"),
]


def build_long_sleeve_exp130_regime(prices, universe, capital=INITIAL_CAPITAL):
    rets = prices[universe].pct_change()
    test_rets = rets.loc[EXP130_START:EXP130_END]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = sorted({test_rets.index[test_rets.index.searchsorted(d)]
                    for d in rebal if d <= test_rets.index[-1]})

    out = []
    prev_w: dict = {}
    nav = capital
    for i, rb in enumerate(rebal):
        tickers = [t for t in universe if not np.isnan(prices.loc[rb, t])]
        if not tickers:
            continue
        w = {t: 1.0 / len(tickers) for t in tickers}
        all_tk = set(list(w) + list(prev_w))
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in all_tk)
        n_trades = sum(1 for t in all_tk
                       if abs(w.get(t, 0) - prev_w.get(t, 0)) > 1e-9)
        per_side_bps, commission = regime_per_side_bps(rb)
        drag = turnover * per_side_bps / 10000.0 + (n_trades * commission) / nav

        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end].iloc[1:]
        if len(period) == 0:
            continue
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if drag > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= drag
        for d, r in zip(period.index, port_rets):
            nav *= (1 + r)
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


def apply_v4_hedge_exp130_regime(port, spy, vix, capital=INITIAL_CAPITAL):
    beta_test = rolling_beta(port, spy).reindex(port.index).ffill().fillna(1.0)
    monthly_beta = beta_test.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > VIX_THRESH, HEDGE_HI, HEDGE_LO),
                  index=port.index)
    h_beta = h * monthly_beta
    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h_beta * spy_aligned
    dh = h_beta.diff().abs().fillna(0)

    per_side = pd.Series(index=port.index, dtype=float)
    commission_series = pd.Series(index=port.index, dtype=float)
    for d in port.index:
        ps, cm = regime_per_side_bps(d)
        per_side.loc[d] = ps
        commission_series.loc[d] = cm

    spread_slippage = dh * (per_side / 10000.0)
    nav_proxy = (1 + port.fillna(0)).cumprod() * capital
    comm_drag = pd.Series(0.0, index=port.index)
    changed_mask = dh > 1e-9
    comm_drag.loc[changed_mask] = (
        commission_series.loc[changed_mask] / nav_proxy.loc[changed_mask]
    )

    hedged = port + hedge_ret - spread_slippage - comm_drag
    diag = {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "days_hedge_hi": int((vix_aligned > VIX_THRESH).sum()),
        "days_total": int(len(h)),
        "pct_days_hedge_hi": float((vix_aligned > VIX_THRESH).sum() / max(len(h), 1)),
        "max_beta": float(monthly_beta.max()),
        "min_beta": float(monthly_beta.min()),
        "total_spread_slippage_drag_bps": float(spread_slippage.sum() * 10000),
        "total_commission_drag_bps": float(comm_drag.sum() * 10000),
    }
    return hedged, diag


def sub_window_metrics(s, label):
    out = {"full": metrics(s, f"{label}_full")}
    for name, sd, ed in SUB_WINDOWS:
        sub = s.loc[sd:ed]
        out[name] = metrics(sub, f"{label}_{name}")
    return out


def run_exp130_regime():
    log.info("=== exp130 replica with regime-conditioned costs ===")
    tickers = EXP130_UNIVERSE + ["SPY", "^VIX"]
    prices = yf_download_with_retry(tickers, EXP130_DATA_START, "2009-07-15")
    prices = prices.ffill()

    universe = []
    for t in EXP130_UNIVERSE:
        if t not in prices.columns:
            continue
        first = prices[t].first_valid_index()
        if first is None or first > EXP130_START:
            continue
        universe.append(t)
    log.info("Kept %d / %d tickers (full 2007-10 history)",
             len(universe), len(EXP130_UNIVERSE))

    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port = build_long_sleeve_exp130_regime(prices, universe)
    hedged, diag = apply_v4_hedge_exp130_regime(port, spy_ret, vix)

    spy_test = spy_ret.loc[EXP130_START:EXP130_END].dropna()
    long_m = sub_window_metrics(port, "long_unhedged")
    v4_m = sub_window_metrics(hedged, "v4_hedged")
    spy_m = sub_window_metrics(spy_test, "spy")

    strat_dd = v4_m["full"]["max_dd"]
    spy_dd = spy_m["full"]["max_dd"]
    long_dd = long_m["full"]["max_dd"]
    pct_shallower = (abs(spy_dd) - abs(strat_dd)) / abs(spy_dd) if spy_dd != 0 else 0.0
    if pct_shallower >= 0.30:
        verdict = "VALIDATED - strategy DD >=30% shallower than SPY"
    elif pct_shallower >= 0.10:
        verdict = "MIXED — hedge softened but not by 30%"
    elif abs(strat_dd) <= abs(spy_dd):
        verdict = "MIXED — hedge marginal"
    else:
        verdict = "FAILED — hedge made things worse"

    log.info("exp130 regime-cost verdict: %s (V4 DD %.1f%% vs SPY DD %.1f%%, shallower %.0f%%)",
             verdict, strat_dd * 100, spy_dd * 100, pct_shallower * 100)
    return {
        "v4_hedged": v4_m,
        "long_unhedged": long_m,
        "spy": spy_m,
        "diagnostics": diag,
        "headline": {
            "v4_max_dd": strat_dd,
            "spy_max_dd": spy_dd,
            "long_unhedged_max_dd": long_dd,
            "pct_shallower_than_spy": pct_shallower,
            "verdict": verdict,
        },
        "universe_kept": universe,
    }


# ──────────────────────────────────────────────────────────────────────
# Comparison + report
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    OUT.mkdir(exist_ok=True)

    # Load baselines from prior results
    exp123_baseline = json.loads((OUT / "exp123_results.json").read_text())
    exp130_baseline = json.loads((OUT / "exp130_results.json").read_text())

    exp123_new = run_exp123_regime()
    exp130_new = run_exp130_regime()

    # Deltas
    b123 = exp123_baseline["full_period"]
    n123 = exp123_new["v4_full"]
    delta123 = {
        "sharpe_delta": n123["sharpe"] - b123["sharpe"],
        "cagr_delta_pp": (n123["cagr"] - b123["cagr"]) * 100,
        "max_dd_delta_pp": (n123["max_dd"] - b123["max_dd"]) * 100,
    }
    b130 = exp130_baseline["v4_hedged"]["full"]
    n130 = exp130_new["v4_hedged"]["full"]
    delta130 = {
        "sharpe_delta": n130["sharpe"] - b130["sharpe"],
        "cagr_delta_pp": (n130["cagr"] - b130["cagr"]) * 100,
        "max_dd_delta_pp": (n130["max_dd"] - b130["max_dd"]) * 100,
    }

    # Re-verdict
    still_robust_123 = exp123_new["verdict"] == "ROBUST" and n123["sharpe"] > 1.5
    survivable_130 = abs(n130["max_dd"]) < 0.25

    materially_degraded_123 = (
        delta123["sharpe_delta"] < -0.5
        or abs(n123["max_dd"]) > 2 * abs(b123["max_dd"])
    )
    materially_degraded_130 = (
        delta130["sharpe_delta"] < -0.5
        or abs(n130["max_dd"]) > 2 * abs(b130["max_dd"])
    )

    results = {
        "generated": datetime.now().isoformat(),
        "exp123": {
            "baseline": {
                "sharpe": b123["sharpe"], "cagr": b123["cagr"],
                "max_dd": b123["max_dd"], "verdict": exp123_baseline["verdict"],
            },
            "regime_conditioned": {
                "sharpe": n123["sharpe"], "cagr": n123["cagr"],
                "max_dd": n123["max_dd"], "verdict": exp123_new["verdict"],
                "years_positive": exp123_new["years_positive"],
                "years_total": exp123_new["years_total"],
                "worst_year_sharpe": exp123_new["worst_year_sharpe"],
                "best_year_sharpe": exp123_new["best_year_sharpe"],
            },
            "delta": delta123,
            "still_robust": still_robust_123,
            "materially_degraded": materially_degraded_123,
            "diagnostics_new": exp123_new["diagnostics"],
        },
        "exp130": {
            "baseline": {
                "v4_sharpe": b130["sharpe"], "v4_cagr": b130["cagr"],
                "v4_max_dd": b130["max_dd"],
                "spy_max_dd": exp130_baseline["spy"]["full"]["max_dd"],
                "verdict": exp130_baseline["headline"]["verdict"],
            },
            "regime_conditioned": {
                "v4_sharpe": n130["sharpe"], "v4_cagr": n130["cagr"],
                "v4_max_dd": n130["max_dd"],
                "spy_max_dd": exp130_new["spy"]["full"]["max_dd"],
                "verdict": exp130_new["headline"]["verdict"],
                "pct_shallower_than_spy": exp130_new["headline"]["pct_shallower_than_spy"],
            },
            "delta": delta130,
            "survivable": survivable_130,
            "materially_degraded": materially_degraded_130,
            "diagnostics_new": exp130_new["diagnostics"],
        },
    }

    (OUT / "exp145_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp145_results.json")

    flag_line = ""
    if materially_degraded_123 or materially_degraded_130:
        flagged = []
        if materially_degraded_123:
            flagged.append("exp123")
        if materially_degraded_130:
            flagged.append("exp130")
        flag_line = (f"\n## 🚩 DEPLOYMENT-RELEVANT FLAG\n"
                     f"**Material degradation in: {', '.join(flagged)}** — Sharpe drop "
                     f">0.5 or drawdown doubled when realistic historical costs applied. "
                     f"Revisit deployment plan before relying on the original verdicts.\n")

    findings = f"""# exp145 — Re-validate exp123 + exp130 with regime-conditioned costs

**Generated**: {results['generated']}
**Cost model**: exp141 regime-conditioned (see `output/exp141_findings.md`)
{flag_line}
## Headline deltas

| Experiment | Metric | Original (fixed 3 bps/side, no comm.) | Regime-conditioned | Δ |
|---|---|---:|---:|---:|
| **exp123** (2010-2025 V4) | Sharpe | {b123['sharpe']:.2f} | {n123['sharpe']:.2f} | {delta123['sharpe_delta']:+.2f} |
| exp123 | CAGR | {b123['cagr']*100:.1f}% | {n123['cagr']*100:.1f}% | {delta123['cagr_delta_pp']:+.2f}pp |
| exp123 | Max DD | {b123['max_dd']*100:.1f}% | {n123['max_dd']*100:.1f}% | {delta123['max_dd_delta_pp']:+.2f}pp |
| **exp130** (2008 GFC) | V4 Sharpe | {b130['sharpe']:.2f} | {n130['sharpe']:.2f} | {delta130['sharpe_delta']:+.2f} |
| exp130 | V4 CAGR | {b130['cagr']*100:.1f}% | {n130['cagr']*100:.1f}% | {delta130['cagr_delta_pp']:+.2f}pp |
| exp130 | V4 Max DD | {b130['max_dd']*100:.1f}% | {n130['max_dd']*100:.1f}% | {delta130['max_dd_delta_pp']:+.2f}pp |

## exp123 verdict (2010-2025)

- **Original**: {exp123_baseline['verdict']} — Sharpe {b123['sharpe']:.2f}, CAGR {b123['cagr']*100:.1f}%, DD {b123['max_dd']*100:.1f}%
- **Regime-conditioned**: {exp123_new['verdict']} — Sharpe {n123['sharpe']:.2f}, CAGR {n123['cagr']*100:.1f}%, DD {n123['max_dd']*100:.1f}%
- Years positive: {exp123_new['years_positive']}/{exp123_new['years_total']} (worst {exp123_new['worst_year_sharpe']:.2f}, best {exp123_new['best_year_sharpe']:.2f})
- Still ROBUST + Sharpe > 1.5? **{'YES' if still_robust_123 else 'NO'}**

Cost drag (regime model, full 15yr window):
- Long sleeve rebalances: {exp123_new['n_rebalances']}
- Hedge total spread+slippage drag: {exp123_new['diagnostics']['total_spread_slippage_drag_bps']:.0f} bps cumulative
- Hedge total commission drag:     {exp123_new['diagnostics']['total_commission_drag_bps']:.0f} bps cumulative

## exp130 verdict (2008 GFC)

- **Original**: {exp130_baseline['headline']['verdict']} — V4 DD {b130['max_dd']*100:.1f}% vs SPY DD {exp130_baseline['spy']['full']['max_dd']*100:.1f}%
- **Regime-conditioned**: {exp130_new['headline']['verdict']} — V4 DD {n130['max_dd']*100:.1f}% vs SPY DD {exp130_new['spy']['full']['max_dd']*100:.1f}%
- DD shallower than SPY by {exp130_new['headline']['pct_shallower_than_spy']*100:.0f}% (regime), vs {exp130_baseline['headline']['pct_shallower_than_spy']*100:.0f}% (original)
- Strategy DD survivable (< -25%)? **{'YES' if survivable_130 else 'NO'}**

Cost drag (regime model, 2007-10 → 2009-06):
- Long sleeve drag included in port stream
- Hedge total spread+slippage drag: {exp130_new['diagnostics']['total_spread_slippage_drag_bps']:.0f} bps cumulative
- Hedge total commission drag:     {exp130_new['diagnostics']['total_commission_drag_bps']:.0f} bps cumulative

## Implications for deployment plan

- exp123 sat in regimes 2011-2019 (7 bps/side + $4 comm) and 2019.10+ (4 bps/side + $0).
  Cost step from 3 → 5-6 bps avg per side adds a few bps per monthly rebalance — modest
  drag on a low-turnover, monthly-rebalanced strategy. Sharpe is expected to slip somewhat
  but stay well above 1.5 unless commission impact at small NAV ($100k assumption) is severe.
- exp130 sat entirely in the 2006-2011 regime (3 bps slippage + 7 bps spread + $5 comm).
  Per-side cost roughly **3× higher** than original assumption. Most of the drag falls on
  the hedge (which adjusts each month-start as β shifts) and the long-sleeve monthly rebal.
- If exp130's V4 DD now exceeds -20% the "crash robustness" narrative weakens; if it stays
  under -25%, the deployment case survives but is less rosy than originally pitched.

## Caveats

- Both replicas use $100k NAV as the commission base. For larger NAVs commission is a
  smaller fraction; for smaller NAVs (or rapid drawdowns in exp130) it grows materially.
  Real production sizing matters for the per-trade-commission impact.
- The 2006-2011 regime values are calibrated to *typical* large-cap conditions. Spreads in
  2008-Q4 spiked to 2-3× regime average; exp141 explicitly flags this as an unmodeled risk
  for crash-period studies. **exp130's drag here is therefore likely a LOWER bound**.
- All other strategy logic (universe, signal cache, beta window, VIX threshold, hedge
  ratios) is identical to the original scripts.
"""

    (OUT / "exp145_findings.md").write_text(findings, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp145_findings.md")

    print(f"\n=== exp145 ===")
    print(f"exp123: {b123['sharpe']:.2f} -> {n123['sharpe']:.2f} Sharpe "
          f"({delta123['sharpe_delta']:+.2f}); verdict {exp123_new['verdict']}")
    print(f"exp130: V4 DD {b130['max_dd']*100:.1f}% -> {n130['max_dd']*100:.1f}% "
          f"({delta130['max_dd_delta_pp']:+.2f}pp); verdict {exp130_new['headline']['verdict']}")
    if materially_degraded_123 or materially_degraded_130:
        print("FLAG: material degradation — see findings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
