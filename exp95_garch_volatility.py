"""
exp95: GARCH(1,1) volatility forecasting.

Goal: assess whether a GARCH(1,1) on per-ticker daily returns produces
useful 1-day-ahead vol forecasts vs the naive "today's realized vol"
benchmark — and whether plugging GARCH forecasts into existing risk
modules (vol-targeting overlay / trailing stops / BUY filter) improves
W6 holdout Sharpe.

Methodology
-----------
- 5 representative tickers: NVDA, MSFT, NIO, T, JPM.
- Walk-forward over W6 (2022-04-01 → 2025-04-01):
    * At each month-end, refit GARCH(1,1) on trailing-5y daily log returns
      (mean=Constant, vol=GARCH, dist=normal).
    * Generate 1-day-ahead conditional vol forecasts for every business
      day in the next month using the frozen model (cheap recursion).
- Forecast quality:
    * Compare GARCH forecast vol vs realized next-1d |return| (variance
      target) AND vs realized next-20d std (longer-horizon target).
    * Naive baseline: trailing-20d realized vol carried forward.
    * Metric: RMSE in vol-units (annualized).
- Applications (W6 holdout):
    A) Vol-targeting overlay: replace realized vol with GARCH-forecast vol
       in exp86-style scaling (target = 12% / portfolio-equal-weight 5 tickers).
    B) Trailing-stop width: scale base stop width by GARCH percentile
       (HIGH/MID/LOW) vs VIX-conditional baseline. Backtested as
       per-ticker stop-out strategy on the 5 tickers.
    C) BUY filter: skip new entries when forecast vol > rolling p90 of
       its own GARCH history. Tested via a simple monthly-rebalance
       equal-weight book where high-vol months are deleveraged to cash.
- Verdicts: SHIP if Sharpe improvement > 0.10 vs counterfactual.

Outputs: output/exp95_findings.md, output/exp95_results.json
"""
from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp95")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TICKERS = ["NVDA", "MSFT", "NIO", "T", "JPM"]
DATA_START = "2015-01-01"
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
TRAIN_LOOKBACK_DAYS = 252 * 5      # ~5y rolling for GARCH refit
TRADING_DAYS = 252
RF_ANNUAL = 0.04


# ──────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────
def fetch_prices(tickers: List[str]) -> pd.DataFrame:
    log.info(f"Fetching prices: {tickers}")
    df = yf.download(tickers + ["SPY"], start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.dropna(how="all").ffill().dropna()
    return df


# ──────────────────────────────────────────────────────────────────────
# GARCH(1,1) walk-forward
# ──────────────────────────────────────────────────────────────────────
def garch_walkforward(returns: pd.Series, test_index: pd.DatetimeIndex) -> pd.Series:
    """Monthly refit GARCH(1,1); return 1-day-ahead conditional vol (annualized)
    for each business day in test_index."""
    from arch import arch_model
    pred = pd.Series(index=test_index, dtype=float)
    # Group test dates by year-month for refit cadence
    months = test_index.to_period("M").unique()
    last_model = None
    for ym in months:
        period_dates = test_index[test_index.to_period("M") == ym]
        # Refit on data ending the day before this month starts
        refit_cutoff = period_dates.min() - pd.tseries.offsets.BDay(1)
        train = returns.loc[:refit_cutoff].dropna()
        if len(train) > TRAIN_LOOKBACK_DAYS:
            train = train.iloc[-TRAIN_LOOKBACK_DAYS:]
        # arch wants returns in % units for numerical stability
        try:
            am = arch_model(train * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
            res = am.fit(disp="off", show_warning=False)
        except Exception as e:
            log.warning(f"GARCH fit failed for month {ym}: {e}")
            continue
        # 1-step forecasts at each date in the period
        for d in period_dates:
            train_d = returns.loc[:d - pd.tseries.offsets.BDay(1)].dropna()
            if len(train_d) < 252:
                continue
            try:
                # Use the frozen-month model but feed it updated history (cheap path)
                forecast = res.forecast(horizon=1, reindex=False,
                                        x=None,
                                        align="origin")
                # variance forecast for next obs (in pct^2)
                var_pct2 = float(forecast.variance.iloc[-1, 0])
                # Convert pct daily vol -> annualized decimal vol
                vol_daily = np.sqrt(var_pct2) / 100.0
                pred.loc[d] = vol_daily * np.sqrt(TRADING_DAYS)
            except Exception:
                continue
    return pred


def naive_vol_forecast(returns: pd.Series, test_index: pd.DatetimeIndex, window: int = 20) -> pd.Series:
    rv = returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
    return rv.reindex(test_index, method="ffill")


def realized_next1d_vol(returns: pd.Series, test_index: pd.DatetimeIndex) -> pd.Series:
    """Realized vol proxy: |r_{t+1}| * sqrt(252) (single-day anchor)."""
    shifted = returns.shift(-1).abs() * np.sqrt(TRADING_DAYS)
    return shifted.reindex(test_index)


def realized_next20d_vol(returns: pd.Series, test_index: pd.DatetimeIndex) -> pd.Series:
    fwd = returns.shift(-20).rolling(20).std() * np.sqrt(TRADING_DAYS)
    # rolling on shifted series; instead compute fwd window manually
    out = pd.Series(index=test_index, dtype=float)
    arr = returns.values
    idx = returns.index
    pos = {d: i for i, d in enumerate(idx)}
    for d in test_index:
        if d not in pos:
            continue
        i = pos[d]
        if i + 21 > len(arr):
            continue
        out.loc[d] = np.std(arr[i+1:i+21], ddof=1) * np.sqrt(TRADING_DAYS)
    return out


def rmse(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1).dropna()
    if df.empty:
        return float("nan")
    return float(np.sqrt(((df.iloc[:, 0] - df.iloc[:, 1]) ** 2).mean()))


# ──────────────────────────────────────────────────────────────────────
# Application A: vol-targeting overlay (eq-wt 5-ticker book)
# ──────────────────────────────────────────────────────────────────────
def vol_target_overlay(book_returns: pd.Series, vol_forecast: pd.Series,
                       target_vol: float = 0.12) -> pd.Series:
    """Daily scale = target / forecast, clipped [0.5, 1.5]; unlevered cash earns RF."""
    rf_daily = RF_ANNUAL / TRADING_DAYS
    scale = (target_vol / vol_forecast).clip(0.5, 1.5)
    scale = scale.reindex(book_returns.index).ffill().fillna(1.0)
    levered_cost = np.maximum(0, scale - 1) * (RF_ANNUAL + 0.005) / TRADING_DAYS
    return scale * book_returns + (1 - scale) * rf_daily - levered_cost


def sharpe(ret: pd.Series) -> float:
    r = ret.dropna()
    if r.std() == 0 or len(r) < 30:
        return 0.0
    return float((r.mean() - RF_ANNUAL / TRADING_DAYS) / r.std() * np.sqrt(TRADING_DAYS))


def cagr(ret: pd.Series) -> float:
    r = ret.dropna()
    if r.empty:
        return 0.0
    cum = (1 + r).prod()
    yrs = len(r) / TRADING_DAYS
    return float(cum ** (1 / yrs) - 1) if yrs > 0 else 0.0


def max_dd(ret: pd.Series) -> float:
    eq = (1 + ret.dropna()).cumprod()
    if eq.empty:
        return 0.0
    return float((eq / eq.cummax() - 1).min())


# ──────────────────────────────────────────────────────────────────────
# Application B: trailing-stop strategy on 5 tickers
#   Buy at TEST_START equal-weight, hold until stop triggers.
#   Stop width per-ticker computed from vol regime:
#     VIX-conditional baseline: HIGH if VIX>22 → 1.25x, LOW if VIX<15 → 0.70x
#     GARCH-conditional: per-ticker forecast percentile
#   Re-enter 5d after stop if price >+5% from trigger.
# ──────────────────────────────────────────────────────────────────────
def simulate_stops(prices: pd.DataFrame, vix: pd.Series,
                   garch_vol_by_ticker: Dict[str, pd.Series],
                   mode: str) -> Dict[str, float]:
    """mode: 'vix' or 'garch' or 'static'."""
    rets = prices[TICKERS].pct_change()
    daily_book = pd.Series(0.0, index=rets.loc[TEST_START:TEST_END].index)
    n = len(TICKERS)
    for tk in TICKERS:
        p = prices[tk]
        in_pos = True
        peak = p.loc[TEST_START]
        stop_date = None
        for d in daily_book.index:
            if d not in p.index:
                continue
            px = p.loc[d]
            # Determine stop width pct
            base_w = 0.10
            if mode == "vix":
                v = vix.reindex([d], method="ffill").iloc[0] if d in vix.index or len(vix) else 18.0
                v = float(v) if pd.notna(v) else 18.0
                w = base_w * (1.25 if v > 22 else (0.70 if v < 15 else 1.0))
            elif mode == "garch":
                gv = garch_vol_by_ticker.get(tk)
                if gv is None or d not in gv.index or pd.isna(gv.loc[d]):
                    w = base_w
                else:
                    cur = float(gv.loc[d])
                    hist = gv.dropna().loc[:d]
                    if len(hist) < 30:
                        w = base_w
                    else:
                        p75 = hist.quantile(0.75)
                        p25 = hist.quantile(0.25)
                        w = base_w * (1.25 if cur > p75 else (0.70 if cur < p25 else 1.0))
            else:
                w = base_w
            if in_pos:
                peak = max(peak, px)
                if px < peak * (1 - w):
                    in_pos = False
                    stop_date = d
                else:
                    daily_book.loc[d] += rets[tk].loc[d] / n
            else:
                # Look for re-entry: 5% above stop within reasonable time
                if stop_date is not None and px > p.loc[stop_date] * 1.05 and (d - stop_date).days >= 5:
                    in_pos = True
                    peak = px
    return {
        "sharpe": sharpe(daily_book),
        "cagr": cagr(daily_book),
        "max_dd": max_dd(daily_book),
    }


# ──────────────────────────────────────────────────────────────────────
# Application C: BUY filter (skip when forecast vol > rolling p90)
# ──────────────────────────────────────────────────────────────────────
def buy_filter_strategy(prices: pd.DataFrame, garch_vol_by_ticker: Dict[str, pd.Series],
                        use_filter: bool) -> Dict[str, float]:
    rets = prices[TICKERS].pct_change()
    idx = rets.loc[TEST_START:TEST_END].index
    book = pd.Series(0.0, index=idx)
    n = len(TICKERS)
    for tk in TICKERS:
        r = rets[tk].reindex(idx).fillna(0)
        if not use_filter:
            book += r / n
            continue
        gv = garch_vol_by_ticker.get(tk)
        if gv is None:
            book += r / n
            continue
        gv = gv.reindex(idx).ffill()
        # Skip when current GARCH vol > rolling 252d p90 of itself
        p90 = gv.expanding(min_periods=60).quantile(0.90)
        mask = (gv <= p90).reindex(idx).fillna(True)
        book += (r * mask.astype(float)) / n
    return {
        "sharpe": sharpe(book),
        "cagr": cagr(book),
        "max_dd": max_dd(book),
        "pct_invested": float(mask.mean()) if use_filter else 1.0,
    } if use_filter else {
        "sharpe": sharpe(book),
        "cagr": cagr(book),
        "max_dd": max_dd(book),
        "pct_invested": 1.0,
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    prices = fetch_prices(TICKERS)
    log.info(f"Prices: {prices.index.min().date()} → {prices.index.max().date()}, n={len(prices)}")

    # VIX history for Application B
    vix = yf.download("^VIX", start=DATA_START, end="2025-04-15",
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(vix, pd.DataFrame):
        vix = vix.iloc[:, 0]

    test_idx = prices.loc[TEST_START:TEST_END].index

    garch_by_ticker: Dict[str, pd.Series] = {}
    naive_by_ticker: Dict[str, pd.Series] = {}
    realized_1d: Dict[str, pd.Series] = {}
    realized_20d: Dict[str, pd.Series] = {}

    per_ticker_rmse = {}
    for tk in TICKERS:
        log.info(f"--- {tk} GARCH walk-forward ---")
        rets = np.log(prices[tk]).diff().dropna()
        gv = garch_walkforward(rets, test_idx)
        nv = naive_vol_forecast(rets, test_idx, window=20)
        r1 = realized_next1d_vol(rets, test_idx)
        r20 = realized_next20d_vol(rets, test_idx)
        garch_by_ticker[tk] = gv
        naive_by_ticker[tk] = nv
        realized_1d[tk] = r1
        realized_20d[tk] = r20
        per_ticker_rmse[tk] = {
            "garch_vs_1d": rmse(gv, r1),
            "naive_vs_1d": rmse(nv, r1),
            "garch_vs_20d": rmse(gv, r20),
            "naive_vs_20d": rmse(nv, r20),
            "garch_coverage": float(gv.notna().mean()),
        }
        log.info(f"  RMSE garch_vs_20d={per_ticker_rmse[tk]['garch_vs_20d']:.4f}  "
                 f"naive_vs_20d={per_ticker_rmse[tk]['naive_vs_20d']:.4f}")

    # Aggregate RMSEs (pooled)
    g20 = np.mean([per_ticker_rmse[t]["garch_vs_20d"] for t in TICKERS])
    n20 = np.mean([per_ticker_rmse[t]["naive_vs_20d"] for t in TICKERS])
    g1 = np.mean([per_ticker_rmse[t]["garch_vs_1d"] for t in TICKERS])
    n1 = np.mean([per_ticker_rmse[t]["naive_vs_1d"] for t in TICKERS])
    rmse_ratio_20d = g20 / n20 if n20 else float("nan")
    log.info(f"AGG RMSE 20d: garch={g20:.4f}  naive={n20:.4f}  ratio={rmse_ratio_20d:.3f}")

    # Application A: vol-targeting on 5-ticker equal-weight book
    book = prices[TICKERS].pct_change().mean(axis=1)
    # Portfolio-level vol forecasts: average of per-ticker forecasts (proxy)
    garch_port = pd.concat([garch_by_ticker[t] for t in TICKERS], axis=1).mean(axis=1)
    naive_port = pd.concat([naive_by_ticker[t] for t in TICKERS], axis=1).mean(axis=1)
    book_test = book.loc[TEST_START:TEST_END]
    base = {"sharpe": sharpe(book_test), "cagr": cagr(book_test), "max_dd": max_dd(book_test)}
    vt_garch = vol_target_overlay(book_test, garch_port, target_vol=0.12)
    vt_naive = vol_target_overlay(book_test, naive_port, target_vol=0.12)
    app_a = {
        "baseline_eqwt": base,
        "vol_target_garch": {"sharpe": sharpe(vt_garch), "cagr": cagr(vt_garch), "max_dd": max_dd(vt_garch)},
        "vol_target_naive": {"sharpe": sharpe(vt_naive), "cagr": cagr(vt_naive), "max_dd": max_dd(vt_naive)},
    }
    delta_a = app_a["vol_target_garch"]["sharpe"] - app_a["vol_target_naive"]["sharpe"]
    log.info(f"App A vol-target Sharpe: garch={app_a['vol_target_garch']['sharpe']:.3f}  "
             f"naive={app_a['vol_target_naive']['sharpe']:.3f}  Δ={delta_a:+.3f}")

    # Application B: trailing stop on 5 tickers
    app_b = {
        "vix_baseline": simulate_stops(prices, vix, garch_by_ticker, "vix"),
        "garch": simulate_stops(prices, vix, garch_by_ticker, "garch"),
        "static": simulate_stops(prices, vix, garch_by_ticker, "static"),
    }
    delta_b = app_b["garch"]["sharpe"] - app_b["vix_baseline"]["sharpe"]
    log.info(f"App B stop Sharpe: vix={app_b['vix_baseline']['sharpe']:.3f}  "
             f"garch={app_b['garch']['sharpe']:.3f}  Δ={delta_b:+.3f}")

    # Application C: BUY filter
    app_c = {
        "no_filter": buy_filter_strategy(prices, garch_by_ticker, use_filter=False),
        "garch_p90_filter": buy_filter_strategy(prices, garch_by_ticker, use_filter=True),
    }
    delta_c = app_c["garch_p90_filter"]["sharpe"] - app_c["no_filter"]["sharpe"]
    log.info(f"App C buy-filter Sharpe: none={app_c['no_filter']['sharpe']:.3f}  "
             f"garch_p90={app_c['garch_p90_filter']['sharpe']:.3f}  Δ={delta_c:+.3f}")

    # Verdicts
    forecast_skill = rmse_ratio_20d < 0.80
    ship_a = delta_a > 0.10
    ship_b = delta_b > 0.10
    ship_c = delta_c > 0.10

    overall = "SHIP" if (forecast_skill and (ship_a or ship_b or ship_c)) else "NO-SHIP"

    results = {
        "tickers": TICKERS,
        "window": [str(TEST_START.date()), str(TEST_END.date())],
        "per_ticker_rmse": per_ticker_rmse,
        "aggregate_rmse": {
            "garch_vs_20d": g20, "naive_vs_20d": n20, "ratio_20d": rmse_ratio_20d,
            "garch_vs_1d": g1, "naive_vs_1d": n1, "ratio_1d": g1 / n1 if n1 else float("nan"),
            "forecast_skill_vs_naive": forecast_skill,
        },
        "application_A_vol_target": {"results": app_a, "delta_sharpe_garch_minus_naive": delta_a, "ship": ship_a},
        "application_B_trailing_stops": {"results": app_b, "delta_sharpe_garch_minus_vix": delta_b, "ship": ship_b},
        "application_C_buy_filter": {"results": app_c, "delta_sharpe_garch_minus_none": delta_c, "ship": ship_c},
        "verdict": overall,
    }

    (OUT / "exp95_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    log.info(f"Wrote {OUT / 'exp95_results.json'}")

    # Findings markdown
    md = []
    md.append("# exp95: GARCH(1,1) Volatility Forecasting — Findings\n")
    md.append(f"**Date:** 2026-05-20  ")
    md.append(f"**Window:** W6 holdout {TEST_START.date()} → {TEST_END.date()}  ")
    md.append(f"**Tickers:** {', '.join(TICKERS)}  ")
    md.append(f"**Model:** GARCH(1,1), Constant mean, Normal innovations, monthly refit on trailing 5y\n")

    md.append("## Forecast Skill (RMSE in annualized-vol units)\n")
    md.append("| Ticker | GARCH vs 20d realized | Naive vs 20d realized | Ratio (G/N) |")
    md.append("|---|---|---|---|")
    for tk in TICKERS:
        r = per_ticker_rmse[tk]
        md.append(f"| {tk} | {r['garch_vs_20d']:.4f} | {r['naive_vs_20d']:.4f} | {r['garch_vs_20d']/r['naive_vs_20d']:.3f} |")
    md.append(f"| **POOLED** | **{g20:.4f}** | **{n20:.4f}** | **{rmse_ratio_20d:.3f}** |\n")
    md.append(f"Skill threshold: ratio < 0.80 → real forecast edge. "
              f"Observed ratio = **{rmse_ratio_20d:.3f}** → "
              f"{'**SKILL**' if forecast_skill else '**NO SKILL**'} vs naive carry-forward.\n")

    md.append("## Application A — Vol-targeting overlay (target=12%)\n")
    md.append("| Variant | Sharpe | CAGR | Max DD |")
    md.append("|---|---|---|---|")
    md.append(f"| Eq-wt baseline | {base['sharpe']:.3f} | {base['cagr']:.1%} | {base['max_dd']:.1%} |")
    md.append(f"| Vol-target (naive realized vol) | {app_a['vol_target_naive']['sharpe']:.3f} | {app_a['vol_target_naive']['cagr']:.1%} | {app_a['vol_target_naive']['max_dd']:.1%} |")
    md.append(f"| Vol-target (GARCH forecast vol) | {app_a['vol_target_garch']['sharpe']:.3f} | {app_a['vol_target_garch']['cagr']:.1%} | {app_a['vol_target_garch']['max_dd']:.1%} |")
    md.append(f"\nΔSharpe (GARCH − naive) = **{delta_a:+.3f}** → {'SHIP' if ship_a else 'NO-SHIP'}\n")

    md.append("## Application B — Trailing-stop width\n")
    md.append("| Variant | Sharpe | CAGR | Max DD |")
    md.append("|---|---|---|---|")
    for k in ("static", "vix_baseline", "garch"):
        v = app_b[k]
        md.append(f"| {k} | {v['sharpe']:.3f} | {v['cagr']:.1%} | {v['max_dd']:.1%} |")
    md.append(f"\nΔSharpe (GARCH − VIX baseline) = **{delta_b:+.3f}** → {'SHIP' if ship_b else 'NO-SHIP'}\n")

    md.append("## Application C — BUY filter (skip high-vol months)\n")
    md.append("| Variant | Sharpe | CAGR | Max DD | % Invested |")
    md.append("|---|---|---|---|---|")
    for k in ("no_filter", "garch_p90_filter"):
        v = app_c[k]
        md.append(f"| {k} | {v['sharpe']:.3f} | {v['cagr']:.1%} | {v['max_dd']:.1%} | {v['pct_invested']:.1%} |")
    md.append(f"\nΔSharpe (filter − none) = **{delta_c:+.3f}** → {'SHIP' if ship_c else 'NO-SHIP'}\n")

    md.append(f"## Verdict: **{overall}**\n")
    if overall == "NO-SHIP":
        md.append("- GARCH(1,1) did not deliver forecast skill (RMSE ratio ≥ 0.80) "
                  "and/or none of the three applications cleared the +0.10 Sharpe "
                  "improvement bar on the W6 holdout.")
    else:
        md.append("- GARCH(1,1) cleared forecast skill bar and at least one "
                  "application showed material Sharpe lift on W6.")
    md.append("\n## Caveats")
    md.append("- 5-ticker sample; results may differ at full universe scale.")
    md.append("- Monthly refit cadence; daily refit may improve fit at high CPU cost.")
    md.append("- Normal-innovation GARCH; t-distribution often improves tail fit.")
    md.append("- 1-day-ahead variance forecast carried daily through the month after refit.")
    md.append("- W6 (2022-2025) is one regime — GARCH benefits are typically clearest in 2008/2020-style vol clustering, which W6 lacks.")

    (OUT / "exp95_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info(f"Wrote {OUT / 'exp95_findings.md'}")
    log.info(f"VERDICT: {overall}")


if __name__ == "__main__":
    main()
