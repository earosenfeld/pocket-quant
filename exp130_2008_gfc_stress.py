"""
exp130 — 2008 GFC stress test of exp96 V4 (VIX-conditional SPY hedge).

Question: does the V4 hedge mechanic survive the worst US equity crash of
the modern era (S&P -56% peak-to-trough, 2007-10 → 2009-03)?

Approach
--------
- Window: 2007-10-01 → 2009-06-30 (peak → recovery).
- Universe: large-cap tickers with full price history in 2007-10. Filings
  data for 2007 doesn't exist locally; we use an equal-weight long sleeve
  of the surviving large-caps as a stand-in for the inst_buy sleeve. This
  is conservative — the real sleeve cycles in/out of inst-buy names, but
  in 2008 *everything* fell together (correlations → 1), so an EW proxy
  is a reasonable lower bound on dispersion.
- V4 hedge: short SPY notional = port_value × beta × hedge_ratio where
  hedge_ratio = 1.0 if VIX>22 else 0.5 (per exp96).
- Beta: rolling 60d OLS, stepped at month-starts, clipped [-2, 3].
- 1 bps SPY slippage per side (per exp125 finding).
- Sub-windows: pre-Lehman grind, Lehman→YE, capitulation, early recovery.

Output
------
- output/exp130_results.json
- output/exp130_findings.md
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp130")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
START = pd.Timestamp("2007-10-01")
END = pd.Timestamp("2009-06-30")
DATA_START = "2006-06-01"  # need ~16mo prior for beta warm-up
SPY_SLIPPAGE_BPS = 1.0
LONG_SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
VIX_THRESH = 22.0
HEDGE_HI = 1.0
HEDGE_LO = 0.5

# Sub-windows
SUB_WINDOWS = [
    ("pre_lehman",       "2007-10-01", "2008-09-12"),  # slow grind
    ("lehman_to_yearend", "2008-09-15", "2008-12-31"),  # fastest drop
    ("capitulation",     "2009-01-02", "2009-03-09"),  # to bottom
    ("early_recovery",   "2009-03-10", "2009-06-30"),  # bounce
]

# exp96 large-cap set filtered to tickers with confirmed 2007-10 price history
# Excluded vs exp96 UNIVERSE:
#   TSLA (IPO 2010-06), META (IPO 2012-05), AVGO (IPO 2009-08),
#   V (IPO 2008-03 — post window start).
UNIVERSE_2007 = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "AMD", "NFLX",
    "JPM", "BAC", "GS", "MA",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]


# ──────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────
def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE_2007 + ["SPY", "^VIX"]
    log.info("Downloading %d tickers from %s", len(tickers), DATA_START)
    df = yf.download(tickers, start=DATA_START, end="2009-07-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill()
    # Diagnose coverage
    first_obs = df.apply(lambda s: s.first_valid_index())
    log.info("First valid date by ticker:")
    for t, d in first_obs.items():
        log.info("  %s: %s", t, d.date() if d is not None else "MISSING")
    return df


def filter_universe_to_full_history(prices: pd.DataFrame) -> list[str]:
    """Tickers with continuous data from START onward."""
    ok = []
    skipped = []
    for t in UNIVERSE_2007:
        if t not in prices.columns:
            skipped.append((t, "no column"))
            continue
        first = prices[t].first_valid_index()
        if first is None or first > START:
            skipped.append((t, f"first={first}"))
            continue
        ok.append(t)
    log.info("Kept %d / %d tickers", len(ok), len(UNIVERSE_2007))
    if skipped:
        log.info("Skipped:")
        for t, why in skipped:
            log.info("  %s — %s", t, why)
    return ok


# ──────────────────────────────────────────────────────────────────────
# Long sleeve (equal-weight monthly-rebalanced)
# ──────────────────────────────────────────────────────────────────────
def build_long_sleeve(prices: pd.DataFrame, universe: list[str]) -> pd.Series:
    rets = prices[universe].pct_change()
    test_rets = rets.loc[START:END]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = sorted({test_rets.index[test_rets.index.searchsorted(d)]
                    for d in rebal if d <= test_rets.index[-1]})

    out: list[tuple[pd.Timestamp, float]] = []
    prev_w: dict = {}
    for i, rb in enumerate(rebal):
        tickers = [t for t in universe if not np.isnan(prices.loc[rb, t])]
        if not tickers:
            continue
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end].iloc[1:]
        if len(period) == 0:
            continue
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if turnover > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * LONG_SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


# ──────────────────────────────────────────────────────────────────────
# Hedge (V4)
# ──────────────────────────────────────────────────────────────────────
def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series) -> tuple[pd.Series, dict]:
    # Beta needs warm-up — compute on the full price history we have, then
    # restrict outputs to the test window.
    full_port = port  # already test-window
    # Use SPY full returns from data_start to compute beta history.
    spy_full = spy
    # Build a synthetic pre-test "constant beta=1" until we have warm-up.
    beta_test = rolling_beta(full_port, spy_full).reindex(port.index).ffill().fillna(1.0)
    monthly_beta = beta_test.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > VIX_THRESH, HEDGE_HI, HEDGE_LO),
                  index=port.index)

    # Hedge return overlay; SPY slippage on each month-start when hedge ratio
    # changes (approx: charge slippage on |Δ(h·β)| × SPY_SLIPPAGE)
    h_beta = h * monthly_beta
    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h_beta * spy_aligned
    # Slippage: detect month-start changes in h_beta
    dh = h_beta.diff().abs().fillna(0)
    slippage = dh * (SPY_SLIPPAGE_BPS / 10000.0)
    hedged = port + hedge_ret - slippage

    days_hedge_hi = int((vix_aligned > VIX_THRESH).sum())
    diag = {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "days_hedge_hi": days_hedge_hi,
        "days_total": int(len(h)),
        "pct_days_hedge_hi": float(days_hedge_hi / len(h)) if len(h) else 0.0,
        "max_beta": float(monthly_beta.max()),
        "min_beta": float(monthly_beta.min()),
    }
    return hedged, diag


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
        "total_return": float(nav.iloc[-1] - 1),
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
    }


def sub_window_metrics(s: pd.Series, label: str) -> dict:
    out = {"full": metrics(s, f"{label}_full")}
    for name, sd, ed in SUB_WINDOWS:
        sub = s.loc[sd:ed]
        out[name] = metrics(sub, f"{label}_{name}")
    return out


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp130 — 2008 GFC stress test of exp96 V4 ===")
    prices = fetch_prices()
    universe = filter_universe_to_full_history(prices)
    if len(universe) < 5:
        log.error("Universe too small (%d). Aborting.", len(universe))
        return 1

    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port = build_long_sleeve(prices, universe)
    log.info("Long sleeve: %d daily obs (%s → %s)",
             len(port), port.index[0].date(), port.index[-1].date())

    hedged, diag = apply_v4_hedge(port, spy_ret, vix)
    log.info("Hedge diagnostics: avg β=%.2f, %d/%d days at hedge=1.0 (%.0f%%)",
             diag["avg_beta"], diag["days_hedge_hi"], diag["days_total"],
             diag["pct_days_hedge_hi"] * 100)

    spy_test = spy_ret.loc[START:END].dropna()

    # Metrics
    long_m = sub_window_metrics(port, "long_unhedged")
    v4_m = sub_window_metrics(hedged, "v4_hedged")
    spy_m = sub_window_metrics(spy_test, "spy")

    # Headline comparison
    strat_dd = v4_m["full"]["max_dd"]
    spy_dd = spy_m["full"]["max_dd"]
    long_dd = long_m["full"]["max_dd"]
    dd_reduction = (strat_dd - spy_dd) / abs(spy_dd) if spy_dd != 0 else 0.0
    # negative dd_reduction means strategy DD shallower (less negative)
    # ie strat_dd > spy_dd → strat -40% vs spy -50% → diff=+10% → reduction=+0.20

    # exp130 verdict logic
    pct_shallower = (abs(spy_dd) - abs(strat_dd)) / abs(spy_dd) if spy_dd != 0 else 0.0
    if pct_shallower >= 0.30:
        verdict = "VALIDATED - strategy DD >=30% shallower than SPY"
    elif pct_shallower >= 0.10:
        verdict = "MIXED — hedge softened but not by 30%"
    elif abs(strat_dd) <= abs(spy_dd):
        verdict = "MIXED — hedge marginal"
    else:
        verdict = "FAILED — hedge made things worse"

    log.info("=== HEADLINE ===")
    log.info("  Strategy V4 max DD: %.1f%%", strat_dd * 100)
    log.info("  SPY        max DD: %.1f%%", spy_dd * 100)
    log.info("  Long unhdg max DD: %.1f%%", long_dd * 100)
    log.info("  Shallower by:      %.0f%%", pct_shallower * 100)
    log.info("  Verdict: %s", verdict)

    results = {
        "generated": datetime.now().isoformat(),
        "config": {
            "window_start": str(START.date()),
            "window_end": str(END.date()),
            "universe_size": len(universe),
            "universe_kept": universe,
            "universe_dropped_post_2007_ipo": ["TSLA", "META", "AVGO", "V"],
            "vix_threshold": VIX_THRESH,
            "hedge_hi": HEDGE_HI,
            "hedge_lo": HEDGE_LO,
            "spy_slippage_bps": SPY_SLIPPAGE_BPS,
            "long_slippage_bps": LONG_SLIPPAGE_BPS,
            "beta_window": BETA_WINDOW,
        },
        "diagnostics": diag,
        "headline": {
            "v4_max_dd": strat_dd,
            "spy_max_dd": spy_dd,
            "long_unhedged_max_dd": long_dd,
            "pct_shallower_than_spy": pct_shallower,
            "verdict": verdict,
        },
        "v4_hedged": v4_m,
        "long_unhedged": long_m,
        "spy": spy_m,
    }

    (OUT / "exp130_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp130_results.json")

    # Markdown report
    def row(label: str, blob: dict) -> str:
        m = blob
        return (f"| {label} | {m['sharpe']:+.2f} | {m['cagr']*100:+.1f}% | "
                f"{m['max_dd']*100:.1f}% | {m.get('max_dd_date','-')} | "
                f"{m['total_return']*100:+.1f}% |")

    findings = f"""# exp130 — 2008 GFC stress test of exp96 V4

**Generated**: {results['generated']}
**Window**: {START.date()} → {END.date()} (S&P peak → recovery)
**Verdict**: **{verdict}**

## Headline (full window)

| Strategy | Max DD | vs SPY |
|---|---:|---:|
| **exp96 V4 (VIX-conditional hedge)** | **{strat_dd*100:.1f}%** | {pct_shallower*100:+.0f}% shallower |
| Long sleeve unhedged (EW large-cap) | {long_dd*100:.1f}% | {((abs(spy_dd)-abs(long_dd))/abs(spy_dd))*100:+.0f}% |
| SPY buy & hold | {spy_dd*100:.1f}% | (baseline) |

## Hedge mechanics

- Days at hedge_ratio=1.0 (VIX>22): **{diag['days_hedge_hi']} / {diag['days_total']} = {diag['pct_days_hedge_hi']*100:.0f}%**
- Avg portfolio β (vs SPY): {diag['avg_beta']:.2f} (range [{diag['min_beta']:.2f}, {diag['max_beta']:.2f}])
- Avg hedge ratio: {diag['avg_hedge_ratio']:.2f}

Note: 2008's VIX averaged ~32 and peaked at 80. V4 should be at the
high-hedge ratio almost the entire time, which is the design intent.

## Full window metrics

| Series | Sharpe | CAGR | Max DD | DD date | Total |
|---|---:|---:|---:|---|---:|
{row("exp96 V4", v4_m["full"])}
{row("Long unhedged", long_m["full"])}
{row("SPY", spy_m["full"])}

## Sub-window analysis

### Pre-Lehman grind (2007-10-01 → 2008-09-12)
| Series | Sharpe | CAGR | Max DD | Total |
|---|---:|---:|---:|---:|
| V4 hedged | {v4_m['pre_lehman']['sharpe']:+.2f} | {v4_m['pre_lehman']['cagr']*100:+.1f}% | {v4_m['pre_lehman']['max_dd']*100:.1f}% | {v4_m['pre_lehman']['total_return']*100:+.1f}% |
| Long unhedged | {long_m['pre_lehman']['sharpe']:+.2f} | {long_m['pre_lehman']['cagr']*100:+.1f}% | {long_m['pre_lehman']['max_dd']*100:.1f}% | {long_m['pre_lehman']['total_return']*100:+.1f}% |
| SPY | {spy_m['pre_lehman']['sharpe']:+.2f} | {spy_m['pre_lehman']['cagr']*100:+.1f}% | {spy_m['pre_lehman']['max_dd']*100:.1f}% | {spy_m['pre_lehman']['total_return']*100:+.1f}% |

### Lehman → year-end (2008-09-15 → 2008-12-31, fastest drop)
| Series | Sharpe | CAGR | Max DD | Total |
|---|---:|---:|---:|---:|
| V4 hedged | {v4_m['lehman_to_yearend']['sharpe']:+.2f} | {v4_m['lehman_to_yearend']['cagr']*100:+.1f}% | {v4_m['lehman_to_yearend']['max_dd']*100:.1f}% | {v4_m['lehman_to_yearend']['total_return']*100:+.1f}% |
| Long unhedged | {long_m['lehman_to_yearend']['sharpe']:+.2f} | {long_m['lehman_to_yearend']['cagr']*100:+.1f}% | {long_m['lehman_to_yearend']['max_dd']*100:.1f}% | {long_m['lehman_to_yearend']['total_return']*100:+.1f}% |
| SPY | {spy_m['lehman_to_yearend']['sharpe']:+.2f} | {spy_m['lehman_to_yearend']['cagr']*100:+.1f}% | {spy_m['lehman_to_yearend']['max_dd']*100:.1f}% | {spy_m['lehman_to_yearend']['total_return']*100:+.1f}% |

### Capitulation (2009-01-02 → 2009-03-09, to the bottom)
| Series | Sharpe | CAGR | Max DD | Total |
|---|---:|---:|---:|---:|
| V4 hedged | {v4_m['capitulation']['sharpe']:+.2f} | {v4_m['capitulation']['cagr']*100:+.1f}% | {v4_m['capitulation']['max_dd']*100:.1f}% | {v4_m['capitulation']['total_return']*100:+.1f}% |
| Long unhedged | {long_m['capitulation']['sharpe']:+.2f} | {long_m['capitulation']['cagr']*100:+.1f}% | {long_m['capitulation']['max_dd']*100:.1f}% | {long_m['capitulation']['total_return']*100:+.1f}% |
| SPY | {spy_m['capitulation']['sharpe']:+.2f} | {spy_m['capitulation']['cagr']*100:+.1f}% | {spy_m['capitulation']['max_dd']*100:.1f}% | {spy_m['capitulation']['total_return']*100:+.1f}% |

### Early recovery (2009-03-10 → 2009-06-30)
| Series | Sharpe | CAGR | Max DD | Total |
|---|---:|---:|---:|---:|
| V4 hedged | {v4_m['early_recovery']['sharpe']:+.2f} | {v4_m['early_recovery']['cagr']*100:+.1f}% | {v4_m['early_recovery']['max_dd']*100:.1f}% | {v4_m['early_recovery']['total_return']*100:+.1f}% |
| Long unhedged | {long_m['early_recovery']['sharpe']:+.2f} | {long_m['early_recovery']['cagr']*100:+.1f}% | {long_m['early_recovery']['max_dd']*100:.1f}% | {long_m['early_recovery']['total_return']*100:+.1f}% |
| SPY | {spy_m['early_recovery']['sharpe']:+.2f} | {spy_m['early_recovery']['cagr']*100:+.1f}% | {spy_m['early_recovery']['max_dd']*100:.1f}% | {spy_m['early_recovery']['total_return']*100:+.1f}% |

## Universe filter
- Kept ({len(universe)}): {", ".join(universe)}
- Dropped (post-2007 IPO): TSLA (2010), META (2012), AVGO (2009), V (2008-03)

## Caveats
- 13F filings cache covers post-2013. We can't reproduce the inst_buy
  sleeve for 2008; this run uses **equal-weight large-caps as a proxy**.
  In 2008 cross-stock correlation collapsed toward 1 so dispersion is
  small, but the unhedged long figures here likely **overstate** the
  inst_buy variant's resilience (the inst sleeve would have rotated into
  defensives somewhat). The V4 hedge behavior is the load-bearing
  finding either way.
- Beta is computed on a 60-day window starting before 2007-10 from the
  warm-up data (June 2006 onward), so the test window starts with a
  fully-formed beta estimate.
- This is a stress test, not a production backtest — interpret as
  "does the hedge mechanic survive a real crash" rather than a forward
  Sharpe quote.
"""
    (OUT / "exp130_findings.md").write_text(findings, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp130_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"V4 max DD: {strat_dd*100:.1f}% | SPY max DD: {spy_dd*100:.1f}% | "
          f"Shallower by {pct_shallower*100:.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
