"""
exp126: Hedge ratio sweep on exp96 V4 — partial vs full vs over-hedge.

Context
-------
exp96 V4 hedges 100% of portfolio beta when VIX>22 (else 0.5 in original).
This sweep asks: across the full hedge_ratio dial — including unhedged (0.0),
partial (0.25/0.50/0.75), full (1.00), and over-hedge (1.25/1.50) — what
ratio maximizes Sharpe?

Method
------
- Standalone re-implementation of exp96 long sleeve + hedge overlay.
- VIX>22 gates whether the hedge is on; hedge_ratio sets size when on.
  hedge_ratio=0 -> never hedged (unhedged baseline).
- W6 window 2022-04-01 → 2025-04-01, monthly rebalance.
- 1 bps/side SPY hedge slippage (realistic per exp125), 3 bps/side long sleeve.
- 5 bps/yr borrow drag on hedge notional.

Verdict
-------
- peak > 1.0  -> over-hedge ships
- peak 0.75-1.0 -> confirm full hedge
- peak 0.25-0.75 -> partial hedge wins
- peak 0.0 -> UNSHIP (hedge doesn't help)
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp126")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
LONG_SLIPPAGE_BPS = 3.0
HEDGE_SLIPPAGE_BPS = 1.0   # exp125 realistic SPY hedge slippage
HEDGE_BORROW_BPS_YR = 5.0
BETA_WINDOW = 60
VIX_THRESHOLD = 22.0

HEDGE_RATIOS = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]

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
    for inst_name, periods in holdings.items():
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
    log.info("Fetching prices: %d tickers", len(tickers))
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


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
        tickers = buy_signals_for_rebalance(holdings, rb)
        tickers = [t for t in tickers if t in universe]
        if not tickers:
            tickers = universe
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"), "n": len(tickers),
                               "tickers": tickers, "turnover": float(turnover)})
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * LONG_SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_hedge_ratio(port: pd.Series, spy: pd.Series, vix: pd.Series,
                       hedge_ratio: float) -> tuple[pd.Series, dict]:
    """V4-style: hedge_ratio applied when VIX>22, else 0 (no hedge)."""
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    vix_aligned = vix.reindex(port.index).ffill()
    hedge_on = (vix_aligned > VIX_THRESHOLD).astype(float)
    h = hedge_on * hedge_ratio

    # Hedge return: short SPY × h × beta
    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h * monthly_beta * spy_aligned

    # Slippage: charged when hedge position changes (h*beta steps)
    notional = (h * monthly_beta).fillna(0)
    dn = notional.diff().abs().fillna(notional.abs().iloc[0] if len(notional) else 0)
    slip = dn * (HEDGE_SLIPPAGE_BPS / 10000.0)

    # Borrow drag: 5 bps/yr proportional to |h*beta|
    borrow_daily = notional.abs() * (HEDGE_BORROW_BPS_YR / 10000.0 / TRADING_DAYS)

    hedged = port + hedge_ret - slip - borrow_daily

    realized = pd.concat([hedged, spy_aligned], axis=1, keys=["h", "s"]).dropna()
    rb = float(realized["h"].cov(realized["s"]) / realized["s"].var()) if len(realized) > 30 else float("nan")

    pct_days_on = float(hedge_on.mean())
    diag = {
        "hedge_ratio": hedge_ratio,
        "pct_days_hedge_on": pct_days_on,
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": rb,
        "avg_hedge_notional": float(notional.abs().mean()),
        "total_slip_cost": float(slip.sum()),
        "total_borrow_cost": float(borrow_daily.sum()),
    }
    return hedged, diag


def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    s_2022 = s.loc["2022-01-01":"2022-12-31"]
    nav_22 = (1 + s_2022).cumprod() if len(s_2022) else None
    dd_2022 = float((nav_22 / nav_22.cummax() - 1).min()) if (nav_22 is not None and len(nav_22)) else float("nan")
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_2022": dd_2022,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def main() -> int:
    log.info("=== exp126 hedge ratio sweep ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d x %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))

    pre_beta = rolling_beta(port, spy_ret).dropna()
    log.info("Pre-hedge portfolio beta: mean=%.2f median=%.2f", pre_beta.mean(), pre_beta.median())

    vix_w6 = vix.loc[TEST_START:TEST_END]
    pct_high_vix = float((vix_w6 > VIX_THRESHOLD).mean())
    log.info("Pct W6 days with VIX>%.0f: %.1f%%", VIX_THRESHOLD, pct_high_vix * 100)

    sweep_results: dict = {}
    for hr in HEDGE_RATIOS:
        hedged, diag = apply_hedge_ratio(port, spy_ret, vix, hr)
        m = compute_metrics(hedged, f"hr={hr}")
        sweep_results[f"{hr:.2f}"] = {"diagnostics": diag, "metrics": m}
        log.info("hr=%.2f Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% 2022DD=%.1f%% realized_beta=%.2f",
                 hr, m["sharpe"], m["cagr"] * 100, m["max_dd"] * 100,
                 m["max_dd_2022"] * 100, diag["realized_post_hedge_beta"])

    # find peak
    best_hr = max(HEDGE_RATIOS, key=lambda x: sweep_results[f"{x:.2f}"]["metrics"]["sharpe"])
    best_sh = sweep_results[f"{best_hr:.2f}"]["metrics"]["sharpe"]

    if best_hr > 1.0:
        verdict = f"SHIP-OVERHEDGE (peak hr={best_hr:.2f}, Sharpe={best_sh:.2f}) — bearish tilt during high VIX adds Sharpe"
    elif best_hr >= 0.75:
        verdict = f"CONFIRM-FULL-HEDGE (peak hr={best_hr:.2f}, Sharpe={best_sh:.2f}) — exp96 V4 default near-optimal"
    elif best_hr >= 0.25:
        verdict = f"SHIP-PARTIAL-HEDGE (peak hr={best_hr:.2f}, Sharpe={best_sh:.2f}) — partial preserves more upside"
    else:
        verdict = f"UNSHIP-HEDGE (peak hr=0.00, Sharpe={best_sh:.2f}) — hedging doesn't help"

    spy_w6 = spy_ret.loc[TEST_START:TEST_END].dropna()
    spy_metrics = compute_metrics(spy_w6, "SPY")

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "long_slippage_bps_per_side": LONG_SLIPPAGE_BPS,
            "hedge_slippage_bps_per_side": HEDGE_SLIPPAGE_BPS,
            "hedge_borrow_bps_yr": HEDGE_BORROW_BPS_YR,
            "vix_threshold": VIX_THRESHOLD,
            "beta_window": BETA_WINDOW,
            "rebalance": "monthly",
        },
        "long_sleeve_n_rebalances": len(weight_hist),
        "long_sleeve_avg_n_holdings": float(np.mean([w["n"] for w in weight_hist])),
        "pre_hedge_beta": {"mean": float(pre_beta.mean()), "median": float(pre_beta.median())},
        "pct_w6_high_vix": pct_high_vix,
        "hedge_ratios_swept": HEDGE_RATIOS,
        "results": sweep_results,
        "spy_baseline": spy_metrics,
        "best_hedge_ratio": best_hr,
        "best_sharpe": best_sh,
        "verdict": verdict,
    }
    (OUT / "exp126_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp126_results.json")

    # Findings
    rows = []
    for hr in HEDGE_RATIOS:
        r = sweep_results[f"{hr:.2f}"]
        m = r["metrics"]
        d = r["diagnostics"]
        rows.append(f"| {hr:.2f} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | {m['max_dd']*100:.1f}% | {m['max_dd_2022']*100:.1f}% | {m['vol_annual']*100:.1f}% | {d['realized_post_hedge_beta']:.2f} |")

    fdoc = f"""# exp126 — Hedge ratio sweep on exp96 V4

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**

## Setup
- Window: 2022-04-01 → 2025-04-01 (W6)
- Long sleeve: equal-weight inst-buy tickers (re-impl of exp96)
- Hedge: short SPY × hedge_ratio × portfolio beta, ON only when VIX>{VIX_THRESHOLD:.0f}
- Realistic costs: long {LONG_SLIPPAGE_BPS}bps/side, hedge {HEDGE_SLIPPAGE_BPS}bps/side
  (per exp125), 5bps/yr borrow drag scaled by |h×β|
- Pre-hedge beta (long sleeve vs SPY): mean {pre_beta.mean():.2f}, median {pre_beta.median():.2f}
- % W6 days with VIX>{VIX_THRESHOLD:.0f}: {pct_high_vix*100:.1f}%

## Sweep results

| hedge_ratio | Sharpe | CAGR | MaxDD | 2022 DD | Vol(ann) | Realized β |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## SPY baseline (W6)
- Sharpe {spy_metrics['sharpe']:.2f}  |  CAGR {spy_metrics['cagr']*100:.1f}%  |  MaxDD {spy_metrics['max_dd']*100:.1f}%

## Sharpe curve (the headline)
- hr=0.00 → {sweep_results['0.00']['metrics']['sharpe']:.2f}
- hr=0.25 → {sweep_results['0.25']['metrics']['sharpe']:.2f}
- hr=0.50 → {sweep_results['0.50']['metrics']['sharpe']:.2f}
- hr=0.75 → {sweep_results['0.75']['metrics']['sharpe']:.2f}
- hr=1.00 → {sweep_results['1.00']['metrics']['sharpe']:.2f}  (exp96 V4 default)
- hr=1.25 → {sweep_results['1.25']['metrics']['sharpe']:.2f}
- hr=1.50 → {sweep_results['1.50']['metrics']['sharpe']:.2f}

**Optimal hedge_ratio: {best_hr:.2f}** (Sharpe {best_sh:.2f})

## Tradeoff interpretation
Full hedge (hr=1.00) zeroes net beta during VIX>22 — flattest equity curve,
lowest CAGR, lowest DD. Partial hedge (0.25–0.75) retains some long exposure
through the vol regime, capturing upside if the spike resolves bullish (the
typical V-recovery case). Over-hedge (>1.0) is a net-short bias during
vol-stress — only profitable if high-VIX regimes have negative forward drift.

## Verdict reasoning
- peak > 1.0  → over-hedge ships (bearish tilt during vol pays)
- peak 0.75–1.00 → confirm exp96 V4 default
- peak 0.25–0.75 → partial hedge preserves upside better
- peak = 0.00 → hedging doesn't help; UNSHIP

Observed peak: **hr={best_hr:.2f} at Sharpe {best_sh:.2f}**.
"""
    (OUT / "exp126_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp126_findings.md")

    print(f"\n=== exp126 VERDICT ===\n{verdict}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
