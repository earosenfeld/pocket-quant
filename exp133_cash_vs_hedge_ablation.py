"""
exp133 — Cash-buffer vs SPY-short-hedge ablation.

Question
--------
exp96 V4 ("VIX>22 → SPY short at beta") improved Sharpe vs unhedged.
Two effects could explain it:
  (A) SPY short adds NEGATIVE beta during stress (delta hedge).
  (B) The reserved margin / reduced equity exposure acts as a CASH BUFFER.

If most of the alpha is from (B), the hedge complexity isn't justified — a
simple "go to cash when VIX>22" rule captures the same edge with less
operational risk.

Variants (all share the same inst-buy long sleeve + VIX>22 trigger)
-------------------------------------------------------------------
V1  Hedge   : VIX>22 → SPY short at portfolio beta × 1.0 (exp96 V4 style)
V2  Cash    : VIX>22 → move (beta × portfolio_value) to cash; no short
V3  Mixed   : VIX>22 → 50% to cash + SPY short at 0.5 × beta
V4  All-cash: VIX>22 → sell everything (return = 0)
V5  None    : never hedge — pure inst_score long (control)

Outside the VIX>22 window every variant is identical (100% long sleeve).

Realism
-------
SPY short slippage: 1 bps/side (per exp125).
Long sleeve slippage: 3 bps/side (matches exp96).
Borrow cost on short: 5 bps/yr scaled by avg(|h × β|).

Verdict
-------
V1 Sharpe >> V2 Sharpe  → hedge contributes; beta neutralization matters
V1 ≈ V2                 → cash buffer captures most of the alpha
V2 > V1                 → cash beats hedge outright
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
log = logging.getLogger("exp133")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS_LONG = 3.0
SPY_SHORT_SLIPPAGE_BPS = 1.0
BORROW_BPS_PER_YEAR = 5.0
BETA_WINDOW = 60
VIX_TRIGGER = 22.0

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
# Data (mirrors exp96 to keep the long sleeve identical)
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
    for _, periods in holdings.items():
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
    df = yf.download(
        tickers, start=DATA_START, end="2025-04-15",
        auto_adjust=True, progress=False,
    )["Close"]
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
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        weight_history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "n": len(tickers),
            "tickers": tickers,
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
            port_rets[0] -= turnover * SLIPPAGE_BPS_LONG / 10000.0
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


# ──────────────────────────────────────────────────────────────────────
# Variant return-series builders
# ──────────────────────────────────────────────────────────────────────
def apply_variant(
    port: pd.Series,
    spy_ret: pd.Series,
    vix: pd.Series,
    monthly_beta: pd.Series,
    variant: str,
) -> tuple[pd.Series, dict]:
    """Build daily-return series for the given variant.

    Outside VIX>22 days every variant returns `port` unchanged.
    On VIX>22 days, variants reshape exposure differently.
    """
    vix_aligned = vix.reindex(port.index).ffill()
    trigger = vix_aligned > VIX_TRIGGER
    spy_aligned = spy_ret.reindex(port.index).fillna(0.0)
    beta = monthly_beta.reindex(port.index).ffill().fillna(1.0).clip(-2.0, 3.0)

    trigger_days = int(trigger.sum())
    total_days = int(len(port))
    pct_triggered = float(trigger_days / total_days) if total_days else 0.0

    # Slippage on entering/exiting hedge or cash position
    # — applied on transition days (first day of trigger and first day after release)
    transitions = trigger.astype(int).diff().abs().fillna(trigger.astype(int).iloc[0])
    n_transitions = int(transitions.sum())

    if variant == "V1_hedge":
        # SPY short at beta*1.0 during trigger
        ret = port.copy()
        h = trigger.astype(float)
        hedge_overlay = -h * beta * spy_aligned
        ret = ret + hedge_overlay
        # SPY short slippage on transition days
        ret = ret - transitions * (SPY_SHORT_SLIPPAGE_BPS / 10000.0) * beta.abs()
        avg_h_beta = float((h * beta).abs().mean())
    elif variant == "V2_cash":
        # Move (beta × portfolio_value) to cash during trigger
        # i.e. equity weight = 1 - beta on trigger days, else 1
        equity_w = 1.0 - trigger.astype(float) * beta.clip(lower=0.0)
        ret = equity_w * port
        # Slippage on transitioning equity in/out of cash (treat as long-side 3bps)
        ret = ret - transitions * (SLIPPAGE_BPS_LONG / 10000.0) * beta.clip(lower=0.0)
        avg_h_beta = float((trigger.astype(float) * beta).abs().mean())
    elif variant == "V3_mixed":
        # 50% to cash + 0.5*beta SPY short during trigger
        equity_w = 1.0 - trigger.astype(float) * 0.5
        hedge_overlay = -(trigger.astype(float) * 0.5 * beta) * spy_aligned
        ret = equity_w * port + hedge_overlay
        ret = (
            ret
            - transitions * (SLIPPAGE_BPS_LONG / 10000.0) * 0.5
            - transitions * (SPY_SHORT_SLIPPAGE_BPS / 10000.0) * 0.5 * beta.abs()
        )
        avg_h_beta = float((trigger.astype(float) * 0.5 * beta).abs().mean())
    elif variant == "V4_all_cash":
        equity_w = 1.0 - trigger.astype(float)
        ret = equity_w * port
        ret = ret - transitions * (SLIPPAGE_BPS_LONG / 10000.0)
        avg_h_beta = 0.0
    elif variant == "V5_none":
        ret = port.copy()
        avg_h_beta = 0.0
    else:
        raise ValueError(variant)

    diag = {
        "variant": variant,
        "trigger_days": trigger_days,
        "total_days": total_days,
        "pct_triggered": pct_triggered,
        "n_transitions": n_transitions,
        "avg_hedge_x_beta": avg_h_beta,
    }
    return ret, diag


def apply_borrow_cost(s: pd.Series, avg_h_beta: float) -> pd.Series:
    """5 bps/yr borrow drag scaled by average |hedge × beta|."""
    if avg_h_beta == 0:
        return s
    daily_cost = BORROW_BPS_PER_YEAR / 10000.0 / TRADING_DAYS * avg_h_beta
    return s - daily_cost


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────
def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n_days": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    s_2022 = s.loc["2022-01-01":"2022-12-31"]
    nav_22 = (1 + s_2022).cumprod() if len(s_2022) else None
    dd_2022 = (
        float((nav_22 / nav_22.cummax() - 1).min())
        if (nav_22 is not None and len(nav_22))
        else float("nan")
    )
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


def realized_post_beta(s: pd.Series, spy: pd.Series) -> float:
    df = pd.concat([s, spy.reindex(s.index)], axis=1, keys=["h", "s"]).dropna()
    if len(df) <= 30 or df["s"].var() == 0:
        return float("nan")
    return float(df["h"].cov(df["s"]) / df["s"].var())


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp133 cash vs hedge ablation ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))

    pre_beta = rolling_beta(port, spy_ret).dropna()
    monthly_beta = (
        pre_beta.resample("MS").first().reindex(port.index, method="ffill").fillna(1.0)
    )
    log.info(
        "Pre-hedge β mean=%.2f median=%.2f range=[%.2f,%.2f]",
        pre_beta.mean(), pre_beta.median(), pre_beta.min(), pre_beta.max(),
    )

    vix_aligned = vix.reindex(port.index).ffill()
    pct_trigger = float((vix_aligned > VIX_TRIGGER).mean())
    log.info("VIX>%.0f days: %.1f%% of W6", VIX_TRIGGER, pct_trigger * 100)

    variants = ["V1_hedge", "V2_cash", "V3_mixed", "V4_all_cash", "V5_none"]
    results: dict = {}
    for v in variants:
        ret, diag = apply_variant(port, spy_ret, vix, monthly_beta, v)
        gross = compute_metrics(ret, v)
        net = compute_metrics(
            apply_borrow_cost(ret, diag["avg_hedge_x_beta"]), v + "_net"
        )
        diag["realized_post_beta"] = realized_post_beta(ret, spy_ret)
        results[v] = {"diagnostics": diag, "gross": gross, "net": net}
        log.info(
            "%s: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% 2022DD=%.1f%% trig=%d β_post=%.2f",
            v, gross["sharpe"], gross["cagr"] * 100, gross["max_dd"] * 100,
            gross["max_dd_2022"] * 100, diag["trigger_days"],
            diag["realized_post_beta"],
        )

    spy_metrics = compute_metrics(spy_ret.loc[TEST_START:TEST_END].dropna(), "SPY")

    v1 = results["V1_hedge"]["gross"]["sharpe"]
    v2 = results["V2_cash"]["gross"]["sharpe"]
    v3 = results["V3_mixed"]["gross"]["sharpe"]
    v4 = results["V4_all_cash"]["gross"]["sharpe"]
    v5 = results["V5_none"]["gross"]["sharpe"]

    gap = v1 - v2
    if abs(gap) < 0.10:
        verdict = "INDIFFERENT — cash buffer captures most of the hedge alpha"
    elif gap >= 0.10:
        verdict = "HEDGE — beta neutralization adds material Sharpe beyond cash"
    else:
        verdict = "CASH — simple defensive cash beats the SPY-short hedge"

    contribution_hedge = v1 - v5
    contribution_cash = v2 - v5

    blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "vix_trigger": VIX_TRIGGER,
            "beta_window_days": BETA_WINDOW,
            "long_slippage_bps_per_side": SLIPPAGE_BPS_LONG,
            "spy_short_slippage_bps_per_side": SPY_SHORT_SLIPPAGE_BPS,
            "borrow_bps_per_year": BORROW_BPS_PER_YEAR,
        },
        "pct_w6_triggered": pct_trigger,
        "pre_hedge_beta": {
            "mean": float(pre_beta.mean()),
            "median": float(pre_beta.median()),
            "min": float(pre_beta.min()),
            "max": float(pre_beta.max()),
        },
        "variants": results,
        "spy_benchmark": spy_metrics,
        "hedge_sharpe": v1,
        "cash_sharpe": v2,
        "mixed_sharpe": v3,
        "all_cash_sharpe": v4,
        "none_sharpe": v5,
        "hedge_contribution_vs_none": contribution_hedge,
        "cash_contribution_vs_none": contribution_cash,
        "sharpe_gap_hedge_minus_cash": gap,
        "verdict": verdict,
    }
    (OUT / "exp133_results.json").write_text(
        json.dumps(blob, indent=2, default=str), encoding="utf-8"
    )
    log.info("Wrote %s", OUT / "exp133_results.json")

    rows = []
    for v in variants:
        g = results[v]["gross"]
        n = results[v]["net"]
        d = results[v]["diagnostics"]
        rows.append(
            f"| {v} | {g['sharpe']:.2f} | {n['sharpe']:.2f} | {g['cagr']*100:.1f}% | "
            f"{g['max_dd']*100:.1f}% | {g['max_dd_2022']*100:.1f}% | "
            f"{g['vol_annual']*100:.1f}% | {d['realized_post_beta']:.2f} | "
            f"{d['trigger_days']} |"
        )
    fdoc = f"""# exp133 — Cash-buffer vs SPY-short-hedge ablation

**Generated**: {blob['generated']}
**Verdict**: **{verdict}**

## Question
exp96 V4 ("VIX>22 → SPY short at portfolio β") improved Sharpe vs the
unhedged inst_score long. Two effects could explain it:
(A) negative-beta delta hedge or (B) effective cash buffer from reduced
equity exposure during stress. This experiment isolates each effect by
testing pure-cash variants under the same VIX>22 trigger.

## Configuration
- Universe: {blob['config']['universe_size']} large-cap tickers (exp96 set)
- Window: {blob['config']['test_start']} → {blob['config']['test_end']} (W6 holdout)
- VIX trigger: > {VIX_TRIGGER}
- Long slippage: {SLIPPAGE_BPS_LONG} bps/side  |  SPY short slippage: {SPY_SHORT_SLIPPAGE_BPS} bps/side
- Borrow cost on short: {BORROW_BPS_PER_YEAR} bps/yr × avg(|h × β|)
- Pre-hedge β: mean {blob['pre_hedge_beta']['mean']:.2f}, median {blob['pre_hedge_beta']['median']:.2f}
- VIX-triggered days: {pct_trigger*100:.1f}% of W6

## Variants

| Variant | Sharpe (gross) | Sharpe (net) | CAGR | MaxDD | 2022 DD | Vol | Realized β | Trigger days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

| SPY B&H | {spy_metrics['sharpe']:.2f} | — | {spy_metrics['cagr']*100:.1f}% | {spy_metrics['max_dd']*100:.1f}% | {spy_metrics['max_dd_2022']*100:.1f}% | {spy_metrics['vol_annual']*100:.1f}% | 1.00 | — |

## Contribution decomposition

- Hedge contribution (V1 − V5): **{contribution_hedge:+.2f}** Sharpe
- Cash contribution  (V2 − V5): **{contribution_cash:+.2f}** Sharpe
- Hedge − Cash gap:             **{gap:+.2f}** Sharpe

## Interpretation

V5 is the pure long sleeve (no defensive action). V1–V4 layer different
defensive overlays on the same long book, gated by VIX>22.

- If `|hedge − cash| < 0.10` → INDIFFERENT: the defensive trigger captures
  the alpha; *how* you defend matters less. Prefer cash (simpler, no
  short borrow, no margin).
- If `hedge − cash ≥ 0.10` → HEDGE: SPY short's negative-beta overlay
  delivers a measurable Sharpe lift beyond exposure reduction. Justifies
  shorting complexity.
- If `cash − hedge ≥ 0.10` → CASH: the hedge actively hurts; simple
  defensive cash wins.

**Observed gap**: {gap:+.2f} → **{verdict}**.

## Operational implication

Hedge complexity costs: borrow fees, margin requirements, intraday
mark-to-market on the short, after-hours fill risk on SPY short
re-balance. If the cash variant matches the hedge variant within noise,
those costs aren't earning their keep — switch to a "go to cash" rule.
"""
    (OUT / "exp133_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp133_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"V1 hedge Sharpe = {v1:.2f}")
    print(f"V2 cash  Sharpe = {v2:.2f}")
    print(f"V3 mixed Sharpe = {v3:.2f}")
    print(f"V4 all-cash Sharpe = {v4:.2f}")
    print(f"V5 none  Sharpe = {v5:.2f}")
    print(f"hedge contribution vs none: {contribution_hedge:+.2f}")
    print(f"cash contribution vs none:  {contribution_cash:+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
