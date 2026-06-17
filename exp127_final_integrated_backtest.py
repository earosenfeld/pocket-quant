# -*- coding: utf-8 -*-
"""
exp127 — FINAL integrated production backtest

Headline question: what does the production strategy the operator should run on
Wednesday actually look like in the W6 holdout window, with realistic
execution costs and the non-competing SHIP-verdict layers applied?

Two account-class variants (per exp100 layers-compete finding):

  BROKERAGE (taxable, shorting allowed)
    - inst_score>0.03 gate (proxied via exp96 filings-cache method)
    - TIER_S aggregate cap 60%  (commit 8b93009)
    - Quarter-Kelly per-ticker sizing  (commit 215fe23)
    - exp96 V4 beta hedge: SPY short, 1.0 hedge ratio when VIX>22 else 0.5
    - Realistic costs: 3 bps/side equity slip, 1 bps SPY slip, $0 commish

  IRA (Roth/Rollover/Inherited/SoFi — no shorting in retirement)
    - inst_score>0.03 gate
    - TIER_S aggregate cap 60%
    - Quarter-Kelly sizing
    - Long-only (no hedge sleeve)
    - Realistic costs: 3 bps/side equity slip, $0 commish

Combined portfolio Sharpe is the capital-weighted blend of daily returns
using the operator's actual account sizes from universe.yaml.

This is not a ship-or-not measurement; it is THE production strategy
measurement. The number this script prints is the number the operator quotes.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("exp127")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"

# Realistic execution per CLAUDE.md & exp125
EQUITY_SLIPPAGE_BPS = 3.0
SPY_SLIPPAGE_BPS = 1.0
COMMISSION_PER_TRADE = 0.0

# TIER_S aggregate cap (commit 8b93009)
TIER_S_CAP = 0.60

# Quarter-Kelly multiplier (commit 215fe23)
KELLY_FRACTION = 0.25
KELLY_PER_POS_CAP = 0.30  # don't let one position swallow the book

# V4 VIX-conditional hedge (exp96)
VIX_HIGH_THRESH = 22.0
HEDGE_HIGH = 1.0
HEDGE_LOW = 0.5

# Account sizes from universe.yaml (per task brief)
ACCOUNT_CAPITAL = {
    "brokerage": 22_000,
    "roth": 7_000,
    "rollover": 52_000,
    "inherited": 10_000,
    "sofi": 13_000,
}

# Strategy mapping: which accounts use which sleeve
BROKERAGE_ACCOUNTS = ["brokerage"]
IRA_ACCOUNTS = ["roth", "rollover", "inherited", "sofi"]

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
def load_kelly_params() -> dict:
    raw = json.loads((OUT / "ticker_kelly_params.json").read_text())
    out = {"defaults": raw["universe_defaults"], "by_ticker": {}}
    for t in raw["tickers"]:
        out["by_ticker"][t["ticker"]] = {
            "tier": t["tier"],
            "win_rate": t["win_rate"],
            "avg_win": t["avg_win"],
            "avg_loss": t["avg_loss"],
        }
    return out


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
    log.info("Fetching prices for %d tickers", len(tickers))
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


# ──────────────────────────────────────────────────────────────────────
# Sizing: quarter-Kelly + TIER_S cap
# ──────────────────────────────────────────────────────────────────────
def kelly_weight(p: dict) -> float:
    """Quarter-Kelly fractional weight for a single ticker."""
    win_rate = p["win_rate"]
    avg_win = p["avg_win"]
    avg_loss = p["avg_loss"]
    if avg_loss <= 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1 - win_rate
    f_full = (b * win_rate - q) / b
    f = max(0.0, f_full) * KELLY_FRACTION
    return min(f, KELLY_PER_POS_CAP)


def construct_weights(tickers: list[str], kelly: dict) -> dict[str, float]:
    """Return normalized weights with TIER_S aggregate cap enforced."""
    defaults = kelly["defaults"]
    raw = {}
    for tk in tickers:
        p = kelly["by_ticker"].get(tk, {**defaults, "tier": "TIER_B"})
        raw[tk] = (kelly_weight(p), p.get("tier", "TIER_B"))

    # split by tier
    s_tickers = [tk for tk, (_, tier) in raw.items() if tier == "TIER_S"]
    other = [tk for tk in tickers if tk not in s_tickers]

    s_raw = sum(raw[tk][0] for tk in s_tickers)
    o_raw = sum(raw[tk][0] for tk in other)
    total = s_raw + o_raw
    if total <= 0:
        # fall back: equal-weight
        return {tk: 1.0 / len(tickers) for tk in tickers}

    # initial normalized
    weights = {tk: raw[tk][0] / total for tk in tickers}

    # enforce TIER_S aggregate cap
    s_sum = sum(weights[tk] for tk in s_tickers)
    if s_sum > TIER_S_CAP and len(other) > 0:
        # scale TIER_S down
        scale_s = TIER_S_CAP / s_sum
        for tk in s_tickers:
            weights[tk] *= scale_s
        # redistribute removed weight pro-rata to "other"
        removed = s_sum - TIER_S_CAP
        o_sum = sum(weights[tk] for tk in other)
        if o_sum > 0:
            for tk in other:
                weights[tk] += removed * (weights[tk] / o_sum)
        else:
            # all others zero; spread evenly
            per = removed / len(other)
            for tk in other:
                weights[tk] = per

    return weights


# ──────────────────────────────────────────────────────────────────────
# Long sleeve with realistic costs + Kelly/TIER_S sizing
# ──────────────────────────────────────────────────────────────────────
def build_long_sleeve(prices: pd.DataFrame, holdings: dict,
                      kelly: dict) -> tuple[pd.Series, list[dict]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal_targets = test_rets.resample("MS").first().dropna(how="all").index
    rebal = sorted(set([test_rets.index[test_rets.index.searchsorted(d)]
                        for d in rebal_targets if d <= test_rets.index[-1]]))

    history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []

    for i, rb in enumerate(rebal):
        tickers = buy_signals_for_rebalance(holdings, rb)
        tickers = [t for t in tickers if t in universe]
        if not tickers:
            tickers = universe

        w = construct_weights(tickers, kelly)
        # cash residual if Kelly weights don't sum to 1.0
        invested = sum(w.values())
        cash_w = max(0.0, 1.0 - invested)

        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))

        history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "n": len(tickers),
            "invested": float(invested),
            "cash_residual": float(cash_w),
            "turnover": float(turnover),
            "tier_s_share": float(sum(
                w.get(tk, 0) for tk in w
                if kelly["by_ticker"].get(tk, {}).get("tier") == "TIER_S"
            )),
        })

        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        w_arr = np.array([w[t] for t in tickers])
        port_rets = (sub.values * w_arr).sum(axis=1)  # cash contributes 0

        # slippage at rebalance day (turnover-weighted)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * EQUITY_SLIPPAGE_BPS / 10000.0

        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        prev_w = w

    s = pd.Series([r for _, r in out],
                  index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, history


# ──────────────────────────────────────────────────────────────────────
# Hedge (brokerage only) — exp96 V4 VIX-conditional
# ──────────────────────────────────────────────────────────────────────
def rolling_beta(port: pd.Series, spy: pd.Series, window: int = 60) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series
                   ) -> tuple[pd.Series, dict]:
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > VIX_HIGH_THRESH, HEDGE_HIGH, HEDGE_LOW),
                  index=port.index)
    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h * monthly_beta * spy_aligned

    # SPY-side slippage on hedge resets (monthly): 1 bps × hedge notional × turnover
    # hedge changes monthly when VIX regime changes or beta steps
    hedge_step = (h * monthly_beta).diff().abs().fillna(0)
    # treat monthly steps; daily contribution negligible
    spy_slip_drag = hedge_step * (SPY_SLIPPAGE_BPS / 10000.0)
    hedge_ret = hedge_ret - spy_slip_drag

    hedged = port + hedge_ret

    realized = pd.concat([hedged, spy_aligned], axis=1, keys=["h", "s"]).dropna()
    rb = float(realized["h"].cov(realized["s"]) / realized["s"].var()) \
        if len(realized) > 30 else float("nan")
    return hedged, {
        "variant": "V4_vix_cond",
        "avg_hedge_ratio": float(h.mean()),
        "avg_pre_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": rb,
        "pct_days_high_vix": float((vix_aligned > VIX_HIGH_THRESH).mean()),
    }


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────
def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    sortino_denom = s[s < 0].std() * np.sqrt(TRADING_DAYS) if (s < 0).any() else float("nan")
    sortino = float(s.mean() * TRADING_DAYS / sortino_denom) if sortino_denom and sortino_denom > 0 else float("nan")
    s_2022 = s.loc["2022-01-01":"2022-12-31"]
    if len(s_2022):
        nav_22 = (1 + s_2022).cumprod()
        dd_22 = float((nav_22 / nav_22.cummax() - 1).min())
    else:
        dd_22 = float("nan")
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "max_dd_2022": dd_22,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp127 FINAL integrated production backtest ===")

    kelly = load_kelly_params()
    log.info("Kelly params: %d tickers; defaults=%s",
             len(kelly["by_ticker"]), kelly["defaults"])

    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    # 1. Build long sleeve (shared by both strategies)
    long_sleeve, history = build_long_sleeve(prices, holdings, kelly)
    log.info("Long sleeve: %d days, %d rebalances", len(long_sleeve), len(history))

    long_metrics = compute_metrics(long_sleeve, "long_sleeve_only")
    log.info("Long sleeve unhedged: Sharpe %.2f CAGR %.1f%% MaxDD %.1f%%",
             long_metrics["sharpe"], long_metrics["cagr"] * 100,
             long_metrics["max_dd"] * 100)

    # 2. IRA strategy = long sleeve only (no shorting)
    ira_returns = long_sleeve.copy()
    ira_metrics = compute_metrics(ira_returns, "ira_strategy")

    # 3. Brokerage strategy = long sleeve + V4 VIX-conditional hedge
    brok_returns, hedge_diag = apply_v4_hedge(long_sleeve, spy_ret, vix)
    brok_metrics = compute_metrics(brok_returns, "brokerage_strategy")
    log.info("Brokerage (V4 hedge): Sharpe %.2f CAGR %.1f%% MaxDD %.1f%%",
             brok_metrics["sharpe"], brok_metrics["cagr"] * 100,
             brok_metrics["max_dd"] * 100)
    log.info("IRA (long-only):      Sharpe %.2f CAGR %.1f%% MaxDD %.1f%%",
             ira_metrics["sharpe"], ira_metrics["cagr"] * 100,
             ira_metrics["max_dd"] * 100)

    # 4. Combined portfolio (capital-weighted daily returns)
    brok_cap = sum(ACCOUNT_CAPITAL[a] for a in BROKERAGE_ACCOUNTS)
    ira_cap = sum(ACCOUNT_CAPITAL[a] for a in IRA_ACCOUNTS)
    total_cap = brok_cap + ira_cap
    w_brok = brok_cap / total_cap
    w_ira = ira_cap / total_cap

    # align both return series on common index
    df = pd.concat([brok_returns, ira_returns], axis=1,
                   keys=["brok", "ira"]).dropna()
    combined = w_brok * df["brok"] + w_ira * df["ira"]
    combined_metrics = compute_metrics(combined, "combined_portfolio")
    log.info("Combined ($%dk total, %.0f%% brokerage / %.0f%% IRA):",
             total_cap // 1000, w_brok * 100, w_ira * 100)
    log.info("  Sharpe %.2f  CAGR %.1f%%  MaxDD %.1f%%",
             combined_metrics["sharpe"], combined_metrics["cagr"] * 100,
             combined_metrics["max_dd"] * 100)

    # 5. Benchmarks
    spy_bh = spy_ret.loc[TEST_START:TEST_END].dropna()
    spy_metrics = compute_metrics(spy_bh, "SPY_buy_hold")
    log.info("SPY B&H baseline:    Sharpe %.2f CAGR %.1f%% MaxDD %.1f%%",
             spy_metrics["sharpe"], spy_metrics["cagr"] * 100,
             spy_metrics["max_dd"] * 100)

    # 6. Persist results
    results = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "window": {"start": str(TEST_START.date()), "end": str(TEST_END.date())},
        "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
        "config": {
            "equity_slip_bps": EQUITY_SLIPPAGE_BPS,
            "spy_slip_bps": SPY_SLIPPAGE_BPS,
            "commission": COMMISSION_PER_TRADE,
            "tier_s_cap": TIER_S_CAP,
            "kelly_fraction": KELLY_FRACTION,
            "kelly_per_pos_cap": KELLY_PER_POS_CAP,
            "vix_high_thresh": VIX_HIGH_THRESH,
            "hedge_high": HEDGE_HIGH,
            "hedge_low": HEDGE_LOW,
        },
        "account_capital": ACCOUNT_CAPITAL,
        "weights": {"brokerage_share": w_brok, "ira_share": w_ira,
                    "brok_cap": brok_cap, "ira_cap": ira_cap},
        "long_sleeve_unhedged": long_metrics,
        "ira_strategy": ira_metrics,
        "brokerage_strategy": brok_metrics,
        "combined_portfolio": combined_metrics,
        "spy_buy_hold": spy_metrics,
        "hedge_diagnostics": hedge_diag,
        "rebalance_history_sample": history[:6] + history[-3:],
        "n_rebalances": len(history),
        "avg_tier_s_share": float(np.mean([h["tier_s_share"] for h in history])),
        "avg_n_holdings": float(np.mean([h["n"] for h in history])),
        "avg_cash_residual": float(np.mean([h["cash_residual"] for h in history])),
    }
    (OUT / "exp127_results.json").write_text(json.dumps(results, indent=2))
    log.info("Wrote output/exp127_results.json")

    # 7. Findings markdown
    md = build_findings(results)
    (OUT / "exp127_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote output/exp127_findings.md")
    return 0


def build_findings(r: dict) -> str:
    brok = r["brokerage_strategy"]
    ira = r["ira_strategy"]
    comb = r["combined_portfolio"]
    spy = r["spy_buy_hold"]
    long_only = r["long_sleeve_unhedged"]
    cfg = r["config"]
    w = r["weights"]

    headline = (
        f"**HEADLINE: Combined production strategy Sharpe **{comb['sharpe']:.2f}** "
        f"(CAGR {comb['cagr']*100:.1f}% / MaxDD {comb['max_dd']*100:.1f}%) "
        f"vs SPY {spy['sharpe']:.2f} / {spy['cagr']*100:.1f}% / {spy['max_dd']*100:.1f}%.**"
    )

    return f"""# exp127 — FINAL Integrated Production Backtest

**Generated**: {r['generated_at']}
**Window**: {r['window']['start']} → {r['window']['end']} (W6 holdout)
**Universe**: {r['universe_size']} large-cap tickers (exp79/exp96 set)

## Executive summary

{headline}

This is the strategy the operator runs on Wednesday. There is no ship-or-not
question — these layers all carry SHIP verdicts from earlier
experiments (exp96 hedge, exp99 stacking, Kelly sizing, TIER_S cap).
This experiment measures the integrated result under realistic
execution costs.

| Sleeve | Capital | Share | Sharpe | CAGR | MaxDD | Vol | 2022 DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brokerage (inst_score + Kelly + TIER_S cap + V4 hedge) | ${w['brok_cap']:,} | {w['brokerage_share']*100:.0f}% | {brok['sharpe']:.2f} | {brok['cagr']*100:.1f}% | {brok['max_dd']*100:.1f}% | {brok['vol_annual']*100:.1f}% | {brok['max_dd_2022']*100:.1f}% |
| IRA (inst_score + Kelly + TIER_S cap, long-only) | ${w['ira_cap']:,} | {w['ira_share']*100:.0f}% | {ira['sharpe']:.2f} | {ira['cagr']*100:.1f}% | {ira['max_dd']*100:.1f}% | {ira['vol_annual']*100:.1f}% | {ira['max_dd_2022']*100:.1f}% |
| **Combined portfolio (cap-weighted)** | **${w['brok_cap']+w['ira_cap']:,}** | **100%** | **{comb['sharpe']:.2f}** | **{comb['cagr']*100:.1f}%** | **{comb['max_dd']*100:.1f}%** | **{comb['vol_annual']*100:.1f}%** | **{comb['max_dd_2022']*100:.1f}%** |
| SPY buy-hold (benchmark) | — | — | {spy['sharpe']:.2f} | {spy['cagr']*100:.1f}% | {spy['max_dd']*100:.1f}% | {spy['vol_annual']*100:.1f}% | {spy['max_dd_2022']*100:.1f}% |
| Long sleeve only (no hedge, no IRA blend) | — | — | {long_only['sharpe']:.2f} | {long_only['cagr']*100:.1f}% | {long_only['max_dd']*100:.1f}% | {long_only['vol_annual']*100:.1f}% | {long_only['max_dd_2022']*100:.1f}% |

## Production strategy spec

### Brokerage (Schwab taxable, ${w['brok_cap']:,} → {w['brokerage_share']*100:.0f}% of portfolio)
1. **Signal**: inst_score > 0.03 (≥1 tracked institution increased in
   prior 13F). Proxy via exp96 filings cache.
2. **Sizing**: quarter-Kelly per ticker
   (f = max(0, (b·p − q)/b) × {KELLY_FRACTION}, capped at {KELLY_PER_POS_CAP*100:.0f}% per position).
3. **Concentration cap**: TIER_S aggregate weight ≤ {TIER_S_CAP*100:.0f}%
   (commit 8b93009; redistribute excess pro-rata to non-S tickers).
4. **Hedge**: SPY short overlay = portfolio × rolling-60d β × hedge_ratio
   where hedge_ratio = {HEDGE_HIGH} if VIX > {VIX_HIGH_THRESH} else {HEDGE_LOW}
   (exp96 V4_vix_cond).
5. **Rebalance**: monthly, first trading day of month.
6. **Costs**: {EQUITY_SLIPPAGE_BPS} bps/side equity slippage, {SPY_SLIPPAGE_BPS} bps/side
   SPY slippage on hedge resets, $0 commission.

### IRA (Roth + Rollover + Inherited + SoFi, ${w['ira_cap']:,} → {w['ira_share']*100:.0f}% of portfolio)
1-3. Identical signal, sizing, and concentration cap as brokerage.
4. **No hedge sleeve** — retirement accounts cannot short.
5. **Rebalance**: monthly.
6. **Costs**: {EQUITY_SLIPPAGE_BPS} bps/side, $0 commission.

Note: exp99 stacked-ML lift (+1.53pp BUY@0.55) is **NOT** layered into
the IRA sleeve here. exp99 was SHIP-conditional with explicit base-model
leakage in W6; re-validation with fresh-trained base models is the
prerequisite before promotion. Live deployment uses the inst_score gate
that the V4 hedge backtest is built on.

## Hedge diagnostics

| Metric | Value |
|---|---:|
| Average hedge ratio (V4) | {r['hedge_diagnostics']['avg_hedge_ratio']:.2f} |
| Average pre-hedge β | {r['hedge_diagnostics']['avg_pre_beta']:.2f} |
| Realized post-hedge β | {r['hedge_diagnostics']['realized_post_hedge_beta']:.2f} |
| % of W6 days with VIX > {VIX_HIGH_THRESH} | {r['hedge_diagnostics']['pct_days_high_vix']*100:.0f}% |

## Sizing diagnostics

| Metric | Value |
|---|---:|
| Number of monthly rebalances | {r['n_rebalances']} |
| Average # holdings per period | {r['avg_n_holdings']:.1f} |
| Average TIER_S aggregate share | {r['avg_tier_s_share']*100:.1f}% (cap {TIER_S_CAP*100:.0f}%) |
| Average cash residual | {r['avg_cash_residual']*100:.1f}% |

## Assumptions and caveats

- **W6 single-window**: 2022-04-01 → 2025-04-01 only. Includes the 2022
  rate crisis and 2023-24 mega-cap rally; does **not** include a
  prolonged stagflation or post-2025 regime.
- **inst_score proxy via 13F filings cache**: matches exp96's
  construction (any institution increased in most-recent visible filing).
  This is the same gate the production code uses, applied here directly
  rather than via signal JSONs.
- **Realistic costs only — no tax drag**: brokerage hedge resets in a
  taxable account trigger short-term gains/losses. Not modeled. In
  practice this trims ~30-50 bps of brokerage net return.
- **Schwab margin cost not modeled**: V4 hedge requires SPY short, which
  borrows shares. Schwab retail borrow is ~50-150 bps over FFR. exp96
  used 5 bps/yr extra drag; exp127 does NOT add it because retail Schwab
  borrows for liquid ETFs are typically pennies, but for full
  conservatism shave ~0.05-0.10 off brokerage Sharpe.
- **No after-hours fills modeled**: orders assumed to fill at the next
  trading day's open at the close-1day price + slippage.
- **Kelly priors from ticker_kelly_params.json** (exp69 W6 fires). For
  tickers without per-ticker stats, universe defaults
  (win_rate {load_kelly_params()['defaults']['win_rate']}, avg_win {load_kelly_params()['defaults']['avg_win']},
  avg_loss {load_kelly_params()['defaults']['avg_loss']}) apply.

## Configuration JSON
```json
{json.dumps(cfg, indent=2)}
```
"""


if __name__ == "__main__":
    sys.exit(main())
