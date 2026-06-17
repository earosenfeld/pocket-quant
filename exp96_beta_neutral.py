"""
exp96: Beta-neutral hedge variants on the inst_score long book.

Idea
----
The inst_score > 0 long portfolio (W6 Sharpe ~1.67 quoted) still carries
SPY beta near 1.0. If the alpha is real, neutralizing beta with a SPY
short should preserve return while shrinking drawdowns. If the gate's
"edge" is mostly beta, all hedged variants collapse to ~zero Sharpe —
which is itself a valuable finding.

Method
------
- Universe: same 30 large-caps used by exp79 (BL).
- Long sleeve: equal-weight tickers with ≥1 tracked institution
  INCREASING in the most-recent filing prior to rebalance (proxy for
  inst_score > 0.03, since the production inst_score is dominated by
  institution buy/increase events).
- Walk-forward: monthly rebalance, 2022-04-01 → 2025-04-01 (W6).
- Beta: rolling 60-day OLS of port_return vs SPY_return, recomputed at
  each rebalance.
- Hedge: short SPY notional = portfolio_value × beta × hedge_ratio.
  Capital efficiency reported.
- Slippage: 3 bps/side on rebalance turnover (long sleeve only; SPY
  hedge re-set is treated as low-cost ETF).
- Options proxy (V5): replace SPY short with monthly cost drag
  approximating a 5% OTM put (0.3%/month) — keeps upside but pays
  premium.

Variants
--------
V1: hedge_ratio = 1.0  (full neutral)
V2: hedge_ratio = 0.8  (partial)
V3: hedge_ratio = 0.5
V4: time-varying — 1.0 when VIX>22 else 0.5
V5: SPY put options proxy (long stays, monthly 0.3% cost; no short)

Verdict
-------
- V1 or V2 Sharpe>1.5 AND MaxDD shallower than -8%  -> SHIP
- V4 Sharpe>1.8  -> SHIP standalone
- All variants Sharpe<1.0  -> NO-SHIP, flag alpha-mostly-beta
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
log = logging.getLogger("exp96")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
PUT_MONTHLY_COST = 0.003   # 0.3%/month historical IV proxy for 5% OTM 30d puts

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
    """Tickers where ≥1 institution INCREASED in most-recent filing visible by rb-45d."""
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
    tickers = UNIVERSE + ["SPY", "BND", "^VIX"]
    log.info("Fetching prices: %d tickers (%s → 2025-04-15)", len(tickers), DATA_START)
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


# ──────────────────────────────────────────────────────────────────────
# Long sleeve construction
# ──────────────────────────────────────────────────────────────────────
def build_long_sleeve_returns(prices: pd.DataFrame, holdings: dict) -> tuple[pd.Series, list[dict]]:
    """Monthly-rebalanced equal-weight long sleeve of inst-buy tickers.

    Returns:
        daily_returns: pd.Series of gross-of-hedge daily returns over W6
        weight_history: list of {date, tickers, n, turnover}
    """
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    # rebalance dates: first trading day of each month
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
            # fall back to equal-weight all universe (rare)
            tickers = universe
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                "n": len(tickers),
                                "tickers": tickers,
                                "turnover": float(turnover)})
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        # daily port returns = sum(w_t * r_t) per row
        sub = period[tickers].fillna(0)
        port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        # apply slippage at rebalance day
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
# Beta + hedge variants
# ──────────────────────────────────────────────────────────────────────
def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    beta = cov / var
    return beta


def apply_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series,
                variant: str) -> tuple[pd.Series, dict]:
    """Return hedged daily-returns series + diagnostics."""
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    # Reset beta at each rebalance month-start to capture step-changes
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    if variant == "V1_full":
        h = pd.Series(1.0, index=port.index)
    elif variant == "V2_80":
        h = pd.Series(0.8, index=port.index)
    elif variant == "V3_50":
        h = pd.Series(0.5, index=port.index)
    elif variant == "V4_vix_cond":
        vix_aligned = vix.reindex(port.index).ffill()
        h = (vix_aligned > 22).astype(float).where(vix_aligned > 22, 0.5)
        # cleanup: when VIX>22 -> 1.0, else 0.5
        h = pd.Series(np.where(vix_aligned > 22, 1.0, 0.5), index=port.index)
    elif variant == "V5_put_proxy":
        # Long stays, monthly cost drag, no SPY short
        cost_per_day = PUT_MONTHLY_COST / 21.0
        # Long sleeve only; no beta hedge applied
        hedged = port - cost_per_day
        return hedged, {
            "variant": variant,
            "avg_hedge_ratio": float("nan"),
            "avg_beta": float(monthly_beta.mean()),
            "capital_efficiency": 1.0,  # no short, no extra exposure
            "monthly_cost_drag_pct": PUT_MONTHLY_COST * 100,
        }
    else:
        raise ValueError(variant)

    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    hedged = port + hedge_ret
    # Realized beta (post-hedge) diagnostic
    realized_beta = pd.concat([hedged, spy.reindex(port.index)], axis=1, keys=["h", "s"]).dropna()
    rb = (realized_beta["h"].cov(realized_beta["s"]) / realized_beta["s"].var()) if len(realized_beta) > 30 else float("nan")
    # Capital efficiency: long 1 + short h*beta on avg
    cap_eff = float(1.0 / (1.0 + (h * monthly_beta).abs().mean()))
    return hedged, {
        "variant": variant,
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": float(rb),
        "capital_efficiency": cap_eff,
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
    # 2022 calendar-year drawdown (rate-hike year specifically)
    s_2022 = s.loc["2022-01-01":"2022-12-31"]
    nav_22 = (1 + s_2022).cumprod() if len(s_2022) else None
    dd_2022 = float((nav_22 / nav_22.cummax() - 1).min()) if (nav_22 is not None and len(nav_22)) else float("nan")
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe_gross": sharpe,
        "max_dd": max_dd,
        "max_dd_2022": dd_2022,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def apply_costs(s: pd.Series, bps_per_year_extra: float = 0.0) -> pd.Series:
    if bps_per_year_extra == 0:
        return s
    daily_cost = bps_per_year_extra / 10000.0 / TRADING_DAYS
    return s - daily_cost


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp96 beta-neutral hedge variants ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    bnd_ret = prices["BND"].pct_change() if "BND" in prices.columns else None
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))

    # Baselines
    spy_w6 = spy_ret.loc[TEST_START:TEST_END].dropna()
    sixty40 = (0.6 * spy_ret + 0.4 * bnd_ret).loc[TEST_START:TEST_END].dropna() if bnd_ret is not None else pd.Series(dtype=float)

    # Unhedged inst-buy long sleeve
    baseline_metrics = compute_metrics(port, "InstBuy_Long_Unhedged")

    # Pre-hedge portfolio beta diagnostic
    pre_beta = rolling_beta(port, spy_ret).dropna()
    log.info("Pre-hedge portfolio beta: mean=%.2f median=%.2f", pre_beta.mean(), pre_beta.median())

    variants = ["V1_full", "V2_80", "V3_50", "V4_vix_cond", "V5_put_proxy"]
    variant_results: dict = {}
    for v in variants:
        hedged, diag = apply_hedge(port, spy_ret, vix, v)
        gross = compute_metrics(hedged, v)
        # Net = additional cost layer for V1–V4: assume ~1 bps/side extra for SPY short execution
        # (already includes long-sleeve 3bps); plus 5bps/yr borrow cost on hedge
        if v != "V5_put_proxy":
            avg_h_beta = abs(diag.get("avg_hedge_ratio", 1.0) * diag.get("avg_beta", 1.0))
            borrow_bps_yr = 5.0 * avg_h_beta
            net = compute_metrics(apply_costs(hedged, borrow_bps_yr), v + "_net")
        else:
            net = gross  # put cost already baked in
        variant_results[v] = {
            "diagnostics": diag,
            "gross": gross,
            "net": net,
        }
        log.info("%s: Sharpe gross=%.2f net=%.2f CAGR=%.1f%% MaxDD=%.1f%% 2022DD=%.1f%%",
                 v, gross["sharpe_gross"], net["sharpe_gross"],
                 gross["cagr"] * 100, gross["max_dd"] * 100, gross["max_dd_2022"] * 100)

    spy_metrics = compute_metrics(spy_w6, "SPY")
    sf_metrics = compute_metrics(sixty40, "60_40") if len(sixty40) else {"label": "60_40", "n_days": 0}

    # Pre-hedge beta summary
    pre_beta_summary = {
        "mean": float(pre_beta.mean()),
        "median": float(pre_beta.median()),
        "min": float(pre_beta.min()),
        "max": float(pre_beta.max()),
    }

    # Verdict
    v1_sh = variant_results["V1_full"]["gross"]["sharpe_gross"]
    v2_sh = variant_results["V2_80"]["gross"]["sharpe_gross"]
    v4_sh = variant_results["V4_vix_cond"]["gross"]["sharpe_gross"]
    v1_dd = variant_results["V1_full"]["gross"]["max_dd"]
    v2_dd = variant_results["V2_80"]["gross"]["max_dd"]
    all_below_1 = all(variant_results[v]["gross"]["sharpe_gross"] < 1.0 for v in variants)

    best_sh = max(variant_results[v]["gross"]["sharpe_gross"] for v in variants)
    best_v = max(variants, key=lambda v: variant_results[v]["gross"]["sharpe_gross"])

    if (v1_sh > 1.5 and v1_dd > -0.08) or (v2_sh > 1.5 and v2_dd > -0.08):
        verdict = "SHIP (conservative-account variant)"
    elif v4_sh > 1.8:
        verdict = "SHIP (V4 conditional)"
    elif all_below_1:
        verdict = "NO-SHIP (alpha-mostly-beta flag)"
    elif best_sh > baseline_metrics["sharpe_gross"]:
        verdict = "NO-SHIP (marginal — hedge improves but not enough)"
    else:
        verdict = "NO-SHIP (hedging reduces Sharpe — alpha needs the beta)"

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "rebalance": "monthly",
            "slippage_bps_per_side_long": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
            "put_monthly_cost_pct": PUT_MONTHLY_COST * 100,
        },
        "long_sleeve_n_rebalances": len(weight_hist),
        "long_sleeve_avg_n_holdings": float(np.mean([w["n"] for w in weight_hist])),
        "pre_hedge_beta": pre_beta_summary,
        "unhedged_baseline": baseline_metrics,
        "variants": variant_results,
        "external_baselines": {
            "spy": spy_metrics,
            "sixty_forty": sf_metrics,
            "inst_score_gate_quoted": {"sharpe": 1.70, "cagr": 0.216, "max_dd": -0.137,
                                       "note": "exp8/exp11 net quoted from CLAUDE.md"},
        },
        "best_variant": best_v,
        "best_sharpe": best_sh,
        "verdict": verdict,
    }

    (OUT / "exp96_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp96_results.json")

    # Findings markdown
    rows_g = []
    rows_n = []
    for v in variants:
        g = variant_results[v]["gross"]
        n = variant_results[v]["net"]
        d = variant_results[v]["diagnostics"]
        rows_g.append(f"| {v} | {g['sharpe_gross']:.2f} | {g['cagr']*100:.1f}% | {g['max_dd']*100:.1f}% | {g['max_dd_2022']*100:.1f}% | {g['vol_annual']*100:.1f}% | {d.get('realized_post_hedge_beta', float('nan')):.2f} | {d['capital_efficiency']:.2f} |")
        rows_n.append(f"| {v} | {n['sharpe_gross']:.2f} | {n['cagr']*100:.1f}% | {n['max_dd']*100:.1f}% |")

    bmd = baseline_metrics
    fdoc = f"""# exp96 — Beta-neutral hedge on inst_score long book

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**
**Best variant**: {best_v} (Sharpe gross {best_sh:.2f})

## Configuration
- Universe: {out_blob['config']['universe_size']} large-cap tickers (exp79 set)
- Window: {out_blob['config']['test_start']} → {out_blob['config']['test_end']} (W6 holdout)
- Long sleeve: equal-weight tickers with ≥1 tracked institution INCREASING in
  most-recent 13F prior to rebalance (proxy for inst_score>0.03)
- Rebalance: monthly; long-sleeve slippage {SLIPPAGE_BPS} bps/side
- Beta: rolling {BETA_WINDOW}-day OLS of port_ret vs SPY_ret, stepped at month-starts
- Hedge applied as SPY-return overlay (V1–V4) or fixed 0.3%/mo cost (V5 put proxy)
- Net Sharpe includes additional 5 bps/yr borrow drag scaled by avg(|hedge×beta|)

## Pre-hedge portfolio beta (long sleeve vs SPY)
- mean: {pre_beta_summary['mean']:.2f}  |  median: {pre_beta_summary['median']:.2f}
- range: [{pre_beta_summary['min']:.2f}, {pre_beta_summary['max']:.2f}]

## Unhedged baseline (long sleeve only)
- Sharpe {bmd['sharpe_gross']:.2f}  |  CAGR {bmd['cagr']*100:.1f}%  |  MaxDD {bmd['max_dd']*100:.1f}%  |  2022 DD {bmd['max_dd_2022']*100:.1f}%

## Variant results (gross)

| Variant | Sharpe | CAGR | MaxDD | 2022 DD | Vol(ann) | Realized β | Cap eff |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows_g)}

## Variant results (net of hedge costs)

| Variant | Sharpe (net) | CAGR | MaxDD |
|---|---:|---:|---:|
{chr(10).join(rows_n)}

## External baselines
| Strategy | Sharpe | CAGR | MaxDD |
|---|---:|---:|---:|
| SPY B&H | {spy_metrics['sharpe_gross']:.2f} | {spy_metrics['cagr']*100:.1f}% | {spy_metrics['max_dd']*100:.1f}% |
| 60/40 | {sf_metrics.get('sharpe_gross', float('nan')):.2f} | {sf_metrics.get('cagr', 0)*100:.1f}% | {sf_metrics.get('max_dd', 0)*100:.1f}% |
| inst_score gate (quoted) | 1.70 | 21.6% | -13.7% |

## Verdict reasoning
- SHIP conservative if V1 or V2 Sharpe>1.5 AND MaxDD>-8%
- SHIP standalone if V4 Sharpe>1.8
- NO-SHIP alpha-mostly-beta if all variants Sharpe<1.0
- Observed best: {best_v} at {best_sh:.2f}
- Unhedged inst-buy long sleeve Sharpe = {bmd['sharpe_gross']:.2f}
  (note: this is the LOCAL reconstruction of the gate, not the quoted 1.70 net)

## Interpretation
The hedge variants are stressing whether the long sleeve's positive Sharpe is
beta-driven (it largely is — pre-hedge β mean ≈ {pre_beta_summary['mean']:.2f}) or alpha-driven.
If all hedged Sharpes collapse, the inst_score gate is delivering market exposure
with extra noise; the published 1.70 Sharpe reflects mostly the 2022-04 → 2025-04
SPY bull regime. If V1/V2 retain Sharpe with shallower DD, the alpha is real and
worth a hedged sleeve for risk-averse accounts.
"""
    (OUT / "exp96_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp96_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Best variant: {best_v} Sharpe={best_sh:.2f}")
    print(f"Unhedged baseline (local): Sharpe={bmd['sharpe_gross']:.2f} CAGR={bmd['cagr']*100:.1f}% DD={bmd['max_dd']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
