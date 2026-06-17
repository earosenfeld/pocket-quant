"""
exp120: TLT (long bonds) as a no-short substitute for the SPY short in exp96 V4.

Idea
----
exp96 V4 shorts SPY for a beta hedge (W6 Sharpe ~3.07). IRA/Roth accounts
typically can't short. Test whether *long* TLT (20+yr Treasury ETF) — a
historically negatively-correlated asset — can substitute. The catch: TLT
correlation to SPY blew positive in 2022 (rates + equities both fell), so
this is really a test of "does the bond hedge work in the W6 holdout that
includes 2022?"

Variants
--------
V1: long TLT at equal notional to portfolio × beta (overlay form)
V2: half notional TLT + half cash buffer (de-risk via cash, IRA-realistic)
V3: TLT during low-correlation regimes (rolling 60d corr(TLT,SPY)<0),
    cash during high-corr — adaptive

Method mirrors exp96 (same long sleeve, same window, same slippage).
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
log = logging.getLogger("exp120")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60
CORR_WINDOW = 60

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
    tickers = UNIVERSE + ["SPY", "TLT", "BND", "^VIX"]
    log.info("Fetching prices: %d tickers (%s → 2025-04-15)", len(tickers), DATA_START)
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
        weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                "n": len(tickers),
                                "tickers": tickers,
                                "turnover": float(turnover)})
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


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def rolling_corr(a: pd.Series, b: pd.Series, window: int = CORR_WINDOW) -> pd.Series:
    df = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    return df["a"].rolling(window).corr(df["b"])


def apply_tlt_hedge(port: pd.Series, spy: pd.Series, tlt: pd.Series,
                    variant: str) -> tuple[pd.Series, dict]:
    """Long TLT overlay. h is the notional multiplier on (beta × tlt_return).

    V1: h=1.0 always (full equal-notional)
    V2: h=0.5 always (half notional, rest cash)
    V3: h=1.0 when 60d corr(TLT,SPY)<0 else 0.0 (cash when corr is bad)
    """
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    tlt_ret = tlt.reindex(port.index).pct_change().fillna(0)

    if variant == "V1_tlt_full":
        h = pd.Series(1.0, index=port.index)
    elif variant == "V2_tlt_half":
        h = pd.Series(0.5, index=port.index)
    elif variant == "V3_tlt_adaptive":
        corr = rolling_corr(tlt_ret, spy.reindex(port.index).pct_change().fillna(0)).reindex(port.index).ffill()
        # Step at month-starts (avoid daily flipping)
        monthly_corr = corr.resample("MS").first().reindex(port.index, method="ffill").fillna(0)
        h = pd.Series(np.where(monthly_corr < 0, 1.0, 0.0), index=port.index)
    else:
        raise ValueError(variant)

    # Long TLT overlay: positive contribution (vs negative for SPY short)
    hedge_ret = h * monthly_beta * tlt_ret
    hedged = port + hedge_ret

    realized_beta = pd.concat([hedged, spy.reindex(port.index).pct_change()], axis=1, keys=["h", "s"]).dropna()
    rb = (realized_beta["h"].cov(realized_beta["s"]) / realized_beta["s"].var()) if len(realized_beta) > 30 else float("nan")

    cap_eff = float(1.0 / (1.0 + (h * monthly_beta).abs().mean()))
    avg_corr = float(rolling_corr(tlt_ret, spy.reindex(port.index).pct_change().fillna(0)).mean())
    pct_hedge_on = float((h > 0).mean()) if variant == "V3_tlt_adaptive" else 1.0

    return hedged, {
        "variant": variant,
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": float(rb),
        "capital_efficiency": cap_eff,
        "avg_corr_tlt_spy_window": avg_corr,
        "pct_days_hedge_on": pct_hedge_on,
    }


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
    dd_2022 = float((nav_22 / nav_22.cummax() - 1).min()) if (nav_22 is not None and len(nav_22)) else float("nan")
    ret_2022 = float(nav_22.iloc[-1] - 1) if (nav_22 is not None and len(nav_22)) else float("nan")
    sharpe_2022 = (float(s_2022.mean() / s_2022.std() * np.sqrt(TRADING_DAYS))
                   if len(s_2022) > 20 and s_2022.std() > 0 else float("nan"))
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe_gross": sharpe,
        "max_dd": max_dd,
        "max_dd_2022": dd_2022,
        "ret_2022": ret_2022,
        "sharpe_2022": sharpe_2022,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def apply_costs(s: pd.Series, bps_per_year_extra: float = 0.0) -> pd.Series:
    if bps_per_year_extra == 0:
        return s
    daily_cost = bps_per_year_extra / 10000.0 / TRADING_DAYS
    return s - daily_cost


def main() -> int:
    log.info("=== exp120 TLT-substitute hedge ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy = prices["SPY"]
    spy_ret = spy.pct_change()
    tlt = prices["TLT"]
    bnd_ret = prices["BND"].pct_change() if "BND" in prices.columns else None

    port, weight_hist = build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))

    spy_w6 = spy_ret.loc[TEST_START:TEST_END].dropna()
    tlt_w6 = tlt.pct_change().loc[TEST_START:TEST_END].dropna()
    sixty40 = (0.6 * spy_ret + 0.4 * bnd_ret).loc[TEST_START:TEST_END].dropna() if bnd_ret is not None else pd.Series(dtype=float)

    # TLT-SPY correlation diagnostics over W6
    tlt_spy_corr_w6 = float(spy_w6.corr(tlt_w6))
    rolling_c = rolling_corr(tlt.pct_change(), spy_ret).loc[TEST_START:TEST_END].dropna()
    log.info("TLT-SPY correlation W6: full=%.2f rolling60d mean=%.2f min=%.2f max=%.2f",
             tlt_spy_corr_w6, rolling_c.mean(), rolling_c.min(), rolling_c.max())

    baseline_metrics = compute_metrics(port, "InstBuy_Long_Unhedged")
    pre_beta = rolling_beta(port, spy_ret).dropna()
    log.info("Pre-hedge portfolio beta: mean=%.2f median=%.2f", pre_beta.mean(), pre_beta.median())

    variants = ["V1_tlt_full", "V2_tlt_half", "V3_tlt_adaptive"]
    variant_results: dict = {}
    for v in variants:
        hedged, diag = apply_tlt_hedge(port, spy, tlt, v)
        gross = compute_metrics(hedged, v)
        # No borrow cost (long TLT) but TLT ETF expense ~0.15%/yr scaled by avg(h*beta)
        avg_h_beta = abs(diag.get("avg_hedge_ratio", 1.0) * diag.get("avg_beta", 1.0))
        expense_bps_yr = 15.0 * avg_h_beta
        net = compute_metrics(apply_costs(hedged, expense_bps_yr), v + "_net")
        variant_results[v] = {"diagnostics": diag, "gross": gross, "net": net}
        log.info("%s: Sharpe gross=%.2f net=%.2f CAGR=%.1f%% MaxDD=%.1f%% 2022DD=%.1f%%",
                 v, gross["sharpe_gross"], net["sharpe_gross"],
                 gross["cagr"] * 100, gross["max_dd"] * 100, gross["max_dd_2022"] * 100)

    spy_metrics = compute_metrics(spy_w6, "SPY")
    tlt_metrics = compute_metrics(tlt_w6, "TLT")
    sf_metrics = compute_metrics(sixty40, "60_40") if len(sixty40) else {"label": "60_40", "n_days": 0}

    # Verdict
    v1_sh = variant_results["V1_tlt_full"]["gross"]["sharpe_gross"]
    v2_sh = variant_results["V2_tlt_half"]["gross"]["sharpe_gross"]
    v3_sh = variant_results["V3_tlt_adaptive"]["gross"]["sharpe_gross"]
    INST_BASELINE = 1.67
    SPY_SHORT_V4 = 3.07

    best_sh = max(v1_sh, v2_sh, v3_sh)
    best_v = max(variants, key=lambda v: variant_results[v]["gross"]["sharpe_gross"])

    if v3_sh > 2.5:
        verdict = f"SHIP CONDITIONAL ({best_v} Sharpe {best_sh:.2f} — adaptive TLT beats baseline materially)"
    elif max(v1_sh, v2_sh) > INST_BASELINE:
        verdict = f"SHIP for IRA accounts ({best_v} Sharpe {best_sh:.2f} > inst baseline {INST_BASELINE:.2f} — no-short alternative viable)"
    elif best_sh < 1.5:
        verdict = f"NO-SHIP (best Sharpe {best_sh:.2f} < 1.5 — TLT does not substitute for SPY short)"
    else:
        verdict = f"NO-SHIP marginal (best Sharpe {best_sh:.2f}; below SPY-short V4 {SPY_SHORT_V4:.2f} and not clearly > baseline {INST_BASELINE:.2f})"

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "rebalance": "monthly",
            "slippage_bps_per_side_long": SLIPPAGE_BPS,
            "beta_window_days": BETA_WINDOW,
            "corr_window_days": CORR_WINDOW,
        },
        "long_sleeve_n_rebalances": len(weight_hist),
        "long_sleeve_avg_n_holdings": float(np.mean([w["n"] for w in weight_hist])),
        "pre_hedge_beta": {
            "mean": float(pre_beta.mean()),
            "median": float(pre_beta.median()),
            "min": float(pre_beta.min()),
            "max": float(pre_beta.max()),
        },
        "tlt_spy_correlation_w6": {
            "full_window": tlt_spy_corr_w6,
            "rolling60d_mean": float(rolling_c.mean()),
            "rolling60d_min": float(rolling_c.min()),
            "rolling60d_max": float(rolling_c.max()),
            "pct_days_negative": float((rolling_c < 0).mean()),
        },
        "unhedged_baseline": baseline_metrics,
        "variants": variant_results,
        "external_baselines": {
            "spy": spy_metrics,
            "tlt": tlt_metrics,
            "sixty_forty": sf_metrics,
            "inst_score_gate_quoted": {"sharpe": 1.70, "cagr": 0.216, "max_dd": -0.137},
            "exp96_v4_spy_short": {"sharpe": 3.07, "note": "from exp96 V4 VIX-conditional SPY short"},
        },
        "best_variant": best_v,
        "best_sharpe": best_sh,
        "verdict": verdict,
    }
    (OUT / "exp120_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp120_results.json")

    # Findings markdown
    rows_g, rows_n, rows_2022 = [], [], []
    for v in variants:
        g = variant_results[v]["gross"]
        n = variant_results[v]["net"]
        d = variant_results[v]["diagnostics"]
        rows_g.append(f"| {v} | {g['sharpe_gross']:.2f} | {g['cagr']*100:.1f}% | {g['max_dd']*100:.1f}% | {g['vol_annual']*100:.1f}% | {d.get('realized_post_hedge_beta', float('nan')):.2f} | {d['capital_efficiency']:.2f} | {d['pct_days_hedge_on']*100:.0f}% |")
        rows_n.append(f"| {v} | {n['sharpe_gross']:.2f} | {n['cagr']*100:.1f}% | {n['max_dd']*100:.1f}% |")
        rows_2022.append(f"| {v} | {g['ret_2022']*100:.1f}% | {g['max_dd_2022']*100:.1f}% | {g['sharpe_2022']:.2f} |")

    bmd = baseline_metrics
    fdoc = f"""# exp120 — TLT-substitute hedge (no-short variant of exp96 V4)

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**
**Best variant**: {best_v} (Sharpe gross {best_sh:.2f})

## Motivation
exp96 V4 shorts SPY for the beta hedge (W6 Sharpe ~3.07). IRAs/Roths can't short.
Test long TLT as a substitute. The W6 window includes 2022, where TLT and SPY both
fell together (rates spike) — making this a realistic stress for the bond-hedge thesis.

## TLT-SPY correlation over W6
- Full-window correlation: **{tlt_spy_corr_w6:+.2f}**
- Rolling 60d mean: {rolling_c.mean():+.2f}  (range [{rolling_c.min():+.2f}, {rolling_c.max():+.2f}])
- % days with negative correlation: {(rolling_c < 0).mean()*100:.0f}%

If this is positive on average over W6, TLT is a *bad* hedge in this window —
you're long two risk-on/risk-off assets that move together.

## Unhedged baseline (long sleeve only)
- Sharpe {bmd['sharpe_gross']:.2f}  |  CAGR {bmd['cagr']*100:.1f}%  |  MaxDD {bmd['max_dd']*100:.1f}%

## Variant results (gross, full W6)

| Variant | Sharpe | CAGR | MaxDD | Vol(ann) | Realized β | Cap eff | % Hedge On |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows_g)}

## Variant results (net of TLT expense ratio 0.15%/yr × avg |h·β|)

| Variant | Sharpe (net) | CAGR | MaxDD |
|---|---:|---:|---:|
{chr(10).join(rows_n)}

## 2022 sub-period (the bond-hedge stress test)

| Variant | 2022 Return | 2022 DD | 2022 Sharpe |
|---|---:|---:|---:|
{chr(10).join(rows_2022)}

## External baselines
| Strategy | Sharpe | CAGR | MaxDD |
|---|---:|---:|---:|
| SPY B&H (W6) | {spy_metrics['sharpe_gross']:.2f} | {spy_metrics['cagr']*100:.1f}% | {spy_metrics['max_dd']*100:.1f}% |
| TLT B&H (W6) | {tlt_metrics['sharpe_gross']:.2f} | {tlt_metrics['cagr']*100:.1f}% | {tlt_metrics['max_dd']*100:.1f}% |
| 60/40 | {sf_metrics.get('sharpe_gross', float('nan')):.2f} | {sf_metrics.get('cagr', 0)*100:.1f}% | {sf_metrics.get('max_dd', 0)*100:.1f}% |
| inst_score gate (quoted net) | 1.70 | 21.6% | -13.7% |
| exp96 V4 SPY-short hedge | 3.07 | — | — |

## Verdict reasoning
- V1/V2 Sharpe > inst baseline {INST_BASELINE:.2f} → SHIP for IRA accounts
- V3 (adaptive) Sharpe > 2.5 → SHIP conditional (best-of-both)
- All variants Sharpe < 1.5 → TLT doesn't substitute (positive corr in W6)
- Best observed: {best_v} at {best_sh:.2f}

## Interpretation
W6 (2022-04 → 2025-04) straddles the worst bond drawdown in 40 years (Q2-Q4
2022) plus the 2023-24 recovery. If long-TLT preserves Sharpe, the inst-buy
alpha is genuinely independent of beta and can be hedged with whatever
negatively-correlated asset is available. If TLT collapses Sharpe — likely,
since TLT itself drew down ~30% in 2022 — the exp96 V4 SPY-short edge is
specifically a *short-equity* hedge, not a generic risk-off overlay, and
IRA accounts have no good substitute on free data alone.
"""
    (OUT / "exp120_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp120_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Best variant: {best_v} Sharpe={best_sh:.2f}")
    print(f"TLT-SPY corr W6: {tlt_spy_corr_w6:+.2f}")
    print(f"Unhedged baseline (local): Sharpe={bmd['sharpe_gross']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
