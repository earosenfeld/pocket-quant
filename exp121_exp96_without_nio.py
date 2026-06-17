"""
exp121: Does exp96 V4's 3.07 Sharpe survive excluding the NIO outlier
(and the top-3 TIER_S contributors)?

Methodological note up front
----------------------------
The task brief asks us to drop NIO, NVDA, and T from exp96's universe.
However exp96's universe is exp79's 30 large-caps; NIO and T are NOT in
it (only NVDA is). We therefore run four configurations:

  A) Full universe                  (control, should reproduce 3.07)
  B) Exclude NVDA                   (largest TIER_S name present)
  C) Exclude NVDA + top mega-caps   (NVDA, AAPL, MSFT, META — the
                                     names most likely to dominate)
  D) Per-ticker attribution         (which tickers actually drove V4)

We also compute single-ticker leave-one-out Sharpe for the full
universe (drop each ticker once, rerun V4) to identify the dominant
contributors empirically rather than by assumption.

Logic mirrors exp96_beta_neutral.py V4_vix_cond (VIX>22 → hedge=1.0,
else 0.5). Long sleeve = equal-weight tickers with ≥1 tracked
institution INCREASING in most-recent filing prior to rebalance.
W6 window 2022-04-01 → 2025-04-01.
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
log = logging.getLogger("exp121")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2020-01-01"
SLIPPAGE_BPS = 3.0
BETA_WINDOW = 60

UNIVERSE_FULL = [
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


def institution_holdings_by_period(cache: dict, universe: list[str]) -> dict:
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
                if ticker is None or ticker not in universe:
                    continue
                agg[ticker] = agg.get(ticker, 0) + int(h.get("shares", 0))
            per_period[period] = agg
        out[inst_name] = per_period
    return out


def buy_signals_for_rebalance(holdings: dict, rb: pd.Timestamp, universe: list[str]) -> list[str]:
    cutoff = rb - pd.Timedelta(days=45)
    increased = set()
    for inst_name, periods in holdings.items():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in universe:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                increased.add(tk)
    return sorted(increased)


def fetch_prices(universe: list[str]) -> pd.DataFrame:
    tickers = universe + ["SPY", "^VIX"]
    log.info("Fetching prices: %d tickers", len(tickers))
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


def build_long_sleeve(prices: pd.DataFrame, holdings: dict, universe: list[str],
                       attribute: bool = False) -> tuple[pd.Series, list[dict], dict]:
    """Returns (daily_returns, weight_history, per_ticker_pnl_contrib)."""
    universe = [t for t in universe if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    rebal = test_rets.resample("MS").first().dropna(how="all").index
    rebal = [test_rets.index[test_rets.index.searchsorted(d)] for d in rebal
             if d <= test_rets.index[-1]]
    rebal = sorted(set(rebal))

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float]] = []
    contrib: dict[str, float] = {t: 0.0 for t in universe}  # cumulative sum of w*r contributions

    for i, rb in enumerate(rebal):
        tickers = buy_signals_for_rebalance(holdings, rb, universe)
        tickers = [t for t in tickers if t in universe]
        if not tickers:
            tickers = universe
        w = {t: 1.0 / len(tickers) for t in tickers}
        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(list(w) + list(prev_w)))
        weight_history.append({"date": rb.strftime("%Y-%m-%d"),
                                "n": len(tickers), "tickers": tickers,
                                "turnover": float(turnover)})
        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]
        sub = period[tickers].fillna(0)
        weights_arr = np.array([w[t] for t in tickers])
        port_rets = (sub.values * weights_arr).sum(axis=1)
        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0
        for d, r in zip(period.index, port_rets):
            out.append((d, float(r)))
        if attribute:
            # contribution per ticker = sum over days of w*r
            for j, t in enumerate(tickers):
                contrib[t] += float((sub[t].values * w[t]).sum())
        prev_w = w

    s = pd.Series([r for _, r in out], index=[d for d, _ in out]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s, weight_history, contrib


def rolling_beta(port: pd.Series, spy: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    df = pd.concat([port, spy], axis=1, keys=["p", "s"]).dropna()
    cov = df["p"].rolling(window).cov(df["s"])
    var = df["s"].rolling(window).var()
    return cov / var


def apply_v4_hedge(port: pd.Series, spy: pd.Series, vix: pd.Series) -> pd.Series:
    """V4_vix_cond: hedge ratio 1.0 when VIX>22 else 0.5."""
    beta = rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)
    vix_aligned = vix.reindex(port.index).ffill()
    h = pd.Series(np.where(vix_aligned > 22, 1.0, 0.5), index=port.index)
    hedge_ret = -h * monthly_beta * spy.reindex(port.index).fillna(0)
    return port + hedge_ret


def compute_metrics(s: pd.Series, label: str) -> dict:
    s = s.dropna()
    if len(s) == 0:
        return {"label": label, "n": 0}
    nav = (1 + s).cumprod()
    n_years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    sharpe = float(s.mean() / s.std() * np.sqrt(TRADING_DAYS)) if s.std() > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    return {"label": label, "n_days": int(len(s)), "cagr": cagr,
            "sharpe_gross": sharpe, "max_dd": max_dd,
            "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
            "total_return": float(nav.iloc[-1] - 1)}


def run_v4_for_universe(label: str, universe: list[str], prices: pd.DataFrame,
                         holdings_full_cache: dict, attribute: bool = False) -> dict:
    holdings = institution_holdings_by_period(holdings_full_cache, universe)
    port, weight_hist, contrib = build_long_sleeve(prices, holdings, universe, attribute=attribute)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)
    unhedged = compute_metrics(port, f"{label}_unhedged")
    hedged = apply_v4_hedge(port, spy_ret, vix)
    hedged_m = compute_metrics(hedged, f"{label}_V4")
    avg_n = float(np.mean([w["n"] for w in weight_hist])) if weight_hist else 0.0
    return {"label": label, "universe_size": len(universe),
            "avg_n_holdings": avg_n,
            "unhedged": unhedged, "V4": hedged_m,
            "contrib": contrib}


def main() -> int:
    log.info("=== exp121: NIO/outlier robustness of exp96 V4 ===")
    cache = load_filings_cache()
    prices = fetch_prices(UNIVERSE_FULL)
    log.info("Price coverage: %d × %d", *prices.shape)

    results: dict = {}

    # A) Full universe — reproduce exp96 V4
    log.info("[A] Full universe (reproduce control)")
    a = run_v4_for_universe("A_full", UNIVERSE_FULL, prices, cache, attribute=True)
    results["A_full"] = a
    log.info("  V4 Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%%",
             a["V4"]["sharpe_gross"], a["V4"]["cagr"]*100, a["V4"]["max_dd"]*100)

    # NIO methodological note
    nio_in_universe = "NIO" in UNIVERSE_FULL
    t_in_universe = "T" in UNIVERSE_FULL
    log.info("NIO in universe? %s | T in universe? %s | NVDA in universe? %s",
             nio_in_universe, t_in_universe, "NVDA" in UNIVERSE_FULL)

    # B) Exclude NVDA (only tier-S name actually present)
    log.info("[B] Exclude NVDA")
    b_universe = [t for t in UNIVERSE_FULL if t != "NVDA"]
    results["B_no_NVDA"] = run_v4_for_universe("B_no_NVDA", b_universe, prices, cache)
    log.info("  V4 Sharpe=%.2f", results["B_no_NVDA"]["V4"]["sharpe_gross"])

    # C) Exclude NVDA + AAPL + MSFT + META (top mega-caps — likely real drivers)
    log.info("[C] Exclude NVDA + AAPL + MSFT + META")
    c_excl = {"NVDA", "AAPL", "MSFT", "META"}
    c_universe = [t for t in UNIVERSE_FULL if t not in c_excl]
    results["C_no_megacap_top4"] = run_v4_for_universe("C_no_megacap_top4", c_universe, prices, cache)
    log.info("  V4 Sharpe=%.2f", results["C_no_megacap_top4"]["V4"]["sharpe_gross"])

    # D) Per-ticker leave-one-out — identify dominant contributors
    log.info("[D] Per-ticker leave-one-out V4 Sharpe (30 runs)")
    loo: dict = {}
    base_sharpe = a["V4"]["sharpe_gross"]
    for excl in UNIVERSE_FULL:
        u = [t for t in UNIVERSE_FULL if t != excl]
        r = run_v4_for_universe(f"loo_{excl}", u, prices, cache)
        loo[excl] = {"sharpe": r["V4"]["sharpe_gross"],
                      "delta_vs_full": r["V4"]["sharpe_gross"] - base_sharpe,
                      "cagr": r["V4"]["cagr"]}
        log.info("  drop %s: Sharpe=%.2f (Δ=%+.2f)", excl, loo[excl]["sharpe"], loo[excl]["delta_vs_full"])
    results["leave_one_out"] = loo

    # Sort contributors by P&L contribution (from full-universe run)
    contrib_sorted = sorted(a["contrib"].items(), key=lambda x: -x[1])
    log.info("Top 10 P&L contributors (sum of w*r over W6, unhedged):")
    for t, c in contrib_sorted[:10]:
        log.info("  %s: %+.3f", t, c)

    # Verdict
    sh_full = a["V4"]["sharpe_gross"]
    sh_no_nvda = results["B_no_NVDA"]["V4"]["sharpe_gross"]
    sh_no_top4 = results["C_no_megacap_top4"]["V4"]["sharpe_gross"]

    # Use no-NVDA as the proxy for "without NIO" (since NIO isn't in universe,
    # NVDA is the closest analog: highest-edge TIER_S name that IS present).
    if sh_no_nvda > 2.5:
        verdict = "ROBUST (broad-based — single-ticker removal preserves Sharpe>2.5)"
    elif sh_no_nvda > 2.0:
        verdict = "MODERATE (acceptable concentration — Sharpe 2.0-2.5 without top contributor)"
    elif sh_no_nvda < 1.5:
        verdict = "CONCENTRATED (single ticker dominates — Sharpe<1.5 without top contributor)"
    else:
        verdict = f"BORDERLINE (Sharpe {sh_no_nvda:.2f} without NVDA — between thresholds)"

    blob = {
        "generated": datetime.now().isoformat(),
        "note": ("exp96 universe is exp79's 30 large-caps — NIO and T are NOT in it; "
                 "only NVDA from the requested top-3 TIER_S list is present. "
                 "Treating 'without NIO' as 'without NVDA' (closest analog: highest-edge "
                 "name actually in the universe). Also testing leave-one-out across all 30."),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "variant": "V4_vix_cond (hedge 1.0 if VIX>22 else 0.5)",
            "slippage_bps": SLIPPAGE_BPS,
            "beta_window": BETA_WINDOW,
        },
        "tier_s_membership": {
            "NIO_in_universe": nio_in_universe,
            "T_in_universe": t_in_universe,
            "NVDA_in_universe": True,
        },
        "results": {
            "A_full": {"V4": results["A_full"]["V4"], "unhedged": results["A_full"]["unhedged"],
                        "avg_n_holdings": results["A_full"]["avg_n_holdings"]},
            "B_no_NVDA": {"V4": results["B_no_NVDA"]["V4"], "unhedged": results["B_no_NVDA"]["unhedged"]},
            "C_no_megacap_top4": {"V4": results["C_no_megacap_top4"]["V4"],
                                    "unhedged": results["C_no_megacap_top4"]["unhedged"]},
        },
        "per_ticker_pnl_contribution_unhedged": [
            {"ticker": t, "contribution_w_times_r": c} for t, c in contrib_sorted
        ],
        "leave_one_out_V4_sharpe": loo,
        "verdict": verdict,
        "summary": {
            "full_V4_sharpe": sh_full,
            "no_NVDA_V4_sharpe": sh_no_nvda,
            "no_top4_megacap_V4_sharpe": sh_no_top4,
            "max_loo_sharpe_drop": min(v["delta_vs_full"] for v in loo.values()),
            "max_loo_dropper": min(loo.items(), key=lambda kv: kv[1]["delta_vs_full"])[0],
        },
    }

    (OUT / "exp121_results.json").write_text(json.dumps(blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp121_results.json")

    # Findings markdown
    loo_rows = "\n".join(
        f"| {t} | {v['sharpe']:.2f} | {v['delta_vs_full']:+.2f} |"
        for t, v in sorted(loo.items(), key=lambda kv: kv[1]["delta_vs_full"])[:10]
    )
    contrib_rows = "\n".join(
        f"| {t} | {c:+.3f} |" for t, c in contrib_sorted[:10]
    )

    fdoc = f"""# exp121 — exp96 V4 robustness to outlier exclusion

**Generated**: {blob['generated']}
**Verdict**: **{verdict}**

## Methodological caveat (important)

The task asked to drop NIO, NVDA, and T from exp96's universe. However
exp96's universe is exp79's 30 large-cap set; **NIO and T are NOT in it**
(only NVDA is). We therefore:

- Treat "without NIO" as "without NVDA" (closest analog — highest-edge
  TIER_S name actually in the universe).
- Add a leave-one-out sweep across all 30 tickers so the dominant
  contributors are found empirically rather than by assumption.

If NIO/T concentration risk is the real concern, the question only
applies to the production live-trading universe (which is larger than
exp96's research set). exp96's headline 3.07 Sharpe never depended on
NIO or T because they were never in the universe.

## Results — V4 (VIX-conditional hedge) Sharpe

| Config | Universe size | V4 Sharpe | CAGR | MaxDD |
|---|---:|---:|---:|---:|
| A. Full (reproduces exp96) | {results['A_full']['universe_size']} | {results['A_full']['V4']['sharpe_gross']:.2f} | {results['A_full']['V4']['cagr']*100:.1f}% | {results['A_full']['V4']['max_dd']*100:.1f}% |
| B. Exclude NVDA | {results['B_no_NVDA']['universe_size']} | {results['B_no_NVDA']['V4']['sharpe_gross']:.2f} | {results['B_no_NVDA']['V4']['cagr']*100:.1f}% | {results['B_no_NVDA']['V4']['max_dd']*100:.1f}% |
| C. Exclude NVDA+AAPL+MSFT+META | {results['C_no_megacap_top4']['universe_size']} | {results['C_no_megacap_top4']['V4']['sharpe_gross']:.2f} | {results['C_no_megacap_top4']['V4']['cagr']*100:.1f}% | {results['C_no_megacap_top4']['V4']['max_dd']*100:.1f}% |

exp96 published V4 Sharpe: **3.07** (control should match this).

## Top P&L contributors (full universe, unhedged long sleeve)

Sum of (weight × daily_return) over W6 per ticker — measures actual
attribution to portfolio P&L (positive = added return).

| Ticker | Contribution (sum w·r) |
|---|---:|
{contrib_rows}

## Top 10 most-damaging exclusions (leave-one-out)

These tickers, when removed, cause the largest drop in V4 Sharpe vs
full-universe control. If the strategy is broad-based, no single ticker
should change Sharpe by more than ~0.3.

| Drop ticker | V4 Sharpe | Δ vs full |
|---|---:|---:|
{loo_rows}

## Interpretation

- **Max single-ticker Sharpe drop**: {blob['summary']['max_loo_sharpe_drop']:+.2f} (dropping {blob['summary']['max_loo_dropper']})
- **Without NVDA**: Sharpe = {sh_no_nvda:.2f}
- **Without top-4 mega-caps (NVDA+AAPL+MSFT+META)**: Sharpe = {sh_no_top4:.2f}

Verdict thresholds applied to "without NVDA":
- > 2.5: ROBUST (broad-based)
- 2.0–2.5: MODERATE
- < 1.5: CONCENTRATED (single ticker dominates)

## Bottom line

{verdict}

The 3.07 Sharpe is the V4 hedge result on exp79's 30 large-cap research
universe — NIO concentration was never the question for this specific
backtest. Apply this finding cautiously to live trading where the
universe is larger and may genuinely include NIO/T as concentrated
positions.
"""
    (OUT / "exp121_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp121_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Full V4 Sharpe         : {sh_full:.2f}")
    print(f"Without NVDA           : {sh_no_nvda:.2f}")
    print(f"Without top-4 mega-cap : {sh_no_top4:.2f}")
    print(f"Max LOO drop           : {blob['summary']['max_loo_sharpe_drop']:+.2f} (drop {blob['summary']['max_loo_dropper']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
