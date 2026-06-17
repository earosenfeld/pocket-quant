"""
exp109: Regime-conditional inst_score gates.

At each monthly rebalance, classify SPY regime via clustering.classify_regime
(BULL_CALM / BULL_VOLATILE / NEUTRAL / BEAR_GRINDING / BEAR_CRISIS) and apply
a regime-specific inst_score threshold. Compares to the uniform 0.03 baseline
and exp96 hedge benchmarks.

The production inst_score >0.03 gate is proxied here (same as exp96) by
"≥k institutions INCREASING in the most-recent 13F". The threshold-to-count
discretization used in this experiment:

    inst_score threshold | min institutions increasing
    0.02                 | 1
    0.025/0.03           | 2  (production baseline)
    0.035/0.04           | 3
    0.05                 | 4

Variants
--------
V1 baseline   — uniform 0.03 (≥2 inst)
V2 4-bucket   — BULL_CALM 0.02 / NEUTRAL 0.03 / VOLATILE 0.04 / BEAR 0.05
V3 5-bucket   — BULL_CALM 0.025 / BULL_VOLATILE 0.035 / NEUTRAL 0.04 /
                BEAR_GRINDING 0.05 / BEAR_CRISIS skip
V4 BEAR confirm — uniform 0.03 but in BEAR regimes also require positive
                60-day price momentum (ml_prob>0.55 proxy)
V5 BEAR_CRISIS pause — uniform 0.03, no BUYs in BEAR_CRISIS regime

Window: 2022-04-01 → 2025-04-01 (W6 holdout).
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

from clustering import classify_regime

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp109")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2018-01-01"
SLIPPAGE_BPS = 3.0
MOMENTUM_LOOKBACK = 60  # days for V4 BEAR-confirm momentum proxy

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

# Discrete thresholds: inst_score float → min count of institutions increasing
THRESHOLD_TO_COUNT = {
    0.02: 1,
    0.025: 1,
    0.03: 2,
    0.035: 2,
    0.04: 3,
    0.05: 4,
}


def threshold_to_count(thr: float) -> int:
    """Map inst_score threshold to discrete institution-count gate."""
    if thr in THRESHOLD_TO_COUNT:
        return THRESHOLD_TO_COUNT[thr]
    # piecewise mapping
    if thr <= 0.02:
        return 1
    if thr <= 0.03:
        return 2
    if thr <= 0.04:
        return 3
    return 4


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


def institutions_increasing(holdings: dict, rb: pd.Timestamp) -> dict[str, int]:
    """Map ticker → count of tracked institutions INCREASING in most-recent
    filing visible by rb − 45 days."""
    cutoff = rb - pd.Timedelta(days=45)
    counts: dict[str, int] = {}
    for inst_name, periods in holdings.items():
        visible = sorted([p for p in periods if pd.Timestamp(p) <= cutoff])
        if len(visible) < 2:
            continue
        curr = periods[visible[-1]]
        prev = periods[visible[-2]]
        for tk in UNIVERSE:
            if curr.get(tk, 0) > prev.get(tk, 0) and curr.get(tk, 0) > 0:
                counts[tk] = counts.get(tk, 0) + 1
    return counts


def fetch_prices() -> pd.DataFrame:
    tickers = UNIVERSE + ["SPY", "^VIX"]
    log.info("Fetching prices: %d tickers (%s → 2025-04-15)", len(tickers), DATA_START)
    df = yf.download(tickers, start=DATA_START, end="2025-04-15",
                     auto_adjust=True, progress=False)["Close"]
    df = df.ffill().dropna(axis=1, how="all")
    return df


# ──────────────────────────────────────────────────────────────────────
# Variant gate logic
# ──────────────────────────────────────────────────────────────────────
def regime_threshold(variant: str, regime: str) -> float | None:
    """Return inst_score threshold for variant×regime, or None to SKIP buys."""
    if variant == "V1_uniform":
        return 0.03
    if variant == "V2_4bucket":
        return {
            "BULL_CALM": 0.02,
            "NEUTRAL": 0.03,
            "BULL_VOLATILE": 0.04,
            "BEAR_GRINDING": 0.05,
            "BEAR_CRISIS": 0.05,
            "INSUFFICIENT_DATA": 0.03,
        }.get(regime, 0.03)
    if variant == "V3_5bucket":
        return {
            "BULL_CALM": 0.025,
            "BULL_VOLATILE": 0.035,
            "NEUTRAL": 0.04,
            "BEAR_GRINDING": 0.05,
            "BEAR_CRISIS": None,
            "INSUFFICIENT_DATA": 0.04,
        }.get(regime, 0.04)
    if variant == "V4_bear_confirm":
        return 0.03  # threshold same; momentum extra-filter applied below
    if variant == "V5_crisis_pause":
        return None if regime == "BEAR_CRISIS" else 0.03
    raise ValueError(variant)


def select_tickers(
    variant: str,
    regime: str,
    inc_counts: dict[str, int],
    rb: pd.Timestamp,
    prices: pd.DataFrame,
    universe: list[str],
) -> list[str]:
    """Apply variant gate at one rebalance."""
    thr = regime_threshold(variant, regime)
    if thr is None:
        return []
    min_count = threshold_to_count(thr)
    picked = [t for t in universe if inc_counts.get(t, 0) >= min_count]

    if variant == "V4_bear_confirm" and regime in ("BEAR_GRINDING", "BEAR_CRISIS"):
        # extra ml_prob>0.55 proxy: positive 60d momentum
        rb_idx = prices.index.searchsorted(rb)
        if rb_idx >= MOMENTUM_LOOKBACK and rb_idx <= len(prices) - 1:
            window = prices.iloc[rb_idx - MOMENTUM_LOOKBACK:rb_idx]
            mom = window.iloc[-1] / window.iloc[0] - 1.0
            picked = [t for t in picked if t in mom.index and mom[t] > 0]
    return picked


# ──────────────────────────────────────────────────────────────────────
# Backtest one variant
# ──────────────────────────────────────────────────────────────────────
def run_variant(
    variant: str,
    prices: pd.DataFrame,
    holdings: dict,
    spy_returns: pd.Series,
    vix: pd.Series,
    yc: pd.Series,
) -> tuple[pd.Series, list[dict]]:
    universe = [t for t in UNIVERSE if t in prices.columns]
    rets_all = prices[universe].pct_change()
    test_rets = rets_all.loc[TEST_START:TEST_END]
    # rebalance dates: first trading day of each month
    rebal_seed = test_rets.resample("MS").first().dropna(how="all").index
    rebal = sorted({test_rets.index[test_rets.index.searchsorted(d)]
                    for d in rebal_seed if d <= test_rets.index[-1]})

    weight_history: list[dict] = []
    prev_w: dict = {}
    out: list[tuple[pd.Timestamp, float, str]] = []

    for i, rb in enumerate(rebal):
        # Classify regime using SPY data strictly before rb
        spy_hist = spy_returns.loc[:rb].iloc[:-1] if rb in spy_returns.index else spy_returns.loc[:rb]
        vix_hist = vix.loc[:rb] if len(vix) else pd.Series(dtype=float)
        yc_hist = yc.loc[:rb] if len(yc) else pd.Series(dtype=float)
        regime = classify_regime(spy_hist, vix_hist, yc_hist)

        inc_counts = institutions_increasing(holdings, rb)
        tickers = select_tickers(variant, regime, inc_counts, rb, prices, universe)

        if tickers:
            w = {t: 1.0 / len(tickers) for t in tickers}
        else:
            w = {}  # all-cash this period

        turnover = sum(abs(w.get(t, 0) - prev_w.get(t, 0))
                       for t in set(list(w) + list(prev_w)))
        weight_history.append({
            "date": rb.strftime("%Y-%m-%d"),
            "regime": regime,
            "n": len(tickers),
            "tickers": tickers,
            "turnover": float(turnover),
        })

        end = rebal[i + 1] if i + 1 < len(rebal) else test_rets.index[-1]
        period = test_rets.loc[rb:end]
        if len(period) <= 1:
            continue
        period = period.iloc[1:]

        if tickers:
            sub = period[tickers].fillna(0)
            port_rets = (sub.values * np.array([w[t] for t in tickers])).sum(axis=1)
        else:
            port_rets = np.zeros(len(period))

        if turnover > 0 and len(port_rets) > 0:
            port_rets = port_rets.copy()
            port_rets[0] -= turnover * SLIPPAGE_BPS / 10000.0

        for d, r in zip(period.index, port_rets):
            out.append((d, float(r), regime))

        prev_w = w

    if not out:
        return pd.Series(dtype=float), weight_history

    df = pd.DataFrame(out, columns=["date", "ret", "regime"]).set_index("date")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    s = df["ret"].copy()
    s.attrs["regime_per_day"] = df["regime"]
    return s, weight_history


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
    return {
        "label": label,
        "n_days": int(len(s)),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "vol_annual": float(s.std() * np.sqrt(TRADING_DAYS)),
        "total_return": float(nav.iloc[-1] - 1),
    }


def per_regime_sharpe(s: pd.Series, regime_series: pd.Series) -> dict:
    """Sharpe of returns within each regime subset."""
    out = {}
    aligned = pd.concat([s, regime_series.rename("regime")], axis=1, join="inner").dropna()
    for regime, grp in aligned.groupby("regime"):
        r = grp.iloc[:, 0]
        if len(r) < 5 or r.std() == 0:
            out[regime] = {"n_days": int(len(r)), "sharpe": float("nan"),
                           "avg_return_bps": float(r.mean() * 10000) if len(r) else 0.0}
        else:
            out[regime] = {
                "n_days": int(len(r)),
                "sharpe": float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)),
                "avg_return_bps": float(r.mean() * 10000),
            }
    return out


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> int:
    log.info("=== exp109 regime-conditional inst_score gates ===")
    cache = load_filings_cache()
    holdings = institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = fetch_prices()
    log.info("Price coverage: %d × %d", *prices.shape)
    spy_returns = prices["SPY"].pct_change().dropna()
    vix = prices["^VIX"].dropna() if "^VIX" in prices.columns else pd.Series(dtype=float)
    yc = pd.Series(dtype=float)  # classify_regime doesn't use it internally

    variants = ["V1_uniform", "V2_4bucket", "V3_5bucket", "V4_bear_confirm", "V5_crisis_pause"]
    results: dict = {}
    regime_days_total: dict = {}

    for v in variants:
        log.info("--- Running %s ---", v)
        s, whist = run_variant(v, prices, holdings, spy_returns, vix, yc)
        if len(s) == 0:
            log.warning("Variant %s produced empty return series", v)
            continue
        regime_series = s.attrs["regime_per_day"]
        m = compute_metrics(s, v)
        per_regime = per_regime_sharpe(s, regime_series)

        # capture regime-day counts once
        if not regime_days_total:
            regime_days_total = {k: v_["n_days"] for k, v_ in per_regime.items()}

        avg_n = float(np.mean([w["n"] for w in whist]))
        empty_periods = sum(1 for w in whist if w["n"] == 0)
        results[v] = {
            "metrics": m,
            "per_regime": per_regime,
            "avg_n_holdings": avg_n,
            "n_rebalances": len(whist),
            "empty_periods": empty_periods,
            "weight_history": whist,
        }
        log.info("%s: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% avg_n=%.1f empty=%d",
                 v, m["sharpe"], m["cagr"] * 100, m["max_dd"] * 100, avg_n, empty_periods)

    # SPY benchmark
    spy_w6 = spy_returns.loc[TEST_START:TEST_END]
    spy_metrics = compute_metrics(spy_w6, "SPY")
    log.info("SPY: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%%",
             spy_metrics["sharpe"], spy_metrics["cagr"] * 100, spy_metrics["max_dd"] * 100)

    # Verdict
    baseline_sh = results["V1_uniform"]["metrics"]["sharpe"]
    challenger = {v: results[v]["metrics"]["sharpe"] for v in variants if v != "V1_uniform" and v in results}
    best_v = max(challenger, key=challenger.get) if challenger else None
    best_sh = challenger[best_v] if best_v else float("nan")

    if best_sh > 2.0:
        verdict = f"SHIP standalone — {best_v} Sharpe {best_sh:.2f} clears 2.0"
    elif best_sh > baseline_sh + 0.2:
        verdict = f"SHIP — {best_v} Sharpe {best_sh:.2f} beats baseline {baseline_sh:.2f} by >0.2"
    elif best_sh > baseline_sh:
        verdict = f"NO-SHIP — best challenger {best_v} {best_sh:.2f} only marginally above baseline {baseline_sh:.2f}"
    else:
        verdict = f"NO-SHIP — uniform 0.03 baseline {baseline_sh:.2f} is best; regime gating adds noise"

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len([t for t in UNIVERSE if t in prices.columns]),
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "rebalance": "monthly",
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "threshold_to_count_map": THRESHOLD_TO_COUNT,
        },
        "variants": {v: {k: r[k] for k in r if k != "weight_history"}
                     for v, r in results.items()},
        "regime_days_total_baseline": regime_days_total,
        "spy_benchmark": spy_metrics,
        "external_baselines": {
            "inst_score_quoted_baseline": {"sharpe": 1.67, "cagr": 0.216, "max_dd": -0.137},
            "exp96_V1_full_hedge": {"sharpe": 1.88, "max_dd": -0.024},
            "exp96_V4_vix_conditional": {"sharpe": 3.07, "max_dd": -0.044},
        },
        "best_challenger": best_v,
        "best_challenger_sharpe": best_sh,
        "baseline_sharpe": baseline_sh,
        "verdict": verdict,
    }

    (OUT / "exp109_results.json").write_text(
        json.dumps(out_blob, indent=2, default=str), encoding="utf-8"
    )
    log.info("Wrote %s", OUT / "exp109_results.json")

    # Markdown findings
    rows = []
    for v in variants:
        if v not in results:
            continue
        m = results[v]["metrics"]
        rows.append(
            f"| {v} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | {m['max_dd']*100:.1f}% | "
            f"{m['vol_annual']*100:.1f}% | {results[v]['avg_n_holdings']:.1f} | "
            f"{results[v]['empty_periods']} |"
        )

    # per-regime breakdown for baseline + best
    def regime_table(v: str) -> str:
        if v not in results:
            return "(no data)"
        lines = ["| Regime | n_days | Sharpe | Avg ret (bps/day) |", "|---|---:|---:|---:|"]
        for reg, stats in sorted(results[v]["per_regime"].items()):
            sh = stats["sharpe"]
            sh_s = f"{sh:.2f}" if sh == sh else "nan"
            lines.append(f"| {reg} | {stats['n_days']} | {sh_s} | {stats['avg_return_bps']:.1f} |")
        return "\n".join(lines)

    fdoc = f"""# exp109 — Regime-conditional inst_score gates

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**

## Configuration
- Universe: {out_blob['config']['universe_size']} large-cap tickers (exp79 set)
- Window: {out_blob['config']['test_start']} → {out_blob['config']['test_end']} (W6 holdout)
- Rebalance: monthly first-trading-day; {SLIPPAGE_BPS} bps/side slippage
- Regime: SPY-only `classify_regime()` (63-day lookback) computed strictly pre-rebalance
- Inst signal: count of tracked institutions INCREASING in most-recent 13F visible
  by rb − 45d. Threshold→count map: {THRESHOLD_TO_COUNT}

## Variants summary

| Variant | Sharpe | CAGR | MaxDD | Vol(ann) | Avg n | Empty rebalances |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Days per regime (baseline V1, holds true for all variants since regime is exogenous)

| Regime | n_days |
|---|---:|
{chr(10).join(f"| {r} | {d} |" for r, d in sorted(regime_days_total.items()))}

## Per-regime sub-period Sharpe — V1 (baseline)

{regime_table('V1_uniform')}

## Per-regime sub-period Sharpe — best challenger ({best_v})

{regime_table(best_v) if best_v else '(none)'}

## External benchmarks

| Strategy | Sharpe | MaxDD |
|---|---:|---:|
| SPY B&H (W6) | {spy_metrics['sharpe']:.2f} | {spy_metrics['max_dd']*100:.1f}% |
| inst_score 0.03 quoted | 1.67 | -13.7% |
| exp96 V1 full hedge | 1.88 | -2.4% |
| exp96 V4 VIX-conditional | 3.07 | -4.4% |

## Verdict reasoning
- SHIP standalone if best challenger Sharpe > 2.0
- SHIP if best challenger Sharpe > baseline + 0.2
- Otherwise NO-SHIP — uniform threshold is right; regime gating adds noise
- Observed: baseline Sharpe {baseline_sh:.2f}, best challenger {best_v} Sharpe {best_sh:.2f}

## Notes
- Local reconstruction Sharpe is intentionally below the quoted 1.67 because the
  proxy (≥k institutions INCREASING) is coarser than the production inst_score.
  What matters here is the *ratio* of challenger to baseline.
- BEAR regimes have small sample sizes in 2022-04→2025-04 (mostly 2022 selloff).
  Per-regime numbers are directional, not precise.
"""
    (OUT / "exp109_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp109_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Baseline V1 Sharpe={baseline_sh:.2f}")
    print(f"Best challenger {best_v} Sharpe={best_sh:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
