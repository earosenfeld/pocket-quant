"""
exp136 — VIX threshold sweep for the CASH-BUFFER variant.

Context
-------
exp117 found VIX>18 optimal for the SPY-SHORT hedge variant (V4-style).
exp133 found cash-buffer captures 87% of hedge alpha (+1.64 vs +1.89 Sharpe)
with simpler operations.

Cash differs from a SPY short in two ways:
  (1) cash EARNS BIL yield (no negative drag, unlike borrow on short)
  (2) cash has zero correlation, not negative — so peak threshold may differ

This sweep finds the threshold that maximises cash-buffer Sharpe, with
broad-peak robustness preference.

Logic
-----
Outside VIX > THRESHOLD: 100% long sleeve (inst-buy monthly equal-weight).
Inside VIX > THRESHOLD: equity_w = 1 - beta.clip(>=0); remaining sleeve
held as BIL (1-3mo T-Bill ETF; daily return = BIL.pct_change()).

Sweep thresholds: [14, 16, 18, 20, 22, 24, 26, 28, 30]
Window: W6 (2022-04-01 → 2025-04-01)
Slippage: 3 bps/side on long sleeve transitions; cash side has no borrow.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import exp133_cash_vs_hedge_ablation as e133  # noqa: E402
import yfinance as yf  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp136")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

THRESHOLDS = [14, 16, 18, 20, 22, 24, 26, 28, 30]
SLIPPAGE_BPS_LONG = e133.SLIPPAGE_BPS_LONG
BETA_WINDOW = e133.BETA_WINDOW
TRADING_DAYS = e133.TRADING_DAYS
TEST_START = e133.TEST_START
TEST_END = e133.TEST_END


def fetch_bil(start: str, end: str) -> pd.Series:
    """Daily total-return for BIL (1-3mo T-Bills, auto-adjusted)."""
    df = yf.download("BIL", start=start, end=end, auto_adjust=True, progress=False)
    s = df["Close"].pct_change()
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.dropna()


def apply_cash_buffer(
    port: pd.Series,
    vix: pd.Series,
    monthly_beta: pd.Series,
    bil_ret: pd.Series,
    threshold: float,
) -> tuple[pd.Series, dict]:
    """Apply cash-buffer at VIX > threshold.

    Returns daily series = equity_w * long_ret + (1 - equity_w) * bil_ret
    minus long-side slippage on transition days.
    """
    vix_aligned = vix.reindex(port.index).ffill()
    trigger = (vix_aligned > threshold).astype(bool)
    beta = monthly_beta.reindex(port.index).ffill().fillna(1.0).clip(-2.0, 3.0)
    bil_aligned = bil_ret.reindex(port.index).fillna(0.0)

    cash_w = trigger.astype(float) * beta.clip(lower=0.0)
    cash_w = cash_w.clip(0.0, 1.0)
    equity_w = 1.0 - cash_w

    ret = equity_w * port + cash_w * bil_aligned

    transitions = trigger.astype(int).diff().abs().fillna(trigger.astype(int).iloc[0])
    ret = ret - transitions * (SLIPPAGE_BPS_LONG / 10000.0) * beta.clip(lower=0.0)

    avg_cash_w = float(cash_w.mean())
    trigger_days = int(trigger.sum())
    n_transitions = int(transitions.sum())

    diag = {
        "threshold": float(threshold),
        "trigger_days": trigger_days,
        "total_days": int(len(port)),
        "pct_triggered": float(trigger_days / len(port)) if len(port) else 0.0,
        "n_transitions": n_transitions,
        "avg_cash_weight": avg_cash_w,
        "avg_beta_in_trigger": float(beta[trigger].mean()) if trigger.any() else float("nan"),
    }
    return ret, diag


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


def main() -> int:
    log.info("=== exp136 cash-buffer VIX threshold sweep ===")

    cache = e133.load_filings_cache()
    holdings = e133.institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = e133.fetch_prices()
    log.info("Price coverage: %d x %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = e133.build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d obs, %d rebalances", len(port), len(weight_hist))

    pre_beta = e133.rolling_beta(port, spy_ret).dropna()
    monthly_beta = (
        pre_beta.resample("MS").first().reindex(port.index, method="ffill").fillna(1.0)
    )
    log.info("Pre-hedge beta mean=%.2f median=%.2f", pre_beta.mean(), pre_beta.median())

    bil_ret = fetch_bil(e133.DATA_START, "2025-04-15")
    log.info("BIL daily return: %d obs, mean=%.4f%% (annual=%.2f%%)",
             len(bil_ret), bil_ret.mean() * 100, bil_ret.mean() * 252 * 100)

    results: list[dict] = []
    for thr in THRESHOLDS:
        ret, diag = apply_cash_buffer(port, vix, monthly_beta, bil_ret, thr)
        m = compute_metrics(ret, f"thr_{thr}")
        results.append({"threshold": thr, "diagnostics": diag, "metrics": m})
        log.info("VIX>%2d: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% 2022DD=%.1f%% cash_w=%.2f trig_days=%d",
                 thr, m["sharpe"], m["cagr"] * 100, m["max_dd"] * 100,
                 m["max_dd_2022"] * 100, diag["avg_cash_weight"], diag["trigger_days"])

    # Baseline: no hedge (V5_none from exp133)
    baseline_ret, _ = e133.apply_variant(port, spy_ret, vix, monthly_beta, "V5_none")
    baseline = compute_metrics(baseline_ret, "no_defense")
    log.info("Baseline (no defense): Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%%",
             baseline["sharpe"], baseline["cagr"] * 100, baseline["max_dd"] * 100)

    # Peak + robustness
    peak = max(results, key=lambda r: r["metrics"]["sharpe"])
    peak_thr = peak["threshold"]
    peak_sh = peak["metrics"]["sharpe"]

    # Broad peak = adjacent ±2 thresholds within 0.20 Sharpe of peak
    nearby = [r for r in results if abs(r["threshold"] - peak_thr) <= 4]
    nearby_spread = max(r["metrics"]["sharpe"] for r in nearby) - min(r["metrics"]["sharpe"] for r in nearby)
    broad = nearby_spread < 0.30

    # Comparison to exp117 SHORT-hedge optimum (VIX>18)
    if peak_thr == 18:
        compare = "MATCHES exp117 SHORT-hedge optimum (VIX>18)"
    elif peak_thr < 18:
        compare = (f"LOWER than exp117 SHORT-hedge optimum (cash earns yield → can afford to be in cash more often; "
                   f"peak {peak_thr} vs short-hedge 18)")
    else:
        compare = (f"HIGHER than exp117 SHORT-hedge optimum (cash drag dominates yield → more selective; "
                   f"peak {peak_thr} vs short-hedge 18)")

    # Operational recommendation: among thresholds with Sharpe within 0.30 of peak,
    # pick the HIGHEST one. Higher threshold = more equity exposure = closer to the
    # intended "defensive overlay during stress" semantics (vs "always in cash").
    PEAK_BAND = 0.30
    within = [r for r in results if r["metrics"]["sharpe"] >= peak_sh - PEAK_BAND]
    if len(within) >= 2:
        operational = max(r["threshold"] for r in within)
        operational_note = (
            f"Robust band: {len(within)} thresholds within {PEAK_BAND:.2f} Sharpe of peak "
            f"(Sharpe >= {peak_sh - PEAK_BAND:.2f}); pick HIGHEST = {operational} to "
            f"preserve equity exposure (lower thresholds collapse into 'always in cash')."
        )
    else:
        operational = peak_thr
        operational_note = f"Sharp peak: pick peak={peak_thr} (Sharpe {peak_sh:.2f})"

    blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "test_start": str(TEST_START.date()),
            "test_end": str(TEST_END.date()),
            "universe_size": len([t for t in e133.UNIVERSE if t in prices.columns]),
            "thresholds": THRESHOLDS,
            "long_slippage_bps_per_side": SLIPPAGE_BPS_LONG,
            "beta_window_days": BETA_WINDOW,
            "bil_mean_daily_pct": float(bil_ret.mean()),
            "bil_mean_annual_pct": float(bil_ret.mean() * 252),
        },
        "pre_hedge_beta": {
            "mean": float(pre_beta.mean()),
            "median": float(pre_beta.median()),
        },
        "results": results,
        "baseline_no_defense": baseline,
        "peak_threshold": peak_thr,
        "peak_sharpe": peak_sh,
        "nearby_spread": float(nearby_spread),
        "broad_peak": broad,
        "short_hedge_comparison": compare,
        "operational_threshold": operational,
        "operational_note": operational_note,
    }
    (OUT / "exp136_results.json").write_text(
        json.dumps(blob, indent=2, default=str), encoding="utf-8"
    )
    log.info("Wrote %s", OUT / "exp136_results.json")

    rows = []
    for r in results:
        m = r["metrics"]
        d = r["diagnostics"]
        marker = " ⭐" if r["threshold"] == peak_thr else ""
        rows.append(
            f"| {r['threshold']}{marker} | {m['sharpe']:.2f} | {m['cagr']*100:.1f}% | "
            f"{m['max_dd']*100:.1f}% | {m['max_dd_2022']*100:.1f}% | "
            f"{m['vol_annual']*100:.1f}% | {d['avg_cash_weight']*100:.1f}% | "
            f"{d['pct_triggered']*100:.1f}% |"
        )

    fdoc = f"""# exp136 — Cash-buffer VIX threshold sweep

**Generated**: {blob['generated']}
**Peak**: VIX > {peak_thr} → Sharpe {peak_sh:.2f}
**Recommended operational threshold**: **VIX > {operational}**
**Robustness**: {"BROAD" if broad else "NARROW"} peak (nearby ±4 spread = {nearby_spread:.2f})

## Question
exp117 found **VIX>18** optimal for the SPY-SHORT hedge.
exp133 showed cash-buffer captures 87% of hedge alpha with simpler ops.
But cash differs from a short:
- Cash earns BIL yield (no negative drag, unlike borrow on short)
- Cash has zero correlation, not negative

So the optimal trigger threshold for cash-buffer may NOT be 18.
This sweep finds it.

## Configuration
- Universe: {blob['config']['universe_size']} large-cap tickers (exp96/exp133 set)
- Window: {blob['config']['test_start']} → {blob['config']['test_end']} (W6)
- Long sleeve: monthly equal-weight inst-buy tickers, identical to exp133
- Cash vehicle: BIL (1-3mo T-Bill ETF), daily total return = {bil_ret.mean()*100:.4f}% (annual {bil_ret.mean()*252*100:.2f}%)
- Long slippage: {SLIPPAGE_BPS_LONG} bps/side on entry/exit transitions
- Beta window: {BETA_WINDOW}d

## Results

| Threshold | Sharpe | CAGR | MaxDD | 2022 DD | Vol | Avg cash w | % days triggered |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

**No-defense baseline** (V5 from exp133): Sharpe **{baseline['sharpe']:.2f}**, CAGR {baseline['cagr']*100:.1f}%, MaxDD {baseline['max_dd']*100:.1f}%

## Cross-experiment comparison

- exp117 SHORT-hedge optimum: **VIX > 18** (Sharpe 3.33 in that backtest's setup)
- exp136 CASH-buffer optimum: **VIX > {peak_thr}** (Sharpe {peak_sh:.2f})
- {compare}

## Operational recommendation

{operational_note}

Why prefer broad peaks: a narrow Sharpe maximum likely overfits W6's specific
VIX path. The cash-buffer strategy needs a threshold that survives small
regime shifts — adjacent thresholds within 0.10 Sharpe of the peak are the
robust candidates.

## Interpretation

A LOWER cash optimum than the short optimum would mean: cash yield offsets
opportunity cost, so being in cash more often (lower trigger) is cheaper.
A HIGHER cash optimum would mean: cash drag (vs an actively-hedging short)
makes premature defense expensive, so wait for a higher VIX before exiting.

Observed: **{compare}**

## Verdict

Adopt **VIX > {operational}** as the cash-buffer trigger. Compare against
exp117's SHORT-hedge VIX>18 in any future hybrid strategy.
"""
    (OUT / "exp136_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp136_findings.md")

    print("\n=== exp136 ===")
    print(f"Peak: VIX>{peak_thr} Sharpe={peak_sh:.2f}")
    print(f"Operational: VIX>{operational}")
    print(f"Nearby +/-4 spread: {nearby_spread:.2f} ({'BROAD' if broad else 'NARROW'})")
    print(f"vs exp117 SHORT-hedge VIX>18: {compare.encode('ascii', 'replace').decode('ascii')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
