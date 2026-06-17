"""
exp117: VIX threshold sweep on exp96 V4 (RETRY of exp104).

V4 logic: time-varying hedge ratio — 1.0 when VIX>THRESHOLD else 0.5.
Sweep thresholds [16, 18, 20, 22, 24, 26, 28, 30] + percentile triggers
(50/75/90th rolling-252d) to verify exp96 V4's choice of 22 wasn't
accidentally lucky.

Reuses exp96_beta_neutral helpers; only the VIX gate is varied.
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

import exp96_beta_neutral as e96  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("exp117")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

ABSOLUTE_THRESHOLDS = [16, 18, 20, 22, 24, 26, 28, 30]
PERCENTILE_TRIGGERS = [50, 75, 90]
PERCENTILE_WINDOW = 252


def hedge_with_gate(port: pd.Series, spy: pd.Series, gate: pd.Series) -> tuple[pd.Series, dict]:
    """Apply V4-style hedge using a boolean `gate` series (True => h=1.0, else 0.5)."""
    beta = e96.rolling_beta(port, spy).reindex(port.index).ffill()
    monthly_beta = beta.resample("MS").first().reindex(port.index, method="ffill")
    monthly_beta = monthly_beta.fillna(1.0).clip(-2.0, 3.0)

    gate_aligned = gate.reindex(port.index).ffill().fillna(False).astype(bool)
    h = pd.Series(np.where(gate_aligned, 1.0, 0.5), index=port.index)

    spy_aligned = spy.reindex(port.index).fillna(0)
    hedge_ret = -h * monthly_beta * spy_aligned
    hedged = port + hedge_ret

    realized_beta = pd.concat([hedged, spy_aligned], axis=1, keys=["h", "s"]).dropna()
    rb = float(realized_beta["h"].cov(realized_beta["s"]) / realized_beta["s"].var()) if len(realized_beta) > 30 else float("nan")
    cap_eff = float(1.0 / (1.0 + (h * monthly_beta).abs().mean()))

    return hedged, {
        "avg_hedge_ratio": float(h.mean()),
        "avg_beta": float(monthly_beta.mean()),
        "realized_post_hedge_beta": rb,
        "capital_efficiency": cap_eff,
        "days_hedged_pct": float(gate_aligned.mean() * 100.0),
    }


def apply_net_costs(hedged: pd.Series, diag: dict) -> pd.Series:
    avg_h_beta = abs(diag["avg_hedge_ratio"] * diag["avg_beta"])
    borrow_bps_yr = 5.0 * avg_h_beta
    return e96.apply_costs(hedged, borrow_bps_yr)


def main() -> int:
    log.info("=== exp117 VIX threshold sweep on exp96 V4 ===")

    cache = e96.load_filings_cache()
    holdings = e96.institution_holdings_by_period(cache)
    log.info("Loaded holdings for %d institutions", len(holdings))

    prices = e96.fetch_prices()
    log.info("Price coverage: %d x %d", *prices.shape)
    spy_ret = prices["SPY"].pct_change()
    vix = prices["^VIX"] if "^VIX" in prices.columns else pd.Series(20.0, index=prices.index)

    port, weight_hist = e96.build_long_sleeve_returns(prices, holdings)
    log.info("Long sleeve: %d daily obs, %d rebalances", len(port), len(weight_hist))

    vix_aligned = vix.reindex(port.index).ffill()

    results: list[dict] = []

    # ── Absolute thresholds ──
    for thr in ABSOLUTE_THRESHOLDS:
        gate = vix_aligned > thr
        hedged, diag = hedge_with_gate(port, spy_ret, gate)
        gross = e96.compute_metrics(hedged, f"abs_{thr}")
        net = e96.compute_metrics(apply_net_costs(hedged, diag), f"abs_{thr}_net")
        results.append({
            "trigger_type": "absolute",
            "threshold": thr,
            "label": f"VIX>{thr}",
            "diagnostics": diag,
            "gross": gross,
            "net": net,
        })
        log.info("VIX>%d: Sharpe gross=%.2f net=%.2f CAGR=%.1f%% MaxDD=%.1f%% days_hedged=%.1f%%",
                 thr, gross["sharpe_gross"], net["sharpe_gross"],
                 gross["cagr"] * 100, gross["max_dd"] * 100, diag["days_hedged_pct"])

    # ── Percentile triggers (rolling 252d) ──
    rolling_pct = vix_aligned.rolling(PERCENTILE_WINDOW, min_periods=60)
    for pct in PERCENTILE_TRIGGERS:
        cutoff = rolling_pct.quantile(pct / 100.0)
        gate = vix_aligned > cutoff
        hedged, diag = hedge_with_gate(port, spy_ret, gate)
        gross = e96.compute_metrics(hedged, f"pct_{pct}")
        net = e96.compute_metrics(apply_net_costs(hedged, diag), f"pct_{pct}_net")
        results.append({
            "trigger_type": "percentile",
            "threshold": pct,
            "label": f"VIX > p{pct}(252d)",
            "diagnostics": diag,
            "gross": gross,
            "net": net,
        })
        log.info("VIX>p%d: Sharpe gross=%.2f net=%.2f CAGR=%.1f%% MaxDD=%.1f%% days_hedged=%.1f%%",
                 pct, gross["sharpe_gross"], net["sharpe_gross"],
                 gross["cagr"] * 100, gross["max_dd"] * 100, diag["days_hedged_pct"])

    # ── Analyze ──
    abs_rows = [r for r in results if r["trigger_type"] == "absolute"]
    peak = max(abs_rows, key=lambda r: r["gross"]["sharpe_gross"])
    peak_thr = peak["threshold"]
    peak_sh = peak["gross"]["sharpe_gross"]

    v4_22_row = next(r for r in abs_rows if r["threshold"] == 22)
    v4_22_sh = v4_22_row["gross"]["sharpe_gross"]

    # exp96 V4 reported Sharpe (gross). Local reconstruction here may differ
    # slightly; we always compare to the 22-threshold result computed in THIS run.
    exp96_v4_sharpe_reported = None
    try:
        e96_blob = json.loads((OUT / "exp96_results.json").read_text())
        exp96_v4_sharpe_reported = e96_blob["variants"]["V4_vix_cond"]["gross"]["sharpe_gross"]
    except Exception:
        pass

    # Robustness: spread across neighboring thresholds (20-26 inclusive)
    neighbors = [r for r in abs_rows if 20 <= r["threshold"] <= 26]
    neighbor_sharpes = [r["gross"]["sharpe_gross"] for r in neighbors]
    neighbor_spread = max(neighbor_sharpes) - min(neighbor_sharpes)
    robust = neighbor_spread < 0.30  # broad plateau if spread <0.3

    if peak_sh > 3.07 + 0.30 and peak_thr != 22:
        verdict = f"SHIP — switch threshold to {peak_thr} (Sharpe {peak_sh:.2f} beats reported 3.07 by >0.30)"
    elif abs(peak_sh - v4_22_sh) <= 0.10:
        verdict = f"CONFIRM exp96 V4 — threshold 22 is within 0.10 of peak (peak={peak_thr}@{peak_sh:.2f}, 22={v4_22_sh:.2f})"
    else:
        verdict = f"MARGINAL — peak at {peak_thr} (Sharpe {peak_sh:.2f}) vs 22 (Sharpe {v4_22_sh:.2f}); diff {peak_sh - v4_22_sh:+.2f}, below 0.30 SHIP bar"

    robustness_note = (f"BROAD plateau (Sharpe spread 20-26 = {neighbor_spread:.2f} < 0.30) — robust"
                       if robust else
                       f"NARROW peak (Sharpe spread 20-26 = {neighbor_spread:.2f} >= 0.30) — possibly overfit")

    out_blob = {
        "generated": datetime.now().isoformat(),
        "config": {
            "universe_size": len([t for t in e96.UNIVERSE if t in prices.columns]),
            "test_start": str(e96.TEST_START.date()),
            "test_end": str(e96.TEST_END.date()),
            "absolute_thresholds": ABSOLUTE_THRESHOLDS,
            "percentile_triggers": PERCENTILE_TRIGGERS,
            "percentile_window_days": PERCENTILE_WINDOW,
            "hedge_ratio_when_gate_true": 1.0,
            "hedge_ratio_when_gate_false": 0.5,
            "slippage_bps_per_side_long": e96.SLIPPAGE_BPS,
            "beta_window_days": e96.BETA_WINDOW,
        },
        "long_sleeve_n_rebalances": len(weight_hist),
        "results": results,
        "peak": {"threshold": peak_thr, "sharpe": peak_sh, "label": peak["label"]},
        "v4_at_22_local": {"sharpe": v4_22_sh, "max_dd": v4_22_row["gross"]["max_dd"]},
        "exp96_v4_sharpe_reported": exp96_v4_sharpe_reported,
        "neighbor_spread_20_to_26": neighbor_spread,
        "robust": robust,
        "robustness_note": robustness_note,
        "verdict": verdict,
    }

    (OUT / "exp117_results.json").write_text(json.dumps(out_blob, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp117_results.json")

    # ── Findings markdown ──
    abs_table = "\n".join(
        f"| {r['threshold']} | {r['gross']['sharpe_gross']:.2f} | {r['net']['sharpe_gross']:.2f} | "
        f"{r['gross']['cagr']*100:.1f}% | {r['gross']['max_dd']*100:.1f}% | "
        f"{r['diagnostics']['days_hedged_pct']:.1f}% |"
        for r in abs_rows
    )
    pct_rows = [r for r in results if r["trigger_type"] == "percentile"]
    pct_table = "\n".join(
        f"| p{r['threshold']} | {r['gross']['sharpe_gross']:.2f} | {r['net']['sharpe_gross']:.2f} | "
        f"{r['gross']['cagr']*100:.1f}% | {r['gross']['max_dd']*100:.1f}% | "
        f"{r['diagnostics']['days_hedged_pct']:.1f}% |"
        for r in pct_rows
    )

    fdoc = f"""# exp117 — VIX threshold sweep on exp96 V4 (RETRY of exp104)

**Generated**: {out_blob['generated']}
**Verdict**: **{verdict}**
**Robustness**: {robustness_note}

## Goal
exp96 V4 chose VIX>22 as the hedge-activation threshold (h=1.0 when VIX>22 else h=0.5).
exp104 crashed without output. This sweep verifies the threshold isn't an
accidentally lucky pick by testing absolute cutoffs [16..30] and rolling
percentile triggers (50/75/90th over 252d).

## Configuration
- Universe: {out_blob['config']['universe_size']} large-cap tickers (exp96/exp79 set)
- Window: {out_blob['config']['test_start']} -> {out_blob['config']['test_end']} (W6)
- Rebalance: monthly equal-weight long sleeve of inst-buy tickers
- Hedge: SPY-return overlay; h=1.0 when gate True, h=0.5 otherwise
- Long-sleeve slippage: {e96.SLIPPAGE_BPS} bps/side
- Net column adds 5 bps/yr borrow drag scaled by avg(|h*beta|)

## Absolute VIX thresholds

| Threshold | Sharpe (gross) | Sharpe (net) | CAGR | MaxDD | Days hedged |
|---:|---:|---:|---:|---:|---:|
{abs_table}

## Percentile triggers (rolling {PERCENTILE_WINDOW}d)

| Trigger | Sharpe (gross) | Sharpe (net) | CAGR | MaxDD | Days hedged |
|---|---:|---:|---:|---:|---:|
{pct_table}

## Headline
- **Peak**: VIX>{peak_thr} -> Sharpe {peak_sh:.2f}
- **exp96 V4 (VIX>22) here**: Sharpe {v4_22_sh:.2f}
- **exp96 V4 (VIX>22) reported in exp96_results.json**: {f"{exp96_v4_sharpe_reported:.2f}" if exp96_v4_sharpe_reported is not None else "n/a"}
- **Neighbor spread 20..26**: {neighbor_spread:.2f}

## Verdict reasoning
- SHIP new threshold if peak Sharpe beats 3.07 by >0.30
- CONFIRM exp96 V4 if 22's Sharpe is within 0.10 of peak
- Otherwise MARGINAL (flag honestly)

{robustness_note}

## Interpretation
A broad plateau across nearby thresholds means the hedge gate is robust to small
VIX-threshold mis-specification. A narrow peak would suggest exp96 V4's 22 is
likely overfit to the W6 sample and the hedge logic should be either widened
(percentile trigger) or de-emphasized.
"""
    (OUT / "exp117_findings.md").write_text(fdoc, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp117_findings.md")

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"Peak: VIX>{peak_thr} Sharpe={peak_sh:.2f}")
    print(f"At 22 (local): Sharpe={v4_22_sh:.2f}")
    if exp96_v4_sharpe_reported is not None:
        print(f"exp96 V4 reported: Sharpe={exp96_v4_sharpe_reported:.2f}")
    print(f"Robustness: {robustness_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
