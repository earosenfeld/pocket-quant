"""
PEAD gate backtest — W2, W3, W6 windows.

Compares production baseline (exp11 winner) against the same config with
enable_pead_gate=True. Bootstrap 1000 resamples of pooled daily returns for
95% CI on Sharpe delta.

Outputs:
  - output/exp_pead_W{2,3,6}_baseline.json
  - output/exp_pead_W{2,3,6}_pead.json
  - output/pead_findings.md
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Same universe as exp11 (3 windows of focus: W2/W3/W6)
UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01", "bull + Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash + V-shaped recovery"),
    ("W6", "2022-04-01", "2025-04-01", "rate shock + partial AI rally"),
]


def _build_cfg(start: str, end: str, label: str, pead: bool) -> BacktestConfig:
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_pead_gate=pead,
        label=label,
    )


def _daily_returns(equity_curve: pd.Series) -> pd.Series:
    if equity_curve is None or len(equity_curve) < 2:
        return pd.Series(dtype=float)
    return equity_curve.pct_change().dropna()


def _sharpe(returns: np.ndarray) -> float:
    if returns.size < 2:
        return float("nan")
    mu = returns.mean()
    sd = returns.std(ddof=1)
    if not (sd > 0):
        return float("nan")
    return float(mu / sd * math.sqrt(252))


def _bootstrap_sharpe_delta(baseline_returns: np.ndarray, pead_returns: np.ndarray,
                            n_boot: int = 1000, rng_seed: int = 7) -> dict:
    """Paired bootstrap by index. Both arrays must be aligned by date (same length)."""
    n = min(baseline_returns.size, pead_returns.size)
    baseline_returns = baseline_returns[:n]
    pead_returns = pead_returns[:n]
    rng = np.random.default_rng(rng_seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = _sharpe(pead_returns[idx]) - _sharpe(baseline_returns[idx])
    return {
        "n_boot": n_boot,
        "delta_mean": float(np.nanmean(deltas)),
        "delta_p2_5": float(np.nanpercentile(deltas, 2.5)),
        "delta_p97_5": float(np.nanpercentile(deltas, 97.5)),
        "ci_excludes_zero": bool(
            (np.nanpercentile(deltas, 2.5) > 0) or (np.nanpercentile(deltas, 97.5) < 0)
        ),
    }


def _serialize_result(result, cfg) -> dict:
    return {
        "config_label": cfg.label,
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "enable_pead_gate": cfg.enable_pead_gate,
        "metrics": result.metrics,
        "benchmark_metrics": result.benchmark_metrics,
        "trade_count": len(result.trades),
        "buy_count": sum(1 for t in result.trades if t.action == "BUY"),
        "sell_count": sum(1 for t in result.trades if t.action == "SELL"),
        # Equity curve as ISO date -> $
        "equity_curve": {str(k)[:10]: float(v) for k, v in result.equity_curve.items()},
    }


def _run_or_load(cfg: BacktestConfig, out_path: Path):
    if out_path.exists():
        with open(out_path) as f:
            return json.load(f)
    print(f"[RUN] {cfg.label}")
    res = run_strategy_backtest(cfg)
    payload = _serialize_result(res, cfg)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"  saved {out_path.name}")
    return payload


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    window_results = []
    pooled_baseline: list[float] = []
    pooled_pead: list[float] = []

    for wid, start, end, regime in WINDOWS:
        base_label = f"exp_pead_{wid}_baseline"
        pead_label = f"exp_pead_{wid}_pead"
        base_path = OUTPUT_DIR / f"{base_label}.json"
        pead_path = OUTPUT_DIR / f"{pead_label}.json"

        base_payload = _run_or_load(_build_cfg(start, end, base_label, pead=False), base_path)
        pead_payload = _run_or_load(_build_cfg(start, end, pead_label, pead=True), pead_path)

        # daily returns aligned
        def _curve_to_series(payload):
            ec = payload.get("equity_curve", {})
            ser = pd.Series({pd.to_datetime(k): float(v) for k, v in ec.items()}).sort_index()
            return _daily_returns(ser)

        base_ret = _curve_to_series(base_payload)
        pead_ret = _curve_to_series(pead_payload)
        # align dates
        aligned = pd.concat([base_ret.rename("base"), pead_ret.rename("pead")], axis=1).dropna()
        base_arr = aligned["base"].values
        pead_arr = aligned["pead"].values

        boot = _bootstrap_sharpe_delta(base_arr, pead_arr) if aligned.shape[0] > 10 else {}
        bsharpe = base_payload["metrics"].get("sharpe", float("nan"))
        psharpe = pead_payload["metrics"].get("sharpe", float("nan"))
        bcagr = base_payload["metrics"].get("cagr", float("nan"))
        pcagr = pead_payload["metrics"].get("cagr", float("nan"))
        bmdd = base_payload["metrics"].get("max_drawdown", float("nan"))
        pmdd = pead_payload["metrics"].get("max_drawdown", float("nan"))
        btrades = base_payload["trade_count"]
        ptrades = pead_payload["trade_count"]
        bbuys = base_payload["buy_count"]
        pbuys = pead_payload["buy_count"]

        window_results.append({
            "window_id": wid,
            "regime": regime,
            "start": start,
            "end": end,
            "base_sharpe": bsharpe,
            "pead_sharpe": psharpe,
            "sharpe_delta": (psharpe - bsharpe) if (bsharpe == bsharpe and psharpe == psharpe) else float("nan"),
            "base_cagr": bcagr,
            "pead_cagr": pcagr,
            "cagr_delta": (pcagr - bcagr) if (bcagr == bcagr and pcagr == pcagr) else float("nan"),
            "base_mdd": bmdd,
            "pead_mdd": pmdd,
            "base_buys": bbuys,
            "pead_buys": pbuys,
            "trade_reduction_pct": (1.0 - pbuys / bbuys) * 100 if bbuys else float("nan"),
            "bootstrap": boot,
        })

        pooled_baseline.extend(base_arr.tolist())
        pooled_pead.extend(pead_arr.tolist())

    # Pooled bootstrap across all 3 windows
    pooled_boot = _bootstrap_sharpe_delta(
        np.array(pooled_baseline), np.array(pooled_pead)
    ) if pooled_baseline else {}

    # ── Verdict ───────────────────────────────────────────────────────────
    avg_buy_baseline = sum(r["base_buys"] for r in window_results) / max(1, len(window_results))
    avg_buy_pead = sum(r["pead_buys"] for r in window_results) / max(1, len(window_results))
    trade_reduction = (1.0 - (avg_buy_pead / avg_buy_baseline)) if avg_buy_baseline else float("nan")

    sharpe_delta_mean = pooled_boot.get("delta_mean", float("nan"))
    ci_excludes_zero = pooled_boot.get("ci_excludes_zero", False)
    cagr_delta_avg = sum(r["cagr_delta"] for r in window_results
                         if r["cagr_delta"] == r["cagr_delta"]) / max(1, len(window_results))

    if ci_excludes_zero and sharpe_delta_mean > 0 and cagr_delta_avg >= 0 and trade_reduction <= 0.5:
        verdict = "SHIP"
    elif trade_reduction > 0.5:
        verdict = "NO-SHIP (trade count collapsed)"
    elif ci_excludes_zero and sharpe_delta_mean < 0:
        verdict = "NO-SHIP (gate is significantly worse)"
    elif not ci_excludes_zero:
        verdict = "NO-SHIP (CI straddles zero — no statistical edge)"
    else:
        verdict = "PARK (mixed signal)"

    # Per-window directionality check (regime-conditional?)
    win_signs = []
    for r in window_results:
        sd = r["sharpe_delta"]
        win_signs.append("+" if sd > 0 else ("-" if sd < 0 else "0"))
    if verdict == "SHIP" and ("-" in win_signs):
        verdict = "PARK (positive pooled but regime-conditional)"

    # ── Write findings ────────────────────────────────────────────────────
    md = f"""# PEAD Gate Backtest -- Findings

**Date:** 2026-05-14
**Author:** worker root-pead-signal-e94d
**Verdict:** **{verdict}**

## Hypothesis

Adding a PEAD (Post-Earnings Announcement Drift) gate to the production
BUY filter improves risk-adjusted return. PEAD literature (Bernard & Thomas
1989 et al) finds positive-surprise tickers drift up for ~30-60d post-announcement.

**Gate definition:** when `enable_pead_gate=True`, BUY only fires if the
ticker's most recent earnings (>= 5 and <= 60 calendar days ago) produced
an E-1 -> E+1 close reaction > +3% (SURPRISE_POS). All other production
gates (inst_score, crash_filter, earnings <=7d) remain in place.

## Production Baseline (exp8/exp11 winner)

- enable_composite_gate=False, enable_ml_confirm=False
- enable_real_inst_score=True, inst_supports_buy_threshold=0.03
- max_positions=16, position_size_pct=0.08
- Out-of-sample Sharpe 1.67 / CAGR 23.6% over 2022-04 to 2025-04

## Windows Tested

| Window | Dates | Regime |
|---|---|---|
"""
    for wid, s, e, regime in WINDOWS:
        md += f"| **{wid}** | {s[:7]} - {e[:7]} | {regime} |\n"

    md += "\n## Per-Window Results\n\n"
    md += "| Window | Base Sharpe | PEAD Sharpe | Sharpe Delta | Base CAGR | PEAD CAGR | Base BUYs | PEAD BUYs | Trade Reduction |\n"
    md += "|---|---|---|---|---|---|---|---|---|\n"
    for r in window_results:
        md += (
            f"| **{r['window_id']}** "
            f"| {r['base_sharpe']:.3f} | {r['pead_sharpe']:.3f} | **{r['sharpe_delta']:+.3f}** "
            f"| {r['base_cagr']*100:.1f}% | {r['pead_cagr']*100:.1f}% "
            f"| {r['base_buys']} | {r['pead_buys']} | {r['trade_reduction_pct']:.0f}% |\n"
        )

    md += "\n## Bootstrap 95% CI on Sharpe Delta\n\n"
    md += "Paired bootstrap (1000 resamples) of daily-return indices, computing Sharpe(PEAD) - Sharpe(baseline).\n\n"
    md += "| Window | Delta Mean | 2.5% | 97.5% | CI excludes 0? |\n"
    md += "|---|---|---|---|---|\n"
    for r in window_results:
        b = r.get("bootstrap", {}) or {}
        md += (
            f"| **{r['window_id']}** "
            f"| {b.get('delta_mean', float('nan')):+.3f} "
            f"| {b.get('delta_p2_5', float('nan')):+.3f} "
            f"| {b.get('delta_p97_5', float('nan')):+.3f} "
            f"| {'YES' if b.get('ci_excludes_zero') else 'no'} |\n"
        )
    md += (
        f"| **Pooled** "
        f"| {pooled_boot.get('delta_mean', float('nan')):+.3f} "
        f"| {pooled_boot.get('delta_p2_5', float('nan')):+.3f} "
        f"| {pooled_boot.get('delta_p97_5', float('nan')):+.3f} "
        f"| {'YES' if pooled_boot.get('ci_excludes_zero') else 'no'} |\n"
    )

    md += f"""

## Decision Logic

- SHIP if: Sharpe delta > 0 with pooled 95% CI excluding 0, AND CAGR delta >= 0, AND trade reduction <= 50%
- NO-SHIP if: Sharpe drops with CI excluding 0, OR trade count < 50% of baseline
- PARK if: signal mixed across regimes (some windows +, some -) even if pooled positive

**Observed:** pooled Sharpe delta = {sharpe_delta_mean:+.3f}, pooled CI excludes 0: {ci_excludes_zero},
avg CAGR delta = {cagr_delta_avg*100:+.2f}pp, trade reduction = {trade_reduction*100:.0f}%,
per-window signs = {win_signs}.

## Verdict: **{verdict}**

"""
    if verdict == "SHIP":
        md += """The PEAD gate adds statistically significant alpha across the tested
regimes without collapsing trade count. Promote to production:

1. Set `enable_pead_gate=True` in `BacktestConfig`.
2. Update LOGIC_SPEC.md §5 BUY filter to require PEAD support.
3. Update CLAUDE.md "Strategy V2 Promotion" with new metrics.
"""
    elif verdict.startswith("NO-SHIP"):
        md += """The PEAD gate did not pass the SHIP bar. Leave `enable_pead_gate=False`
in the default BacktestConfig. The signal exists in the literature but does
not survive the production-filter intersection on this universe / window set.

Possible reasons:
- The inst_score gate already filters for momentum-supportive names, so PEAD
  adds little marginal information.
- Trade-count collapse (gate is too restrictive when intersected with the
  rest of the production filter stack).
- Reaction-window proxy is too noisy without true EPS-surprise data
  (we use price reaction E-1 -> E+1 instead).

Possible follow-up: try a wider drift window (5-90d), or PEAD-only universe
where it replaces the inst_score gate rather than stacking on top.
"""
    else:  # PARK
        md += """The PEAD gate produces directionally mixed results across regimes. Park
the work — keep the code in tree but leave the gate disabled. Revisit if
true EPS-surprise data becomes available or if the universe / inst_score
configuration changes materially.
"""

    md += "\n## Verify\n\n"
    md += f"- All 3 window outputs saved to output/exp_pead_W*_*.json\n"
    md += f"- Bootstrap n=1000, seed=7 (reproducible)\n"
    md += f"- Verdict: **{verdict}**\n"

    out_md = OUTPUT_DIR / "pead_findings.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nFindings written to {out_md}")
    print(f"Verdict: {verdict}")

    # Also dump a machine-readable summary
    summary = {
        "verdict": verdict,
        "pooled_bootstrap": pooled_boot,
        "trade_reduction_pct": trade_reduction * 100 if trade_reduction == trade_reduction else float("nan"),
        "avg_cagr_delta_pp": cagr_delta_avg * 100,
        "windows": window_results,
    }
    with open(OUTPUT_DIR / "pead_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


if __name__ == "__main__":
    main()
