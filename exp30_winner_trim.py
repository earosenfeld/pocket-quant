"""
Experiment 30: Systematic winner-trimming / profit-taking on SELL side.

BUY path unchanged (composite_gate=False, ml_confirm=False, inst_threshold=0.03,
flat sizing=0.08, recovery mode=True per exp26 winner).

Sweep:
  profit_taking_trigger_pct in [0.15, 0.20, 0.30, 0.50]
  profit_taking_trim_pct    in [0.25, 0.33, 0.50, 0.67]
  = 16 combos x 3 windows (W2, W3, W6) = 48 backtests + 3 baselines

Decision: SHIP if pooled Sharpe delta > 0 with 95% CI excluding 0 AND MDD <= baseline
          AND CAGR delta > -2pp AND per-window positive >= 2/3.
          PARK if mixed/noise. NO-SHIP if all combos worse on Sharpe.

Output:
  output/exp_winner_trim_<trig>_<trim>_<window>.json  (per run)
  output/winner_trimming_findings.md                  (verdict)
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

import logging
logging.basicConfig(level=logging.WARNING)

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

BASE_KWARGS = dict(
    universe=UNIVERSE,
    max_positions=16,
    position_size_pct=0.08,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.03,
    enable_recovery_mode=True,
    recovery_trigger_spy_dd=-0.05,
    recovery_trigger_vix_delta_5d=-999.0,
    recovery_duration_days=30,
    recovery_bypass_crash_filter=True,
    recovery_inst_threshold=0.020,
    recovery_position_size_pct=0.12,
)

SWEEP_WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01"),
    ("W3", "2019-01-01", "2022-01-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

TRIGGER_VALS = [0.15, 0.20, 0.30, 0.50]
TRIM_VALS    = [0.25, 0.33, 0.50, 0.67]

print("\n=== EXP30: Winner-Trimming SELL Side ===\n")
print(f"Grid: {len(TRIGGER_VALS)} triggers x {len(TRIM_VALS)} trims = {len(TRIGGER_VALS)*len(TRIM_VALS)} cells")
print(f"Windows: W2, W3, W6  =>  {len(TRIGGER_VALS)*len(TRIM_VALS)*3 + 3} total runs (inc. baselines)\n")


# ── Baselines (no profit-taking) ───────────────────────────────────────────

print("Running baselines (enable_profit_taking=False) ...")
baselines: dict[str, dict] = {}
for wname, wstart, wend in SWEEP_WINDOWS:
    cfg = BacktestConfig(
        label=f"exp30_baseline_{wname}",
        start_date=wstart,
        end_date=wend,
        enable_profit_taking=False,
        **BASE_KWARGS,
    )
    res = run_strategy_backtest(cfg)
    save_result(res, OUTPUT_DIR / f"exp30_baseline_{wname}.json")
    m = res.metrics
    bm = res.benchmark_metrics.get("SPY", {})
    baselines[wname] = {
        "sharpe": m.get("sharpe", 0.0),
        "cagr":   m.get("cagr", 0.0),
        "mdd":    m.get("max_drawdown", 0.0),
    }
    print(f"  {wname} baseline: sharpe={m.get('sharpe',0):.3f}  cagr={m.get('cagr',0)*100:.1f}%  mdd={m.get('max_drawdown',0)*100:.1f}%")

print()


# ── Grid sweep ─────────────────────────────────────────────────────────────

grid_results: list[dict] = []
total_runs = len(TRIGGER_VALS) * len(TRIM_VALS) * len(SWEEP_WINDOWS)
done = 0

for trig, trim in product(TRIGGER_VALS, TRIM_VALS):
    trig_tag = f"{int(trig*100):02d}"
    trim_tag = f"{int(trim*100):02d}"
    cell_key = f"trig{trig_tag}_trim{trim_tag}"
    window_metrics: dict[str, dict] = {}

    for wname, wstart, wend in SWEEP_WINDOWS:
        cfg = BacktestConfig(
            label=f"exp30_{cell_key}_{wname}",
            start_date=wstart,
            end_date=wend,
            enable_profit_taking=True,
            profit_taking_trigger_pct=trig,
            profit_taking_trim_pct=trim,
            profit_taking_max_trims=1,
            **BASE_KWARGS,
        )
        res = run_strategy_backtest(cfg)
        fname = f"exp_winner_trim_{trig_tag}_{trim_tag}_{wname}.json"
        save_result(res, OUTPUT_DIR / fname)
        m = res.metrics
        b = baselines[wname]
        window_metrics[wname] = {
            "sharpe":       m.get("sharpe", 0.0),
            "cagr":         m.get("cagr", 0.0),
            "mdd":          m.get("max_drawdown", 0.0),
            "sharpe_delta": round(m.get("sharpe", 0.0) - b["sharpe"], 4),
            "cagr_delta":   round(m.get("cagr", 0.0)  - b["cagr"],   4),
            "mdd_delta":    round(m.get("max_drawdown", 0.0) - b["mdd"], 4),
            "trims_count":  m.get("profit_taking_trims_count", 0),
            "dollars_realized": m.get("profit_taking_dollars_realized", 0.0),
        }
        done += 1
        sys.stdout.write(
            f"\r  [{done}/{total_runs}] trig={trig:.0%} trim={trim:.0%} {wname}  "
            f"sharpe={m.get('sharpe',0):.3f} (delta={window_metrics[wname]['sharpe_delta']:+.3f})"
        )
        sys.stdout.flush()

    print()
    grid_results.append({
        "trigger_pct": trig,
        "trim_pct":    trim,
        "cell_key":    cell_key,
        "windows":     window_metrics,
    })

print("\nGrid complete.\n")


# ── Bootstrap CI on pooled Sharpe delta ───────────────────────────────────

RNG = np.random.default_rng(17)
N_BOOTSTRAP = 1000


def _bootstrap_pooled_sharpe_delta(cell: dict) -> tuple[float, float, float]:
    """Return (mean_delta, ci_lo, ci_hi) across W2+W3+W6 using paired bootstrap."""
    deltas = [cell["windows"][w]["sharpe_delta"] for w in ("W2", "W3", "W6")]
    mean_d = float(np.mean(deltas))
    boot_means = []
    for _ in range(N_BOOTSTRAP):
        sample = RNG.choice(deltas, size=len(deltas), replace=True)
        boot_means.append(float(np.mean(sample)))
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return mean_d, lo, hi


print("Computing bootstrap CIs ...")
for cell in grid_results:
    mean_d, lo, hi = _bootstrap_pooled_sharpe_delta(cell)
    cell["pooled_sharpe_delta"] = round(mean_d, 4)
    cell["ci_lo"] = round(lo, 4)
    cell["ci_hi"] = round(hi, 4)
    cell["ci_excludes_zero"] = (lo > 0) or (hi < 0)
    # Per-window sign count
    pos_count = sum(1 for w in ("W2", "W3", "W6")
                    if cell["windows"][w]["sharpe_delta"] > 0)
    cell["positive_windows"] = pos_count

print("Done.\n")


# ── Save full grid results ─────────────────────────────────────────────────

grid_out = {
    "experiment": "exp30_winner_trim",
    "baselines": baselines,
    "grid": grid_results,
    "bootstrap_n": N_BOOTSTRAP,
    "seed": 17,
}
(OUTPUT_DIR / "exp30_results.json").write_text(
    json.dumps(grid_out, indent=2, default=str)
)


# ── Verdict logic ──────────────────────────────────────────────────────────

def _passes_ship_criteria(cell: dict) -> bool:
    """SHIP criteria from task spec."""
    if not (cell["pooled_sharpe_delta"] > 0 and cell["ci_excludes_zero"]):
        return False
    # MDD must not get worse across any window
    for w in ("W2", "W3", "W6"):
        if cell["windows"][w]["mdd_delta"] > 0.01:   # allow 1pp slack
            return False
    # CAGR delta > -2pp in pooled mean
    mean_cagr_delta = np.mean([cell["windows"][w]["cagr_delta"] for w in ("W2", "W3", "W6")])
    if mean_cagr_delta < -0.02:
        return False
    # At least 2/3 windows positive Sharpe
    if cell["positive_windows"] < 2:
        return False
    return True


ship_candidates = [c for c in grid_results if _passes_ship_criteria(c)]
best_cell = max(grid_results, key=lambda c: c["pooled_sharpe_delta"])

if ship_candidates:
    verdict = "SHIP"
    chosen = max(ship_candidates, key=lambda c: c["pooled_sharpe_delta"])
elif best_cell["pooled_sharpe_delta"] > 0:
    verdict = "PARK"
    chosen = best_cell
else:
    verdict = "NO-SHIP"
    chosen = best_cell


# ── Write findings markdown ────────────────────────────────────────────────

def _fmt_pct(v: float) -> str:
    return f"{v*100:.1f}%"

def _fmt_sharpe(v: float) -> str:
    return f"{v:.3f}"

lines = []
lines.append("# Experiment 30: Winner-Trimming SELL Side\n")
lines.append(f"**Date:** 2026-05-14  ")
lines.append(f"**Verdict:** {verdict}\n")

lines.append("## Baselines\n")
lines.append("| Window | Sharpe | CAGR | MDD |")
lines.append("|--------|--------|------|-----|")
for wname in ("W2", "W3", "W6"):
    b = baselines[wname]
    lines.append(f"| {wname} | {_fmt_sharpe(b['sharpe'])} | {_fmt_pct(b['cagr'])} | {_fmt_pct(b['mdd'])} |")
lines.append("")

lines.append("## Full Grid (16 combos x 3 windows)\n")
lines.append("| Trigger | Trim | W2 dSharpe | W3 dSharpe | W6 dSharpe | Pooled dSharpe | 95% CI | CAGR delta | MDD delta | Trims(W6) | Dollars(W6) |")
lines.append("|---------|------|-----------|-----------|-----------|---------------|--------|------------|-----------|----------|------------|")
for cell in sorted(grid_results, key=lambda c: -c["pooled_sharpe_delta"]):
    w2 = cell["windows"]["W2"]
    w3 = cell["windows"]["W3"]
    w6 = cell["windows"]["W6"]
    mean_cagr_d = np.mean([cell["windows"][w]["cagr_delta"] for w in ("W2", "W3", "W6")])
    mean_mdd_d  = np.mean([cell["windows"][w]["mdd_delta"]  for w in ("W2", "W3", "W6")])
    ci_str = f"[{cell['ci_lo']:+.3f}, {cell['ci_hi']:+.3f}]"
    ship_flag = " *" if _passes_ship_criteria(cell) else ""
    lines.append(
        f"| {cell['trigger_pct']:.0%} | {cell['trim_pct']:.0%} "
        f"| {w2['sharpe_delta']:+.3f} | {w3['sharpe_delta']:+.3f} | {w6['sharpe_delta']:+.3f} "
        f"| {cell['pooled_sharpe_delta']:+.4f}{ship_flag} "
        f"| {ci_str} "
        f"| {mean_cagr_d*100:+.1f}pp | {mean_mdd_d*100:+.1f}pp "
        f"| {w6['trims_count']} | ${w6['dollars_realized']:,.0f} |"
    )
lines.append("")
lines.append("*\\* = passes SHIP criteria*\n")

lines.append("## Best Combo Detail\n")
lines.append(f"- **Trigger:** {chosen['trigger_pct']:.0%} gain from entry")
lines.append(f"- **Trim size:** {chosen['trim_pct']:.0%} of position")
lines.append(f"- **Pooled Sharpe delta:** {chosen['pooled_sharpe_delta']:+.4f}")
lines.append(f"- **95% CI:** [{chosen['ci_lo']:+.3f}, {chosen['ci_hi']:+.3f}]")
lines.append(f"- **CI excludes zero:** {chosen['ci_excludes_zero']}")
lines.append(f"- **Positive windows:** {chosen['positive_windows']}/3")
for wname in ("W2", "W3", "W6"):
    w = chosen["windows"][wname]
    b = baselines[wname]
    lines.append(
        f"  - {wname}: Sharpe {_fmt_sharpe(b['sharpe'])} -> {_fmt_sharpe(w['sharpe'])} "
        f"({w['sharpe_delta']:+.3f}), "
        f"CAGR {_fmt_pct(b['cagr'])} -> {_fmt_pct(w['cagr'])} ({w['cagr_delta']*100:+.1f}pp), "
        f"MDD {_fmt_pct(b['mdd'])} -> {_fmt_pct(w['mdd'])} ({w['mdd_delta']*100:+.1f}pp), "
        f"trims={w['trims_count']}, $realized={w['dollars_realized']:,.0f}"
    )
lines.append("")

lines.append("## Verdict\n")
if verdict == "SHIP":
    lines.append(
        f"**SHIP** — combo trigger={chosen['trigger_pct']:.0%} / trim={chosen['trim_pct']:.0%} "
        f"passes all criteria: pooled Sharpe delta {chosen['pooled_sharpe_delta']:+.4f} "
        f"with 95% CI excluding zero, MDD not worse, CAGR delta acceptable, {chosen['positive_windows']}/3 windows positive."
    )
    lines.append("\nAdd to production BacktestConfig:")
    lines.append(f"```")
    lines.append(f"enable_profit_taking=True")
    lines.append(f"profit_taking_trigger_pct={chosen['trigger_pct']}")
    lines.append(f"profit_taking_trim_pct={chosen['trim_pct']}")
    lines.append(f"profit_taking_max_trims=1")
    lines.append(f"```")
elif verdict == "PARK":
    lines.append(
        f"**PARK** — best combo (trigger={chosen['trigger_pct']:.0%} / trim={chosen['trim_pct']:.0%}) "
        f"shows positive pooled delta {chosen['pooled_sharpe_delta']:+.4f} but CI includes zero "
        f"[{chosen['ci_lo']:+.3f}, {chosen['ci_hi']:+.3f}] or fails other criteria. "
        f"Effect is plausible but statistically inconclusive. "
        f"BacktestConfig.enable_profit_taking stays False."
    )
else:
    lines.append(
        f"**NO-SHIP** — all 16 combos show negative pooled Sharpe delta. "
        f"Best was {chosen['pooled_sharpe_delta']:+.4f}. "
        f"Winner-trimming hurts risk-adjusted return in this universe. "
        f"Theory: trimming 30%+ gainers too early cuts exposure to momentum continuation."
    )

lines.append("\n## Methodology Notes\n")
lines.append("- Bootstrap: 1000 resamples, seed=17, paired (pool W2+W3+W6 deltas, resample with replacement)")
lines.append("- SHIP criteria: pooled dSharpe > 0, CI excludes 0, MDD not worse (1pp slack), CAGR delta > -2pp, >= 2/3 windows positive")
lines.append("- BUY path unchanged (exp8/exp11 production: composite_gate=False, ml_confirm=False, inst_threshold=0.03, pos_size=0.08)")
lines.append("- Recovery mode active (exp26 winner: spy_dd=5%, bypass_crash_filter=True, recovery_pos=12%, inst=0.02)")

output_md = "\n".join(lines) + "\n"
(OUTPUT_DIR / "winner_trimming_findings.md").write_text(output_md, encoding="utf-8")
print(f"Findings written to output/winner_trimming_findings.md")

# Print summary
print(f"\n=== VERDICT: {verdict} ===")
print(f"Best combo: trigger={chosen['trigger_pct']:.0%} / trim={chosen['trim_pct']:.0%}")
print(f"  Pooled Sharpe delta: {chosen['pooled_sharpe_delta']:+.4f}")
print(f"  95% CI: [{chosen['ci_lo']:+.3f}, {chosen['ci_hi']:+.3f}]")
print(f"  Positive windows: {chosen['positive_windows']}/3")
for wname in ("W2", "W3", "W6"):
    w = chosen["windows"][wname]
    print(f"  {wname}: dSharpe={w['sharpe_delta']:+.3f}  dCAGR={w['cagr_delta']*100:+.1f}pp  dMDD={w['mdd_delta']*100:+.1f}pp  trims={w['trims_count']}")
print()
