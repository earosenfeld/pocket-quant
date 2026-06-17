"""
Experiment 26: Recovery params sweep -- bypass=True + SPY-DD-only trigger.

Fixed: recovery_trigger_spy_dd=-0.05, recovery_trigger_vix_delta_5d=-999.0 (off),
       recovery_duration_days=30, enable_recovery_mode=True,
       recovery_bypass_crash_filter=True

Sweep:
  recovery_position_size_pct in [0.10, 0.12, 0.15, 0.18, 0.20]
  recovery_inst_threshold    in [0.005, 0.01, 0.015, 0.02]

Windows: W2 (2017-2020), W3 (2019-2022), W6 (2022-2025)
Baseline comparison from exp25 best config (spydd05_bypass_d30) for reference.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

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
    # Fixed recovery params
    enable_recovery_mode=True,
    recovery_trigger_spy_dd=-0.05,
    recovery_trigger_vix_delta_5d=-999.0,
    recovery_duration_days=30,
    recovery_bypass_crash_filter=True,
)

SWEEP_WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01"),
    ("W3", "2019-01-01", "2022-01-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

SIZE_VALS  = [0.10, 0.12, 0.15, 0.18, 0.20]
INST_VALS  = [0.005, 0.01, 0.015, 0.02]

print("\n=== EXP26: Recovery Params Sweep ===\n")
print(f"Grid: {len(SIZE_VALS)} size x {len(INST_VALS)} inst = {len(SIZE_VALS)*len(INST_VALS)} cells")
print(f"Windows: W2, W3, W6  =>  {len(SIZE_VALS)*len(INST_VALS)*3} total runs\n")

# Also run baseline (no recovery mode) for W2, W3, W6
print("Running baselines (no recovery) ...")
baselines: dict[str, dict] = {}
for wname, wstart, wend in SWEEP_WINDOWS:
    cfg = BacktestConfig(
        label=f"exp26_baseline_{wname}",
        start_date=wstart,
        end_date=wend,
        **{k: v for k, v in BASE_KWARGS.items()
           if k not in ("enable_recovery_mode", "recovery_trigger_spy_dd",
                        "recovery_trigger_vix_delta_5d", "recovery_duration_days",
                        "recovery_bypass_crash_filter")},
        enable_recovery_mode=False,
    )
    res = run_strategy_backtest(cfg)
    save_result(res, OUTPUT_DIR / f"exp26_baseline_{wname}.json")
    m = res.metrics
    bm = res.benchmark_metrics.get("SPY", {})
    alpha = m.get("sharpe", 0) - bm.get("sharpe", 0)
    baselines[wname] = {"sharpe": m.get("sharpe", 0), "cagr": m.get("cagr", 0),
                        "alpha": alpha, "spy_sharpe": bm.get("sharpe", 0)}
    print(f"  {wname} baseline: sharpe={m.get('sharpe',0):.3f}  cagr={m.get('cagr',0)*100:.1f}%  alpha={alpha:+.3f}")

print()

# Grid sweep
results: list[dict] = []
total = len(SIZE_VALS) * len(INST_VALS) * len(SWEEP_WINDOWS)
done = 0

for pos_size, inst_thresh in product(SIZE_VALS, INST_VALS):
    size_tag = f"{int(pos_size*100):02d}"
    inst_tag = str(inst_thresh).replace("0.", "").rstrip("0") or "0"
    cell_key = f"pos{size_tag}_inst{inst_tag}"
    cell_row = {"cell": cell_key, "pos_size": pos_size, "inst_thresh": inst_thresh}

    for wname, wstart, wend in SWEEP_WINDOWS:
        label = f"exp26_{cell_key}_{wname}"
        cfg = BacktestConfig(
            label=label,
            start_date=wstart,
            end_date=wend,
            **BASE_KWARGS,
            recovery_position_size_pct=pos_size,
            recovery_inst_threshold=inst_thresh,
        )
        res = run_strategy_backtest(cfg)
        save_result(res, OUTPUT_DIR / f"exp26_{cell_key}_{wname}.json")

        m = res.metrics
        bm = res.benchmark_metrics.get("SPY", {})
        alpha = m.get("sharpe", 0) - bm.get("sharpe", 0)
        cell_row[f"{wname}_sharpe"] = round(m.get("sharpe", 0), 3)
        cell_row[f"{wname}_cagr"] = round(m.get("cagr", 0) * 100, 2)
        cell_row[f"{wname}_alpha"] = round(alpha, 3)
        cell_row[f"{wname}_mdd"] = round(m.get("max_drawdown", 0) * 100, 2)
        cell_row[f"{wname}_trades"] = m.get("n_trades", 0)

        done += 1
        print(f"  [{done:3d}/{total}] {label:<36}  sharpe={m.get('sharpe',0):.3f}  alpha={alpha:+.3f}  trades={m.get('n_trades',0)}")

    results.append(cell_row)

print("\nAll runs complete.\n")

# ── Analysis ────────────────────────────────────────────────────────────────

# Aggregate alpha = W2_alpha + W3_alpha (W6 is robustness only)
for row in results:
    row["agg_alpha_W2W3"] = round(row["W2_alpha"] + row["W3_alpha"], 3)
    row["agg_alpha_delta"] = round(row["agg_alpha_W2W3"] - (baselines["W2"]["alpha"] + baselines["W3"]["alpha"]), 3)
    row["W6_alpha_delta"] = round(row["W6_alpha"] - baselines["W6"]["alpha"], 3)

results_sorted = sorted(results, key=lambda r: r["agg_alpha_W2W3"], reverse=True)

best = results_sorted[0]
baseline_agg = round(baselines["W2"]["alpha"] + baselines["W3"]["alpha"], 3)

print("=== TOP 10 CELLS BY W2+W3 AGGREGATE ALPHA ===\n")
header = f"{'Cell':<24} {'PosSize':>8} {'InstThr':>8} {'W2_alp':>8} {'W3_alp':>8} {'Agg_alp':>9} {'AggDelta':>9} {'W6_alp':>8} {'W6_delta':>9}"
print(header)
print("-" * len(header))
for row in results_sorted[:10]:
    print(f"  {row['cell']:<22} {row['pos_size']:>8.2f} {row['inst_thresh']:>8.3f}"
          f" {row['W2_alpha']:>+8.3f} {row['W3_alpha']:>+8.3f}"
          f" {row['agg_alpha_W2W3']:>+9.3f} {row['agg_alpha_delta']:>+9.3f}"
          f" {row['W6_alpha']:>+8.3f} {row['W6_alpha_delta']:>+9.3f}")

print()
print(f"Baseline (no recovery) agg alpha W2+W3: {baseline_agg:+.3f}")
print(f"Best cell: {best['cell']}  pos_size={best['pos_size']:.2f}  inst_thresh={best['inst_thresh']:.3f}")
print(f"  W2 alpha: {best['W2_alpha']:+.3f}  W3 alpha: {best['W3_alpha']:+.3f}  Agg: {best['agg_alpha_W2W3']:+.3f}  (delta: {best['agg_alpha_delta']:+.3f})")
print(f"  W6 alpha: {best['W6_alpha']:+.3f}  W6 delta: {best['W6_alpha_delta']:+.3f}")

# W6 robustness: pass if W6_alpha_delta >= -0.05
W6_PASS_THRESH = -0.05
w6_pass = best["W6_alpha_delta"] >= W6_PASS_THRESH
print(f"\nW6 robustness: {'PASS' if w6_pass else 'FAIL'} (delta={best['W6_alpha_delta']:+.3f}, threshold={W6_PASS_THRESH})")

# Promotion verdict
promote = best["agg_alpha_delta"] > 0.0 and w6_pass

# ── Save JSON results ────────────────────────────────────────────────────────

summary = {
    "experiment": "exp26",
    "description": "Recovery params sweep: pos_size x inst_thresh, bypass=True, SPY-DD-only",
    "fixed_params": {
        "recovery_trigger_spy_dd": -0.05,
        "recovery_trigger_vix_delta_5d": -999.0,
        "recovery_duration_days": 30,
        "recovery_bypass_crash_filter": True,
    },
    "sweep": {
        "recovery_position_size_pct": SIZE_VALS,
        "recovery_inst_threshold": INST_VALS,
    },
    "windows": {wname: {"start": wstart, "end": wend} for wname, wstart, wend in SWEEP_WINDOWS},
    "baselines": baselines,
    "cells": results_sorted,
    "best_cell": best,
    "baseline_agg_alpha_W2W3": baseline_agg,
    "best_agg_alpha_W2W3": best["agg_alpha_W2W3"],
    "best_agg_alpha_delta": best["agg_alpha_delta"],
    "W6_pass": w6_pass,
    "verdict": "PROMOTE" if promote else "ABANDON",
}

results_path = OUTPUT_DIR / "exp26_results.json"
results_path.write_text(json.dumps(summary, indent=2))
print(f"\nResults saved to {results_path}")

# ── Markdown findings ────────────────────────────────────────────────────────

EXP25_BEST_AGG = 0.440  # from exp25 spydd05_bypass_d30
exp25_best_config = "spydd05_bypass_d30 (pos=0.10, inst=0.01)"
exp26_lift = round(best["agg_alpha_W2W3"] - EXP25_BEST_AGG, 3)

md_lines = [
    "# Experiment 26: Recovery Params Sweep",
    "",
    "## Setup",
    "",
    "Fixed: `recovery_trigger_spy_dd=-0.05`, `recovery_trigger_vix_delta_5d=-999.0` (off),",
    "`recovery_duration_days=30`, `recovery_bypass_crash_filter=True`",
    "",
    f"Sweep: `recovery_position_size_pct` x `recovery_inst_threshold`  ({len(SIZE_VALS)}x{len(INST_VALS)} = {len(SIZE_VALS)*len(INST_VALS)} cells)",
    f"  - pos_size: {SIZE_VALS}",
    f"  - inst_thresh: {INST_VALS}",
    "",
    "Windows: W2 (2017-2020), W3 (2019-2022), W6 (2022-2025 robustness)",
    "",
    "## Baselines (no recovery)",
    "",
    "| Window | Sharpe | CAGR | Alpha vs SPY |",
    "|--------|--------|------|--------------|",
]
for wname in ["W2", "W3", "W6"]:
    b = baselines[wname]
    md_lines.append(f"| {wname} | {b['sharpe']:.3f} | {b['cagr']*100:.1f}% | {b['alpha']:+.3f} |")

md_lines += [
    "",
    f"Baseline agg alpha W2+W3: **{baseline_agg:+.3f}**",
    "",
    "## Top 10 Cells by W2+W3 Aggregate Alpha",
    "",
    "| Cell | PosSize | InstThr | W2 alpha | W3 alpha | Agg alpha | Agg delta | W6 alpha | W6 delta |",
    "|------|---------|---------|----------|----------|-----------|-----------|----------|----------|",
]
for row in results_sorted[:10]:
    md_lines.append(
        f"| {row['cell']} | {row['pos_size']:.2f} | {row['inst_thresh']:.3f}"
        f" | {row['W2_alpha']:+.3f} | {row['W3_alpha']:+.3f}"
        f" | {row['agg_alpha_W2W3']:+.3f} | {row['agg_alpha_delta']:+.3f}"
        f" | {row['W6_alpha']:+.3f} | {row['W6_alpha_delta']:+.3f} |"
    )

md_lines += [
    "",
    "## Best Cell",
    "",
    f"**{best['cell']}** -- `recovery_position_size_pct={best['pos_size']:.2f}`, `recovery_inst_threshold={best['inst_thresh']:.3f}`",
    "",
    f"- W2 alpha: {best['W2_alpha']:+.3f}",
    f"- W3 alpha: {best['W3_alpha']:+.3f}",
    f"- Agg W2+W3: **{best['agg_alpha_W2W3']:+.3f}** (delta vs no-recovery baseline: {best['agg_alpha_delta']:+.3f})",
    f"- vs exp25 best ({exp25_best_config}) agg={EXP25_BEST_AGG:+.3f}: lift **{exp26_lift:+.3f}**",
    "",
    "## W6 Robustness",
    "",
    f"- W6 alpha delta: {best['W6_alpha_delta']:+.3f}  (threshold >= {W6_PASS_THRESH})",
    f"- Status: **{'PASS' if w6_pass else 'FAIL'}**",
    "",
    "## Verdict",
    "",
    f"**{'PROMOTE' if promote else 'ABANDON'}**",
    "",
]

if promote:
    md_lines += [
        "Best cell improves W2+W3 aggregate alpha over baseline and W6 is stable.",
        "",
        "Promotion config additions to BacktestConfig defaults:",
        f"  - `recovery_position_size_pct = {best['pos_size']:.2f}`",
        f"  - `recovery_inst_threshold = {best['inst_thresh']:.3f}`",
        f"  - `recovery_trigger_spy_dd = -0.05`",
        f"  - `recovery_trigger_vix_delta_5d = -999.0`",
        f"  - `recovery_duration_days = 30`",
        f"  - `recovery_bypass_crash_filter = True`",
        f"  - `enable_recovery_mode = True`",
    ]
else:
    md_lines += [
        "Best cell does not meet promotion criteria (agg_alpha_delta <= 0 or W6 fails).",
        "Retain exp25 config (pos=0.10, inst=0.01) as best recovery mode config.",
    ]

findings_path = OUTPUT_DIR / "exp26_findings.md"
findings_path.write_text("\n".join(md_lines), encoding="utf-8")
print(f"Findings saved to {findings_path}")

print(f"\n=== EXP26 COMPLETE ===")
print(f"Verdict: {'PROMOTE' if promote else 'ABANDON'}")
print(f"Best: {best['cell']}  agg_alpha={best['agg_alpha_W2W3']:+.3f}  delta={best['agg_alpha_delta']:+.3f}  W6_delta={best['W6_alpha_delta']:+.3f}")
