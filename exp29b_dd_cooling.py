"""
Experiment 29b: Drawdown-aware position cooling (resume-aware retry).

This is a resume-aware driver for Experiment 29. It skips any cell/window
combination that already has a saved JSON output, then computes final rankings
across all 20 cells x 3 windows.

BacktestConfig knobs (default OFF, added by prior exp29 commit):
  enable_dd_cooling: bool = False
  dd_cooling_threshold: float = -0.15
  dd_cooling_size_factor: float = 0.5
  dd_cooling_duration_days: int = 30

Trigger: on SELL, if min-price-during-hold drove drawdown <= threshold from
entry, arm cooling for duration_days. Next BUY of that ticker within the window
has its position_size_pct multiplied by size_factor (0.0 = skip re-entry).

Sweep: 20 focused cells across 3 windows (W2, W3, W6).
"""

from __future__ import annotations

import json
import sys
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
)

SWEEP_WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01"),
    ("W3", "2019-01-01", "2022-01-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

# 20 focused cells: (dd_threshold, size_factor, duration_days)
CELLS = [
    (-0.10, 0.00, 30),
    (-0.10, 0.25, 30),
    (-0.10, 0.50, 30),
    (-0.15, 0.00, 15),
    (-0.15, 0.00, 30),
    (-0.15, 0.00, 60),
    (-0.15, 0.25, 15),
    (-0.15, 0.25, 30),
    (-0.15, 0.25, 60),
    (-0.15, 0.50, 15),
    (-0.15, 0.50, 30),
    (-0.15, 0.50, 60),
    (-0.15, 0.75, 30),
    (-0.20, 0.00, 30),
    (-0.20, 0.25, 30),
    (-0.20, 0.50, 30),
    (-0.20, 0.50, 60),
    (-0.25, 0.00, 30),
    (-0.25, 0.25, 30),
    (-0.25, 0.50, 30),
]


def cell_tag(thr: float, sf: float, dur: int) -> str:
    return f"t{int(abs(thr) * 100):02d}_s{int(sf * 100):02d}_d{dur:02d}"


def load_metrics_from_json(path: Path) -> dict:
    """Extract metrics + benchmark from a saved result JSON."""
    d = json.loads(path.read_text())
    metrics = d.get("metrics", {})
    benchmarks = d.get("benchmark_metrics", {})
    spy_bm = benchmarks.get("SPY", {})
    alpha = metrics.get("sharpe", 0) - spy_bm.get("sharpe", 0)
    return {
        "sharpe": metrics.get("sharpe", 0),
        "cagr": metrics.get("cagr", 0),
        "mdd": metrics.get("max_drawdown", 0),
        "alpha": alpha,
        "spy_sharpe": spy_bm.get("sharpe", 0),
        "n_trades": metrics.get("n_trades", 0),
    }


def load_cooled_count_from_json(path: Path) -> int:
    d = json.loads(path.read_text())
    trades = d.get("trades", [])
    return sum(1 for t in trades if "_cooled" in t.get("reason", ""))


def main() -> None:
    print("\n=== EXP29b: Drawdown-Aware Position Cooling (resume-aware) ===\n")
    print(f"Cells: {len(CELLS)}  Windows: 3  Max runs: {len(CELLS) * 3 + 3}\n")

    # --- Baselines ---
    print("Checking/running baselines ...")
    baselines: dict[str, dict] = {}
    for wname, wstart, wend in SWEEP_WINDOWS:
        out_path = OUTPUT_DIR / f"exp29_baseline_{wname}.json"
        if out_path.exists():
            baselines[wname] = load_metrics_from_json(out_path)
            b = baselines[wname]
            print(f"  {wname} baseline [CACHED]: sharpe={b['sharpe']:.3f}  cagr={b['cagr']*100:.1f}%"
                  f"  mdd={b['mdd']*100:.1f}%  alpha={b['alpha']:+.3f}  trades={b['n_trades']}")
        else:
            cfg = BacktestConfig(
                label=f"exp29_baseline_{wname}",
                start_date=wstart,
                end_date=wend,
                **BASE_KWARGS,
                enable_dd_cooling=False,
            )
            res = run_strategy_backtest(cfg)
            save_result(res, out_path)
            m = res.metrics
            bm = res.benchmark_metrics.get("SPY", {})
            alpha = m.get("sharpe", 0) - bm.get("sharpe", 0)
            baselines[wname] = {
                "sharpe": m.get("sharpe", 0),
                "cagr": m.get("cagr", 0),
                "mdd": m.get("max_drawdown", 0),
                "alpha": alpha,
                "spy_sharpe": bm.get("sharpe", 0),
                "n_trades": m.get("n_trades", 0),
            }
            b = baselines[wname]
            print(f"  {wname} baseline [NEW]: sharpe={b['sharpe']:.3f}  cagr={b['cagr']*100:.1f}%"
                  f"  mdd={b['mdd']*100:.1f}%  alpha={b['alpha']:+.3f}  trades={b['n_trades']}")

    print()

    # --- Sweep ---
    results: list[dict] = []
    total = len(CELLS) * len(SWEEP_WINDOWS)
    done = 0

    for thr, sf, dur in CELLS:
        tag = cell_tag(thr, sf, dur)
        cell_row = {
            "cell": tag,
            "dd_threshold": thr,
            "size_factor": sf,
            "duration_days": dur,
        }
        for wname, wstart, wend in SWEEP_WINDOWS:
            label = f"exp29_{tag}_{wname}"
            out_path = OUTPUT_DIR / f"exp29_{tag}_{wname}.json"
            done += 1

            if out_path.exists():
                wm = load_metrics_from_json(out_path)
                n_cooled = load_cooled_count_from_json(out_path)
                cell_row[f"{wname}_sharpe"] = round(wm["sharpe"], 3)
                cell_row[f"{wname}_cagr"] = round(wm["cagr"] * 100, 2)
                cell_row[f"{wname}_mdd"] = round(wm["mdd"] * 100, 2)
                cell_row[f"{wname}_alpha"] = round(wm["alpha"], 3)
                cell_row[f"{wname}_trades"] = wm["n_trades"]
                cell_row[f"{wname}_cooled_buys"] = n_cooled
                print(f"  [{done:3d}/{total}] {label:<32}  sharpe={wm['sharpe']:.3f}"
                      f"  alpha={wm['alpha']:+.3f}  cooled={n_cooled}/{wm['n_trades']}  [CACHED]")
            else:
                cfg = BacktestConfig(
                    label=label,
                    start_date=wstart,
                    end_date=wend,
                    **BASE_KWARGS,
                    enable_dd_cooling=True,
                    dd_cooling_threshold=thr,
                    dd_cooling_size_factor=sf,
                    dd_cooling_duration_days=dur,
                )
                res = run_strategy_backtest(cfg)
                save_result(res, out_path)
                m = res.metrics
                bm = res.benchmark_metrics.get("SPY", {})
                alpha = m.get("sharpe", 0) - bm.get("sharpe", 0)
                n_cooled = sum(1 for t in res.trades if "_cooled" in t.reason)
                cell_row[f"{wname}_sharpe"] = round(m.get("sharpe", 0), 3)
                cell_row[f"{wname}_cagr"] = round(m.get("cagr", 0) * 100, 2)
                cell_row[f"{wname}_mdd"] = round(m.get("max_drawdown", 0) * 100, 2)
                cell_row[f"{wname}_alpha"] = round(alpha, 3)
                cell_row[f"{wname}_trades"] = m.get("n_trades", 0)
                cell_row[f"{wname}_cooled_buys"] = n_cooled
                print(f"  [{done:3d}/{total}] {label:<32}  sharpe={m.get('sharpe',0):.3f}"
                      f"  alpha={alpha:+.3f}  cooled={n_cooled}/{m.get('n_trades',0)}")

        results.append(cell_row)

    print("\nAll runs complete.\n")

    # --- Aggregate ---
    baseline_agg = round(sum(baselines[w]["alpha"] for w in ["W2", "W3", "W6"]), 3)
    baseline_W2W3 = round(baselines["W2"]["alpha"] + baselines["W3"]["alpha"], 3)
    for row in results:
        row["agg_alpha_W2W3W6"] = round(row["W2_alpha"] + row["W3_alpha"] + row["W6_alpha"], 3)
        row["agg_alpha_W2W3"] = round(row["W2_alpha"] + row["W3_alpha"], 3)
        row["agg_alpha_delta"] = round(row["agg_alpha_W2W3W6"] - baseline_agg, 3)
        row["W6_alpha_delta"] = round(row["W6_alpha"] - baselines["W6"]["alpha"], 3)

    results_sorted = sorted(results, key=lambda r: r["agg_alpha_W2W3W6"], reverse=True)
    best = results_sorted[0]

    print("=== TOP 20 CELLS BY AGGREGATE ALPHA (W2+W3+W6) ===\n")
    header = (
        f"{'Cell':<18} {'thr':>6} {'sf':>5} {'dur':>4} "
        f"{'W2_alp':>8} {'W3_alp':>8} {'W6_alp':>8} {'Agg':>8} {'Delta':>8} {'W6_d':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results_sorted[:20]:
        print(
            f"  {row['cell']:<16} {row['dd_threshold']:>+6.2f} {row['size_factor']:>5.2f} {row['duration_days']:>4d}"
            f" {row['W2_alpha']:>+8.3f} {row['W3_alpha']:>+8.3f} {row['W6_alpha']:>+8.3f}"
            f" {row['agg_alpha_W2W3W6']:>+8.3f} {row['agg_alpha_delta']:>+8.3f} {row['W6_alpha_delta']:>+7.3f}"
        )

    print()
    print(f"Baseline agg alpha W2+W3+W6: {baseline_agg:+.3f}  (W2+W3: {baseline_W2W3:+.3f})")
    print(f"Best cell: {best['cell']}  thr={best['dd_threshold']:+.2f}  sf={best['size_factor']:.2f}  dur={best['duration_days']}d")
    print(f"  Agg alpha: {best['agg_alpha_W2W3W6']:+.3f}  (delta: {best['agg_alpha_delta']:+.3f})")
    print(f"  W6 alpha delta: {best['W6_alpha_delta']:+.3f}")

    W6_PASS_THRESH = -0.05
    w6_pass = best["W6_alpha_delta"] >= W6_PASS_THRESH
    promote = best["agg_alpha_delta"] > 0.0 and w6_pass
    if best["agg_alpha_delta"] > 0.0 and not w6_pass:
        verdict = "RESEARCH-ONLY"
    elif promote:
        verdict = "PROMOTE"
    else:
        verdict = "ABANDON"

    print(f"\nW6 robustness: {'PASS' if w6_pass else 'FAIL'} (delta={best['W6_alpha_delta']:+.3f}, threshold={W6_PASS_THRESH})")
    print(f"Verdict: {verdict}")

    # --- JSON results ---
    summary = {
        "experiment": "exp29b",
        "description": "Drawdown-aware position cooling sweep (resume-aware retry)",
        "sweep": {"cells": [{"threshold": t, "size_factor": s, "duration_days": d} for t, s, d in CELLS]},
        "windows": {wname: {"start": wstart, "end": wend} for wname, wstart, wend in SWEEP_WINDOWS},
        "baselines": baselines,
        "baseline_agg_alpha_W2W3W6": baseline_agg,
        "baseline_agg_alpha_W2W3": baseline_W2W3,
        "cells": results_sorted,
        "best_cell": best,
        "W6_pass": w6_pass,
        "verdict": verdict,
    }
    results_path = OUTPUT_DIR / "exp29_results.json"
    results_path.write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {results_path}")

    # --- Markdown findings ---
    md = []
    md.append("# Experiment 29: Drawdown-Aware Position Cooling")
    md.append("")
    md.append("## Hypothesis")
    md.append("")
    md.append("When a held position experiences drawdown <= `dd_threshold` during its hold,")
    md.append("the next re-entry on that ticker should be sized smaller (or skipped) for a")
    md.append("cooling window. Goal: reduce avoidable losses from averaging into broken theses.")
    md.append("")
    md.append("## Knobs (added to BacktestConfig, default OFF)")
    md.append("")
    md.append("- `enable_dd_cooling: bool = False`")
    md.append("- `dd_cooling_threshold: float = -0.15`")
    md.append("- `dd_cooling_size_factor: float = 0.5`")
    md.append("- `dd_cooling_duration_days: int = 30`")
    md.append("")
    md.append("## Sweep")
    md.append("")
    md.append("- Threshold in `[-0.10, -0.15, -0.20, -0.25]`")
    md.append("- Size factor in `[0.00, 0.25, 0.50, 0.75]`")
    md.append("- Duration in `[15, 30, 60]` days")
    md.append(f"- {len(CELLS)} of 48 cells (focused by likely impact)")
    md.append("")
    md.append("## Baselines (cooling OFF)")
    md.append("")
    md.append("| Window | Sharpe | CAGR | MDD | Alpha vs SPY | Trades |")
    md.append("|--------|--------|------|-----|--------------|--------|")
    for wname in ["W2", "W3", "W6"]:
        b = baselines[wname]
        md.append(
            f"| {wname} | {b['sharpe']:.3f} | {b['cagr']*100:.1f}% | "
            f"{b['mdd']*100:.1f}% | {b['alpha']:+.3f} | {b['n_trades']} |"
        )
    md.append("")
    md.append(f"Baseline aggregate alpha (W2+W3+W6): **{baseline_agg:+.3f}**  "
              f"(W2+W3 only: {baseline_W2W3:+.3f})")
    md.append("")
    md.append(f"## Top {min(20, len(results_sorted))} Cells by Aggregate Alpha (W2+W3+W6)")
    md.append("")
    md.append("| Cell | thr | sf | dur | W2 alpha | W3 alpha | W6 alpha | Agg alpha | Agg delta | W6 delta |")
    md.append("|------|-----|----|-----|----------|----------|----------|-----------|-----------|----------|")
    for row in results_sorted[:20]:
        md.append(
            f"| {row['cell']} | {row['dd_threshold']:+.2f} | {row['size_factor']:.2f} | {row['duration_days']}"
            f" | {row['W2_alpha']:+.3f} | {row['W3_alpha']:+.3f} | {row['W6_alpha']:+.3f}"
            f" | {row['agg_alpha_W2W3W6']:+.3f} | {row['agg_alpha_delta']:+.3f} | {row['W6_alpha_delta']:+.3f} |"
        )
    md.append("")
    md.append("## Best Cell")
    md.append("")
    md.append(f"**{best['cell']}** -- `threshold={best['dd_threshold']:+.2f}`, "
              f"`size_factor={best['size_factor']:.2f}`, `duration={best['duration_days']}d`")
    md.append("")
    md.append(f"- W2 alpha: {best['W2_alpha']:+.3f}  (baseline {baselines['W2']['alpha']:+.3f})")
    md.append(f"- W3 alpha: {best['W3_alpha']:+.3f}  (baseline {baselines['W3']['alpha']:+.3f})")
    md.append(f"- W6 alpha: {best['W6_alpha']:+.3f}  (baseline {baselines['W6']['alpha']:+.3f})")
    md.append(f"- Aggregate W2+W3+W6: **{best['agg_alpha_W2W3W6']:+.3f}**  "
              f"(delta vs baseline: {best['agg_alpha_delta']:+.3f})")
    md.append("")
    md.append("## W6 Robustness")
    md.append("")
    md.append(f"- W6 alpha delta: {best['W6_alpha_delta']:+.3f}  (threshold >= {W6_PASS_THRESH})")
    md.append(f"- Status: **{'PASS' if w6_pass else 'FAIL'}**")
    md.append("")
    md.append("## Verdict")
    md.append("")
    md.append(f"**{verdict}**")
    md.append("")
    if verdict == "PROMOTE":
        md.append("Best cell improves aggregate alpha over baseline and W6 stays within tolerance.")
        md.append("Promotion config additions to BacktestConfig defaults:")
        md.append(f"  - `enable_dd_cooling = True`")
        md.append(f"  - `dd_cooling_threshold = {best['dd_threshold']:+.2f}`")
        md.append(f"  - `dd_cooling_size_factor = {best['size_factor']:.2f}`")
        md.append(f"  - `dd_cooling_duration_days = {best['duration_days']}`")
    elif verdict == "RESEARCH-ONLY":
        md.append("Best cell improves W2+W3 aggregate but fails W6 robustness.")
        md.append("Keep `enable_dd_cooling=False` in production; revisit with regime conditioning.")
    else:
        md.append("No cell improves on baseline aggregate alpha.")
        md.append("Hypothesis not supported on these windows / this universe.")
    md.append("")
    md.append("## Recommended exp30")
    md.append("")
    md.append("- **Per-ticker volatility scaling on add**: instead of a binary cool/no-cool, size")
    md.append("  re-entries inversely to recent realized vol (sigma_21d) so high-vol bouncebacks")
    md.append("  get fractional sizing automatically without a hand-tuned threshold.")
    md.append("- Alternative if exp29 underperforms: **entry-distance veto** -- skip re-buys")
    md.append("  within N days of exit regardless of drawdown, to test whether cooling adds value")
    md.append("  beyond a simple no-immediate-re-entry rule.")
    md.append("")

    findings_path = OUTPUT_DIR / "exp29_findings.md"
    findings_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Findings saved to {findings_path}")
    print(f"\n=== EXP29b COMPLETE === Verdict: {verdict}  Best: {best['cell']}")


if __name__ == "__main__":
    main()
