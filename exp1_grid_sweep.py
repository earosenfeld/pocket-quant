"""
Experiment 1: composite_threshold × enable_ml_confirm grid sweep.
Writes output/exp1_<label>.json for each cell, then output/exp1_findings.md.
Usage: .venv/Scripts/python.exe exp1_grid_sweep.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Add the project root to sys.path so strategy_backtest imports cleanly
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "TSLA",
    "JNJ", "WMT", "JPM", "XOM", "PG", "KO", "INTC", "AMD", "AVGO", "COST"
]
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

THRESHOLDS = [0, 40, 50, 55, 60, 65, 70]
ML_FLAGS = [True, False]

BASELINE_NO_COMPOSITE_SHARPE = 1.18  # from strategy_backtest_no_composite_gate.json


def label(threshold: float, ml: bool) -> str:
    ml_tag = "ml1" if ml else "ml0"
    return f"t{int(threshold)}_{ml_tag}"


def run_cell(threshold: float, ml: bool) -> dict:
    lbl = label(threshold, ml)
    out_path = OUTPUT_DIR / f"exp1_{lbl}.json"

    cfg = BacktestConfig(
        start_date=START_DATE,
        end_date=END_DATE,
        universe=UNIVERSE,
        label=f"exp1_{lbl}",
        composite_threshold=float(threshold),
        enable_ml_confirm=ml,
        # All other gates at defaults
        enable_composite_gate=True,
        enable_13f=True,
        enable_crash_filter=True,
        enable_earnings_filter=True,
        enable_caps=True,
        enable_etf_routing=True,
    )

    print(f"  Running: threshold={threshold}, ml_confirm={ml} -> exp1_{lbl}.json", flush=True)
    result = run_strategy_backtest(cfg)
    save_result(result, out_path)

    m = result.metrics
    summary = {
        "label": lbl,
        "threshold": threshold,
        "ml_confirm": ml,
        "sharpe": m.get("sharpe", 0),
        "cagr": m.get("cagr", 0),
        "total_return": m.get("total_return", 0),
        "max_drawdown": m.get("max_drawdown", 0),
        "calmar": m.get("calmar", 0),
        "win_rate": m.get("win_rate", 0),
        "n_trades": m.get("n_trades", 0),
        "n_buys": m.get("n_buys", 0),
        "annual_turnover": m.get("annual_turnover", 0),
    }
    print(
        f"    → Sharpe={summary['sharpe']:.2f}  CAGR={summary['cagr']*100:.1f}%"
        f"  MDD={summary['max_drawdown']*100:.1f}%  Trades={summary['n_trades']}",
        flush=True
    )
    return summary


def write_findings(results: list[dict]) -> None:
    by_sharpe = sorted(results, key=lambda r: -r["sharpe"])
    by_cagr = sorted(results, key=lambda r: -r["cagr"])
    by_calmar = sorted(results, key=lambda r: -r["calmar"])

    best_sharpe = by_sharpe[0]["sharpe"] if by_sharpe else 0
    beat_baseline = best_sharpe >= BASELINE_NO_COMPOSITE_SHARPE

    lines: list[str] = []
    lines.append("# Experiment 1 Findings: composite_threshold × ml_confirm grid sweep\n")
    lines.append(f"**Baseline (no_composite_gate):** Sharpe {BASELINE_NO_COMPOSITE_SHARPE}  ")
    lines.append(f"**Best grid Sharpe:** {best_sharpe:.2f}  ")
    lines.append(f"**Beats baseline:** {'YES' if beat_baseline else 'NO'}\n")

    # ── Main table sorted by Sharpe ─────────────────────────────────────────
    lines.append("## All 14 Cells — Sorted by Sharpe\n")
    lines.append(
        "| Rank | Label | Threshold | ML Confirm | Sharpe | CAGR | Max DD | Calmar | Win% | Trades | Turnover |"
    )
    lines.append(
        "|------|-------|-----------|------------|--------|------|--------|--------|------|--------|----------|"
    )
    for rank, r in enumerate(by_sharpe, 1):
        lines.append(
            f"| {rank} | {r['label']} | {r['threshold']} | {'Yes' if r['ml_confirm'] else 'No'} "
            f"| {r['sharpe']:.2f} | {r['cagr']*100:.1f}% | {r['max_drawdown']*100:.1f}% "
            f"| {r['calmar']:.2f} | {r['win_rate']*100:.0f}% | {r['n_trades']} | {r['annual_turnover']:.1f}x |"
        )
    lines.append("")

    # ── Sub-table by CAGR ───────────────────────────────────────────────────
    lines.append("## Sub-Table: Top 5 by CAGR\n")
    lines.append("| Rank | Label | Threshold | ML | CAGR | Sharpe | Calmar |")
    lines.append("|------|-------|-----------|----|----- |--------|--------|")
    for rank, r in enumerate(by_cagr[:5], 1):
        lines.append(
            f"| {rank} | {r['label']} | {r['threshold']} | {'Y' if r['ml_confirm'] else 'N'} "
            f"| {r['cagr']*100:.1f}% | {r['sharpe']:.2f} | {r['calmar']:.2f} |"
        )
    lines.append("")

    # ── Sub-table by Calmar ─────────────────────────────────────────────────
    lines.append("## Sub-Table: Top 5 by Calmar (risk-adjusted)\n")
    lines.append("| Rank | Label | Threshold | ML | Calmar | Sharpe | MDD |")
    lines.append("|------|-------|-----------|----|----- |--------|-----|")
    for rank, r in enumerate(by_calmar[:5], 1):
        lines.append(
            f"| {rank} | {r['label']} | {r['threshold']} | {'Y' if r['ml_confirm'] else 'N'} "
            f"| {r['calmar']:.2f} | {r['sharpe']:.2f} | {r['max_drawdown']*100:.1f}% |"
        )
    lines.append("")

    # ── Top 3 by Sharpe ─────────────────────────────────────────────────────
    lines.append("## Top 3 Configurations by Sharpe\n")
    for rank, r in enumerate(by_sharpe[:3], 1):
        lines.append(
            f"**#{rank}:** `{r['label']}` — threshold={r['threshold']}, ml_confirm={'Yes' if r['ml_confirm'] else 'No'}  "
        )
        lines.append(
            f"Sharpe {r['sharpe']:.2f} | CAGR {r['cagr']*100:.1f}% | MDD {r['max_drawdown']*100:.1f}% | "
            f"Calmar {r['calmar']:.2f} | Trades {r['n_trades']}  "
        )
        lines.append("")

    # ── Narrative ────────────────────────────────────────────────────────────
    lines.append("## Narrative Interpretation\n")

    # Threshold curve analysis
    for ml_val in [True, False]:
        subset = [r for r in results if r["ml_confirm"] == ml_val]
        subset_sorted = sorted(subset, key=lambda r: r["threshold"])
        sharpes = [r["sharpe"] for r in subset_sorted]
        thresholds_used = [r["threshold"] for r in subset_sorted]
        sharpe_range = max(sharpes) - min(sharpes) if sharpes else 0
        peak_thresh = subset_sorted[sharpes.index(max(sharpes))]["threshold"] if sharpes else None

    ml_true_results = sorted([r for r in results if r["ml_confirm"]], key=lambda r: r["threshold"])
    ml_false_results = sorted([r for r in results if not r["ml_confirm"]], key=lambda r: r["threshold"])

    ml_true_sharpes = [r["sharpe"] for r in ml_true_results]
    ml_false_sharpes = [r["sharpe"] for r in ml_false_results]

    ml_true_best = max(ml_true_sharpes) if ml_true_sharpes else 0
    ml_false_best = max(ml_false_sharpes) if ml_false_sharpes else 0
    ml_true_peak_t = ml_true_results[ml_true_sharpes.index(ml_true_best)]["threshold"] if ml_true_sharpes else None
    ml_false_peak_t = ml_false_results[ml_false_sharpes.index(ml_false_best)]["threshold"] if ml_false_sharpes else None

    curve_range_true = max(ml_true_sharpes) - min(ml_true_sharpes) if ml_true_sharpes else 0
    curve_range_false = max(ml_false_sharpes) - min(ml_false_sharpes) if ml_false_sharpes else 0

    gate_meaningful = curve_range_true > 0.1 or curve_range_false > 0.1

    if gate_meaningful:
        para1 = (
            f"**Threshold curve shape:** The composite gate is NOT flat — the Sharpe varies meaningfully across thresholds. "
            f"With ML confirm ON, Sharpe peaks at threshold={ml_true_peak_t} (Sharpe {ml_true_best:.2f}) and spans "
            f"{curve_range_true:.2f} units across the sweep. "
            f"With ML confirm OFF, Sharpe peaks at threshold={ml_false_peak_t} (Sharpe {ml_false_best:.2f}), spanning "
            f"{curve_range_false:.2f} units. "
            f"This indicates the gate has a real sweet spot — overly tight thresholds starve the signal of trades, "
            f"while overly loose ones let noise through."
        )
    else:
        para1 = (
            f"**Threshold curve shape:** The Sharpe curve is relatively flat across thresholds — the composite gate "
            f"is mostly ineffective in this backtest window. "
            f"With ML confirm ON, the range is only {curve_range_true:.2f} Sharpe units (peak at threshold={ml_true_peak_t}). "
            f"With ML confirm OFF, the range is {curve_range_false:.2f} units (peak at threshold={ml_false_peak_t}). "
            f"The gate is adding friction without proportional signal quality improvement."
        )
    lines.append(para1)
    lines.append("")

    if ml_false_best > ml_true_best:
        ml_delta = ml_false_best - ml_true_best
        para2 = (
            f"**ML confirm effect:** Dropping ML confirm IMPROVES Sharpe by {ml_delta:.2f} units at the best threshold. "
            f"This is consistent with the known finding that the current ML BUY signal operates near 47-55% accuracy — "
            f"barely above noise. The ML confirm gate is filtering out valid buys without adding genuine predictive value. "
            f"The best configuration in this grid uses ML confirm=OFF."
        )
    elif ml_true_best > ml_false_best:
        ml_delta = ml_true_best - ml_false_best
        para2 = (
            f"**ML confirm effect:** Keeping ML confirm ON improves Sharpe by {ml_delta:.2f} units at the best threshold. "
            f"Even with ~47-55% BUY accuracy, the ML gate is providing some filtering value — likely by correlating "
            f"with momentum signals that the composite proxy also captures. "
            f"Dropping it opens the door to more lower-quality trades."
        )
    else:
        para2 = (
            f"**ML confirm effect:** ML confirm ON vs OFF makes negligible Sharpe difference ({abs(ml_true_best - ml_false_best):.2f} units). "
            f"The ML gate is neither adding nor significantly hurting returns in this window — it's approximately "
            f"orthogonal to the other gates."
        )
    lines.append(para2)
    lines.append("")

    best = by_sharpe[0]
    beat_str = "beats" if beat_baseline else "does NOT beat"
    if not beat_baseline:
        explanation = (
            f"The best grid result ({best['sharpe']:.2f}) falls short of the no_composite_gate baseline (1.18). "
            f"This strongly suggests the composite gate (even at low threshold) is adding friction in this backtest window "
            f"without commensurate quality filtering. The no_composite_gate baseline runs more trades "
            f"({results[0].get('n_trades','N/A')} vs baseline 472) with better risk-adjusted returns — "
            f"the gate may be cutting good trades along with bad ones."
        )
    else:
        explanation = (
            f"The best grid result ({best['sharpe']:.2f}) meets or exceeds the no_composite_gate baseline (1.18), "
            f"confirming that a properly-tuned threshold adds signal value. The sweet spot appears to be "
            f"threshold={best['threshold']} with ml_confirm={'ON' if best['ml_confirm'] else 'OFF'}."
        )

    para3 = (
        f"**Best config recommendation:** `{best['label']}` — threshold={best['threshold']}, "
        f"ml_confirm={'Yes' if best['ml_confirm'] else 'No'}, Sharpe {best['sharpe']:.2f}, "
        f"CAGR {best['cagr']*100:.1f}%, MDD {best['max_drawdown']*100:.1f}%, Calmar {best['calmar']:.2f}. "
        f"This {beat_str} the no_composite_gate baseline of Sharpe 1.18. "
        f"{explanation}"
    )
    lines.append(para3)
    lines.append("")

    # ── Next experiment recommendation ───────────────────────────────────────
    lines.append("## Recommended Next Experiment\n")
    if not beat_baseline:
        next_exp = (
            "**Experiment 2: Composite gate OFF × fine-grain threshold extension.**\n\n"
            "Since no gate configuration in this 14-cell sweep exceeded the no_composite_gate Sharpe of 1.18, "
            "the next experiment should investigate whether the performance gap is structural (gate always hurts) "
            "or window-specific (the 2023-2025 bull-run disfavors quality filters). Specifically:\n\n"
            "- Run the no_composite_gate configuration over **3 additional windows**: 2020-2022, 2018-2020, 2016-2018 "
            "to test if the gate provides value in bear/volatile regimes.\n"
            "- Simultaneously test `composite_threshold ∈ [10, 20, 30]` (sub-40 range not tested here) with ml_confirm=False "
            "to check if a very lenient threshold preserves most of the no_gate Sharpe while still filtering extreme outliers.\n"
            "- If the gate consistently fails across all windows, consider **replacing composite_threshold with a crash_score "
            "dynamic threshold** — e.g., `threshold = 40 + crash_score * 0.3` — so the gate tightens automatically in risk-off regimes."
        )
    else:
        next_exp = (
            f"**Experiment 2: Fine-grain sweep around the sweet spot (threshold={best['threshold']} ± 5).**\n\n"
            f"The grid found threshold={best['threshold']} as the optimum at 5-10 point granularity. "
            f"The next step is a higher-resolution sweep: `composite_threshold ∈ [{max(0,best['threshold']-7)}, "
            f"{max(0,best['threshold']-5)}, {best['threshold']}, {best['threshold']+5}, {best['threshold']+7}]` "
            f"with step size 2, holding ml_confirm={'True' if best['ml_confirm'] else 'False'} fixed. "
            f"Additionally, test **crash_score-adaptive thresholding**: threshold += (crash_score - 45) * 0.5 so the "
            f"gate automatically loosens in benign markets and tightens in stress. "
            f"This would test whether the fixed threshold is overfitting the 2023-2025 low-volatility regime."
        )
    lines.append(next_exp)
    lines.append("")

    md_path = OUTPUT_DIR / "exp1_findings.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {md_path}", flush=True)
    return md_path


def main():
    print(f"=== Experiment 1 Grid Sweep ===", flush=True)
    print(f"Universe: {len(UNIVERSE)} tickers, {START_DATE} to {END_DATE}", flush=True)
    print(f"Grid: {len(THRESHOLDS)} thresholds x {len(ML_FLAGS)} ml_confirm = {len(THRESHOLDS)*len(ML_FLAGS)} cells\n", flush=True)

    results = []
    errors = []

    for threshold in THRESHOLDS:
        for ml in ML_FLAGS:
            lbl = label(threshold, ml)
            try:
                summary = run_cell(threshold, ml)
                results.append(summary)
            except Exception as e:
                print(f"  ERROR in {lbl}: {e}", flush=True)
                traceback.print_exc()
                errors.append({"label": lbl, "error": str(e)})

    print(f"\n{'='*60}", flush=True)
    print(f"Completed {len(results)}/{len(THRESHOLDS)*len(ML_FLAGS)} cells. Errors: {len(errors)}", flush=True)

    if results:
        by_sharpe = sorted(results, key=lambda r: -r["sharpe"])
        best = by_sharpe[0]
        print(f"\nTop 3 by Sharpe:", flush=True)
        for r in by_sharpe[:3]:
            print(f"  {r['label']:15s}  Sharpe={r['sharpe']:.2f}  CAGR={r['cagr']*100:.1f}%  Calmar={r['calmar']:.2f}  Trades={r['n_trades']}", flush=True)

        write_findings(results)

        print(f"\nBaseline no_composite_gate Sharpe: {BASELINE_NO_COMPOSITE_SHARPE}", flush=True)
        print(f"Best grid Sharpe:                  {best['sharpe']:.2f}", flush=True)
        if best["sharpe"] >= BASELINE_NO_COMPOSITE_SHARPE:
            print("✓ BEATS baseline", flush=True)
        else:
            print("✗ Does NOT beat baseline — see findings for why", flush=True)

    if errors:
        print(f"\nFailed cells: {errors}", flush=True)


if __name__ == "__main__":
    main()
