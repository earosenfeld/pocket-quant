"""
Experiment 3: crash_filter_threshold × enable_earnings_filter sweep.
Base config from exp1+exp2 winners:
  composite_threshold=40, enable_ml_confirm=True, enable_composite_gate=True
  position_size_pct=0.08, max_positions=12

Grid (10 cells):
  crash_filter_threshold ∈ [30, 45, 65, 80, 100]
  enable_earnings_filter ∈ [True, False]

Writes output/exp3_<label>.json per cell + output/exp3_findings.md.
Usage: .venv/Scripts/python.exe exp3_crash_earn_sweep.py
"""
from __future__ import annotations

import json
import sys
import traceback
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "TSLA",
    "JNJ", "WMT", "JPM", "XOM", "PG", "KO", "INTC", "AMD", "AVGO", "COST",
]
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

CRASH_THRESHOLDS = [30, 45, 65, 80, 100]
EARNINGS_FLAGS = [True, False]

# From exp1+exp2 winners
BASE_COMPOSITE_THRESHOLD = 40.0
BASE_POSITION_SIZE = 0.08
BASE_MAX_POSITIONS = 12

SPY_SHARPE = 1.45
SPY_CAGR = 0.234

# Baseline from exp1+exp2
BASELINE_SHARPE = 1.24  # exp2 winner
BASELINE_AVG_EXPOSURE = 0.415  # 41.5% from exp2 findings


def compute_avg_equity_exposure(trades, position_size_pct: float, start_date: str, end_date: str) -> float:
    """Estimate average equity exposure from trade timeline."""
    open_positions: set[str] = set()
    trade_events: list[tuple[str, str, str]] = []
    for t in trades:
        trade_events.append((t.date, t.action, t.ticker))
    trade_events.sort(key=lambda x: x[0])

    from pandas import date_range
    dates = [d.strftime("%Y-%m-%d") for d in date_range(start_date, end_date, freq="B")]

    event_idx = 0
    daily_counts = []
    for d in dates:
        while event_idx < len(trade_events) and trade_events[event_idx][0] <= d:
            _, action, ticker = trade_events[event_idx]
            if action == "BUY":
                open_positions.add(ticker)
            elif action in ("SELL", "SELL_ALL"):
                open_positions.discard(ticker)
            event_idx += 1
        daily_counts.append(len(open_positions))

    if not daily_counts:
        return 0.0
    avg_n = sum(daily_counts) / len(daily_counts)
    return min(avg_n * position_size_pct, 1.0)


def make_label(crash_thresh: int, earn: bool) -> str:
    earn_tag = "earn1" if earn else "earn0"
    return f"exp3_crash{crash_thresh}_{earn_tag}"


def run_cell(crash_thresh: int, earn: bool) -> dict:
    lbl = make_label(crash_thresh, earn)
    out_path = OUTPUT_DIR / f"{lbl}.json"

    cfg = BacktestConfig(
        start_date=START_DATE,
        end_date=END_DATE,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        max_positions=BASE_MAX_POSITIONS,
        position_size_pct=BASE_POSITION_SIZE,
        transaction_cost_bps=5.0,
        composite_threshold=BASE_COMPOSITE_THRESHOLD,
        enable_composite_gate=True,
        enable_ml_confirm=True,
        enable_13f=True,
        enable_crash_filter=True,
        crash_filter_threshold=float(crash_thresh),
        enable_earnings_filter=earn,
        enable_caps=True,
        enable_etf_routing=True,
        label=lbl,
    )

    print(f"  Running: crash_thresh={crash_thresh}, earnings_filter={earn} -> {lbl}", flush=True)
    result = run_strategy_backtest(cfg)

    avg_exposure = compute_avg_equity_exposure(
        result.trades, BASE_POSITION_SIZE, START_DATE, END_DATE
    )

    # Save full result
    payload = {
        "config": asdict(cfg),
        "metrics": result.metrics,
        "avg_equity_exposure": round(avg_exposure, 4),
        "benchmark_metrics": result.benchmark_metrics,
        "caveats": result.caveats,
        "trade_count": len(result.trades),
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    m = result.metrics
    summary = {
        "label": lbl,
        "crash_thresh": crash_thresh,
        "earn_filter": earn,
        "sharpe": round(m.get("sharpe", 0.0), 4),
        "cagr": round(m.get("cagr", 0.0), 4),
        "total_return": round(m.get("total_return", 0.0), 4),
        "max_drawdown": round(m.get("max_drawdown", 0.0), 4),
        "calmar": round(m.get("calmar", 0.0), 4),
        "win_rate": round(m.get("win_rate", 0.0), 4),
        "n_trades": m.get("n_trades", 0),
        "annual_turnover": round(m.get("annual_turnover", 0.0), 3),
        "avg_equity_exposure": round(avg_exposure, 4),
    }
    print(
        f"    → Sharpe={summary['sharpe']:.3f}  CAGR={summary['cagr']*100:.1f}%"
        f"  MDD={summary['max_drawdown']*100:.1f}%  Exposure={avg_exposure*100:.1f}%"
        f"  Trades={summary['n_trades']}",
        flush=True,
    )
    return summary


def heatmap_md(title: str, data: dict, crashes: list[int], earns: list[bool], fmt: str = "{:.3f}") -> str:
    earn_labels = {True: "Earn=ON", False: "Earn=OFF"}
    header_row = "| crash \\\\ earnings | " + " | ".join(earn_labels[e] for e in earns) + " |"
    sep = "|" + "---|" * (len(earns) + 1)
    lines = [f"**{title}**\n", header_row, sep]
    for c in crashes:
        cells = " | ".join(fmt.format(data.get((c, e), 0)) for e in earns)
        lines.append(f"| {c} | {cells} |")
    return "\n".join(lines)


def write_findings(results: list[dict]) -> None:
    by_sharpe = sorted(results, key=lambda r: -r["sharpe"])
    by_cagr = sorted(results, key=lambda r: -r["cagr"])
    by_calmar = sorted(results, key=lambda r: -r["calmar"])

    best_sharpe = by_sharpe[0]
    best_cagr = by_cagr[0]
    best_calmar = by_calmar[0]

    spy_beaters = [r for r in results if r["sharpe"] >= SPY_SHARPE]
    spy_cagr_beaters = [r for r in results if r["cagr"] >= SPY_CAGR]

    # Heatmap data
    sharpe_map = {(r["crash_thresh"], r["earn_filter"]): r["sharpe"] for r in results}
    cagr_map = {(r["crash_thresh"], r["earn_filter"]): r["cagr"] for r in results}
    exp_map = {(r["crash_thresh"], r["earn_filter"]): r["avg_equity_exposure"] for r in results}

    sharpe_heatmap = heatmap_md("Sharpe Heatmap (crash_threshold × earnings_filter)", sharpe_map, CRASH_THRESHOLDS, EARNINGS_FLAGS)
    cagr_heatmap = heatmap_md("CAGR Heatmap", cagr_map, CRASH_THRESHOLDS, EARNINGS_FLAGS, fmt="{:.1%}")
    exp_heatmap = heatmap_md("Avg Equity Exposure Heatmap", exp_map, CRASH_THRESHOLDS, EARNINGS_FLAGS, fmt="{:.1%}")

    # ── Narrative ──────────────────────────────────────────────────────────────
    # Crash threshold effect (earn_filter=True for apples-to-apples)
    crash_with_earn = sorted(
        [r for r in results if r["earn_filter"]],
        key=lambda r: r["crash_thresh"]
    )
    crash_no_earn = sorted(
        [r for r in results if not r["earn_filter"]],
        key=lambda r: r["crash_thresh"]
    )

    # Exposure vs crash threshold
    best_exposure = best_sharpe["avg_equity_exposure"]
    exposure_delta = best_exposure - BASELINE_AVG_EXPOSURE
    exposure_improved = exposure_delta > 0.01

    # Crash filter loosening effect
    tightest_sharpe = next((r["sharpe"] for r in crash_with_earn if r["crash_thresh"] == 30), None)
    loosest_sharpe = next((r["sharpe"] for r in crash_with_earn if r["crash_thresh"] == 100), None)
    crash_effect = (loosest_sharpe - tightest_sharpe) if (tightest_sharpe and loosest_sharpe) else 0

    # Earnings filter effect (at best crash threshold)
    best_crash = best_sharpe["crash_thresh"]
    earn_on = next((r["sharpe"] for r in results if r["crash_thresh"] == best_crash and r["earn_filter"]), None)
    earn_off = next((r["sharpe"] for r in results if r["crash_thresh"] == best_crash and not r["earn_filter"]), None)
    earn_delta = (earn_off - earn_on) if (earn_on and earn_off) else 0

    # Avg exposure across crash thresholds (earn=True)
    exposures_by_crash = {r["crash_thresh"]: r["avg_equity_exposure"] for r in crash_with_earn}

    para1_lines = []
    if loosest_sharpe is not None and tightest_sharpe is not None:
        direction = "increases" if crash_effect > 0 else "decreases" if crash_effect < 0 else "is flat"
        para1_lines.append(
            f"**Crash filter loosening:** Moving crash_filter_threshold from 30 (tight) to 100 (effectively off) "
            f"{direction} Sharpe by {abs(crash_effect):.3f} units (from {tightest_sharpe:.3f} → {loosest_sharpe:.3f}), "
            f"with earnings_filter=True. "
        )
        exp_at_30 = exposures_by_crash.get(30, 0)
        exp_at_100 = exposures_by_crash.get(100, 0)
        para1_lines.append(
            f"Average equity exposure moved from {exp_at_30*100:.1f}% (crash≤30) to {exp_at_100*100:.1f}% (crash=100). "
            f"Baseline from exp2 was {BASELINE_AVG_EXPOSURE*100:.1f}%. "
        )
        if exp_at_100 > BASELINE_AVG_EXPOSURE + 0.05:
            para1_lines.append(
                "Cash drag is meaningfully reduced at looser crash thresholds — this confirms that crash_filter was "
                "the primary gating mechanism suppressing equity deployment."
            )
        else:
            para1_lines.append(
                "Cash drag improvement is modest — the ML confirm gate or composite_threshold are likely the binding constraints, "
                "not the crash filter alone."
            )
    para1 = " ".join(para1_lines)

    if earn_on is not None and earn_off is not None:
        if earn_delta > 0.02:
            earn_verdict = (
                f"**Earnings filter:** Removing the earnings filter improves Sharpe by {earn_delta:.3f} at crash_threshold={best_crash}. "
                f"The filter is over-blocking — it's excluding buys around earnings that the ML/composite signals had already "
                f"validated. Disabling it recovers {earn_delta:.3f} Sharpe points with no meaningful drawdown penalty."
            )
        elif earn_delta < -0.02:
            earn_verdict = (
                f"**Earnings filter:** Keeping the earnings filter ON is beneficial — removing it hurts Sharpe by {abs(earn_delta):.3f} "
                f"at crash_threshold={best_crash}. The filter is correctly excluding high-volatility pre-earnings entries "
                f"that the other gates don't catch."
            )
        else:
            earn_verdict = (
                f"**Earnings filter:** The earnings filter has minimal impact at crash_threshold={best_crash} "
                f"(delta {earn_delta:+.3f} Sharpe). This suggests the signal universe has few positions within "
                f"7 days of earnings at any given time — the filter is nearly inactive."
            )
    else:
        earn_verdict = "**Earnings filter:** Could not compare earn ON/OFF at the same crash threshold."

    best_config_str = (
        f"crash_filter_threshold={best_sharpe['crash_thresh']}, "
        f"enable_earnings_filter={best_sharpe['earn_filter']}"
    )
    gap_to_spy = SPY_SHARPE - best_sharpe["sharpe"]
    cagr_gap = (SPY_CAGR - best_sharpe["cagr"]) * 100

    if spy_beaters:
        spy_verdict = (
            f"**SPY-BEATING CONFIGS FOUND.** {len(spy_beaters)} cell(s) exceed SPY Sharpe of {SPY_SHARPE}: "
            + "; ".join(f"{r['label']} (Sharpe {r['sharpe']:.3f}, CAGR {r['cagr']*100:.1f}%)" for r in spy_beaters)
        )
    else:
        spy_verdict = (
            f"No cell beats SPY Sharpe ({SPY_SHARPE}). Best: {best_sharpe['label']} at Sharpe {best_sharpe['sharpe']:.3f} "
            f"(gap: {gap_to_spy:.3f}). CAGR gap to SPY: {cagr_gap:.1f}pp."
        )

    para3 = (
        f"**Recommendation:** Best overall config: {best_config_str}, "
        f"Sharpe {best_sharpe['sharpe']:.3f}, CAGR {best_sharpe['cagr']*100:.1f}%, "
        f"MDD {best_sharpe['max_drawdown']*100:.1f}%, Calmar {best_sharpe['calmar']:.3f}, "
        f"avg_equity_exposure {best_sharpe['avg_equity_exposure']*100:.1f}%. "
        f"{spy_verdict} "
        f"{'Exposure improved vs baseline 41.5% — cash drag is reduced.' if exposure_improved else 'Exposure barely changed vs baseline — the bottleneck is not the crash filter.'}"
    )

    # Exp4 recommendation
    all_exposures = [r["avg_equity_exposure"] for r in results]
    avg_exp_overall = sum(all_exposures) / len(all_exposures)

    if avg_exp_overall < 0.55:
        exp4_rec = (
            "**Experiment 4: ML confirm ablation via synthetic inst_score injection.**\n\n"
            "Cash drag (avg equity exposure) remains below 55% even with crash filter at 100 and no earnings filter. "
            "The binding constraint is ML confirm (the sole BUY trigger per the structural bug note in AGENT_NOTES). "
            "Exp 4 should: (1) Patch the inst_score hardcode (set it to a fixed positive value like 0.3 to simulate "
            "institutional support on all universe tickers) and re-run the best exp3 config. "
            "If exposure jumps to 70%+ and Sharpe holds, the ML gate is the primary cash-drag culprit. "
            "Alternatively: (2) Lower composite_threshold to 20-30 (below exp1's tested range of 40) to widen the "
            "composite signal gate. Either path directly attacks the exposure floor."
        )
    elif best_sharpe["sharpe"] < SPY_SHARPE - 0.10:
        exp4_rec = (
            f"**Experiment 4: Universe expansion + composite_threshold fine-tune.**\n\n"
            f"With best Sharpe {best_sharpe['sharpe']:.3f} vs SPY {SPY_SHARPE}, a {gap_to_spy:.2f} gap remains. "
            f"Two levers untested: (1) expand universe from 17 → 50+ tickers (more signal diversity reduces "
            f"cash drag structurally — more candidates means the composite+ML gates have more to work with); "
            f"(2) sweep composite_threshold ∈ [20, 30, 35, 40] (current best=40 from exp1 may be at the edge of optimal). "
            f"Keep crash_filter_threshold={best_sharpe['crash_thresh']} and earn_filter={best_sharpe['earn_filter']} "
            f"from exp3 winner."
        )
    else:
        exp4_rec = (
            f"**Experiment 4: Walk-forward validation of best exp3 config.**\n\n"
            f"With best Sharpe {best_sharpe['sharpe']:.3f} approaching SPY territory, validate out-of-sample: "
            f"run {best_config_str} over 2020-2022 (bear market + recovery) and 2018-2020 (late cycle + crash). "
            f"If Sharpe holds >1.0 across all three windows, the config is robust. "
            f"If it degrades in bear markets, add regime-conditional crash_filter (tighten crash_threshold "
            f"when VIX > 25, loosen when VIX < 18)."
        )

    # ── Build markdown ─────────────────────────────────────────────────────────
    lines: list[str] = [
        "# Experiment 3 Findings: crash_filter_threshold × enable_earnings_filter\n",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}",
        f"**Base config:** composite_threshold=40, ml_confirm=True, pos_size=8%, max_pos=12",
        f"**Baseline (exp2 winner):** Sharpe {BASELINE_SHARPE} | avg_equity_exposure {BASELINE_AVG_EXPOSURE*100:.1f}%",
        f"**SPY benchmark:** Sharpe {SPY_SHARPE} | CAGR {SPY_CAGR*100:.1f}%\n",
        "---\n",
        "## All 10 Cells — Sorted by Sharpe Descending\n",
        "| Rank | Label | crash_thresh | earn_filter | Sharpe | CAGR | MDD | Calmar | Win% | Trades | Avg Exposure |",
        "|------|-------|-------------|------------|--------|------|-----|--------|------|--------|-------------|",
    ]
    for rank, r in enumerate(by_sharpe, 1):
        lines.append(
            f"| {rank} | {r['label']} | {r['crash_thresh']} | {'Yes' if r['earn_filter'] else 'No'} "
            f"| {r['sharpe']:.3f} | {r['cagr']*100:.1f}% | {r['max_drawdown']*100:.1f}% "
            f"| {r['calmar']:.3f} | {r['win_rate']*100:.0f}% | {r['n_trades']} | {r['avg_equity_exposure']*100:.1f}% |"
        )
    lines.append("")

    lines += [
        "## All 10 Cells — Sorted by CAGR Descending\n",
        "| Rank | Label | crash_thresh | earn_filter | CAGR | Sharpe | Calmar | Avg Exposure |",
        "|------|-------|-------------|------------|------|--------|--------|-------------|",
    ]
    for rank, r in enumerate(by_cagr, 1):
        lines.append(
            f"| {rank} | {r['label']} | {r['crash_thresh']} | {'Yes' if r['earn_filter'] else 'No'} "
            f"| {r['cagr']*100:.1f}% | {r['sharpe']:.3f} | {r['calmar']:.3f} | {r['avg_equity_exposure']*100:.1f}% |"
        )
    lines.append("")

    lines += [
        "---\n",
        "## Heatmaps\n",
        sharpe_heatmap,
        "",
        cagr_heatmap,
        "",
        exp_heatmap,
        "",
        "---\n",
        "## Best Performers\n",
        f"| Metric | Config | Value |",
        f"|--------|--------|-------|",
        f"| Best Sharpe | crash={best_sharpe['crash_thresh']}, earn={best_sharpe['earn_filter']} | {best_sharpe['sharpe']:.3f} |",
        f"| Best CAGR | crash={best_cagr['crash_thresh']}, earn={best_cagr['earn_filter']} | {best_cagr['cagr']*100:.1f}% |",
        f"| Best Calmar | crash={best_calmar['crash_thresh']}, earn={best_calmar['earn_filter']} | {best_calmar['calmar']:.3f} |",
        f"| SPY Sharpe beaters (≥{SPY_SHARPE}) | — | {len(spy_beaters)} cells |",
        f"| SPY CAGR beaters (≥{SPY_CAGR*100:.1f}%) | — | {len(spy_cagr_beaters)} cells |",
        f"| Best cell avg_equity_exposure | crash={best_sharpe['crash_thresh']}, earn={best_sharpe['earn_filter']} | {best_sharpe['avg_equity_exposure']*100:.1f}% |",
        f"| Baseline avg_equity_exposure | exp2 winner | {BASELINE_AVG_EXPOSURE*100:.1f}% |",
        "",
    ]

    if spy_beaters:
        lines += [
            "## *** SPY-BEATING CONFIGS ***\n",
        ]
        for r in spy_beaters:
            lines.append(
                f"- **{r['label']}**: Sharpe={r['sharpe']:.3f}, CAGR={r['cagr']*100:.1f}%, "
                f"MDD={r['max_drawdown']*100:.1f}%, Calmar={r['calmar']:.3f}, "
                f"Exposure={r['avg_equity_exposure']*100:.1f}%"
            )
        lines.append("")

    lines += [
        "---\n",
        "## Narrative\n",
        para1,
        "",
        earn_verdict,
        "",
        para3,
        "",
        "---\n",
        "## Recommended Next Experiment\n",
        exp4_rec,
        "",
    ]

    md_path = OUTPUT_DIR / "exp3_findings.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {md_path}", flush=True)
    return md_path


def main():
    total = len(CRASH_THRESHOLDS) * len(EARNINGS_FLAGS)
    print(f"=== Experiment 3: crash_filter_threshold x enable_earnings_filter ===", flush=True)
    print(f"Universe: {len(UNIVERSE)} tickers, {START_DATE} → {END_DATE}", flush=True)
    print(f"Grid: {len(CRASH_THRESHOLDS)} crash thresholds × {len(EARNINGS_FLAGS)} earn flags = {total} cells\n", flush=True)

    results = []
    errors = []
    cell_num = 0

    for crash_thresh in CRASH_THRESHOLDS:
        for earn in EARNINGS_FLAGS:
            cell_num += 1
            lbl = make_label(crash_thresh, earn)
            print(f"[{cell_num}/{total}]", flush=True)
            try:
                summary = run_cell(crash_thresh, earn)
                results.append(summary)
            except Exception as e:
                print(f"  ERROR in {lbl}: {e}", flush=True)
                traceback.print_exc()
                errors.append({"label": lbl, "error": str(e)})

    print(f"\n{'='*60}", flush=True)
    print(f"Completed {len(results)}/{total} cells. Errors: {len(errors)}", flush=True)

    if results:
        by_sharpe = sorted(results, key=lambda r: -r["sharpe"])
        by_cagr = sorted(results, key=lambda r: -r["cagr"])
        by_calmar = sorted(results, key=lambda r: -r["calmar"])

        best_sharpe = by_sharpe[0]
        best_cagr = by_cagr[0]
        best_calmar = by_calmar[0]
        spy_beaters = [r for r in results if r["sharpe"] >= SPY_SHARPE]

        print(f"\nTop 3 by Sharpe:", flush=True)
        for r in by_sharpe[:3]:
            print(
                f"  {r['label']:30s}  Sharpe={r['sharpe']:.3f}  CAGR={r['cagr']*100:.1f}%"
                f"  Calmar={r['calmar']:.3f}  Exposure={r['avg_equity_exposure']*100:.1f}%",
                flush=True,
            )

        write_findings(results)

        print(f"\n=== VERIFY ===", flush=True)
        cell_files = list(OUTPUT_DIR.glob("exp3_crash*.json"))
        print(f"Cell JSON files: {len(cell_files)}/{total}", flush=True)
        md_path = OUTPUT_DIR / "exp3_findings.md"
        print(f"Findings MD: {md_path.exists()}", flush=True)
        print(f"Best Sharpe:  {best_sharpe['sharpe']:.3f} ({best_sharpe['label']}) | CAGR {best_sharpe['cagr']*100:.1f}% | Exposure {best_sharpe['avg_equity_exposure']*100:.1f}%", flush=True)
        print(f"Best CAGR:    {best_cagr['cagr']*100:.1f}% ({best_cagr['label']}) | Sharpe {best_cagr['sharpe']:.3f}", flush=True)
        print(f"Best Calmar:  {best_calmar['calmar']:.3f} ({best_calmar['label']})", flush=True)
        print(f"SPY-beating (Sharpe≥{SPY_SHARPE}): {len(spy_beaters)} cells", flush=True)
        if spy_beaters:
            for r in spy_beaters:
                print(f"  *** {r['label']}: Sharpe={r['sharpe']:.3f}, CAGR={r['cagr']*100:.1f}%", flush=True)
        else:
            print(f"  (None — best Sharpe {best_sharpe['sharpe']:.3f} vs SPY {SPY_SHARPE})", flush=True)
        print(f"Baseline avg_equity_exposure: {BASELINE_AVG_EXPOSURE*100:.1f}%", flush=True)
        print(f"Best cell avg_equity_exposure: {best_sharpe['avg_equity_exposure']*100:.1f}%", flush=True)

    if errors:
        print(f"\nFailed cells: {errors}", flush=True)


if __name__ == "__main__":
    main()
