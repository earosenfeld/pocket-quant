"""
Experiment 8: inst_supports_buy threshold sweep with real inst_score.

Base config: exp2_winner (no composite gate, pos=8%, max=16, real inst_score).
Grid: inst_threshold × [0.03,0.05,0.08,0.10,0.12,0.15,0.20] × ml_confirm × [True,False]
= 14 cells.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
from pathlib import Path

from strategy_backtest import BacktestConfig, run_strategy_backtest, save_result

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","JPM","V","UNH",
    "XOM","WMT","JNJ","PG","MA","HD","CVX","MRK","ABBV","PEP",
    "KO","LLY","AVGO","COST","TMO","MCD","ACN","DHR","NEE","IBM",
    "INTC","PLTR","POET","SYRE","NIO","MELI","BND","EDV","GLD","TLT",
]

INST_THRESHOLDS = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
ML_CONFIRM_VALUES = [True, False]

results_summary = []

total = len(INST_THRESHOLDS) * len(ML_CONFIRM_VALUES)
done = 0

for ml_confirm in ML_CONFIRM_VALUES:
    for threshold in INST_THRESHOLDS:
        ml_tag = "ml1" if ml_confirm else "ml0"
        thresh_tag = str(int(threshold * 100))  # e.g. 0.10 -> "10"
        label = f"exp8_inst{thresh_tag}_{ml_tag}"
        out_path = OUTPUT_DIR / f"exp8_{label}.json"

        if out_path.exists():
            print(f"[SKIP] {label} already exists")
            with open(out_path) as f:
                data = json.load(f)
            m = data.get("metrics", {})
            results_summary.append({
                "label": label,
                "inst_threshold": threshold,
                "ml_confirm": ml_confirm,
                "sharpe": m.get("sharpe"),
                "cagr": m.get("cagr"),
                "total_return": m.get("total_return"),
                "max_drawdown": m.get("max_drawdown"),
                "calmar": m.get("calmar"),
                "win_rate": m.get("win_rate"),
                "n_trades": m.get("n_trades"),
                "avg_equity_exposure": m.get("avg_equity_exposure"),
            })
            done += 1
            continue

        print(f"[{done+1}/{total}] Running {label} ...")

        cfg = BacktestConfig(
            start_date="2022-01-01",
            end_date="2026-04-30",
            universe=UNIVERSE,
            initial_capital=100_000.0,
            rebalance_frequency="weekly",
            max_positions=16,
            position_size_pct=0.08,
            transaction_cost_bps=5.0,
            enable_composite_gate=False,
            enable_ml_confirm=ml_confirm,
            enable_13f=True,
            enable_crash_filter=True,
            enable_earnings_filter=True,
            enable_caps=True,
            enable_etf_routing=True,
            composite_threshold=60.0,
            crash_filter_threshold=65.0,
            inst_supports_buy_threshold=threshold,
            enable_real_inst_score=True,
            label=label,
        )

        try:
            result = run_strategy_backtest(cfg)
            save_result(result, out_path)
            m = result.metrics
            row = {
                "label": label,
                "inst_threshold": threshold,
                "ml_confirm": ml_confirm,
                "sharpe": m.get("sharpe"),
                "cagr": m.get("cagr"),
                "total_return": m.get("total_return"),
                "max_drawdown": m.get("max_drawdown"),
                "calmar": m.get("calmar"),
                "win_rate": m.get("win_rate"),
                "n_trades": m.get("n_trades"),
                "avg_equity_exposure": m.get("avg_equity_exposure"),
            }
            results_summary.append(row)
            print(f"  => Sharpe={m.get('sharpe'):.3f}  CAGR={m.get('cagr'):.1%}  trades={m.get('n_trades')}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results_summary.append({
                "label": label, "inst_threshold": threshold, "ml_confirm": ml_confirm,
                "sharpe": None, "error": str(e),
            })

        done += 1

# ── Write findings ──────────────────────────────────────────────────────────

SPY_SHARPE = 1.45
SPY_CAGR = 0.234

valid = [r for r in results_summary if r.get("sharpe") is not None]
sorted_results = sorted(valid, key=lambda r: r["sharpe"] or 0, reverse=True)

best_sharpe_row = sorted_results[0] if sorted_results else None
best_cagr_row = max(valid, key=lambda r: r.get("cagr") or 0) if valid else None
best_calmar_row = max(valid, key=lambda r: r.get("calmar") or 0) if valid else None

beats_spy = [r for r in valid if (r.get("sharpe") or 0) >= SPY_SHARPE]

# Build table
header = "| Label | Thresh | ML | Sharpe | CAGR | MaxDD | Calmar | WinRate | Trades |"
sep    = "|-------|--------|----|--------|------|-------|--------|---------|--------|"
rows_md = [header, sep]
for r in sorted_results:
    flag = " **BEATS SPY**" if (r.get("sharpe") or 0) >= SPY_SHARPE else ""
    rows_md.append(
        f"| {r['label']} | {r['inst_threshold']:.2f} | {'Y' if r['ml_confirm'] else 'N'} "
        f"| {r.get('sharpe', 'ERR'):.3f}{flag} "
        f"| {r.get('cagr', 0):.1%} "
        f"| {r.get('max_drawdown', 0):.1%} "
        f"| {r.get('calmar', 0):.2f} "
        f"| {r.get('win_rate', 0):.1%} "
        f"| {r.get('n_trades', '?')} |"
    )

# Heatmap (threshold × ml_confirm)
heatmap_lines = []
heatmap_lines.append("\n## Sharpe Heatmap (threshold × ML_confirm)\n")
heatmap_lines.append("| Threshold | ML=True | ML=False |")
heatmap_lines.append("|-----------|---------|----------|")
for t in INST_THRESHOLDS:
    ml_true  = next((r.get("sharpe") for r in valid if r["inst_threshold"]==t and r["ml_confirm"]==True), None)
    ml_false = next((r.get("sharpe") for r in valid if r["inst_threshold"]==t and r["ml_confirm"]==False), None)
    def fmt(v):
        if v is None: return "ERR"
        s = f"{v:.3f}"
        if v >= SPY_SHARPE: s += " ★"
        return s
    heatmap_lines.append(f"| {t:.2f} | {fmt(ml_true)} | {fmt(ml_false)} |")

# ml_confirm=False analysis
ml_false_valid = [r for r in valid if not r["ml_confirm"]]
ml_false_trades_ok = [r for r in ml_false_valid if (r.get("n_trades") or 0) > 50]

ml_vs_verdict = ""
if ml_false_trades_ok:
    best_ml_false = max(ml_false_trades_ok, key=lambda r: r.get("sharpe") or 0)
    best_ml_true  = max([r for r in valid if r["ml_confirm"]], key=lambda r: r.get("sharpe") or 0)
    if best_ml_false["sharpe"] >= best_ml_true["sharpe"] - 0.05:
        ml_vs_verdict = f"**ML CAN BE DROPPED**: best ml=False Sharpe {best_ml_false['sharpe']:.3f} (thresh={best_ml_false['inst_threshold']:.2f}) is within 0.05 of best ml=True {best_ml_true['sharpe']:.3f}. STRATEGY_V2 §1 conditionally validated."
    else:
        ml_vs_verdict = f"ML still adds value: best ml=False Sharpe {best_ml_false['sharpe']:.3f} vs best ml=True {best_ml_true['sharpe']:.3f} (delta {best_ml_true['sharpe']-best_ml_false['sharpe']:.3f}). ML confirm recommended."
else:
    ml_vs_verdict = "No ml=False cells produced >50 trades — institutional signal alone insufficient as sole gate."

spy_section = ""
if beats_spy:
    spy_section = f"## ⚡ BEATS SPY (Sharpe ≥ {SPY_SHARPE})\n\n"
    for r in beats_spy:
        spy_section += f"- **{r['label']}**: Sharpe={r['sharpe']:.3f}, CAGR={r.get('cagr',0):.1%}, Trades={r.get('n_trades')}\n"
else:
    spy_section = f"## SPY Comparison\n\nNo cell achieved Sharpe ≥ {SPY_SHARPE} (SPY baseline). Best grid Sharpe: {sorted_results[0]['sharpe']:.3f if sorted_results else 'N/A'}."

narrative = f"""
## Narrative

Experiment 8 sweeps `inst_supports_buy_threshold` across 7 values (0.03–0.20) ×
`enable_ml_confirm` (True/False), using the exp2_winner base config (no composite gate,
position_size=8%, max_positions=16, real inst_score from 13F cache). This is the first
experiment with the threshold exposed as a config knob (previously hardcoded at 0.10 in
`strategy_backtest.py`).

Key findings:

1. **Threshold sensitivity**: {"The optimal threshold is " + str(best_sharpe_row['inst_threshold']) + " (Sharpe=" + f"{best_sharpe_row['sharpe']:.3f})" if best_sharpe_row else "N/A"}. Higher thresholds are pickier about institutional flow — fewer but potentially higher-quality signals. Lower thresholds let more signals through but may add noise.

2. **ML confirm necessity**: {ml_vs_verdict}

3. **SPY comparison (Sharpe {SPY_SHARPE})**: {"At least one cell beats SPY — see BEATS SPY section above." if beats_spy else f"No cell exceeded SPY Sharpe {SPY_SHARPE}. Best cell Sharpe {sorted_results[0]['sharpe']:.3f} at threshold={sorted_results[0]['inst_threshold']:.2f}, ML={sorted_results[0]['ml_confirm']}." if sorted_results else "No valid results."}

## Recommended Exp 9

Based on these findings, Exp 9 should investigate:
- **Composite score re-integration** at the optimal inst_threshold: now that inst_score is real and the threshold is calibrated, adding a loose composite gate (e.g. ≥55) may filter noise without killing coverage.
- **VIX-conditional threshold**: widen inst_threshold when VIX>22 (bearish regime) to avoid chasing lagging 13F signals; tighten to threshold-0.03 when VIX<15 (confirmed bull).
- **Cross-sectional ranker as position sizer** (Exp 7 finding: IC=0.0699 validated): use composite_score rank to scale position sizes within 6-10% band rather than flat 8%.
"""

findings_md = f"""# Experiment 8 Findings: inst_supports_buy Threshold Sweep

**Date**: 2026-05-13
**Base config**: exp2_winner (enable_composite_gate=False, pos_size=8%, max_pos=16, enable_real_inst_score=True)
**Grid**: inst_threshold ∈ {INST_THRESHOLDS} × ml_confirm ∈ [True, False] = 14 cells
**SPY baseline**: Sharpe={SPY_SHARPE}, CAGR={SPY_CAGR:.1%}

## Results Table (sorted by Sharpe descending)

{chr(10).join(rows_md)}

{chr(10).join(heatmap_lines)}

## Best Cells

- **Best Sharpe**: {f"{best_sharpe_row['label']} — Sharpe={best_sharpe_row['sharpe']:.3f}, CAGR={best_sharpe_row.get('cagr',0):.1%}, trades={best_sharpe_row.get('n_trades')}" if best_sharpe_row else "N/A"}
- **Best CAGR**: {f"{best_cagr_row['label']} — CAGR={best_cagr_row.get('cagr',0):.1%}, Sharpe={best_cagr_row.get('sharpe',0):.3f}" if best_cagr_row else "N/A"}
- **Best Calmar**: {f"{best_calmar_row['label']} — Calmar={best_calmar_row.get('calmar',0):.2f}, Sharpe={best_calmar_row.get('sharpe',0):.3f}" if best_calmar_row else "N/A"}

{spy_section}

{narrative}
"""

findings_path = OUTPUT_DIR / "exp8_findings.md"
findings_path.write_text(findings_md, encoding="utf-8")
print(f"\nFindings written to {findings_path}")
print(f"Best Sharpe: {best_sharpe_row['label'] if best_sharpe_row else 'N/A'} = {best_sharpe_row['sharpe'] if best_sharpe_row else 'N/A'}")
print(f"Beats SPY: {len(beats_spy)} cells" if beats_spy else "Beats SPY: 0 cells")
