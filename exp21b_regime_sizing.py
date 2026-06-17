"""
Experiment 21b -- Regime-conditional sizing boost post-correction.

Evidence from exp18 + exp23b:
- Strategy bleeds -31,445 cum bps on post-correction bounce days (15% win rate)
- Two V-recovery events confirmed in OOS 2025-05 to 2026-05
- Proposed fix: drop inst_threshold 0.03->0.01 + boost size 0.08->0.10
  for 20 days after SPY DD<-5% + VIX 5d delta>+3

Sweep: 27 cells
  recovery_inst_threshold  in [0.005, 0.01, 0.02]
  recovery_position_size_pct in [0.10, 0.12, 0.15]
  recovery_duration_days   in [10, 20, 30]

Primary windows: W2 (2017-2020) and W3 (2019-2022) -- worst V-recovery damage
Robustness: W6 (2022-2025) -- in-sample for exp8/exp11

b-suffix: opus version (root-exp21-regime-sizing-opus-...) was killed before completing.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Same universe as exp11 (production winner)
UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

# Primary sweep windows (worst V-recovery damage per exp18)
SWEEP_WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01", "bull+Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash+V-recovery"),
]

# Robustness window (in-sample for exp8/exp11 -- should NOT degrade)
ROBUSTNESS_WINDOW = ("W6", "2022-04-01", "2025-04-01", "rate-shock+AI rally")

# Sweep axes
INST_THRESHOLDS = [0.005, 0.01, 0.02]
POSITION_SIZES = [0.10, 0.12, 0.15]
DURATIONS = [10, 20, 30]

# Shared production knobs (recovery_mode key omitted -- set per call)
BASELINE_CONFIG_KWARGS = dict(
    universe=UNIVERSE,
    max_positions=16,
    position_size_pct=0.08,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.03,
)


def _run_or_load(label: str, cfg: BacktestConfig) -> dict:
    """Run backtest or load cached result. Returns metrics dict."""
    path = OUTPUT_DIR / f"exp21_{label}.json"
    if path.exists():
        print(f"  [CACHE] {label}")
        with open(path) as f:
            return json.load(f)
    print(f"  [RUN]   {label}")
    result = run_strategy_backtest(cfg)
    payload = {
        "config_label": label,
        "metrics": result.metrics,
        "benchmark_metrics": result.benchmark_metrics,
        "caveats": result.caveats,
        "trade_count": len(result.trades),
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    return payload


def _alpha(data: dict) -> float:
    """Sharpe alpha vs SPY."""
    strat = data["metrics"].get("sharpe", 0.0)
    spy = data["benchmark_metrics"].get("SPY", {}).get("sharpe", 0.0)
    return round(strat - spy, 3)


def _sharpe(data: dict) -> float:
    return round(data["metrics"].get("sharpe", 0.0), 3)


def _cagr(data: dict) -> float:
    return round(data["metrics"].get("cagr", 0.0) * 100, 2)


# ── Step 1: Baseline per sweep window ──────────────────────────────────────

print("\n=== EXP21b: Regime-Conditional Sizing Boost ===\n")
print("Step 1: Baseline (recovery OFF) on W2, W3, W6...")

baselines = {}
for win_id, start, end, regime in SWEEP_WINDOWS + [ROBUSTNESS_WINDOW]:
    label = f"baseline_{win_id}"
    cfg = BacktestConfig(
        start_date=start, end_date=end,
        label=label,
        enable_recovery_mode=False,
        **BASELINE_CONFIG_KWARGS,
    )
    baselines[win_id] = _run_or_load(label, cfg)
    d = baselines[win_id]
    print(f"  {win_id} baseline: Sharpe={_sharpe(d):.2f} CAGR={_cagr(d):.1f}%"
          f" alpha_vs_SPY={_alpha(d):+.3f}")


# ── Step 2: 27-cell sweep on W2 + W3 ──────────────────────────────────────

print("\nStep 2: 27-cell sweep (recovery ON) on W2 + W3...")

sweep_results = []

for inst_thr, pos_size, dur in product(INST_THRESHOLDS, POSITION_SIZES, DURATIONS):
    cell_alphas = {}
    for win_id, start, end, _ in SWEEP_WINDOWS:
        label = f"exp21_rcv_inst{int(inst_thr*1000):03d}_sz{int(pos_size*100):02d}_d{dur:02d}_{win_id}"
        cfg = BacktestConfig(
            start_date=start, end_date=end,
            label=label,
            enable_recovery_mode=True,
            recovery_inst_threshold=inst_thr,
            recovery_position_size_pct=pos_size,
            recovery_duration_days=dur,
            **BASELINE_CONFIG_KWARGS,
        )
        data = _run_or_load(label, cfg)
        cell_alphas[win_id] = _alpha(data)

    agg_alpha = round(sum(cell_alphas.values()) / len(cell_alphas), 3)
    delta_W2 = round(cell_alphas["W2"] - _alpha(baselines["W2"]), 3)
    delta_W3 = round(cell_alphas["W3"] - _alpha(baselines["W3"]), 3)

    sweep_results.append({
        "inst_threshold": inst_thr,
        "position_size_pct": pos_size,
        "duration_days": dur,
        "alpha_W2": cell_alphas["W2"],
        "alpha_W3": cell_alphas["W3"],
        "agg_alpha_W2_W3": agg_alpha,
        "delta_alpha_W2": delta_W2,
        "delta_alpha_W3": delta_W3,
        "delta_agg": round(agg_alpha - (_alpha(baselines["W2"]) + _alpha(baselines["W3"])) / 2, 3),
    })

# Sort by aggregate alpha descending
sweep_results.sort(key=lambda x: -x["agg_alpha_W2_W3"])

best = sweep_results[0]
print(f"\n  Best cell: inst={best['inst_threshold']} size={best['position_size_pct']}"
      f" dur={best['duration_days']}d -> agg_alpha={best['agg_alpha_W2_W3']:+.3f}"
      f" (delta vs baseline: {best['delta_agg']:+.3f})")


# ── Step 3: W6 robustness check on best cell ──────────────────────────────

print("\nStep 3: W6 robustness check on best cell...")

best_label = (f"exp21_rcv_best_W6_inst{int(best['inst_threshold']*1000):03d}"
              f"_sz{int(best['position_size_pct']*100):02d}_d{best['duration_days']:02d}")
win_id, start, end, _ = ROBUSTNESS_WINDOW
best_w6_cfg = BacktestConfig(
    start_date=start, end_date=end,
    label=best_label,
    enable_recovery_mode=True,
    recovery_inst_threshold=best["inst_threshold"],
    recovery_position_size_pct=best["position_size_pct"],
    recovery_duration_days=best["duration_days"],
    **BASELINE_CONFIG_KWARGS,
)
best_w6_data = _run_or_load(best_label, best_w6_cfg)

w6_baseline_sharpe = _sharpe(baselines["W6"])
w6_best_sharpe = _sharpe(best_w6_data)
w6_delta = round(w6_best_sharpe - w6_baseline_sharpe, 3)
w6_ok = w6_delta >= -0.05  # allow up to 0.05 Sharpe degradation as acceptable
print(f"  W6 baseline Sharpe: {w6_baseline_sharpe:.2f}  ->  best-cell Sharpe: {w6_best_sharpe:.2f}"
      f"  delta={w6_delta:+.3f}  {'OK' if w6_ok else 'DEGRADED'}")


# ── Step 4: Per-window alpha delta table ──────────────────────────────────

print("\nStep 4: Per-window alpha delta (baseline vs best cell)...")
all_windows = SWEEP_WINDOWS + [ROBUSTNESS_WINDOW]
per_window_deltas = {}

for win_id, start, end, regime in all_windows:
    if win_id == "W6":
        best_data = best_w6_data
    else:
        # Re-load the best cell result for this sweep window
        label = (f"exp21_rcv_inst{int(best['inst_threshold']*1000):03d}"
                 f"_sz{int(best['position_size_pct']*100):02d}"
                 f"_d{best['duration_days']:02d}_{win_id}")
        path = OUTPUT_DIR / f"exp21_{label}.json"
        if path.exists():
            with open(path) as f:
                best_data = json.load(f)
        else:
            best_data = baselines[win_id]  # fallback

    base_alpha = _alpha(baselines[win_id])
    best_alpha = _alpha(best_data)
    delta = round(best_alpha - base_alpha, 3)
    per_window_deltas[win_id] = {
        "regime": regime,
        "baseline_sharpe": _sharpe(baselines[win_id]),
        "best_sharpe": _sharpe(best_data),
        "baseline_alpha": base_alpha,
        "best_alpha": best_alpha,
        "delta_alpha": delta,
    }
    print(f"  {win_id} ({regime}): alpha {base_alpha:+.3f} -> {best_alpha:+.3f} ({delta:+.3f})")


# ── Step 5: Verdict ────────────────────────────────────────────────────────

# Promote if: best cell improves W2+W3 avg alpha AND W6 not degraded
w2w3_delta = best["delta_agg"]
if w2w3_delta > 0.05 and w6_ok:
    verdict = "PROMOTE"
    verdict_reason = (f"Best cell lifts W2+W3 avg alpha by {w2w3_delta:+.3f} Sharpe pts "
                      f"and W6 stable ({w6_delta:+.3f}).")
elif w2w3_delta > 0 and w6_ok:
    verdict = "RESEARCH-ONLY"
    verdict_reason = (f"Positive W2+W3 improvement ({w2w3_delta:+.3f}) but marginal; "
                      f"W6 stable ({w6_delta:+.3f}). Monitor with more OOS data.")
elif not w6_ok:
    verdict = "RESEARCH-ONLY"
    verdict_reason = (f"W6 degraded by {w6_delta:+.3f} Sharpe pts -- rule is overfit to crisis windows.")
else:
    verdict = "ABANDON"
    verdict_reason = f"No improvement in primary windows (W2+W3 delta={w2w3_delta:+.3f})."

print(f"\nVerdict: {verdict}\n  {verdict_reason}")


# ── Step 6: Save JSON + write findings.md ─────────────────────────────────

full_results = {
    "experiment": "exp21b",
    "description": "Regime-conditional sizing boost post-correction",
    "best_cell": best,
    "w6_robustness": {
        "baseline_sharpe": w6_baseline_sharpe,
        "best_sharpe": w6_best_sharpe,
        "delta": w6_delta,
        "ok": w6_ok,
    },
    "per_window_deltas": per_window_deltas,
    "verdict": verdict,
    "verdict_reason": verdict_reason,
    "sweep_table": sweep_results,
    "baselines": {
        win_id: {"sharpe": _sharpe(d), "cagr": _cagr(d), "alpha_vs_spy": _alpha(d)}
        for win_id, d in baselines.items()
    },
}

json_path = OUTPUT_DIR / "exp21_results.json"
json_path.write_text(json.dumps(full_results, indent=2, default=str))
print(f"\nSaved JSON: {json_path}")


# ── Step 7: Write findings.md ─────────────────────────────────────────────

def _fmt_row(r: dict) -> str:
    return (
        f"| {r['inst_threshold']:.3f} | {r['position_size_pct']:.2f} | {r['duration_days']:2d}d "
        f"| {r['alpha_W2']:+.3f} | {r['alpha_W3']:+.3f} "
        f"| {r['agg_alpha_W2_W3']:+.3f} | {r['delta_agg']:+.3f} |"
    )


md_lines = [
    "# Experiment 21b: Regime-Conditional Sizing Boost",
    "",
    "**Hypothesis (from exp18/exp23b):** Strategy bleeds -31,445 cum bps on post-correction",
    "bounce days (15% win rate). Dropping inst_threshold 0.03->0.01 and boosting size",
    "0.08->0.10 for 20d after SPY DD<-5% + VIX 5d delta>+3 expected to capture +9,400 bps.",
    "",
    "## Baseline (recovery OFF)",
    "",
    "| Window | Regime | Sharpe | CAGR | Alpha vs SPY |",
    "|--------|--------|--------|------|--------------|",
]
for win_id, d in baselines.items():
    regime = next((r for wid, _, _, r in SWEEP_WINDOWS + [ROBUSTNESS_WINDOW] if wid == win_id), "")
    md_lines.append(f"| {win_id} | {regime} | {_sharpe(d):.2f} | {_cagr(d):.1f}% | {_alpha(d):+.3f} |")

md_lines += [
    "",
    "## 27-Cell Sweep (W2 + W3), Sorted by Aggregate Alpha",
    "",
    "| inst_thr | pos_size | dur | alpha_W2 | alpha_W3 | agg_alpha | delta_agg |",
    "|----------|----------|-----|----------|----------|-----------|-----------|",
]
for r in sweep_results:
    md_lines.append(_fmt_row(r))

md_lines += [
    "",
    f"**Best cell:** inst_threshold={best['inst_threshold']}, position_size={best['position_size_pct']},",
    f"duration={best['duration_days']}d",
    f"  - W2 alpha: {best['alpha_W2']:+.3f}  (baseline: {_alpha(baselines['W2']):+.3f})",
    f"  - W3 alpha: {best['alpha_W3']:+.3f}  (baseline: {_alpha(baselines['W3']):+.3f})",
    f"  - Aggregate alpha delta vs baseline: {best['delta_agg']:+.3f}",
    "",
    "## Per-Window Alpha Delta (Baseline vs Best Cell)",
    "",
    "| Window | Regime | Baseline Sharpe | Best Sharpe | Baseline Alpha | Best Alpha | Delta |",
    "|--------|--------|-----------------|-------------|----------------|------------|-------|",
]
for win_id, pw in per_window_deltas.items():
    md_lines.append(
        f"| {win_id} | {pw['regime']} | {pw['baseline_sharpe']:.2f} | {pw['best_sharpe']:.2f}"
        f" | {pw['baseline_alpha']:+.3f} | {pw['best_alpha']:+.3f} | {pw['delta_alpha']:+.3f} |"
    )

md_lines += [
    "",
    "## W6 Robustness Check",
    "",
    f"Best cell applied to W6 (2022-2025, in-sample for exp8/exp11):",
    f"- Baseline Sharpe: {w6_baseline_sharpe:.2f}",
    f"- Best-cell Sharpe: {w6_best_sharpe:.2f}",
    f"- Delta: {w6_delta:+.3f}",
    f"- Status: {'**STABLE** (delta >= -0.05)' if w6_ok else '**DEGRADED** (delta < -0.05) -- rule overfit to crisis windows'}",
    "",
    "## Verdict",
    "",
    f"**{verdict}**",
    "",
    verdict_reason,
    "",
    "### Promotion criteria:",
    "- PROMOTE: W2+W3 avg alpha delta > +0.05 AND W6 delta >= -0.05",
    "- RESEARCH-ONLY: positive improvement but marginal OR W6 degraded",
    "- ABANDON: no improvement in primary windows",
]

md_path = OUTPUT_DIR / "exp21_findings.md"
md_path.write_text("\n".join(md_lines), encoding="utf-8")
print(f"Saved findings: {md_path}")
print("\nexp21b DONE.")
