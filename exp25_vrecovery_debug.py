"""
Experiment 25: Debug + retry V-recovery rule with crash-filter bypass.

Root cause identified by code analysis before running:
  The crash filter blocks ALL buys when crash_score >= 65.
  During COVID (W3), crash_score ~ 90+ because:
    crash = 30 + max(0, -dd*1.0) + max(0, (vol60-15)*0.8)
    dd = -34%  -> +34 pts
    vol60 ~ 50% annualized -> (50-15)*0.8 = +28 pts
    total ~ 92
  Recovery trigger fires DURING the crash, when crash_score is at its peak.
  The 20-30 day recovery window expires before crash_score drops back below 65.
  Result: zero recovery-mode trades ever executed, identical metrics to baseline.

Fix: recovery_bypass_crash_filter=True knob added to BacktestConfig (exp25).
  When in_recovery=True and bypass enabled, crash filter is skipped.

Diagnostic: count trigger days, crash-filter-blocked days in W3.
Retry: W2+W3 sweep with bypass enabled.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yfinance as yf

from strategy_backtest import BacktestConfig, run_strategy_backtest, _trailing_crash_proxy

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.WARNING)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

BASELINE_CONFIG_KWARGS = dict(
    universe=UNIVERSE,
    max_positions=16,
    position_size_pct=0.08,
    enable_composite_gate=False,
    enable_ml_confirm=False,
    enable_real_inst_score=True,
    inst_supports_buy_threshold=0.03,
)

SWEEP_WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01", "bull+Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash+V-recovery"),
]
ROBUSTNESS_WINDOW = ("W6", "2022-04-01", "2025-04-01", "rate-shock+AI rally")


# ── Step 1: Diagnostic on W3 ────────────────────────────────────────────────

print("\n=== EXP25: V-Recovery Debug + Crash-Filter Bypass ===\n")
print("Step 1: Diagnostic -- count trigger/crash-filter days in W3 (2019-2022)...")

W3_START, W3_END = "2019-01-01", "2022-01-01"

spy_df = yf.Ticker("SPY").history(start=W3_START, end=W3_END, auto_adjust=True)
spy = spy_df["Close"]

vix_df = yf.Ticker("^VIX").history(start=W3_START, end=W3_END, auto_adjust=True)
vix_close = vix_df["Close"]

spy_dates = spy.index.normalize().tz_localize(None)
vix_dates = vix_close.index.normalize().tz_localize(None)
vix_tz_free = pd.Series(vix_close.values, index=vix_dates)
vix_aligned = vix_tz_free.reindex(spy_dates).ffill()
vix_series = pd.Series(vix_aligned.values, index=spy.index)

SPY_DD_THRESH = -0.05
VIX_DELTA_THRESH = 3.0
CRASH_FILTER_THRESH = 65.0

days_spy_dd_hit = 0
days_vix_delta_hit = 0
days_both_hit = 0
days_entered_recovery = 0
days_in_recovery = 0
days_in_recovery_crash_blocked = 0

recovery_end_date = None

per_day_rows = []

for i in range(len(spy)):
    d = spy.index[i]
    if i < 90:
        continue
    spy_window = spy.iloc[max(0, i-90):i+1]
    spy_peak = float(spy_window.max())
    spy_now = float(spy.iloc[i])
    spy_dd = (spy_now - spy_peak) / spy_peak

    vix_now = float(vix_series.iloc[i]) if not pd.isna(vix_series.iloc[i]) else 0.0
    vix_5d_ago = float(vix_series.iloc[i-5]) if (i >= 5 and not pd.isna(vix_series.iloc[i-5])) else vix_now
    vix_delta = vix_now - vix_5d_ago

    spy_dd_hit = spy_dd <= SPY_DD_THRESH
    vix_delta_hit = vix_delta >= VIX_DELTA_THRESH
    both_hit = spy_dd_hit and vix_delta_hit

    if spy_dd_hit:
        days_spy_dd_hit += 1
    if vix_delta_hit:
        days_vix_delta_hit += 1
    if both_hit:
        days_both_hit += 1

    # State machine
    d_dt = d.to_pydatetime()
    if both_hit and recovery_end_date is None:
        recovery_end_date = d_dt + __import__("datetime").timedelta(days=20)
        days_entered_recovery += 1

    in_recovery = False
    if recovery_end_date is not None:
        if d_dt <= recovery_end_date:
            in_recovery = True
        else:
            recovery_end_date = None

    if in_recovery:
        days_in_recovery += 1
        crash_score = _trailing_crash_proxy(spy, i)
        if crash_score >= CRASH_FILTER_THRESH:
            days_in_recovery_crash_blocked += 1

    per_day_rows.append({
        "date": d.date().isoformat(),
        "spy_dd_pct": round(spy_dd * 100, 2),
        "vix_now": round(vix_now, 1),
        "vix_delta": round(vix_delta, 1),
        "spy_dd_hit": spy_dd_hit,
        "vix_delta_hit": vix_delta_hit,
        "both_hit": both_hit,
        "in_recovery": in_recovery,
        "crash_score": round(_trailing_crash_proxy(spy, i), 1) if i >= 90 else 45.0,
    })

print(f"  W3 total trading days (i>=90): {len([r for r in per_day_rows if r['spy_dd_pct'] is not None])}")
print(f"  Days spy_dd <= {SPY_DD_THRESH*100:.0f}%:   {days_spy_dd_hit}")
print(f"  Days vix_delta >= {VIX_DELTA_THRESH:.0f}:    {days_vix_delta_hit}")
print(f"  Days BOTH conditions hit:      {days_both_hit}")
print(f"  Days entered recovery:         {days_entered_recovery}")
print(f"  Days in_recovery=True:         {days_in_recovery}")
print(f"  Days in_recovery + crash blocked (crash>={CRASH_FILTER_THRESH:.0f}): {days_in_recovery_crash_blocked}")

if days_in_recovery > 0:
    block_pct = 100.0 * days_in_recovery_crash_blocked / days_in_recovery
    print(f"  => Crash filter blocked {block_pct:.0f}% of recovery-mode days")
    if days_in_recovery_crash_blocked == days_in_recovery:
        print("  => ROOT CAUSE CONFIRMED: crash filter blocked ALL recovery-mode days")
    elif days_in_recovery_crash_blocked == 0:
        print("  => Crash filter NOT the issue; look for other bug")
else:
    print("  => Recovery NEVER triggered -- AND-logic too strict OR VIX data missing")

# Show crash scores during recovery days
recovery_days = [r for r in per_day_rows if r["in_recovery"]]
if recovery_days:
    crash_scores_in_rcv = [r["crash_score"] for r in recovery_days]
    print(f"  Crash score range during recovery: {min(crash_scores_in_rcv):.1f} - {max(crash_scores_in_rcv):.1f} (mean {sum(crash_scores_in_rcv)/len(crash_scores_in_rcv):.1f})")

diag = {
    "window": "W3",
    "start": W3_START,
    "end": W3_END,
    "spy_dd_thresh": SPY_DD_THRESH,
    "vix_delta_thresh": VIX_DELTA_THRESH,
    "crash_filter_thresh": CRASH_FILTER_THRESH,
    "days_spy_dd_hit": days_spy_dd_hit,
    "days_vix_delta_hit": days_vix_delta_hit,
    "days_both_hit": days_both_hit,
    "days_entered_recovery": days_entered_recovery,
    "days_in_recovery": days_in_recovery,
    "days_in_recovery_crash_blocked": days_in_recovery_crash_blocked,
    "root_cause": (
        "CRASH_FILTER_BLOCKS_ALL" if days_in_recovery > 0 and days_in_recovery_crash_blocked == days_in_recovery
        else "AND_LOGIC_TOO_STRICT" if days_both_hit == 0
        else "PARTIAL_CRASH_BLOCK" if days_in_recovery_crash_blocked > 0
        else "UNKNOWN"
    ),
    "recovery_days_sample": [r for r in recovery_days[:10]],
}
(OUTPUT_DIR / "exp25_diagnostic.json").write_text(json.dumps(diag, indent=2, default=str))
print(f"  Saved: output/exp25_diagnostic.json")


# ── Step 2: Baseline run (recovery OFF) ─────────────────────────────────────

print("\nStep 2: Baseline (recovery OFF) on W2, W3, W6...")

def _run_or_load(label: str, cfg: BacktestConfig) -> dict:
    path = OUTPUT_DIR / f"exp25_{label}.json"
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
    strat = data["metrics"].get("sharpe", 0.0)
    spy = data["benchmark_metrics"].get("SPY", {}).get("sharpe", 0.0)
    return round(strat - spy, 3)

def _sharpe(data: dict) -> float:
    return round(data["metrics"].get("sharpe", 0.0), 3)

def _cagr(data: dict) -> float:
    return round(data["metrics"].get("cagr", 0.0) * 100, 2)


baselines = {}
for win_id, start, end, regime in SWEEP_WINDOWS + [ROBUSTNESS_WINDOW]:
    label = f"baseline_{win_id}"
    cfg = BacktestConfig(
        start_date=start, end_date=end, label=label,
        enable_recovery_mode=False,
        **BASELINE_CONFIG_KWARGS,
    )
    baselines[win_id] = _run_or_load(label, cfg)
    d = baselines[win_id]
    print(f"  {win_id}: Sharpe={_sharpe(d):.2f} CAGR={_cagr(d):.1f}% alpha={_alpha(d):+.3f}")


# ── Step 3: Retry with crash-filter bypass + single-condition trigger ────────

print("\nStep 3: Retry with recovery_bypass_crash_filter=True, SPY-only trigger (vix_delta=-999)...")

# Single-condition trigger: SPY DD only (vix off), bypass crash filter
retry_results = []
RETRY_CONFIGS = [
    # (spy_dd_thresh, vix_delta_thresh, duration, bypass_crash_filter, label_suffix)
    (-0.05, -999.0, 20, True,  "spydd05_bypass_d20"),
    (-0.05, -999.0, 30, True,  "spydd05_bypass_d30"),
    (-0.03, -999.0, 20, True,  "spydd03_bypass_d20"),
    (-0.03, -999.0, 30, True,  "spydd03_bypass_d30"),
    (-0.05,   3.0,  20, True,  "and_bypass_d20"),    # original AND + bypass
    (-0.05,   3.0,  30, True,  "and_bypass_d30"),
]

for spy_thr, vix_thr, dur, bypass, suffix in RETRY_CONFIGS:
    cell_alphas = {}
    for win_id, start, end, _ in SWEEP_WINDOWS:
        label = f"rcv_{suffix}_{win_id}"
        cfg = BacktestConfig(
            start_date=start, end_date=end, label=label,
            enable_recovery_mode=True,
            recovery_trigger_spy_dd=spy_thr,
            recovery_trigger_vix_delta_5d=vix_thr,
            recovery_duration_days=dur,
            recovery_bypass_crash_filter=bypass,
            recovery_inst_threshold=0.01,
            recovery_position_size_pct=0.10,
            **BASELINE_CONFIG_KWARGS,
        )
        data = _run_or_load(label, cfg)
        cell_alphas[win_id] = _alpha(data)

    agg_alpha = round(sum(cell_alphas.values()) / len(cell_alphas), 3)
    baseline_agg = round((_alpha(baselines["W2"]) + _alpha(baselines["W3"])) / 2, 3)
    delta_agg = round(agg_alpha - baseline_agg, 3)

    retry_results.append({
        "config": suffix,
        "spy_dd_thresh": spy_thr,
        "vix_delta_thresh": vix_thr,
        "duration_days": dur,
        "bypass_crash_filter": bypass,
        "alpha_W2": cell_alphas["W2"],
        "alpha_W3": cell_alphas["W3"],
        "agg_alpha": agg_alpha,
        "delta_agg": delta_agg,
    })
    print(f"  [{suffix}] W2={cell_alphas['W2']:+.3f} W3={cell_alphas['W3']:+.3f} agg={agg_alpha:+.3f} delta={delta_agg:+.3f}")

retry_results.sort(key=lambda x: -x["delta_agg"])
best_retry = retry_results[0]
print(f"\n  Best retry: {best_retry['config']} -> delta_agg={best_retry['delta_agg']:+.3f}")


# ── Step 4: W6 robustness on best retry config ───────────────────────────────

print("\nStep 4: W6 robustness on best retry config...")

win_id, start, end, _ = ROBUSTNESS_WINDOW
best_w6_label = f"rcv_{best_retry['config']}_W6"
best_w6_cfg = BacktestConfig(
    start_date=start, end_date=end, label=best_w6_label,
    enable_recovery_mode=True,
    recovery_trigger_spy_dd=best_retry["spy_dd_thresh"],
    recovery_trigger_vix_delta_5d=best_retry["vix_delta_thresh"],
    recovery_duration_days=best_retry["duration_days"],
    recovery_bypass_crash_filter=best_retry["bypass_crash_filter"],
    recovery_inst_threshold=0.01,
    recovery_position_size_pct=0.10,
    **BASELINE_CONFIG_KWARGS,
)
w6_data = _run_or_load(best_w6_label, best_w6_cfg)
w6_baseline_sharpe = _sharpe(baselines["W6"])
w6_best_sharpe = _sharpe(w6_data)
w6_delta = round(w6_best_sharpe - w6_baseline_sharpe, 3)
w6_ok = w6_delta >= -0.05
print(f"  W6 baseline Sharpe: {w6_baseline_sharpe:.2f}  -> best Sharpe: {w6_best_sharpe:.2f}  delta={w6_delta:+.3f}  {'OK' if w6_ok else 'DEGRADED'}")


# ── Step 5: Verdict + save JSON ──────────────────────────────────────────────

if best_retry["delta_agg"] > 0.05 and w6_ok:
    verdict = "PROMOTE"
    verdict_reason = f"Crash-filter bypass lifts W2+W3 avg alpha by {best_retry['delta_agg']:+.3f} and W6 stable ({w6_delta:+.3f})."
elif best_retry["delta_agg"] > 0 and w6_ok:
    verdict = "RESEARCH-ONLY"
    verdict_reason = f"Positive W2+W3 improvement ({best_retry['delta_agg']:+.3f}) but marginal; W6 stable ({w6_delta:+.3f})."
elif not w6_ok:
    verdict = "RESEARCH-ONLY"
    verdict_reason = f"W6 degraded by {w6_delta:+.3f} -- bypass overfit to crash windows."
else:
    verdict = "ABANDON"
    verdict_reason = f"Even with crash-filter bypass, no improvement in W2+W3 (delta={best_retry['delta_agg']:+.3f})."

print(f"\nVerdict: {verdict}")
print(f"  {verdict_reason}")

full_results = {
    "experiment": "exp25",
    "root_cause": diag["root_cause"],
    "diagnostic_counts": {
        "days_spy_dd_hit": diag["days_spy_dd_hit"],
        "days_vix_delta_hit": diag["days_vix_delta_hit"],
        "days_both_hit": diag["days_both_hit"],
        "days_entered_recovery": diag["days_entered_recovery"],
        "days_in_recovery": diag["days_in_recovery"],
        "days_in_recovery_crash_blocked": diag["days_in_recovery_crash_blocked"],
    },
    "baselines": {
        win_id: {"sharpe": _sharpe(d), "cagr": _cagr(d), "alpha_vs_spy": _alpha(d)}
        for win_id, d in baselines.items()
    },
    "retry_results": retry_results,
    "best_retry": best_retry,
    "w6_robustness": {
        "baseline_sharpe": w6_baseline_sharpe,
        "best_sharpe": w6_best_sharpe,
        "delta": w6_delta,
        "ok": w6_ok,
    },
    "verdict": verdict,
    "verdict_reason": verdict_reason,
    "next_experiment": (
        "exp26: If PROMOTE, sweep recovery_position_size_pct (0.10-0.20) and recovery_inst_threshold (0.005-0.02) with bypass. "
        "If ABANDON, pivot to exp20 (regime-conditional ML target horizon)."
    ),
}
json_path = OUTPUT_DIR / "exp25_results.json"
json_path.write_text(json.dumps(full_results, indent=2, default=str))
print(f"\nSaved: {json_path}")


# ── Step 6: Write findings.md ─────────────────────────────────────────────────

md_lines = [
    "# Experiment 25: V-Recovery Debug + Crash-Filter Bypass",
    "",
    "## Root Cause (pre-run analysis)",
    "",
    "The exp21b V-recovery rule had ZERO impact across all 27 cells because:",
    "- `_trailing_crash_proxy` returns ~90+ during COVID crash (SPY -34%, realized vol ~50% annual)",
    "  - crash = 30 + max(0, -(-34%)*1.0*100) + max(0, (50-15)*0.8) = 30 + 34 + 28 = 92",
    "- crash_filter threshold = 65 blocks ALL buys in `_replay_buy_decision`",
    "- Recovery trigger fires DURING the crash (when crash_score is at its peak)",
    "- The 20-30 day recovery window expires before crash_score drops below 65",
    "- Zero recovery-mode trades ever executed => identical metrics to baseline",
    "",
    "## Diagnostic Counts (W3: 2019-2022, COVID window)",
    "",
    f"| Condition | Count |",
    f"|-----------|-------|",
    f"| Days spy_dd <= {SPY_DD_THRESH*100:.0f}% | {diag['days_spy_dd_hit']} |",
    f"| Days vix_delta >= {VIX_DELTA_THRESH:.0f} | {diag['days_vix_delta_hit']} |",
    f"| Days BOTH | {diag['days_both_hit']} |",
    f"| Days entered recovery | {diag['days_entered_recovery']} |",
    f"| Days in_recovery=True | {diag['days_in_recovery']} |",
    f"| Days in_recovery + crash blocked | {diag['days_in_recovery_crash_blocked']} |",
    "",
    f"**Root cause: {diag['root_cause']}**",
    "",
    "## Fix Applied (strategy_backtest.py)",
    "",
    "- Added `recovery_bypass_crash_filter: bool = False` to `BacktestConfig`",
    "- Added `bypass_crash_filter: bool = False` to `_replay_buy_decision`",
    "- When `in_recovery=True` and `recovery_bypass_crash_filter=True`, crash filter is skipped",
    "",
    "## Retry Results (W2 + W3)",
    "",
    "| Config | spy_dd | vix_delta | dur | W2 alpha | W3 alpha | agg_alpha | delta_agg |",
    "|--------|--------|-----------|-----|----------|----------|-----------|-----------|",
]
for r in retry_results:
    vix_str = f"{r['vix_delta_thresh']:.0f}" if r["vix_delta_thresh"] > -100 else "OFF"
    md_lines.append(
        f"| {r['config']} | {r['spy_dd_thresh']*100:.0f}% | {vix_str} | {r['duration_days']}d "
        f"| {r['alpha_W2']:+.3f} | {r['alpha_W3']:+.3f} | {r['agg_alpha']:+.3f} | {r['delta_agg']:+.3f} |"
    )

md_lines += [
    "",
    f"**Best config:** {best_retry['config']}",
    f"  - W2 alpha: {best_retry['alpha_W2']:+.3f}  (baseline: {_alpha(baselines['W2']):+.3f})",
    f"  - W3 alpha: {best_retry['alpha_W3']:+.3f}  (baseline: {_alpha(baselines['W3']):+.3f})",
    f"  - Aggregate alpha delta: {best_retry['delta_agg']:+.3f}",
    "",
    "## W6 Robustness",
    "",
    f"- Baseline Sharpe: {w6_baseline_sharpe:.2f}",
    f"- Best-config Sharpe: {w6_best_sharpe:.2f}",
    f"- Delta: {w6_delta:+.3f}",
    f"- Status: {'**STABLE** (delta >= -0.05)' if w6_ok else '**DEGRADED** (delta < -0.05)'}",
    "",
    "## Verdict",
    "",
    f"**{verdict}**",
    "",
    verdict_reason,
    "",
    "## Next Experiment",
    "",
    full_results["next_experiment"],
]

md_path = OUTPUT_DIR / "exp25_findings.md"
md_path.write_text("\n".join(md_lines), encoding="utf-8")
print(f"Saved: {md_path}")
print("\nexp25 DONE.")
