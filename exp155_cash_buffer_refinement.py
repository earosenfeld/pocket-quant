"""exp155 — Cash-buffer refinement sweep.

Tests 5 V3 cash-buffer variants against V3 baseline (vix_only) on:
  - 30yr aggregate (1995-2025, regime_conditioned costs)
  - W6 holdout (2022-04-01 → 2025-04-01)

Variants:
  V3 baseline : cash_buffer_mode="vix_only"
  V3.1        : cash_buffer_mode="multi_condition" (VIX>18 AND T10Y3M<0.5)
  V3.2        : cash_buffer_mode="time_capped"     (90d max consecutive cash, 50% reduction)
  V3.3        : cash_buffer_mode="asymmetric"      (enter VIX>20, exit VIX<14)
  V3.4        : cash_buffer_mode="graduated"       (piecewise cash_w by VIX bracket)
  V3.5        : cash_buffer_mode="combined"        (asymmetric + time_capped stacked)

Reads exp139a_v2 patterns; commits incrementally after each variant.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp155")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# Long-history universe (same as exp139a v2 — survivorship-biased)
CANDIDATES = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C", "GS",
]

VARIANTS = [
    ("baseline_vix_only", "vix_only"),
    ("v3_1_multi_condition", "multi_condition"),
    ("v3_2_time_capped", "time_capped"),
    ("v3_3_asymmetric", "asymmetric"),
    ("v3_4_graduated", "graduated"),
    ("v3_5_combined", "combined"),
]

WINDOWS = {
    "30yr": ("1995-01-01", "2025-12-31"),
    "W6":   ("2022-04-01", "2025-04-01"),
}


def _ticker_has_history_before(symbol: str, before: str = "1996-01-01") -> bool:
    for delay in (0, 30, 60):
        if delay:
            time.sleep(delay)
        try:
            df = yf.Ticker(symbol).history(start="1990-01-01", end="1996-06-01", auto_adjust=True)
            if df is None or df.empty:
                return False
            first = pd.Timestamp(df.index[0]).tz_localize(None)
            return first < pd.Timestamp(before)
        except Exception as e:
            log.warning("probe %s: %s", symbol, e)
    return False


def _filter_universe() -> list[str]:
    cache = OUT / "exp155_universe_cache.json"
    if cache.exists():
        try:
            kept = json.loads(cache.read_text())
            if isinstance(kept, list) and len(kept) >= 5:
                log.info("Universe cache hit (%d tickers)", len(kept))
                return kept
        except Exception:
            pass
    log.info("Probing %d candidates for pre-1996 yfinance coverage...", len(CANDIDATES))
    kept: list[str] = []
    for t in CANDIDATES:
        if _ticker_has_history_before(t):
            kept.append(t)
            log.info("  KEEP  %s", t)
        else:
            log.info("  SKIP  %s", t)
        time.sleep(0.3)
    cache.write_text(json.dumps(kept))
    return kept


def _run_one(label: str, mode: str, window: str, universe: list[str]) -> dict:
    start, end = WINDOWS[window]
    log.info("=== %s [%s] (mode=%s, %s→%s) ===", label, window, mode, start, end)
    t0 = time.time()
    try:
        cfg = BacktestConfig(
            start_date=start,
            end_date=end,
            universe=universe,
            initial_capital=100_000.0,
            rebalance_frequency="weekly",
            cash_buffer_enabled=True,
            vix_threshold=18.0,
            cash_buffer_mode=mode,
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            enable_recovery_mode=True,
            cost_regime_mode="regime_conditioned",
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"exp155_{label}_{window}",
        )
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)

        # Pct days in cash (estimated via overlay re-compute on the same VIX series)
        try:
            from strategy_backtest import _compute_cash_buffer_weights
            spy_df = yf.Ticker("^VIX").history(start=start, end=end, auto_adjust=True)
            vix_s = spy_df["Close"]
            vix_s.index = pd.DatetimeIndex(vix_s.index).tz_localize(None)
            vix_aligned = vix_s.reindex(eq.index).ffill()
            beta_stub = pd.Series(1.0, index=eq.index)
            _cw, trig = _compute_cash_buffer_weights(vix_aligned, beta_stub, cfg)
            m["pct_days_in_cash"] = round(float(trig.mean()) * 100, 2)
        except Exception as e:
            log.warning("pct_days_in_cash compute failed: %s", e)
            m["pct_days_in_cash"] = None

        # Per-year SPY beats
        try:
            spy_hist = yf.Ticker("SPY").history(start=start, end=end, auto_adjust=True)
            spy_prices = spy_hist["Close"]
            spy_prices.index = pd.DatetimeIndex(spy_prices.index).tz_localize(None)
        except Exception:
            spy_prices = None
        years = sorted({d.year for d in eq.index})
        spy_beats = 0
        compared = 0
        for y in years:
            yr_eq = eq[eq.index.year == y]
            if len(yr_eq) < 2 or spy_prices is None:
                continue
            yr_spy = spy_prices[spy_prices.index.year == y]
            if len(yr_spy) < 2:
                continue
            strat_ret = float(yr_eq.iloc[-1] / yr_eq.iloc[0] - 1)
            spy_ret = float(yr_spy.iloc[-1] / yr_spy.iloc[0] - 1)
            compared += 1
            if strat_ret > spy_ret:
                spy_beats += 1
        m["spy_beat_years"] = spy_beats
        m["total_years_compared"] = compared

        # Calmar
        max_dd = m.get("max_drawdown", 0)
        cagr = m.get("cagr", 0)
        try:
            m["calmar"] = round(cagr / abs(max_dd), 3) if max_dd else None
        except Exception:
            m["calmar"] = None

        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.2f CAGR=%.2f%% MaxDD=%.2f%% (%.0fs)",
                 label, window, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100,
                 m["elapsed_sec"])
        return {"status": "ok", "metrics": m, "config_label": cfg.label}
    except Exception as e:
        log.error("%s [%s] FAILED: %s\n%s", label, window, e, traceback.format_exc())
        return {"status": "error", "error": str(e), "elapsed_sec": round(time.time() - t0, 1)}


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save_results(summary: dict) -> None:
    out = OUT / "exp155_results.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", out)


def _summarize(summary: dict) -> dict:
    """Pick winner: variant beating baseline on BOTH 30yr Sharpe AND W6 Sharpe."""
    baseline = summary["results"].get("baseline_vix_only", {})
    b30 = baseline.get("30yr", {}).get("metrics", {}).get("sharpe")
    bw6 = baseline.get("W6", {}).get("metrics", {}).get("sharpe")
    if b30 is None or bw6 is None:
        return {"winner": None, "reason": "baseline incomplete"}
    candidates = []
    for label, _mode in VARIANTS:
        if label == "baseline_vix_only":
            continue
        r = summary["results"].get(label, {})
        s30 = r.get("30yr", {}).get("metrics", {}).get("sharpe")
        sw6 = r.get("W6", {}).get("metrics", {}).get("sharpe")
        if s30 is None or sw6 is None:
            continue
        beats_30 = s30 > b30
        beats_w6 = sw6 > bw6
        candidates.append({
            "label": label, "sharpe_30yr": s30, "sharpe_w6": sw6,
            "beats_30yr": beats_30, "beats_w6": beats_w6,
            "delta_30yr": s30 - b30, "delta_w6": sw6 - bw6,
        })
    both = [c for c in candidates if c["beats_30yr"] and c["beats_w6"]]
    if both:
        winner = max(both, key=lambda c: c["delta_30yr"] + c["delta_w6"])
        return {
            "winner": winner["label"],
            "reason": "beats baseline on BOTH 30yr and W6",
            "winner_metrics": winner,
            "all_candidates": candidates,
            "next_step": f"OOS-validate {winner['label']} on W3 (2019-04→2022-04) as exp158",
        }
    return {"winner": None, "reason": "no variant beats baseline on BOTH windows",
            "all_candidates": candidates,
            "next_step": "do NOT promote; cash-buffer trigger refinement insufficient"}


def _write_findings(summary: dict, verdict: dict) -> None:
    rows = []
    rows.append("| Variant | 30yr Sharpe | 30yr CAGR | 30yr MaxDD | 30yr Calmar | 30yr %cash | W6 Sharpe | W6 CAGR | W6 MaxDD |")
    rows.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, _mode in VARIANTS:
        r = summary["results"].get(label, {})
        m30 = r.get("30yr", {}).get("metrics", {})
        m6 = r.get("W6", {}).get("metrics", {})
        def _f(v, pct=False, places=2):
            if v is None:
                return "—"
            if pct:
                return f"{v*100:.{places}f}%"
            return f"{v:.{places}f}"
        rows.append(
            f"| **{label}** "
            f"| {_f(m30.get('sharpe'))} "
            f"| {_f(m30.get('cagr'), pct=True)} "
            f"| {_f(m30.get('max_drawdown'), pct=True)} "
            f"| {_f(m30.get('calmar'))} "
            f"| {_f(m30.get('pct_days_in_cash'))}% "
            f"| {_f(m6.get('sharpe'))} "
            f"| {_f(m6.get('cagr'), pct=True)} "
            f"| {_f(m6.get('max_drawdown'), pct=True)} |"
        )
    table = "\n".join(rows)

    winner_text = ""
    if verdict.get("winner"):
        w = verdict["winner_metrics"]
        winner_text = (
            f"### Winner: **{verdict['winner']}**\n\n"
            f"- 30yr Sharpe: {w['sharpe_30yr']:.3f} (Δ {w['delta_30yr']:+.3f} vs baseline)\n"
            f"- W6 Sharpe:   {w['sharpe_w6']:.3f} (Δ {w['delta_w6']:+.3f} vs baseline)\n"
            f"- Next step: {verdict['next_step']}\n"
        )
    else:
        winner_text = (
            "### No winner declared\n\n"
            f"Reason: {verdict.get('reason', 'unknown')}\n\n"
            f"Next step: {verdict.get('next_step', 'see details')}\n"
        )

    md = f"""# exp155 — Multi-condition cash-buffer refinement

**Generated**: {summary['generated']}
**Universe** ({summary['universe_size']} tickers): {", ".join(summary['universe'])}
**Cost regime**: regime_conditioned (exp141 table) + 3bps slippage + 5bps spread

## Hypothesis

V3 cash-buffer @ VIX>18 generalizes poorly (30yr Sharpe 1.00 vs W6 3.44 — exp139a v2).
Test whether refined triggers recover headline Sharpe without adding paid data.

## Results

{table}

## Verdict

{winner_text}

## Per-variant detail

"""
    for label, mode in VARIANTS:
        r = summary["results"].get(label, {})
        md += f"\n### {label} (mode={mode})\n\n"
        for window in ("30yr", "W6"):
            sub = r.get(window, {})
            if sub.get("status") != "ok":
                md += f"- **{window}**: FAILED — {sub.get('error', 'no result')}\n"
                continue
            m = sub["metrics"]
            md += (
                f"- **{window}**: "
                f"Sharpe={m.get('sharpe', 0):.3f} "
                f"CAGR={m.get('cagr', 0)*100:.2f}% "
                f"MaxDD={m.get('max_drawdown', 0)*100:.2f}% "
                f"Calmar={m.get('calmar')} "
                f"%cash={m.get('pct_days_in_cash')}% "
                f"SPY-beats={m.get('spy_beat_years')}/{m.get('total_years_compared')} "
                f"({m.get('elapsed_sec')}s)\n"
            )
    md += """
## Caveats

- **Survivorship bias**: yfinance universe is present-day-listed only; no Enron/Lehman.
- **inst_score pre-2013**: 13F coverage thin pre-2013; 30yr headline dominated by 2013-2025.
- **multi_condition**: T10Y3M from FRED CSV; if fetch fails, mode falls back to vix_only (logged).
- **Overlay = post-loop**: all modes share the post-simulation overlay path (mirrors exp136/exp139a v2).

## Reliability-first standard

Per memory `feedback_reliability_first_research`: a variant is only declared WINNER
if it beats baseline on BOTH 30yr AND W6 Sharpe. Single-window wins are treated as
W6-overfit candidates and require additional OOS confirmation.

## Files

- `output/exp155_results.json` — full metric blob
- `tests/test_cash_buffer_modes.py` — 7 trigger-logic tests (all pass)
- `strategy_backtest.py` — patched: cash_buffer_mode dispatch via `_compute_cash_buffer_weights`
"""
    (OUT / "exp155_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp155_findings.md")


def main() -> int:
    log.info("=== exp155 cash-buffer refinement ===")
    universe = _filter_universe()
    if len(universe) < 5:
        log.error("Universe too small (%d)", len(universe))
        return 2
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp155",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "variants": [v[0] for v in VARIANTS],
        "windows": WINDOWS,
        "results": {},
    }

    for label, mode in VARIANTS:
        per_variant = {}
        for window in ("30yr", "W6"):
            per_variant[window] = _run_one(label, mode, window, universe)
        summary["results"][label] = per_variant

        # Checkpoint and commit per variant
        _save_results(summary)
        s30 = per_variant["30yr"].get("metrics", {}).get("sharpe")
        s6 = per_variant["W6"].get("metrics", {}).get("sharpe")
        s30s = f"{s30:.2f}" if s30 is not None else "FAIL"
        s6s = f"{s6:.2f}" if s6 is not None else "FAIL"
        _git_commit(f"exp155 partial: {label} 30yr Sharpe {s30s} / W6 {s6s}")

    verdict = _summarize(summary)
    summary["verdict"] = verdict
    _save_results(summary)
    _write_findings(summary, verdict)

    winner = verdict.get("winner") or "none"
    baseline_s30 = summary["results"].get("baseline_vix_only", {}).get("30yr", {}).get("metrics", {}).get("sharpe")
    bs = f"{baseline_s30:.2f}" if baseline_s30 is not None else "n/a"
    if winner != "none":
        w = verdict["winner_metrics"]
        _git_commit(f"exp155 multi-condition cash-buffer sweep: winner {winner} (30yr Sharpe {w['sharpe_30yr']:.2f} vs V3 baseline {bs})")
    else:
        _git_commit(f"exp155 multi-condition cash-buffer sweep: NO WINNER (baseline {bs})")

    print("\n=== exp155 headline ===")
    for label, _mode in VARIANTS:
        r = summary["results"].get(label, {})
        m30 = r.get("30yr", {}).get("metrics", {})
        m6 = r.get("W6", {}).get("metrics", {})
        print(f"  {label:30s}  30yr={m30.get('sharpe', 'FAIL')}  W6={m6.get('sharpe', 'FAIL')}")
    print(f"Winner: {winner}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
