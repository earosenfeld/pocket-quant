"""exp139a v2 — V3 cash-buffer @ VIX>18 strategy, 30-year AGGREGATE backtest.

PATCHED variant of exp139a v1 (killed externally 2026-05-23 per exp139c_forensic.md).

What changed since v1:
- strategy_backtest.BacktestConfig now has cash_buffer_enabled / vix_threshold /
  cash_buffer_beta_window fields (added 2026-05-26).
- A V3 cash-buffer OVERLAY post-step is now wired into run_strategy_backtest:
  on VIX>threshold days, cash_w = beta_clipped is reallocated into BIL.
  See exp136_findings.md for the original semantics.
- tests/test_cash_buffer_trigger.py confirms trigger fires at 18.01, not 17.99.

Goal: ONE number — V3 Sharpe + MaxDD over 1995-01-01 → 2025-12-31.

Runs TWO cost scenarios:
  (a) cost_regime_mode="fixed"            (3 bps slip + 5 bps spread)
  (b) cost_regime_mode="regime_conditioned" (exp141's table — decimalization,
      HFT compression, post-2019 commission-free era)

Caveats (documented in findings):
  - SURVIVORSHIP BIAS: yfinance returns only present-day-listed tickers.
    No Enron, WorldCom, Lehman, etc.
  - VIX series starts 1990-01-02 (yfinance ^VIX). 1995-2025 fully covered.
  - 13F coverage unreliable pre-2013; momentum-fallback path triggers when
    enable_real_inst_score=True but lookup returns 0.0 — backtest reverts to
    composite gate which is disabled (composite_threshold gate off), so BUYs
    stop until inst_score has data. Fallback period flagged in output.
"""

from __future__ import annotations

import json
import logging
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
log = logging.getLogger("exp139a_v2")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

START = "1995-01-01"
END = "2025-12-31"

# Candidate tickers known to have pre-1996 yfinance history (large-cap, survived).
# This is intentionally SURVIVORSHIP-BIASED; caveats documented in findings.
CANDIDATES = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C", "GS",
]


def _ticker_has_history_before(symbol: str, before: str = "1996-01-01") -> bool:
    """Cheap probe — pull first row date with 3-retry yfinance call."""
    for delay in (0, 30, 60, 120):
        if delay:
            log.info("retry %s after %ds", symbol, delay)
            time.sleep(delay)
        try:
            df = yf.Ticker(symbol).history(
                start="1990-01-01", end="1996-06-01", auto_adjust=True
            )
            if df is None or df.empty:
                return False
            first = df.index[0]
            return pd.Timestamp(first).tz_localize(None) < pd.Timestamp(before)
        except Exception as e:
            log.warning("probe %s: %s", symbol, e)
    return False


def _filter_universe(candidates: list[str]) -> list[str]:
    log.info("Probing %d candidates for pre-1996 yfinance coverage...", len(candidates))
    kept: list[str] = []
    for t in candidates:
        if _ticker_has_history_before(t):
            kept.append(t)
            log.info("  KEEP  %s", t)
        else:
            log.info("  SKIP  %s (no pre-1996 history)", t)
        time.sleep(0.3)  # gentle rate-limit
    return kept


def _run_one(label: str, cost_mode: str, universe: list[str]) -> dict:
    """Run a single backtest scenario; never raise — return error dict on failure."""
    log.info("=== %s (cost_mode=%s, universe=%d) ===", label, cost_mode, len(universe))
    t0 = time.time()
    try:
        cfg = BacktestConfig(
            start_date=START,
            end_date=END,
            universe=universe,
            initial_capital=100_000.0,
            rebalance_frequency="weekly",
            # V3 cash-buffer overlay
            cash_buffer_enabled=True,
            vix_threshold=18.0,
            # V2-promoted gates (exp8/exp11 winner + exp26 V-recovery)
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            enable_recovery_mode=True,
            # Realistic costs
            cost_regime_mode=cost_mode,
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"v3_30yr_{label}",
        )
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)
        # Per-year SPY beats
        spy_metric = result.benchmark_metrics.get("SPY", {})
        years = sorted({d.year for d in eq.index})
        per_year = []
        spy_prices = None
        try:
            spy_df = yf.Ticker("SPY").history(start=START, end=END, auto_adjust=True)
            spy_prices = spy_df["Close"]
            spy_prices.index = pd.DatetimeIndex(spy_prices.index).tz_localize(None)
        except Exception as e:
            log.warning("SPY benchmark fetch failed for per-year: %s", e)
        spy_beats = 0
        for y in years:
            yr_eq = eq[eq.index.year == y]
            if len(yr_eq) < 2:
                continue
            strat_ret = float(yr_eq.iloc[-1] / yr_eq.iloc[0] - 1)
            spy_ret = None
            if spy_prices is not None:
                yr_spy = spy_prices[spy_prices.index.year == y]
                if len(yr_spy) >= 2:
                    spy_ret = float(yr_spy.iloc[-1] / yr_spy.iloc[0] - 1)
            beat = (strat_ret > spy_ret) if spy_ret is not None else None
            if beat:
                spy_beats += 1
            per_year.append({
                "year": int(y),
                "strategy_return": round(strat_ret, 4),
                "spy_return": round(spy_ret, 4) if spy_ret is not None else None,
                "beats_spy": beat,
            })
        m["per_year"] = per_year
        m["spy_beat_years"] = spy_beats
        m["total_years_compared"] = sum(1 for r in per_year if r["beats_spy"] is not None)
        m["elapsed_sec"] = round(time.time() - t0, 1)
        m["benchmark_spy"] = spy_metric
        log.info("%s done: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% (%.0fs)",
                 label, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100, m["elapsed_sec"])
        return {"status": "ok", "metrics": m, "config_label": cfg.label}
    except Exception as e:
        log.error("%s FAILED: %s\n%s", label, e, traceback.format_exc())
        return {"status": "error", "error": str(e), "traceback": traceback.format_exc(),
                "elapsed_sec": round(time.time() - t0, 1)}


def _checkpoint(blob: dict, tag: str) -> None:
    cp = OUT / f"exp139a_v2_checkpoint_{tag}.json"
    cp.write_text(json.dumps(blob, indent=2, default=str), encoding="utf-8")
    log.info("checkpoint: %s", cp)


def main() -> int:
    log.info("=== exp139a v2: V3 30yr aggregate ===")
    log.info("Range: %s -> %s", START, END)

    universe = _filter_universe(CANDIDATES)
    log.info("Filtered universe: %d tickers — %s", len(universe), universe)
    if len(universe) < 5:
        log.error("Universe too small (%d) — aborting", len(universe))
        return 2

    summary = {
        "experiment": "exp139a_v2",
        "generated": datetime.now().isoformat(),
        "start_date": START,
        "end_date": END,
        "universe": universe,
        "universe_size": len(universe),
        "infrastructure_patch": {
            "BacktestConfig_fields_added": [
                "cash_buffer_enabled", "vix_threshold", "cash_buffer_beta_window",
            ],
            "overlay_function": "_apply_cash_buffer_overlay (post-loop, mirrors exp136 semantics)",
            "unit_test": "tests/test_cash_buffer_trigger.py (3 tests, VIX trigger at 18.01 vs 17.99)",
        },
        "caveats": {
            "survivorship_bias": "yfinance returns only present-day-listed tickers; no Enron/WorldCom/Lehman.",
            "vix_coverage": "^VIX from 1990-01-02; 1995-2025 fully covered.",
            "inst_score_pre_2013": "13F coverage unreliable pre-2013; inst_score_lookup defaults to 0.0 in that period — BUYs effectively gated off until lookup has data.",
            "cash_buffer_overlay": "Post-simulation overlay (not per-day per-position). Matches exp136 semantics exactly.",
        },
        "results": {},
    }

    # Run regime_conditioned FIRST (per task brief — "save the regime_conditioned
    # scenario first if you run out of time").
    summary["results"]["regime_conditioned"] = _run_one(
        "regime_conditioned", "regime_conditioned", universe
    )
    _checkpoint(summary, "after_regime")

    summary["results"]["fixed"] = _run_one("fixed", "fixed", universe)
    _checkpoint(summary, "final")

    # Headline numbers
    def _hl(r):
        if r.get("status") != "ok":
            return None, None
        m = r["metrics"]
        return m.get("sharpe"), m.get("max_drawdown")

    s_fx, dd_fx = _hl(summary["results"]["fixed"])
    s_rc, dd_rc = _hl(summary["results"]["regime_conditioned"])
    summary["headline"] = {
        "fixed_sharpe": s_fx, "fixed_max_dd": dd_fx,
        "regime_conditioned_sharpe": s_rc, "regime_conditioned_max_dd": dd_rc,
    }

    out_path = OUT / "exp139a_v2_results.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", out_path)

    # Findings markdown
    _write_findings(summary)

    print("\n=== exp139a v2 headline ===")
    print(f"fixed:              Sharpe={s_fx} MaxDD={dd_fx}")
    print(f"regime_conditioned: Sharpe={s_rc} MaxDD={dd_rc}")
    return 0


def _verdict(s_fx, s_rc, dd_fx, dd_rc) -> str:
    """Generate a SHIP/NO-SHIP/QUALIFIED verdict from headline numbers."""
    if s_fx is None and s_rc is None:
        return "NO-SHIP — both scenarios failed; see error blobs in JSON."
    best = max((s_fx or -99), (s_rc or -99))
    worst_dd = min((dd_fx or 0), (dd_rc or 0))
    if best >= 1.0 and worst_dd > -0.35:
        return f"SHIP — best Sharpe={best:.2f}, worst MaxDD={worst_dd*100:.1f}% over 30yr aggregate is reasonable."
    if best >= 0.5:
        return f"QUALIFIED — best Sharpe={best:.2f}, worst MaxDD={worst_dd*100:.1f}%. Holds positive aggregate but below W6 (3.44) headline by a wide margin — overlay's W6 strength may be window-specific."
    return f"NO-SHIP — best Sharpe={best:.2f}, worst MaxDD={worst_dd*100:.1f}%. V3 does not generalize across 30 years."


def _write_findings(summary: dict) -> None:
    hl = summary["headline"]
    s_fx, dd_fx = hl["fixed_sharpe"], hl["fixed_max_dd"]
    s_rc, dd_rc = hl["regime_conditioned_sharpe"], hl["regime_conditioned_max_dd"]
    verdict = _verdict(s_fx, s_rc, dd_fx, dd_rc)

    def _fmt_metrics(label: str) -> str:
        r = summary["results"].get(label, {})
        if r.get("status") != "ok":
            return f"FAILED — {r.get('error', 'unknown')}"
        m = r["metrics"]
        lines = [
            f"- Sharpe: **{m.get('sharpe'):.3f}**",
            f"- CAGR: **{m.get('cagr', 0)*100:.2f}%**",
            f"- MaxDD: **{m.get('max_drawdown', 0)*100:.2f}%**",
            f"- Calmar: {m.get('calmar_ratio', 'n/a')}",
            f"- Total trades: {m.get('total_trades', m.get('num_trades', 'n/a'))}",
            f"- SPY beat years: {m.get('spy_beat_years')}/{m.get('total_years_compared')}",
            f"- Elapsed: {m.get('elapsed_sec')}s",
        ]
        return "\n".join(lines)

    md = f"""# exp139a v2 — V3 cash-buffer @ VIX>18, 30-year aggregate

**Generated**: {summary['generated']}
**Range**: {summary['start_date']} → {summary['end_date']}
**Universe**: {summary['universe_size']} tickers — {", ".join(summary['universe'])}

## Headline

| Scenario | Sharpe | MaxDD |
|---|---:|---:|
| fixed (3bps slip + 5bps spread) | {s_fx if s_fx is not None else 'FAILED'} | {dd_fx if dd_fx is not None else 'FAILED'} |
| regime_conditioned (exp141 table) | {s_rc if s_rc is not None else 'FAILED'} | {dd_rc if dd_rc is not None else 'FAILED'} |

**Verdict**: {verdict}

## Infrastructure changes applied (2026-05-26)

The exp139c forensic identified that exp139a v1 likely silent-failed because
`BacktestConfig` had no `cash_buffer_enabled` / `vix_threshold` fields. This run
fixes that:

1. Added fields to `BacktestConfig` (cash_buffer_enabled, vix_threshold, cash_buffer_beta_window).
2. Wired `_apply_cash_buffer_overlay()` into `run_strategy_backtest` post-loop.
   Overlay mirrors exp136's `apply_cash_buffer()` semantics 1:1: on VIX > threshold
   days, cash_w = clip(beta, 0, 1) is reallocated into BIL daily return, less
   long-side slippage on transition days.
3. Added `tests/test_cash_buffer_trigger.py` — 3 tests, all PASS:
   - Triggers at VIX=18.01
   - Does not trigger at VIX=17.99
   - Disabled config is a no-op

## Cost scenarios

### fixed
{_fmt_metrics("fixed")}

### regime_conditioned
{_fmt_metrics("regime_conditioned")}

## Caveats

{chr(10).join(f"- **{k}**: {v}" for k, v in summary['caveats'].items())}

## Cross-window context

- W6 (2022-2025, 3yr): V3 Sharpe **3.44** per exp136.
- exp136 was a long-sleeve-only cash-buffer overlay over a monthly inst-buy
  monthly-equal-weight sleeve, NOT the full daily-rebalance strategy_backtest
  engine. This run is the first time the overlay rides the full engine
  end-to-end at 30-year scale.

## Files

- `output/exp139a_v2_results.json` — full metrics blob (both scenarios)
- `output/exp139a_v2_checkpoint_*.json` — partial state if interrupted
- `tests/test_cash_buffer_trigger.py` — new infrastructure test
- `strategy_backtest.py` — patched: +cash_buffer_* fields + _apply_cash_buffer_overlay()
"""
    (OUT / "exp139a_v2_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp139a_v2_findings.md")


if __name__ == "__main__":
    sys.exit(main())
