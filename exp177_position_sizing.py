"""exp177 — V4 position-sizing optimization.

V4 (graduated cash-buffer) is production. Position sizing was last tuned for V2
(flat position_size_pct=0.08). This re-optimizes per-position sizing for V4 on
W6 (2022-04→2025-04) WITH cash_buffer_mode="graduated" + regime_conditioned costs.

Variants (all share graduated cash buffer + regime_conditioned + V-recovery):
  V_BASELINE      : flat 0.08 (current production)
  V_VOL_SCALED    : inverse trailing-vol sizing (inv_vol mode)
  V_CONVICTION    : inst_score-weighted sizing (sqrt mode)
  V_HALF_KELLY    : half-Kelly (kelly mode, mult=0.5)
  V_VOL_TARGET_12 : target 12% annualized portfolio vol (enable_vol_target)
  V_COMBINED      : best 2 of the above stacked (chosen after first 5 run)

DECISION: SURVIVES if Sharpe >= baseline + 0.15 AND MaxDD not materially worse
(<= baseline MaxDD * 1.25 in magnitude). Positive -> flag for W3 OOS as exp177a.

Engine knobs are opt-in (default flat); see strategy_backtest.py exp177 block.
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

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp177")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# Same long-history universe as exp155/exp158 (survivorship-biased).
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

W6 = ("2022-04-01", "2025-04-01")

# Config deltas layered on the shared V4 base. V_COMBINED is filled in at runtime.
VARIANTS: list[tuple[str, dict]] = [
    ("V_BASELINE", {"position_sizing_mode": "flat", "position_size_pct": 0.08}),
    ("V_VOL_SCALED", {
        "position_sizing_mode": "inv_vol",
        "position_size_pct": 0.08,
        "sizing_inv_vol_target_daily": 0.012,
        "position_sizing_min": 0.04,
        "position_sizing_max": 0.16,
    }),
    ("V_CONVICTION", {
        "position_sizing_mode": "sqrt",
        "position_size_pct": 0.08,
        "position_sizing_k_sqrt": 0.45,
        "position_sizing_min": 0.04,
        "position_sizing_max": 0.16,
    }),
    ("V_HALF_KELLY", {
        "position_sizing_mode": "kelly",
        "position_size_pct": 0.08,
        "sizing_kelly_multiplier": 0.5,
        "position_sizing_min": 0.04,
        "position_sizing_max": 0.20,
    }),
    ("V_VOL_TARGET_12", {
        "position_sizing_mode": "flat",
        "position_size_pct": 0.08,
        "enable_vol_target": True,
        "vol_target_annual": 0.12,
        "vol_target_lookback": 20,
    }),
]


def _base_cfg(label: str, delta: dict) -> BacktestConfig:
    start, end = W6
    kw = dict(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        # V4 production overlay
        cash_buffer_enabled=True,
        cash_buffer_mode="graduated",
        vix_threshold=18.0,
        # production decision gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        enable_recovery_mode=True,
        # realistic costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        label=f"exp177_{label}",
    )
    kw.update(delta)
    return BacktestConfig(**kw)


def _turnover(result, eq: pd.Series) -> float:
    """Annualized one-way turnover = total BUY dollars / mean equity / years."""
    try:
        buy_dollars = sum(t.dollars for t in result.trades if t.action == "BUY")
        mean_eq = float(eq.mean()) if len(eq) else 0.0
        years = max(1e-6, (eq.index[-1] - eq.index[0]).days / 365.25)
        if mean_eq <= 0:
            return 0.0
        return round(buy_dollars / mean_eq / years, 3)
    except Exception:
        return 0.0


def _spy_beat_years(eq: pd.Series, spy_prices) -> tuple[int, int]:
    if spy_prices is None:
        return 0, 0
    years = sorted({d.year for d in eq.index})
    beats = compared = 0
    for y in years:
        yr_eq = eq[eq.index.year == y]
        yr_spy = spy_prices[spy_prices.index.year == y]
        if len(yr_eq) < 2 or len(yr_spy) < 2:
            continue
        compared += 1
        if (yr_eq.iloc[-1] / yr_eq.iloc[0] - 1) > (yr_spy.iloc[-1] / yr_spy.iloc[0] - 1):
            beats += 1
    return beats, compared


def _spy_prices():
    start, end = W6
    for delay in (0, 30, 60):
        if delay:
            time.sleep(delay)
        try:
            h = yf.Ticker("SPY").history(start=start, end=end, auto_adjust=True)
            if h is not None and not h.empty:
                s = h["Close"]
                s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                return s
        except Exception as e:
            log.warning("SPY fetch retry (delay=%s): %s", delay, e)
    return None


def _run_one(label: str, delta: dict, spy_prices) -> dict:
    log.info("=== %s ===  delta=%s", label, delta)
    t0 = time.time()
    try:
        cfg = _base_cfg(label, delta)
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)
        max_dd = m.get("max_drawdown", 0)
        cagr = m.get("cagr", 0)
        m["calmar"] = round(cagr / abs(max_dd), 3) if max_dd else None
        m["turnover_annual"] = _turnover(result, eq)
        beats, compared = _spy_beat_years(eq, spy_prices)
        m["spy_beat_years"] = beats
        m["total_years_compared"] = compared
        m["n_trades"] = len(result.trades)
        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s DONE: Sharpe=%.3f CAGR=%.2f%% MaxDD=%.2f%% Calmar=%s turn=%.2f (%.0fs)",
                 label, m.get("sharpe", float("nan")), cagr * 100, max_dd * 100,
                 m["calmar"], m["turnover_annual"], m["elapsed_sec"])
        return {"status": "ok", "metrics": m, "delta": delta}
    except Exception as e:
        log.error("%s FAILED: %s\n%s", label, e, traceback.format_exc())
        return {"status": "error", "error": str(e), "delta": delta,
                "elapsed_sec": round(time.time() - t0, 1)}


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save(summary: dict) -> None:
    (OUT / "exp177_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def main() -> int:
    log.info("=== exp177 V4 position sizing ===")
    spy_prices = _spy_prices()

    summary = {
        "experiment": "exp177",
        "generated": datetime.now().isoformat(),
        "universe": UNIVERSE,
        "universe_size": len(UNIVERSE),
        "window": {"W6": W6},
        "decision_rule": "SURVIVES if Sharpe >= baseline+0.15 AND MaxDD <= baseline_MaxDD*1.25 (magnitude)",
        "results": {},
    }

    # Run first 5 variants
    for label, delta in VARIANTS:
        summary["results"][label] = _run_one(label, delta, spy_prices)
        _save(summary)
        s = summary["results"][label].get("metrics", {}).get("sharpe")
        ss = f"{s:.2f}" if s is not None else "FAIL"
        _git_commit(f"exp177 partial: {label} W6 Sharpe {ss}")

    # Pick best 2 non-baseline variants by Sharpe; stack their deltas for V_COMBINED.
    base_sharpe = summary["results"]["V_BASELINE"].get("metrics", {}).get("sharpe")
    ranked = []
    for label, _delta in VARIANTS:
        if label == "V_BASELINE":
            continue
        r = summary["results"].get(label, {})
        s = r.get("metrics", {}).get("sharpe")
        if s is not None:
            ranked.append((label, s))
    ranked.sort(key=lambda x: -x[1])
    top2 = [lab for lab, _ in ranked[:2]]
    log.info("V_COMBINED stacks top-2: %s", top2)

    combined_delta: dict = {"position_size_pct": 0.08}
    for lab in top2:
        combined_delta.update(dict(next(d for n, d in VARIANTS if n == lab)))
    # If both top-2 set position_sizing_mode, the later one wins; record provenance.
    combined_delta["_stacked_from"] = top2
    cd_run = {k: v for k, v in combined_delta.items() if not k.startswith("_")}
    summary["results"]["V_COMBINED"] = _run_one("V_COMBINED", cd_run, spy_prices)
    summary["results"]["V_COMBINED"]["stacked_from"] = top2
    _save(summary)
    cs = summary["results"]["V_COMBINED"].get("metrics", {}).get("sharpe")
    css = f"{cs:.2f}" if cs is not None else "FAIL"
    _git_commit(f"exp177 partial: V_COMBINED ({'+'.join(top2)}) W6 Sharpe {css}")

    # Verdict
    verdict = _verdict(summary, base_sharpe)
    summary["verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)

    winner = verdict.get("winner") or "none"
    if winner != "none":
        wm = verdict["winner_metrics"]
        _git_commit(f"exp177 V4 position sizing: winner {winner} Sharpe {wm['sharpe']:.2f} "
                    f"vs baseline {base_sharpe:.2f}")
    else:
        bs = f"{base_sharpe:.2f}" if base_sharpe is not None else "n/a"
        _git_commit(f"exp177 V4 position sizing: NO WINNER (baseline {bs})")

    print("\n=== exp177 headline ===")
    for label in [v[0] for v in VARIANTS] + ["V_COMBINED"]:
        m = summary["results"].get(label, {}).get("metrics", {})
        print(f"  {label:18s} Sharpe={m.get('sharpe', 'FAIL')} "
              f"MaxDD={m.get('max_drawdown', 'FAIL')} Calmar={m.get('calmar')}")
    print(f"Winner: {winner}")
    return 0


def _verdict(summary: dict, base_sharpe) -> dict:
    base_m = summary["results"].get("V_BASELINE", {}).get("metrics", {})
    base_dd = base_m.get("max_drawdown")
    if base_sharpe is None or base_dd is None:
        return {"winner": None, "reason": "baseline incomplete"}
    cands = []
    for label in [v[0] for v in VARIANTS if v[0] != "V_BASELINE"] + ["V_COMBINED"]:
        m = summary["results"].get(label, {}).get("metrics", {})
        s = m.get("sharpe")
        dd = m.get("max_drawdown")
        if s is None or dd is None:
            continue
        sharpe_ok = s >= base_sharpe + 0.15
        dd_ok = abs(dd) <= abs(base_dd) * 1.25
        cands.append({
            "label": label, "sharpe": s, "max_drawdown": dd,
            "delta_sharpe": s - base_sharpe,
            "sharpe_gate": sharpe_ok, "maxdd_gate": dd_ok,
            "survives": sharpe_ok and dd_ok,
        })
    survivors = [c for c in cands if c["survives"]]
    if survivors:
        w = max(survivors, key=lambda c: c["delta_sharpe"])
        return {
            "winner": w["label"], "reason": "Sharpe>=baseline+0.15 AND MaxDD not materially worse",
            "winner_metrics": w, "all_candidates": cands,
            "next_step": f"OOS-validate {w['label']} on W3 (2019-04→2022-04) as exp177a",
        }
    return {"winner": None, "reason": "no variant clears Sharpe+0.15 AND MaxDD gates",
            "all_candidates": cands,
            "next_step": "do NOT promote; V2 sizing (flat 0.08) remains optimal for V4"}


def _write_findings(summary: dict, verdict: dict) -> None:
    order = [v[0] for v in VARIANTS] + ["V_COMBINED"]

    def _f(v, pct=False, places=2):
        if v is None:
            return "—"
        return f"{v*100:.{places}f}%" if pct else f"{v:.{places}f}"

    rows = ["| Variant | Sharpe | CAGR | MaxDD | Calmar | Turnover | SPY-beats | n_trades |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label in order:
        m = summary["results"].get(label, {}).get("metrics", {})
        if not m:
            rows.append(f"| **{label}** | FAILED | | | | | | |")
            continue
        rows.append(
            f"| **{label}** | {_f(m.get('sharpe'))} | {_f(m.get('cagr'), pct=True)} "
            f"| {_f(m.get('max_drawdown'), pct=True)} | {_f(m.get('calmar'))} "
            f"| {_f(m.get('turnover_annual'))} "
            f"| {m.get('spy_beat_years')}/{m.get('total_years_compared')} "
            f"| {m.get('n_trades')} |")
    table = "\n".join(rows)

    if verdict.get("winner"):
        w = verdict["winner_metrics"]
        verdict_text = (
            f"### Winner: **{verdict['winner']}** — SURVIVES\n\n"
            f"- Sharpe: {w['sharpe']:.3f} (Δ {w['delta_sharpe']:+.3f} vs baseline)\n"
            f"- MaxDD: {w['max_drawdown']*100:.2f}% (gate: {'PASS' if w['maxdd_gate'] else 'FAIL'})\n"
            f"- Next step: {verdict['next_step']}\n")
    else:
        verdict_text = (
            f"### No winner — KEEP V2 SIZING\n\n"
            f"Reason: {verdict.get('reason')}\n\n"
            f"Next step: {verdict.get('next_step')}\n")

    combined_from = summary["results"].get("V_COMBINED", {}).get("stacked_from", [])

    md = f"""# exp177 — V4 position-sizing optimization

**Generated**: {summary['generated']}
**Window**: W6 (2022-04-01 → 2025-04-01)
**Universe** ({summary['universe_size']}): {", ".join(summary['universe'])}
**Overlay**: cash_buffer_mode=graduated (V4) + regime_conditioned costs + 3bps slippage + V-recovery
**Decision rule**: {summary['decision_rule']}

## Why

V4 graduated cash-buffer is production (30yr Sharpe 1.40). Per-position sizing was last
tuned for V2 (flat position_size_pct=0.08) before the graduated overlay changed the
equity-exposure profile. This sweep re-optimizes sizing on the V4 stack.

## Results

{table}

## Verdict

{verdict_text}

## Variant definitions

- **V_BASELINE**: flat 0.08 per position (current production sizing).
- **V_VOL_SCALED**: `inv_vol` mode — size = clip(0.08 × 0.012/vol_20d, 0.04, 0.16). Lower-vol names larger.
- **V_CONVICTION**: `sqrt` mode — size = clip(√inst_score × 0.45, 0.04, 0.16). Higher 13F conviction larger.
- **V_HALF_KELLY**: `kelly` mode — f = 0.5 × (p·b−(1−p))/b, p tilts with inst_score, cap 0.20 (quarter-Kelly ≈ baseline 0.08).
- **V_VOL_TARGET_12**: flat 0.08 scaled each rebalance by clip(12%/√252 ÷ trailing-20d realized daily vol, 0.3, 2.0).
- **V_COMBINED**: top-2 by Sharpe stacked → {combined_from or 'n/a'}.

## Caveats

- Single-window (W6) discovery. Per reliability-first, a survivor needs W3 OOS (exp177a) before applying.
- W6 spans 2022 selloff + 2023-24 recovery; favorable to vol-aware sizing — OOS is essential.
- Survivorship bias: yfinance universe is present-day-listed only.
- inst_score coverage strong post-2013; W6 fully inside that range.
- Engine knobs are opt-in (default flat); production sizing unchanged unless promoted.

## Files

- `output/exp177_results.json` — full metric blob
- `exp177_position_sizing.py` — this harness
- `strategy_backtest.py` — exp177 block: inv_vol/kelly modes + vol-target gross scaling (opt-in)
"""
    (OUT / "exp177_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp177_findings.md")


if __name__ == "__main__":
    sys.exit(main())
