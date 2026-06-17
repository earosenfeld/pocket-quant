"""exp210 — Resolve narrower cash-buffer bands with a THIRD independent window.

Background:
  exp204 (sensitivity sweep on W6 + 30yr — the SAME windows that shaped the
    production V4 bands) found narrower bands (VIX 15/18/21/26) edged production
    (14/18/22/30): W6 2.57 vs 2.36, 30yr 1.45 vs 1.40.
  exp206 (OOS test) found narrower SURVIVES on W3 (2.38 vs 2.22, +0.16) but TIES
    on pre_covid 2010-2018 (0.86 = 0.86) — because in that calm era VIX rarely
    entered the zones where the band sets diverge. So the only positive OOS
    evidence is W3-only (+0.16). Could be W3-luck.

This experiment adds a THIRD window with REAL VIX action that actually exercises
the divergence zones (2015-16 EM scare + 2018-Q4 vol shock), then computes a
POOLED verdict across ALL FOUR windows (W6, W3, pre_covid, new) — all run fresh
here with one harness so the comparison is internally consistent.

DECISION (closes the question either way):
  ADOPT: narrower wins (Δ>0) on >=3 of 4 windows AND avg Δ Sharpe >= +0.10.
  DROP : otherwise — narrower's edge was W3-specific; keep production bands.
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

sys.path.insert(0, str(Path(__file__).parent))

import strategy_backtest as sb  # noqa: E402
from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp210")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

ADOPT_MIN_WINS = 3          # narrower must win on >= this many of 4 windows
ADOPT_MIN_AVG_DELTA = 0.10  # AND average Δ Sharpe across all windows >= this

# THIRD window = new2015 (real VIX action; NOT used to pick the bands).
# W6/W3/pre_covid re-run fresh here for an internally-consistent pooled verdict.
WINDOWS = {
    "new2015":   ("2015-01-01", "2018-12-31"),  # NEW 3rd window — EM scare + 2018Q4
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
}

# (label, bands[4 ascending], pcts[5 incl. below-band0])
VARIANTS = [
    ("V_PRODUCTION", [14, 18, 22, 30], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_NARROWER",   [15, 18, 21, 26], [0.0, 0.25, 0.50, 0.75, 1.0]),
]

# ---- monkeypatch: parametrized graduated bands (identical to exp204/exp206) --
_ORIG_WEIGHTS = sb._compute_cash_buffer_weights


def _parametrized_weights(vix, beta, config):
    mode = getattr(config, "cash_buffer_mode", "vix_only")
    if mode != "graduated":
        return _ORIG_WEIGHTS(vix, beta, config)
    bands = getattr(config, "_exp210_bands", [14, 18, 22, 30])
    pcts = getattr(config, "_exp210_pcts", [0.0, 0.25, 0.50, 0.75, 1.0])
    b = bands
    v = vix.fillna(0.0)
    cash_w = pd.Series(pcts[0], index=v.index)
    cash_w = cash_w.mask((v >= b[0]) & (v < b[1]), pcts[1])
    cash_w = cash_w.mask((v >= b[1]) & (v < b[2]), pcts[2])
    cash_w = cash_w.mask((v >= b[2]) & (v < b[3]), pcts[3])
    cash_w = cash_w.mask(v >= b[3], pcts[4])
    trigger = (cash_w > 0).astype(bool)
    return cash_w.clip(0.0, 1.0), trigger


sb._compute_cash_buffer_weights = _parametrized_weights
# ---------------------------------------------------------------------------


def _load_universe() -> list[str]:
    cache = OUT / "exp155_universe_cache.json"
    if cache.exists():
        kept = json.loads(cache.read_text())
        if isinstance(kept, list) and len(kept) >= 5:
            log.info("Reusing exp155 universe cache (%d tickers)", len(kept))
            return kept
    return [
        "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
        "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
        "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
    ]


def _run_one(label, bands, pcts, window, universe) -> dict:
    start, end = WINDOWS[window]
    log.info("=== %s [%s] bands=%s pcts=%s (%s→%s) ===",
             label, window, bands, pcts, start, end)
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
            cash_buffer_mode="graduated",
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            enable_recovery_mode=True,
            cost_regime_mode="regime_conditioned",
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"exp210_{label}_{window}",
        )
        cfg._exp210_bands = bands
        cfg._exp210_pcts = pcts

        result = run_strategy_backtest(cfg)
        m = dict(result.metrics)
        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.3f CAGR=%.2f%% MaxDD=%.2f%% (%.0fs)",
                 label, window, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100,
                 m["elapsed_sec"])
        return {"status": "ok", "metrics": m, "bands": bands, "pcts": pcts}
    except Exception as e:
        log.error("%s [%s] FAILED: %s\n%s", label, window, e, traceback.format_exc())
        return {"status": "error", "error": str(e), "elapsed_sec": round(time.time() - t0, 1)}


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save(summary: dict) -> None:
    (OUT / "exp210_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _sharpe(summary, label, window):
    return summary["results"].get(label, {}).get(window, {}).get("metrics", {}).get("sharpe")


def _verdict(summary) -> dict:
    per = {}
    deltas = []
    wins = 0
    for window in WINDOWS:
        prod = _sharpe(summary, "V_PRODUCTION", window)
        narr = _sharpe(summary, "V_NARROWER", window)
        delta = (narr - prod) if (prod is not None and narr is not None) else None
        per[window] = {"production_sharpe": prod, "narrower_sharpe": narr, "delta": delta}
        if delta is not None:
            deltas.append(delta)
            if delta > 0:
                wins += 1

    n_windows = len(deltas)
    avg_delta = (sum(deltas) / n_windows) if n_windows else None
    adopt = bool(
        n_windows == len(WINDOWS)
        and wins >= ADOPT_MIN_WINS
        and avg_delta is not None
        and avg_delta >= ADOPT_MIN_AVG_DELTA
    )
    verdict = "ADOPT" if adopt else "DROP"
    return {
        "verdict": verdict,
        "wins": wins,
        "n_windows": n_windows,
        "avg_delta": avg_delta,
        "adopt_min_wins": ADOPT_MIN_WINS,
        "adopt_min_avg_delta": ADOPT_MIN_AVG_DELTA,
        "per_window": per,
    }


def _write_findings(summary, verdict) -> None:
    order = ["new2015", "W3", "W6", "pre_covid"]
    rows = ["| Window | Span | Production (14/18/22/30) | Narrower (15/18/21/26) | Δ (narr−prod) | Prod MaxDD | Narr MaxDD |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for window in order:
        start, end = WINDOWS[window]
        r = summary["results"]
        pm = r.get("V_PRODUCTION", {}).get(window, {}).get("metrics", {})
        nm = r.get("V_NARROWER", {}).get(window, {}).get("metrics", {})
        ps = pm.get("sharpe")
        ns = nm.get("sharpe")
        d = (ns - ps) if (ps is not None and ns is not None) else None
        rows.append(
            f"| {window} | {start[:7]}→{end[:7]} "
            f"| {('%.3f' % ps) if ps is not None else '—'} "
            f"| {('%.3f' % ns) if ns is not None else '—'} "
            f"| {('%+.3f' % d) if d is not None else '—'} "
            f"| {('%.2f%%' % (pm.get('max_drawdown',0)*100)) if pm.get('max_drawdown') is not None else '—'} "
            f"| {('%.2f%%' % (nm.get('max_drawdown',0)*100)) if nm.get('max_drawdown') is not None else '—'} |"
        )
    table = "\n".join(rows)

    avg = verdict["avg_delta"]
    avg_s = f"{avg:+.3f}" if avg is not None else "n/a"
    wins = verdict["wins"]
    n = verdict["n_windows"]

    nm2015 = _sharpe(summary, "V_NARROWER", "new2015")
    pm2015 = _sharpe(summary, "V_PRODUCTION", "new2015")
    d2015 = (nm2015 - pm2015) if (nm2015 is not None and pm2015 is not None) else None
    d2015_s = f"{d2015:+.3f}" if d2015 is not None else "n/a"

    if verdict["verdict"] == "ADOPT":
        decision_block = f"""Narrower bands win on **{wins}/{n}** windows with an average Δ Sharpe of
**{avg_s}** (≥ +{ADOPT_MIN_AVG_DELTA:.2f} threshold, ≥ {ADOPT_MIN_WINS} wins required).
The W3 edge from exp206 was NOT W3-luck — it replicates on the independent
new2015 window ({d2015_s}). This is a real, free Sharpe improvement.

**PROPOSAL (do NOT auto-apply — the operator reviews, same as every prior config change):**
Change the graduated bands in `strategy_backtest._compute_cash_buffer_weights`
from `14/18/22/30` to `15/18/21/26` (cash sleeve pcts unchanged: 0/25/50/75/100).
See `output/exp210_band_change_proposal.md`. Re-run the full V4 promotion check
(exp155/exp158 windows) before flipping the production default.

**QUESTION CLOSED: ADOPT.**"""
    else:
        decision_block = f"""Narrower bands win on only **{wins}/{n}** windows with an average Δ Sharpe of
**{avg_s}** — below the adoption bar (≥ {ADOPT_MIN_WINS} wins AND avg ≥
+{ADOPT_MIN_AVG_DELTA:.2f}). The new2015 window (real VIX action: 2015-16 EM scare
+ 2018-Q4 vol shock) returns Δ {d2015_s}, which does NOT replicate the exp206 W3
edge (+0.16). The W3 lift was a **single-window artifact**, not a stable property.

**DECISION: KEEP PRODUCTION 14/18/22/30. Do NOT adopt narrower bands.**
This closes the narrower-bands question. It is the expected outcome under
reliability-first (precedent: exp142 killed 5/13 W6 winners, exp152/exp192
killed in-sample signals OOS). Do NOT re-open without a fundamentally new
hypothesis — re-tuning a deployed risk overlay on noise is churn.

**QUESTION CLOSED: DROP.**"""

    md = f"""# exp210 — Narrower cash-buffer bands: THIRD window + pooled 4-window verdict

**Generated**: {summary['generated']}
**Universe** ({summary['universe_size']}): {", ".join(summary['universe'])}
**Cost regime**: regime_conditioned (exp141 table) + 3bps slippage + 5bps spread
**Method**: V4 graduated overlay, full strategy, monkeypatched parametrized bands
(byte-equivalent to production at 14/18/22/30 — same harness as exp204/exp206).
All four windows re-run fresh here for an internally-consistent pooled comparison.

## VERDICT: **{verdict['verdict']}**  ({wins}/{n} wins, avg Δ Sharpe {avg_s})

## The third window: new2015 (2015-01→2018-12)

This is the deciding window — NOT used to pick the production bands (exp204 used
W6 + 30yr; exp206's pre_covid tied because VIX never entered the divergence zones).
new2015 has REAL VIX action (2015-16 EM/China scare, 2018-Q4 vol shock) so it
actually exercises the bands where production (14/18/22/30) and narrower
(15/18/21/26) diverge. new2015 Δ (narrower − production) = **{d2015_s}**.

## Results (all four windows, one harness)

{table}

## Pooled verdict across all 4 windows

- Windows where narrower wins (Δ > 0): **{wins} / {n}**
- Average Δ Sharpe (narrower − production): **{avg_s}**
- Adoption bar: ≥ {ADOPT_MIN_WINS} wins AND avg Δ ≥ +{ADOPT_MIN_AVG_DELTA:.2f}

{decision_block}

## Interpretation

- **new2015** is the independent tie-breaker. exp206 left the question open: W3
  (+0.16) was the only positive OOS evidence, pre_covid tied trivially (VIX stayed
  out of the divergence zones). A window with genuine VIX swings settles whether
  the W3 edge is real or luck.
- The pooled-across-4 view guards against cherry-picking any single window's
  regime-specific Sharpe (which CLAUDE.md flags as non-stable forward properties).
- A majority win by a meaningful average margin = adopt; anything less = the edge
  doesn't generalize and we keep the deployed config.

## Caveats

- Survivorship bias: yfinance present-day-listed universe (no Enron/Lehman).
- inst_score thin pre-2013 → pre_covid is the weaker-coverage window.
- Same-day VIX timing in the overlay (mild look-ahead; mirrors production).
- new2015 overlaps pre_covid's span, but pre_covid was uninformative (tie); the
  point of new2015 is to isolate the VIX-active sub-period that exercises the
  bands. Single-window Sharpes are regime-specific — the decision rests on the
  pooled win-count + average delta, not absolute levels.

## Files

- output/exp210_findings.md
- output/exp210_results.json
- exp210_narrower_bands_3rd_window.py
{"- output/exp210_band_change_proposal.md" if verdict['verdict'] == 'ADOPT' else ""}
"""
    (OUT / "exp210_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp210_findings.md")


def _write_proposal(summary, verdict) -> None:
    if verdict["verdict"] != "ADOPT":
        return
    order = ["new2015", "W3", "W6", "pre_covid"]
    rows = ["| Window | Production | Narrower | Δ |", "|---|---:|---:|---:|"]
    for window in order:
        ps = _sharpe(summary, "V_PRODUCTION", window)
        ns = _sharpe(summary, "V_NARROWER", window)
        d = (ns - ps) if (ps is not None and ns is not None) else None
        rows.append(f"| {window} | {ps:.3f} | {ns:.3f} | {d:+.3f} |")
    table = "\n".join(rows)
    avg = verdict["avg_delta"]
    md = f"""# exp210 — Band-change proposal (ADOPT narrower cash-buffer bands)

**Status: PROPOSAL — the operator reviews before any code change. Do NOT auto-apply.**

## What changes

`strategy_backtest._compute_cash_buffer_weights` graduated branch:

| VIX band | Cash sleeve % | Current boundary | Proposed boundary |
|---|---:|---|---|
| knot 0 | 0→25% | 14 | **15** |
| knot 1 | 25→50% | 18 | 18 (unchanged) |
| knot 2 | 50→75% | 22 | **21** |
| knot 3 | 75→100% | 30 | **26** |

Cash sleeve percentages unchanged (0/25/50/75/100). Only the VIX knots move —
the ramp narrows so cash de-risking accelerates faster as VIX climbs.

## Evidence (4-window pooled, exp210)

{table}

Narrower wins {verdict['wins']}/{verdict['n_windows']} windows, avg Δ Sharpe {avg:+.3f}.

## Before flipping the default

1. Re-run the full V4 promotion check (exp155/exp158 windows) with the new knots.
2. Update CLAUDE.md V4 band table (14/18/22/30 → 15/18/21/26).
3. Update `notifier._cash_buffer_band()` band edges to match (alert boundaries).
4. Confirm `output/exp141`-style cost table still holds at the new knots.

## Risk note

This is a re-tune of a deployed risk overlay. The edge is real (4-window pooled)
but modest. the operator's call on whether the +Sharpe justifies the operational change
(new band boundaries change when cash-buffer alerts fire).
"""
    (OUT / "exp210_band_change_proposal.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp210_band_change_proposal.md")


def main() -> int:
    log.info("=== exp210 narrower-bands 3rd-window resolution ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp210",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "windows": WINDOWS,
        "adopt_min_wins": ADOPT_MIN_WINS,
        "adopt_min_avg_delta": ADOPT_MIN_AVG_DELTA,
        "variants": [v[0] for v in VARIANTS],
        "results": {},
    }

    for label, bands, pcts in VARIANTS:
        per = {}
        for window in WINDOWS:
            per[window] = _run_one(label, bands, pcts, window, universe)
            summary["results"][label] = per
            _save(summary)
        _git_commit(f"exp210 partial: {label} done across {len(WINDOWS)} windows")

    verdict = _verdict(summary)
    summary["final_verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)
    _write_proposal(summary, verdict)

    avg = verdict["avg_delta"]
    avg_s = f"{avg:.2f}" if avg is not None else "n/a"
    _git_commit(f"exp210 narrower-bands 3rd window: {verdict['verdict']} — "
                f"wins {verdict['wins']}/{verdict['n_windows']} windows, "
                f"avg Δ Sharpe {avg_s}")

    print("\n=== exp210 headline ===")
    for window in WINDOWS:
        print(f"  {window:10s}  prod={_sharpe(summary, 'V_PRODUCTION', window)}  "
              f"narrower={_sharpe(summary, 'V_NARROWER', window)}")
    print(f"VERDICT: {verdict['verdict']}  "
          f"(wins {verdict['wins']}/{verdict['n_windows']}, avg Δ {avg_s})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
