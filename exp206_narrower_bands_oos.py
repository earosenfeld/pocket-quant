"""exp206 — OOS validation of narrower cash-buffer bands.

exp204 (a sensitivity sweep on W6 + 30yr-aggregate) found V_NARROWER_BANDS
(VIX 15/18/21/26) tested HIGHER than production (14/18/22/30):
  30yr Sharpe 1.45 vs 1.40, W6 2.57 vs 2.36.
But those are the SAME windows that shaped the production bands, so the lift
could be in-sample overfit. Per reliability-first (which has killed many
in-sample winners — exp142 5/13, exp152, exp192), narrower must clear an
INDEPENDENT OOS window before we'd consider changing production.

This experiment re-uses exp158's OOS windows (the ones NOT used in exp204):
  W3        : 2019-04-01 → 2022-04-01  (canonical OOS window)
  pre_covid : 2010-01-01 → 2018-12-31  (long pre-COVID era)

Method: monkeypatch `strategy_backtest._compute_cash_buffer_weights` so the
graduated branch reads bands/pcts from per-config attributes (identical to
exp204's approach — keeps product code untouched and byte-equivalent to the
hardcoded production branch when bands=[14,18,22,30]).

DECISION:
  SURVIVES (propose adoption): narrower beats production on W3 by Sharpe >= 0.10
    AND holds on pre_covid (narrower >= production, i.e. Δ >= 0).
  NOISE (keep production): narrower fails either test — exp204 edge was in-sample.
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
log = logging.getLogger("exp206")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

W3_LIFT_THRESHOLD = 0.10  # narrower must beat production on W3 by >= this

WINDOWS = {
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
}

# (label, bands[4 ascending], pcts[5 incl. below-band0])
VARIANTS = [
    ("V_PRODUCTION", [14, 18, 22, 30], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_NARROWER",   [15, 18, 21, 26], [0.0, 0.25, 0.50, 0.75, 1.0]),
]

# ---- monkeypatch: parametrized graduated bands (identical to exp204) -------
_ORIG_WEIGHTS = sb._compute_cash_buffer_weights


def _parametrized_weights(vix, beta, config):
    mode = getattr(config, "cash_buffer_mode", "vix_only")
    if mode != "graduated":
        return _ORIG_WEIGHTS(vix, beta, config)
    bands = getattr(config, "_exp206_bands", [14, 18, 22, 30])
    pcts = getattr(config, "_exp206_pcts", [0.0, 0.25, 0.50, 0.75, 1.0])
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
            label=f"exp206_{label}_{window}",
        )
        cfg._exp206_bands = bands
        cfg._exp206_pcts = pcts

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
    (OUT / "exp206_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _sharpe(summary, label, window):
    return summary["results"].get(label, {}).get(window, {}).get("metrics", {}).get("sharpe")


def _verdict(summary) -> dict:
    per = {}
    for window in WINDOWS:
        prod = _sharpe(summary, "V_PRODUCTION", window)
        narr = _sharpe(summary, "V_NARROWER", window)
        delta = (narr - prod) if (prod is not None and narr is not None) else None
        per[window] = {"production_sharpe": prod, "narrower_sharpe": narr, "delta": delta}

    w3_delta = per.get("W3", {}).get("delta")
    pc_delta = per.get("pre_covid", {}).get("delta")

    w3_pass = w3_delta is not None and w3_delta >= W3_LIFT_THRESHOLD
    pc_holds = pc_delta is not None and pc_delta >= 0.0

    survives = bool(w3_pass and pc_holds)
    verdict = "SURVIVES" if survives else "NOISE"
    return {
        "verdict": verdict,
        "w3_lift_threshold": W3_LIFT_THRESHOLD,
        "w3_delta": w3_delta,
        "w3_pass": w3_pass,
        "pre_covid_delta": pc_delta,
        "pre_covid_holds": pc_holds,
        "per_window": per,
    }


def _write_findings(summary, verdict) -> None:
    rows = ["| Window | Production (14/18/22/30) Sharpe | Narrower (15/18/21/26) Sharpe | Δ (narrower − prod) | Prod MaxDD | Narrower MaxDD |",
            "|---|---:|---:|---:|---:|---:|"]
    for window in WINDOWS:
        r = summary["results"]
        pm = r.get("V_PRODUCTION", {}).get(window, {}).get("metrics", {})
        nm = r.get("V_NARROWER", {}).get(window, {}).get("metrics", {})
        ps = pm.get("sharpe")
        ns = nm.get("sharpe")
        d = (ns - ps) if (ps is not None and ns is not None) else None
        rows.append(
            f"| {window} "
            f"| {('%.3f' % ps) if ps is not None else '—'} "
            f"| {('%.3f' % ns) if ns is not None else '—'} "
            f"| {('%+.3f' % d) if d is not None else '—'} "
            f"| {('%.2f%%' % (pm.get('max_drawdown',0)*100)) if pm.get('max_drawdown') is not None else '—'} "
            f"| {('%.2f%%' % (nm.get('max_drawdown',0)*100)) if nm.get('max_drawdown') is not None else '—'} |"
        )
    table = "\n".join(rows)

    w3d = verdict["w3_delta"]
    pcd = verdict["pre_covid_delta"]
    w3d_s = f"{w3d:+.3f}" if w3d is not None else "n/a"
    pcd_s = f"{pcd:+.3f}" if pcd is not None else "n/a"

    if verdict["verdict"] == "SURVIVES":
        decision_block = f"""The narrower bands beat production on the W3 OOS window by {w3d_s} Sharpe
(threshold ≥ +{W3_LIFT_THRESHOLD:.2f}) AND held on pre_covid ({pcd_s}). The exp204
edge is NOT pure in-sample overfit — it reproduces on an independent window.

**PROPOSAL (do NOT auto-apply — the operator reviews, same as every prior config change):**
Change the graduated bands in `strategy_backtest._compute_cash_buffer_weights`
from `14/18/22/30` to `15/18/21/26` (cash sleeve pcts unchanged: 0/25/50/75/100).
This narrows the ramp so cash de-risking accelerates faster as VIX climbs.
Re-run the full V4 promotion check (exp155/exp158 windows) before flipping."""
    else:
        why = []
        if not verdict["w3_pass"]:
            why.append(f"W3 lift {w3d_s} is below the +{W3_LIFT_THRESHOLD:.2f} threshold")
        if not verdict["pre_covid_holds"]:
            why.append(f"narrower degrades on pre_covid ({pcd_s} < 0)")
        decision_block = f"""The narrower bands FAILED OOS: {"; ".join(why)}.
The exp204 advantage (30yr +0.05 / W6 +0.21) was **in-sample noise** — it does
not reproduce on the independent W3 / pre_covid windows that were NOT used to
pick the production bands.

**DECISION: KEEP PRODUCTION 14/18/22/30.** Do NOT adopt the narrower bands.
This is the expected outcome under reliability-first (precedent: exp142 killed
5/13 W6 winners, exp152 / exp192 killed in-sample signals OOS)."""

    md = f"""# exp206 — OOS validation of narrower cash-buffer bands

**Generated**: {summary['generated']}
**Universe** ({summary['universe_size']}): {", ".join(summary['universe'])}
**Cost regime**: regime_conditioned (exp141 table) + 3bps slippage + 5bps spread
**Method**: V4 graduated overlay, full strategy, monkeypatched parametrized bands
(byte-equivalent to production at 14/18/22/30 — same harness as exp204).

## VERDICT: **{verdict['verdict']}**

| Test | Result |
|---|---|
| W3 lift (narrower − prod) ≥ +{W3_LIFT_THRESHOLD:.2f}? | {w3d_s} → {"PASS" if verdict['w3_pass'] else "FAIL"} |
| pre_covid holds (narrower ≥ prod)? | {pcd_s} → {"PASS" if verdict['pre_covid_holds'] else "FAIL"} |

{decision_block}

## Context

exp204 was a sensitivity sweep on W6 + 30yr-aggregate — the SAME windows that
shaped the production V4 bands. It found narrower bands (15/18/21/26) edged out
production (30yr 1.45 vs 1.40, W6 2.57 vs 2.36). Because those windows are not
independent of the band selection, the edge needed an OOS test on the exp158
validation windows (W3 + pre_covid) before any adoption.

## Results

{table}

## Interpretation

- **W3 (2019-04→2022-04)** is the canonical OOS window — regime-rich (COVID crash
  + 2022 selloff), and the same window exp158 used to promote V4 graduated. A real
  band improvement should show up here.
- **pre_covid (2010-2018)** is a long, calmer pre-COVID era with weaker inst_score
  coverage. Used as a second independent check that any W3 lift is not itself a
  single-window artifact.
- Adoption requires BOTH: a clear W3 lift (≥ +{W3_LIFT_THRESHOLD:.2f}) and no
  degradation on pre_covid. A win on only one window is treated as noise.

## Caveats

- Survivorship bias: yfinance present-day-listed universe (no Enron/Lehman).
- inst_score thin pre-2013 → pre_covid window is the weaker-coverage one.
- Same-day VIX timing in the overlay (mild look-ahead; mirrors production).
- Single-window Sharpes are regime-specific, not stable forward properties;
  the decision rests on the OOS deltas reproducing, not absolute levels.

## Files

- output/exp206_findings.md
- output/exp206_results.json
- exp206_narrower_bands_oos.py
"""
    (OUT / "exp206_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp206_findings.md")


def main() -> int:
    log.info("=== exp206 narrower-bands OOS validation ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp206",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "windows": WINDOWS,
        "w3_lift_threshold": W3_LIFT_THRESHOLD,
        "variants": [v[0] for v in VARIANTS],
        "results": {},
    }

    for label, bands, pcts in VARIANTS:
        per = {}
        for window in ("W3", "pre_covid"):
            per[window] = _run_one(label, bands, pcts, window, universe)
        summary["results"][label] = per
        _save(summary)
        sw3 = per["W3"].get("metrics", {}).get("sharpe")
        spc = per["pre_covid"].get("metrics", {}).get("sharpe")
        sw3s = f"{sw3:.2f}" if sw3 is not None else "FAIL"
        spcs = f"{spc:.2f}" if spc is not None else "FAIL"
        _git_commit(f"exp206 partial: {label} W3 Sharpe {sw3s} / pre_covid {spcs}")

    verdict = _verdict(summary)
    summary["final_verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)

    w3d = verdict["w3_delta"]
    nw3 = _sharpe(summary, "V_NARROWER", "W3")
    pw3 = _sharpe(summary, "V_PRODUCTION", "W3")
    nw3s = f"{nw3:.2f}" if nw3 is not None else "FAIL"
    pw3s = f"{pw3:.2f}" if pw3 is not None else "FAIL"
    _git_commit(f"exp206 narrower-bands OOS: {verdict['verdict']} — "
                f"W3 narrower {nw3s} vs production {pw3s}")

    print("\n=== exp206 headline ===")
    for window in ("W3", "pre_covid"):
        print(f"  {window:10s}  prod={_sharpe(summary, 'V_PRODUCTION', window)}  "
              f"narrower={_sharpe(summary, 'V_NARROWER', window)}")
    print(f"VERDICT: {verdict['verdict']}  (W3 Δ {w3d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
