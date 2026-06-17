"""exp204 — Cash-buffer band-boundary sensitivity analysis.

V4's graduated cash-buffer uses VIX bands at 14/18/22/30 with cash sleeve
0%/25%/50%/75%/100% (chosen by exp155, OOS-validated exp158). This experiment
perturbs the band boundaries and cash percentages to confirm the +0.40 Sharpe
lift is NOT on a knife-edge — a robust result tolerates ±2 VIX on boundaries.

Method: monkeypatch `strategy_backtest._compute_cash_buffer_weights` so the
graduated branch reads bands/pcts from per-config attributes
(`_exp204_bands`, `_exp204_pcts`). All other modes delegate to the original.
This leaves product code untouched and keeps the experiment self-contained.

Variants:
  V_BASE            : 14/18/22/30, pcts 0/.25/.50/.75/1.0  (production)
  V_SHIFT_DOWN2     : 12/16/20/28  (all boundaries -2 VIX)
  V_SHIFT_UP2       : 16/20/24/32  (all boundaries +2 VIX)
  V_WIDER_BANDS     : 14/20/26/34  (wider spacing)
  V_NARROWER_BANDS  : 15/18/21/26  (tighter spacing)
  V_DIFFERENT_PCTS  : 14/18/22/30, pcts 0/.20/.40/.70/1.0

Verdict: ROBUST if all perturbations are within ±0.15 Sharpe of base on BOTH
windows; SENSITIVE if any perturbation collapses Sharpe (flag the boundary).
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

import strategy_backtest as sb  # noqa: E402
from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp204")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

ROBUST_TOL = 0.15  # |Δ Sharpe vs base| must be <= this on BOTH windows

WINDOWS = {
    "30yr": ("1995-01-01", "2025-12-31"),
    "W6":   ("2022-04-01", "2025-04-01"),
}

# (label, bands[4 ascending], pcts[5 incl. below-band0])
VARIANTS = [
    ("V_BASE",           [14, 18, 22, 30], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_SHIFT_DOWN2",    [12, 16, 20, 28], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_SHIFT_UP2",      [16, 20, 24, 32], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_WIDER_BANDS",    [14, 20, 26, 34], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_NARROWER_BANDS", [15, 18, 21, 26], [0.0, 0.25, 0.50, 0.75, 1.0]),
    ("V_DIFFERENT_PCTS", [14, 18, 22, 30], [0.0, 0.20, 0.40, 0.70, 1.0]),
]

# ---- monkeypatch: parametrized graduated bands -----------------------------
_ORIG_WEIGHTS = sb._compute_cash_buffer_weights


def _parametrized_weights(vix, beta, config):
    mode = getattr(config, "cash_buffer_mode", "vix_only")
    if mode != "graduated":
        return _ORIG_WEIGHTS(vix, beta, config)
    bands = getattr(config, "_exp204_bands", [14, 18, 22, 30])
    pcts = getattr(config, "_exp204_pcts", [0.0, 0.25, 0.50, 0.75, 1.0])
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
    # Fallback to the documented V4 universe (29 tickers)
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
            label=f"exp204_{label}_{window}",
        )
        # Inject perturbed bands read by the monkeypatched graduated branch.
        cfg._exp204_bands = bands
        cfg._exp204_pcts = pcts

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
    (OUT / "exp204_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _sharpe(summary, label, window):
    return summary["results"].get(label, {}).get(window, {}).get("metrics", {}).get("sharpe")


def _verdict(summary) -> dict:
    b30 = _sharpe(summary, "V_BASE", "30yr")
    bw6 = _sharpe(summary, "V_BASE", "W6")
    rows = []
    all_deltas = []
    sensitive = []
    for label, bands, pcts in VARIANTS:
        if label == "V_BASE":
            continue
        s30 = _sharpe(summary, label, "30yr")
        sw6 = _sharpe(summary, label, "W6")
        d30 = (s30 - b30) if (s30 is not None and b30 is not None) else None
        dw6 = (sw6 - bw6) if (sw6 is not None and bw6 is not None) else None
        for d in (d30, dw6):
            if d is not None:
                all_deltas.append(d)
        within = (d30 is not None and dw6 is not None
                  and abs(d30) <= ROBUST_TOL and abs(dw6) <= ROBUST_TOL)
        if not within:
            sensitive.append({"label": label, "delta_30yr": d30, "delta_w6": dw6})
        rows.append({"label": label, "bands": bands, "pcts": pcts,
                     "sharpe_30yr": s30, "sharpe_w6": sw6,
                     "delta_30yr": d30, "delta_w6": dw6, "within_tol": within})
    verdict = "ROBUST" if not sensitive else "SENSITIVE"
    return {
        "verdict": verdict,
        "base_sharpe_30yr": b30,
        "base_sharpe_w6": bw6,
        "tolerance": ROBUST_TOL,
        "perturbation_deltas": rows,
        "sensitive_variants": sensitive,
        "delta_range": [min(all_deltas), max(all_deltas)] if all_deltas else [None, None],
    }


def _write_findings(summary, verdict) -> None:
    def f(v, pct=False, places=3):
        if v is None:
            return "—"
        return f"{v*100:.2f}%" if pct else f"{v:+.3f}" if places == 3 and isinstance(v, float) else f"{v:.{places}f}"

    rows = []
    rows.append("| Variant | Bands (VIX) | Cash pcts | 30yr Sharpe | 30yr MaxDD | W6 Sharpe | W6 MaxDD | Δ30yr | ΔW6 | within ±0.15 |")
    rows.append("|---|---|---|---:|---:|---:|---:|---:|---:|:---:|")
    for label, bands, pcts in VARIANTS:
        r = summary["results"].get(label, {})
        m30 = r.get("30yr", {}).get("metrics", {})
        m6 = r.get("W6", {}).get("metrics", {})
        if label == "V_BASE":
            d30 = d6 = None
            within = "base"
        else:
            row = next((x for x in verdict["perturbation_deltas"] if x["label"] == label), {})
            d30 = row.get("delta_30yr")
            d6 = row.get("delta_w6")
            within = "✅" if row.get("within_tol") else "❌"
        bandstr = "/".join(str(x) for x in bands)
        pctstr = "/".join(f"{int(p*100)}" for p in pcts)
        s30 = m30.get("sharpe")
        sw6 = m6.get("sharpe")
        rows.append(
            f"| **{label}** | {bandstr} | {pctstr} "
            f"| {('%.3f' % s30) if s30 is not None else '—'} "
            f"| {('%.2f%%' % (m30.get('max_drawdown',0)*100)) if m30.get('max_drawdown') is not None else '—'} "
            f"| {('%.3f' % sw6) if sw6 is not None else '—'} "
            f"| {('%.2f%%' % (m6.get('max_drawdown',0)*100)) if m6.get('max_drawdown') is not None else '—'} "
            f"| {('%+.3f' % d30) if d30 is not None else '—'} "
            f"| {('%+.3f' % d6) if d6 is not None else '—'} "
            f"| {within} |"
        )
    table = "\n".join(rows)

    dr = verdict["delta_range"]
    dr_str = f"{dr[0]:+.3f} to {dr[1]:+.3f}" if dr[0] is not None else "n/a"

    sens_text = ""
    if verdict["sensitive_variants"]:
        sens_text = "\n**Fragile perturbations (outside ±0.15):**\n\n"
        for s in verdict["sensitive_variants"]:
            sens_text += (f"- {s['label']}: Δ30yr={s['delta_30yr']:+.3f}, "
                          f"ΔW6={s['delta_w6']:+.3f}\n")
    else:
        sens_text = ("\nNo perturbation moved Sharpe by more than ±0.15 on either "
                     "window — the bands are not on a knife-edge.\n")

    md = f"""# exp204 — Cash-buffer band-boundary sensitivity

**Generated**: {summary['generated']}
**Universe** ({summary['universe_size']}): {", ".join(summary['universe'])}
**Cost regime**: regime_conditioned (exp141 table) + 3bps slippage + 5bps spread
**Method**: V4 graduated overlay, full strategy, monkeypatched parametrized bands.

## VERDICT: **{verdict['verdict']}**

Perturbation Sharpe-delta range across all variants/windows: **{dr_str}**
(tolerance for ROBUST = ±{verdict['tolerance']} on BOTH windows).
{sens_text}
Base (production 14/18/22/30) Sharpe: 30yr={verdict['base_sharpe_30yr']:.3f}, W6={verdict['base_sharpe_w6']:.3f}.

## Hypothesis

If the +0.40 30yr Sharpe lift only survives at EXACTLY 14/18/22/30, the V4 bands
are overfit. A robust risk-management overlay should tolerate ±2 VIX shifts and
moderate re-spacing without the Sharpe collapsing.

## Results

{table}

## Interpretation

- **V_SHIFT_DOWN2 / V_SHIFT_UP2** move every boundary ±2 VIX. If Sharpe holds,
  the lift is a property of *graduated de-risking into rising VIX*, not the exact
  knot locations.
- **V_WIDER / V_NARROWER_BANDS** change the spacing (how fast cash ramps). Tests
  whether the ramp slope matters more than the absolute knots.
- **V_DIFFERENT_PCTS** keeps the VIX knots but changes the sleeve sizes
  (0/20/40/70/100 vs 0/25/50/75/100). Tests sensitivity to the cash quantities.

## Caveats

- Survivorship bias: yfinance present-day-listed universe (no Enron/Lehman).
- inst_score thin pre-2013 → 30yr headline dominated by 2013-2025.
- Same-day VIX timing in the overlay (mild look-ahead; mirrors production).
- Single-window (W6) Sharpes are regime-specific, not stable forward properties;
  the robustness claim rests on deltas being small, not the absolute levels.

## Files

- output/exp204_findings.md
- output/exp204_results.json
- exp204_band_sensitivity.py
"""
    (OUT / "exp204_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp204_findings.md")


def main() -> int:
    log.info("=== exp204 band-boundary sensitivity ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp204",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "windows": WINDOWS,
        "tolerance": ROBUST_TOL,
        "variants": [v[0] for v in VARIANTS],
        "results": {},
    }

    for label, bands, pcts in VARIANTS:
        per = {}
        for window in ("30yr", "W6"):
            per[window] = _run_one(label, bands, pcts, window, universe)
        summary["results"][label] = per
        _save(summary)
        s30 = per["30yr"].get("metrics", {}).get("sharpe")
        s6 = per["W6"].get("metrics", {}).get("sharpe")
        s30s = f"{s30:.2f}" if s30 is not None else "FAIL"
        s6s = f"{s6:.2f}" if s6 is not None else "FAIL"
        _git_commit(f"exp204 partial: {label} 30yr Sharpe {s30s} / W6 {s6s}")

    verdict = _verdict(summary)
    summary["final_verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)

    dr = verdict["delta_range"]
    dr_str = f"{dr[0]:+.2f} to {dr[1]:+.2f}" if dr[0] is not None else "n/a"
    _git_commit(f"exp204 cash-buffer band sensitivity: {verdict['verdict']} — "
                f"perturbation range Sharpe {dr_str}")

    print("\n=== exp204 headline ===")
    for label, _b, _p in VARIANTS:
        print(f"  {label:18s}  30yr={_sharpe(summary, label, '30yr')}  "
              f"W6={_sharpe(summary, label, 'W6')}")
    print(f"VERDICT: {verdict['verdict']}  (delta range {dr_str})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
