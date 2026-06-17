"""exp250 — VIX term-structure enhancement to the V4 graduated cash-buffer.

The V4 cash-buffer (our biggest WIN — 30yr Sharpe 1.40) triggers on SPOT VIX bands.
VIX term structure (VIX/VIX3M: contango <1 vs backwardation >1) is a documented
acute-stress signal. Test whether adding it improves the cash-buffer.

Variants (all layered on the graduated bands):
  V4_BASELINE   : cash_buffer_mode="graduated"            (current production default)
  V4_TS_CONFIRM : cash_buffer_mode="graduated_ts_confirm" (engage only when backwardated)
  V4_TS_EARLY   : cash_buffer_mode="graduated_ts_early"   (bump a band higher on backwardation)
  V4_TS_BLEND   : cash_buffer_mode="graduated_ts_blend"   (cash% = band * ts_mult)

Sweep windows: 30yr aggregate (1995-2025) + W6 (2022-04→2025-04).
OOS validation: W3 (2019-04→2022-04) + pre_covid (2010-01→2018-12).

VIX3M (^VIX3M) history starts 2006-07-17; pre-2006 dates have no term-structure
signal and the modes degrade gracefully to plain graduated. The 30yr headline is
dominated by 2013-2025 (inst_score coverage), so this limit is acceptable.

Mirrors exp155/exp158 harness. Costs: regime_conditioned + 3bps slip + 5bps spread.
Checkpoints + git commit per variant.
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

from strategy_backtest import (  # noqa: E402
    BacktestConfig,
    run_strategy_backtest,
    _compute_cash_buffer_weights,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp250")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# Same long-history universe as exp155/exp158 (survivorship-biased)
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

VARIANTS = [
    ("V4_BASELINE", "graduated"),
    ("V4_TS_CONFIRM", "graduated_ts_confirm"),
    ("V4_TS_EARLY", "graduated_ts_early"),
    ("V4_TS_BLEND", "graduated_ts_blend"),
]

WINDOWS = {
    "30yr": ("1995-01-01", "2025-12-31"),
    "W6":   ("2022-04-01", "2025-04-01"),
}
OOS_WINDOWS = {
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
}

# Crisis windows for per-crisis protection behavior (all post-2006 → VIX3M covered)
CRISES = {
    "GFC_2008":  ("2008-08-01", "2009-03-31"),
    "COVID_2020": ("2020-02-01", "2020-04-30"),
    "2022_bear": ("2022-01-01", "2022-10-31"),
}

_VIX_CACHE: dict = {}


def _get_vix(start: str, end: str) -> pd.Series | None:
    key = (start, end)
    if key in _VIX_CACHE:
        return _VIX_CACHE[key]
    for delay in (0, 30, 60):
        if delay:
            time.sleep(delay)
        try:
            df = yf.Ticker("^VIX").history(start=start, end=end, auto_adjust=True)
            if df is None or df.empty:
                continue
            s = df["Close"].copy()
            s.index = pd.DatetimeIndex(s.index).tz_localize(None)
            _VIX_CACHE[key] = s
            return s
        except Exception as e:
            log.warning("VIX fetch attempt failed (delay=%ds): %s", delay, e)
    _VIX_CACHE[key] = None
    return None


def _max_drawdown(eq: pd.Series) -> float:
    if eq is None or len(eq) < 2:
        return 0.0
    peak = eq.cummax()
    dd = (eq / peak - 1.0)
    return float(dd.min())


def _run_one(label: str, mode: str, window: str, start: str, end: str) -> dict:
    log.info("=== %s [%s] (mode=%s, %s→%s) ===", label, window, mode, start, end)
    t0 = time.time()
    try:
        cfg = BacktestConfig(
            start_date=start,
            end_date=end,
            universe=UNIVERSE,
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
            label=f"exp250_{label}_{window}",
        )
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve.copy()
        # Normalize equity-curve index to tz-naive (run_strategy_backtest returns tz-aware)
        eq.index = pd.DatetimeIndex(eq.index)
        if eq.index.tz is not None:
            eq.index = eq.index.tz_localize(None)
        m = dict(result.metrics)

        # Cash-engagement diagnostics + crisis behavior (compute on real VIX series)
        crisis = {}
        pct_days_cash = None
        mean_cash = None
        vix_s = _get_vix(start, end)
        if vix_s is not None:
            vix_aligned = vix_s.reindex(eq.index).ffill()
            beta_stub = pd.Series(1.0, index=eq.index)
            cw, trig = _compute_cash_buffer_weights(vix_aligned, beta_stub, cfg)
            pct_days_cash = round(float(trig.mean()) * 100, 2)
            mean_cash = round(float(cw.mean()) * 100, 2)
            # Per-crisis: equity DD + cash engagement timing within window
            for cname, (cs, ce) in CRISES.items():
                cs_t, ce_t = pd.Timestamp(cs), pd.Timestamp(ce)
                if not (eq.index[0] <= cs_t and eq.index[-1] >= ce_t):
                    continue
                seg_eq = eq[(eq.index >= cs_t) & (eq.index <= ce_t)]
                seg_cw = cw[(cw.index >= cs_t) & (cw.index <= ce_t)]
                if len(seg_eq) < 2:
                    continue
                # first day cash sleeve >= 25% engaged
                engaged = seg_cw[seg_cw >= 0.25]
                first_engage = str(engaged.index[0].date()) if len(engaged) else None
                crisis[cname] = {
                    "max_dd_pct": round(_max_drawdown(seg_eq) * 100, 2),
                    "peak_cash_pct": round(float(seg_cw.max()) * 100, 2),
                    "mean_cash_pct": round(float(seg_cw.mean()) * 100, 2),
                    "first_engage_date": first_engage,
                }
        m["pct_days_in_cash"] = pct_days_cash
        m["mean_cash_pct"] = mean_cash
        m["crisis"] = crisis

        max_dd = m.get("max_drawdown", 0)
        cagr = m.get("cagr", 0)
        try:
            m["calmar"] = round(cagr / abs(max_dd), 3) if max_dd else None
        except Exception:
            m["calmar"] = None

        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.2f CAGR=%.2f%% MaxDD=%.2f%% meanCash=%s%% (%.0fs)",
                 label, window, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100,
                 mean_cash, m["elapsed_sec"])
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


def _save(summary: dict) -> None:
    (OUT / "exp250_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _sharpe(summary, label, window):
    return (summary["results"].get(label, {}).get(window, {})
            .get("metrics", {}).get("sharpe"))


def main() -> int:
    log.info("=== exp250 VIX term-structure cash-buffer ===")
    summary = {
        "experiment": "exp250",
        "generated": datetime.now().isoformat(),
        "universe": UNIVERSE,
        "universe_size": len(UNIVERSE),
        "variants": [v[0] for v in VARIANTS],
        "windows": WINDOWS,
        "oos_windows": OOS_WINDOWS,
        "crises": CRISES,
        "vix3m_note": "^VIX3M starts 2006-07-17; pre-2006 has no term-structure signal "
                      "(modes degrade to plain graduated). 30yr headline dominated by 2013-2025.",
        "results": {},
    }

    # ── Main sweep: 4 variants × {30yr, W6} ──
    for label, mode in VARIANTS:
        per = {}
        for window, (s, e) in WINDOWS.items():
            per[window] = _run_one(label, mode, window, s, e)
        summary["results"][label] = per
        _save(summary)
        s30 = _sharpe(summary, label, "30yr")
        s6 = _sharpe(summary, label, "W6")
        s30s = f"{s30:.2f}" if s30 is not None else "FAIL"
        s6s = f"{s6:.2f}" if s6 is not None else "FAIL"
        _git_commit(f"exp250 partial: {label} 30yr Sharpe {s30s} / W6 {s6s}")

    # ── Pick best TS variant by 30yr Sharpe (must also not regress W6 badly) ──
    b30 = _sharpe(summary, "V4_BASELINE", "30yr")
    bw6 = _sharpe(summary, "V4_BASELINE", "W6")
    cand = []
    for label, _m in VARIANTS:
        if label == "V4_BASELINE":
            continue
        s30 = _sharpe(summary, label, "30yr")
        s6 = _sharpe(summary, label, "W6")
        if s30 is None:
            continue
        cand.append({"label": label, "s30": s30, "s6": s6,
                     "d30": (s30 - b30) if b30 is not None else None,
                     "d6": (s6 - bw6) if (s6 is not None and bw6 is not None) else None})
    cand.sort(key=lambda c: c["s30"], reverse=True)
    summary["sweep_candidates"] = cand
    summary["baseline_30yr_sharpe"] = b30
    summary["baseline_w6_sharpe"] = bw6

    best = cand[0] if cand else None

    # ── OOS validate the best TS variant (and baseline for comparison) ──
    oos = {}
    if best and best["s30"] is not None and b30 is not None and best["s30"] > b30:
        best_mode = dict(VARIANTS)[best["label"]]
        for win_label, (s, e) in OOS_WINDOWS.items():
            oos[win_label] = {
                "V4_BASELINE": _run_one("V4_BASELINE", "graduated", win_label, s, e),
                best["label"]: _run_one(best["label"], best_mode, win_label, s, e),
            }
            _save(summary | {"oos": oos})
    summary["oos"] = oos

    # ── Verdict ──
    verdict = _verdict(summary, best, b30, oos)
    summary["verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)

    # Final commit
    w = verdict.get("winner") or "none"
    bs = f"{b30:.2f}" if b30 is not None else "n/a"
    if w != "none":
        ws = verdict["winner_30yr_sharpe"]
        oy = verdict.get("oos_summary", "")
        _git_commit(f"exp250 VIX term-structure cash-buffer: winner {w} "
                    f"30yr Sharpe {ws:.2f} vs V4 {bs}, OOS {oy} — SHIP")
    else:
        _git_commit(f"exp250 VIX term-structure cash-buffer: no variant beats V4 "
                    f"baseline {bs} on 30yr+OOS — NO-SHIP")

    print("\n=== exp250 headline ===")
    print(f"  V4_BASELINE (graduated)  30yr={b30}  W6={bw6}")
    for c in cand:
        print(f"  {c['label']:18s}  30yr={round(c['s30'],3) if c['s30'] is not None else 'FAIL'}  "
              f"W6={round(c['s6'],3) if c['s6'] is not None else 'FAIL'}  d30={c['d30']}")
    print(f"VERDICT: {verdict.get('decision')} — winner={w}")
    return 0


def _verdict(summary, best, b30, oos) -> dict:
    """SHIP iff best TS variant beats baseline on 30yr AND on BOTH OOS windows."""
    if not best or best["s30"] is None or b30 is None:
        return {"decision": "NO-SHIP", "winner": None,
                "reason": "no usable TS candidate / baseline"}
    if best["s30"] <= b30:
        return {"decision": "NO-SHIP", "winner": None,
                "reason": f"best TS variant {best['label']} 30yr Sharpe {best['s30']:.3f} "
                          f"<= V4 baseline {b30:.3f}",
                "best_candidate": best}
    # Check OOS
    oos_pass = True
    oos_detail = {}
    for win_label in OOS_WINDOWS:
        bw = (oos.get(win_label, {}).get("V4_BASELINE", {})
              .get("metrics", {}).get("sharpe"))
        cw = (oos.get(win_label, {}).get(best["label"], {})
              .get("metrics", {}).get("sharpe"))
        d = (cw - bw) if (cw is not None and bw is not None) else None
        oos_detail[win_label] = {"baseline": bw, "candidate": cw, "delta": d}
        if d is None or d < 0:
            oos_pass = False
    oos_summary = "; ".join(
        f"{k} {v['candidate']:.2f}v{v['baseline']:.2f}"
        for k, v in oos_detail.items()
        if v["candidate"] is not None and v["baseline"] is not None
    )
    if oos_pass:
        return {"decision": "SHIP", "winner": best["label"],
                "winner_30yr_sharpe": best["s30"],
                "baseline_30yr_sharpe": b30,
                "delta_30yr": best["s30"] - b30,
                "oos_detail": oos_detail, "oos_summary": oos_summary,
                "reason": "beats V4 baseline on 30yr AND both OOS windows"}
    return {"decision": "NO-SHIP", "winner": None,
            "best_candidate": best,
            "winner_30yr_sharpe": best["s30"],
            "oos_detail": oos_detail, "oos_summary": oos_summary,
            "reason": "best TS variant wins 30yr but fails OOS (≥1 window regresses)"}


def _write_findings(summary: dict, verdict: dict) -> None:
    def _f(v, pct=False, p=2):
        if v is None:
            return "—"
        return f"{v*100:.{p}f}%" if pct else f"{v:.{p}f}"

    rows = ["| Variant | 30yr Sharpe | 30yr CAGR | 30yr MaxDD | 30yr Calmar | 30yr meanCash | W6 Sharpe | W6 CAGR | W6 MaxDD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, _m in VARIANTS:
        m30 = summary["results"].get(label, {}).get("30yr", {}).get("metrics", {})
        m6 = summary["results"].get(label, {}).get("W6", {}).get("metrics", {})
        rows.append(
            f"| **{label}** | {_f(m30.get('sharpe'))} | {_f(m30.get('cagr'), pct=True)} "
            f"| {_f(m30.get('max_drawdown'), pct=True)} | {_f(m30.get('calmar'))} "
            f"| {m30.get('mean_cash_pct')}% | {_f(m6.get('sharpe'))} "
            f"| {_f(m6.get('cagr'), pct=True)} | {_f(m6.get('max_drawdown'), pct=True)} |")
    table = "\n".join(rows)

    # Crisis table (from 30yr run)
    crows = ["| Variant | Crisis | MaxDD | peak cash | mean cash | first engage |",
             "|---|---|---:|---:|---:|---|"]
    for label, _m in VARIANTS:
        cr = summary["results"].get(label, {}).get("30yr", {}).get("metrics", {}).get("crisis", {})
        for cname in CRISES:
            c = cr.get(cname)
            if not c:
                continue
            crows.append(f"| {label} | {cname} | {c['max_dd_pct']}% | {c['peak_cash_pct']}% "
                         f"| {c['mean_cash_pct']}% | {c.get('first_engage_date') or '—'} |")
    crisis_table = "\n".join(crows)

    # OOS table
    orows = ["| Window | Baseline Sharpe | Candidate Sharpe | Δ |", "|---|---:|---:|---:|"]
    for win_label in OOS_WINDOWS:
        d = verdict.get("oos_detail", {}).get(win_label, {})
        if not d:
            continue
        delta = d.get("delta")
        orows.append(f"| {win_label} | {_f(d.get('baseline'))} | {_f(d.get('candidate'))} "
                     f"| {('%+.2f' % delta) if delta is not None else '—'} |")
    oos_table = "\n".join(orows) if len(orows) > 2 else "_(OOS not run — best TS variant did not beat baseline on 30yr)_"

    decision = verdict.get("decision", "NO-SHIP")
    md = f"""# exp250 — VIX term-structure enhancement to V4 graduated cash-buffer

**Generated**: {summary['generated']}
**Universe** ({summary['universe_size']}): {", ".join(summary['universe'])}
**Cost regime**: regime_conditioned + 3bps slippage + 5bps spread
**VIX3M note**: {summary['vix3m_note']}

## Hypothesis

The V4 cash-buffer (30yr Sharpe 1.40 — our biggest WIN) engages on SPOT VIX bands.
VIX term structure (VIX/VIX3M: contango <1, backwardation >1) is a documented
acute-stress signal — backwardation flags real stress better than spot alone.
Test whether adding it improves the defensive overlay (free data only: ^VIX3M).

## Variants

- **V4_BASELINE** — graduated spot-VIX bands (current production default).
- **V4_TS_CONFIRM** — engage cash only when band triggers AND backwardated (ts > 1.0) — more selective, less false-positive cash.
- **V4_TS_EARLY** — bump one band higher when backwardation appears (ts > 0.95) — catch stress sooner.
- **V4_TS_BLEND** — cash% = graduated(VIX) × ts_mult (ts_mult scales 0.5→1.5 across contango→backwardation).

## Results — main sweep (30yr + W6)

{table}

## Per-crisis protection (from 30yr equity curve; all 3 crises post-2006 → VIX3M covered)

{crisis_table}

## OOS validation

{oos_table}

## Verdict

### **{decision}**

Reason: {verdict.get('reason', '—')}
"""
    if verdict.get("winner"):
        md += (f"\n- **Winner: {verdict['winner']}** — 30yr Sharpe "
               f"{verdict['winner_30yr_sharpe']:.3f} (Δ {verdict.get('delta_30yr', 0):+.3f} vs V4 "
               f"{verdict.get('baseline_30yr_sharpe', float('nan')):.3f})\n"
               f"- OOS: {verdict.get('oos_summary', '—')}\n"
               f"- Deploy: flip default `cash_buffer_mode` to `{dict(VARIANTS)[verdict['winner']]}`.\n")
    else:
        bc = verdict.get("best_candidate")
        if bc:
            md += (f"\n- Best TS variant: **{bc['label']}** 30yr Sharpe {bc['s30']:.3f} "
                   f"(Δ {bc['d30']:+.3f} vs baseline) — insufficient.\n")
        md += "- Keep V4 production default (`graduated`) unchanged.\n"

    md += f"""
## Reliability-first standard

Per memory `feedback_reliability_first_research`: SHIP only if the best TS variant
beats the V4 baseline on **30yr AND both OOS windows** (W3 + pre_covid). Single-window
or in-sample-only wins are treated as overfit and rejected.

## Caveats

- **VIX3M coverage**: ^VIX3M starts 2006-07-17. Pre-2006 dates lack the term-structure
  signal; all TS modes degrade to plain `graduated` there (CONFIRM defaults to engage,
  EARLY/BLEND default to neutral). 30yr headline is dominated by 2013-2025 regardless.
- **Survivorship bias**: yfinance universe is present-day-listed only (no Lehman/Enron).
- **inst_score pre-2013**: 13F coverage thin pre-2013.
- **Overlay = post-loop**: all modes share the post-simulation overlay path (mirrors V3/V4).

## Files

- `output/exp250_results.json` — full metric blob (incl. per-crisis + OOS)
- `exp250_vix_term_structure.py` — this experiment
- `strategy_backtest.py` — added `_fetch_vix3m_historical`, `_vix_term_structure_ratio`,
  `_graduated_cash_w_from_vix`, and modes `graduated_ts_{{confirm,early,blend}}`.
"""
    (OUT / "exp250_findings.md").write_text(md, encoding="utf-8")
    log.info("Wrote %s", OUT / "exp250_findings.md")


if __name__ == "__main__":
    sys.exit(main())
