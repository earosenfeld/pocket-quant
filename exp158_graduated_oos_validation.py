"""exp158 — OOS validation of exp155 winner (v3_4_graduated cash buffer).

Per reliability-first directive: exp155 declared v3_4_graduated as winner on
the 1995-2025 walk-forward window (30yr Sharpe 1.40 vs baseline 1.00, W6
Sharpe 2.36 vs 2.11). This script tests the variant on TWO held-out windows
against the vix_only baseline to determine deploy-or-don't.

Windows:
  W3       : 2019-04-01 → 2022-04-01 (canonical OOS window)
  pre_covid: 2010-01-01 → 2018-12-31 (long pre-COVID era)

Decision rules:
  SURVIVES  : graduated Sharpe >= baseline + 0.10 on BOTH windows
  PARTIAL   : beats on one, within +/-0.10 on the other
  KILL      : graduated < baseline on either window

Universe is identical to exp155 (cached).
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
log = logging.getLogger("exp158")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

WINDOWS = {
    "W3":         ("2019-04-01", "2022-04-01"),
    "pre_covid":  ("2010-01-01", "2018-12-31"),
}

VARIANTS = [
    ("baseline_vix_only", "vix_only"),
    ("v3_4_graduated",    "graduated"),
]

DEPLOY_DELTA = 0.10  # Sharpe lift required to "SURVIVE"


def _load_universe() -> list[str]:
    cache = OUT / "exp155_universe_cache.json"
    if cache.exists():
        try:
            kept = json.loads(cache.read_text())
            if isinstance(kept, list) and len(kept) >= 5:
                log.info("Universe cache hit (%d tickers)", len(kept))
                return kept
        except Exception:
            pass
    # Fallback: use the exp155 candidate list as-is (W3 + 2010 windows have plenty of yfinance coverage)
    fallback = [
        "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
        "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
        "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
    ]
    log.warning("No universe cache — using full fallback list (%d)", len(fallback))
    return fallback


def _band_distribution(vix_aligned: pd.Series) -> dict:
    """Compute pct of days in each graduated VIX band."""
    bands = {"<14": 0.0, "14-18": 0.0, "18-22": 0.0, "22-30": 0.0, ">30": 0.0}
    if vix_aligned is None or vix_aligned.empty:
        return bands
    v = vix_aligned.dropna()
    if v.empty:
        return bands
    n = len(v)
    bands["<14"]    = round(float((v < 14).mean()) * 100, 2)
    bands["14-18"]  = round(float(((v >= 14) & (v < 18)).mean()) * 100, 2)
    bands["18-22"]  = round(float(((v >= 18) & (v < 22)).mean()) * 100, 2)
    bands["22-30"]  = round(float(((v >= 22) & (v < 30)).mean()) * 100, 2)
    bands[">30"]    = round(float((v >= 30).mean()) * 100, 2)
    return bands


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
            label=f"exp158_{label}_{window}",
        )
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)

        # VIX band distribution
        try:
            vix_df = yf.Ticker("^VIX").history(start=start, end=end, auto_adjust=True)
            vix_s = vix_df["Close"]
            vix_s.index = pd.DatetimeIndex(vix_s.index).tz_localize(None)
            vix_aligned = vix_s.reindex(eq.index).ffill()
            m["vix_band_pct"] = _band_distribution(vix_aligned)

            from strategy_backtest import _compute_cash_buffer_weights
            beta_stub = pd.Series(1.0, index=eq.index)
            _cw, trig = _compute_cash_buffer_weights(vix_aligned, beta_stub, cfg)
            m["pct_days_buffer_active"] = round(float(trig.mean()) * 100, 2)
        except Exception as e:
            log.warning("vix band compute failed: %s", e)
            m["vix_band_pct"] = None
            m["pct_days_buffer_active"] = None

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


def _save(summary: dict) -> None:
    (OUT / "exp158_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _verdict(summary: dict) -> dict:
    """Apply decision rules across both OOS windows."""
    out = {"per_window": {}}
    survives = True
    inconclusive = False
    kill = False
    deltas = []
    for window in WINDOWS:
        base = summary["results"]["baseline_vix_only"].get(window, {}).get("metrics", {})
        grad = summary["results"]["v3_4_graduated"].get(window, {}).get("metrics", {})
        bs = base.get("sharpe")
        gs = grad.get("sharpe")
        if bs is None or gs is None:
            out["per_window"][window] = {"status": "missing"}
            survives = False
            continue
        delta = gs - bs
        deltas.append((window, delta))
        if delta < 0:
            kill = True
            survives = False
        elif delta < DEPLOY_DELTA:
            inconclusive = True
            survives = False
        out["per_window"][window] = {
            "baseline_sharpe": bs,
            "graduated_sharpe": gs,
            "delta_sharpe": round(delta, 3),
            "baseline_cagr": base.get("cagr"),
            "graduated_cagr": grad.get("cagr"),
            "baseline_maxdd": base.get("max_drawdown"),
            "graduated_maxdd": grad.get("max_drawdown"),
        }
    if kill:
        verdict = "KILL"
        reason = "graduated < baseline on at least one window"
    elif survives:
        verdict = "SURVIVES"
        reason = f"graduated >= baseline + {DEPLOY_DELTA} on BOTH windows"
    elif inconclusive:
        verdict = "INCONCLUSIVE"
        reason = f"graduated within +/-{DEPLOY_DELTA} of baseline on at least one window"
    else:
        verdict = "UNKNOWN"
        reason = "incomplete data"
    out["verdict"] = verdict
    out["reason"] = reason
    out["deltas"] = deltas
    return out


def _write_findings(summary: dict, verdict: dict) -> None:
    md = [
        "# exp158 — OOS validation of v3_4_graduated cash buffer",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Universe** ({summary['universe_size']}): {', '.join(summary['universe'])}",
        f"**Cost regime**: regime_conditioned + 3bps slippage + 5bps spread",
        f"**Deploy threshold**: graduated Sharpe must beat baseline by ≥ {DEPLOY_DELTA} on BOTH windows",
        "",
        "## Context",
        "",
        "exp155 (commit 573b4d1) shipped 6 cash-buffer variants over 1995-2025 walk-forward.",
        "Winner: **v3_4_graduated** at 30yr Sharpe 1.40 vs V3 baseline 1.00 (W6 2.36 vs 2.11).",
        "Per reliability-first standard, an in-sample winner needs OOS validation on a",
        "different window before being promoted. Precedent: 5/5 prior similar tests failed",
        "OOS (exp142 5/13 W6 winners killed; exp152 1/1 free-data signal killed).",
        "",
        "## Results",
        "",
        "| Window | Variant | Sharpe | CAGR | MaxDD | Calmar | %days buffer | SPY beats |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for window in WINDOWS:
        for label, _mode in VARIANTS:
            r = summary["results"][label].get(window, {})
            if r.get("status") != "ok":
                md.append(f"| {window} | {label} | FAIL | — | — | — | — | — |")
                continue
            m = r["metrics"]
            md.append(
                f"| {window} | {label} "
                f"| {m.get('sharpe', 0):.2f} "
                f"| {m.get('cagr', 0)*100:.2f}% "
                f"| {m.get('max_drawdown', 0)*100:.2f}% "
                f"| {m.get('calmar')} "
                f"| {m.get('pct_days_buffer_active')}% "
                f"| {m.get('spy_beat_years')}/{m.get('total_years_compared')} |"
            )
    md += [
        "",
        "## Per-window deltas",
        "",
        "| Window | Baseline Sharpe | Graduated Sharpe | Δ Sharpe |",
        "|---|---:|---:|---:|",
    ]
    for window, info in verdict["per_window"].items():
        if info.get("status") == "missing":
            md.append(f"| {window} | — | — | MISSING |")
        else:
            md.append(
                f"| {window} | {info['baseline_sharpe']:.2f} "
                f"| {info['graduated_sharpe']:.2f} "
                f"| {info['delta_sharpe']:+.2f} |"
            )
    md += [
        "",
        "## VIX band distribution",
        "",
    ]
    for window in WINDOWS:
        r = summary["results"]["v3_4_graduated"].get(window, {})
        m = r.get("metrics", {}) if r.get("status") == "ok" else {}
        bands = m.get("vix_band_pct") or {}
        md.append(f"### {window}")
        if not bands:
            md.append("- (vix band data unavailable)")
        else:
            for k, v in bands.items():
                md.append(f"- VIX {k}: {v}%")
        md.append("")

    md += [
        "## Verdict",
        "",
        f"### **{verdict['verdict']}**",
        "",
        f"{verdict['reason']}",
        "",
    ]
    if verdict["verdict"] == "SURVIVES":
        md.append("- Deploy: flip default `cash_buffer_mode` from `vix_only` to `graduated` in `BacktestConfig`.")
        md.append("- See `exp158_v4_deployment_plan.md` for promotion checklist.")
    elif verdict["verdict"] == "KILL":
        md.append("- Do NOT deploy. Keep 30yr aggregate Sharpe at ~1.00 baseline.")
        md.append("- Adds to the OOS kill list (6/6 free-data refinements now killed OOS).")
    else:
        md.append("- Do NOT deploy yet. Run additional windows before promotion.")

    md += [
        "",
        "## Caveats",
        "",
        "- Universe is yfinance-only (survivorship-biased; no failed firms).",
        "- pre_covid window has weaker inst_score coverage (<2013 13F thin).",
        "- W3 spans COVID crash + 2022 selloff (regime-rich; favorable to vol-aware overlays).",
        "",
    ]
    (OUT / "exp158_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp158_findings.md")


def _write_deployment_plan(summary: dict, verdict: dict) -> None:
    md = [
        "# V4 Deployment Plan — graduated cash-buffer promotion",
        "",
        f"**Generated**: {summary['generated']}",
        "",
        "## Trigger",
        "",
        "exp158 OOS validation passed: v3_4_graduated beat vix_only baseline by ≥0.10 Sharpe",
        "on BOTH W3 (2019-04→2022-04) AND pre_covid (2010-2018) windows.",
        "",
        "## Code changes",
        "",
        "### 1. `strategy_backtest.py` — flip default mode",
        "",
        "```python",
        "# in BacktestConfig dataclass",
        "cash_buffer_mode: str = \"graduated\"   # was \"vix_only\"",
        "```",
        "",
        "### 2. `runner.py` — confirm production config inherits new default",
        "",
        "Search for explicit `cash_buffer_mode=` overrides in runner.py / config.yaml.",
        "If any pin `vix_only`, remove the override so they pick up the new default.",
        "",
        "### 3. Dashboard cash-buffer status indicator",
        "",
        "Current indicator is binary (BUFFER ON / OFF at VIX>18).",
        "Graduated mode has 5 bands; update the dashboard tile:",
        "",
        "| VIX band | Cash sleeve % | Indicator color |",
        "|---|---:|---|",
        "| < 14 | 0% | green |",
        "| 14-18 | 25% | green-yellow |",
        "| 18-22 | 50% | yellow |",
        "| 22-30 | 75% | orange |",
        "| > 30 | 100% | red |",
        "",
        "File to edit: `signal_dashboard.py` — search for the V3 cash-buffer status block",
        "(grep for `cash_buffer` or `VIX>18`).",
        "",
        "### 4. CLAUDE.md V4 section",
        "",
        "Add a `## Strategy V4 Promotion` block under the V3 block. Headline metrics from",
        "this experiment (W3 + pre_covid OOS Sharpe deltas). Note that the 30yr aggregate",
        "still anchors at the exp155 number (1.40 Sharpe).",
        "",
        "## Verification",
        "",
        "- `pytest tests/test_cash_buffer_modes.py -q`  — confirms graduated trigger logic still passes",
        "- Spot-run: `python runner.py --mode signal --dry-run` — confirm no crash on default change",
        "- Dashboard smoke: load Streamlit, verify new band indicator renders",
        "",
        "## Rollback",
        "",
        "If live behavior regresses, revert default to `vix_only` in `BacktestConfig`.",
        "No state migration needed (overlay is post-loop, no persisted state).",
        "",
    ]
    (OUT / "exp158_v4_deployment_plan.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp158_v4_deployment_plan.md")


def main() -> int:
    log.info("=== exp158 graduated OOS validation ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp158",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "variants": [v[0] for v in VARIANTS],
        "windows": WINDOWS,
        "deploy_delta_threshold": DEPLOY_DELTA,
        "results": {label: {} for label, _ in VARIANTS},
    }

    # Run W3 first (cheapest, canonical OOS), commit, then pre_covid.
    for window in ("W3", "pre_covid"):
        for label, mode in VARIANTS:
            summary["results"][label][window] = _run_one(label, mode, window, universe)
        _save(summary)
        bs = summary["results"]["baseline_vix_only"][window].get("metrics", {}).get("sharpe")
        gs = summary["results"]["v3_4_graduated"][window].get("metrics", {}).get("sharpe")
        bss = f"{bs:.2f}" if bs is not None else "FAIL"
        gss = f"{gs:.2f}" if gs is not None else "FAIL"
        _git_commit(f"exp158 partial: {window} baseline {bss} / graduated {gss}")

    verdict = _verdict(summary)
    summary["verdict"] = verdict
    _save(summary)
    _write_findings(summary, verdict)
    if verdict["verdict"] == "SURVIVES":
        _write_deployment_plan(summary, verdict)

    # Final commit with verdict summary
    w3 = verdict["per_window"].get("W3", {})
    pc = verdict["per_window"].get("pre_covid", {})
    w3_str = (f"W3 grad {w3.get('graduated_sharpe', 0):.2f} vs base {w3.get('baseline_sharpe', 0):.2f}"
              if "graduated_sharpe" in w3 else "W3 FAIL")
    pc_str = (f"pre_covid grad {pc.get('graduated_sharpe', 0):.2f} vs base {pc.get('baseline_sharpe', 0):.2f}"
              if "graduated_sharpe" in pc else "pre_covid FAIL")
    _git_commit(f"exp158 v3.4 graduated OOS validation: {w3_str} | {pc_str} — verdict {verdict['verdict']}")

    print("\n=== exp158 headline ===")
    for window in WINDOWS:
        info = verdict["per_window"].get(window, {})
        print(f"  {window}: base={info.get('baseline_sharpe')}  grad={info.get('graduated_sharpe')}  Δ={info.get('delta_sharpe')}")
    print(f"Verdict: {verdict['verdict']} — {verdict['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
