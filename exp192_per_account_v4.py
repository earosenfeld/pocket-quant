"""exp192 — Per-account V4 parameter tuning.

Question: does tuning V4 (graduated cash-buffer bands + position size) PER ACCOUNT
ARCHETYPE beat applying one-size-fits-all V4 (moderate defaults) to every account?

The system runs 5 accounts with different mandates:
  roth_ira      $7,000   aggressive  -> AGGRESSIVE archetype
  rollover_ira  $50,000  moderate    -> MODERATE   archetype
  inherited_ira $10,000   conservative-> CONSERVATIVE archetype
  brokerage     $20,000  aggressive  -> AGGRESSIVE archetype
  sofi_invest   $15,000  aggressive  -> AGGRESSIVE archetype

Archetypes (V4 graduated cash-buffer bands + sizing):
  AGGRESSIVE   : bands start HIGH VIX (less cash); position_size 0.10; max_pos 16
  MODERATE     : current V4 defaults (bands start VIX 14); position_size 0.08; max_pos 16
  CONSERVATIVE : bands start LOW VIX (more cash earlier); position_size 0.06; max_pos 12

Method: the engine's graduated overlay hardcodes its VIX bands inside
strategy_backtest._compute_cash_buffer_weights. We monkeypatch that function
per archetype so the ENTIRE engine overlay path (beta, BIL, slippage) runs
exactly as production — only the band thresholds change. position_size /
max_positions are normal BacktestConfig knobs.

Blended (capital-weighted across the 5 accounts):
  matched  = w_agg*r_agg + w_mod*r_mod + w_con*r_con  (account-matched tuning)
  uniform  = r_mod                                     (everyone gets MODERATE V4)

DECISION (per reliability-first): SURVIVES if blended Sharpe improves >= 0.10
AND each archetype's risk profile is appropriate (CONSERVATIVE MaxDD <= MODERATE
MaxDD). If positive on W6 -> run W3 OOS as exp192a before any proposal.
Does NOT auto-edit universe.yaml.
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

import strategy_backtest as sbt  # noqa: E402
from strategy_backtest import BacktestConfig, run_strategy_backtest, compute_metrics  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp192")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),   # primary holdout
    "W3": ("2019-04-01", "2022-04-01"),   # OOS validation (exp192a)
}

# Archetype band sets: list of (vix_lo, cash_w). Each band applies for
# vix_lo <= VIX < next_band_lo; last band applies for VIX >= its threshold.
ARCHETYPES = {
    "AGGRESSIVE": {
        "bands": [(18, 0.25), (22, 0.50), (26, 0.75), (34, 1.00)],
        "position_size_pct": 0.10,
        "max_positions": 16,
    },
    "MODERATE": {  # current V4 production defaults
        "bands": [(14, 0.25), (18, 0.50), (22, 0.75), (30, 1.00)],
        "position_size_pct": 0.08,
        "max_positions": 16,
    },
    "CONSERVATIVE": {
        "bands": [(12, 0.25), (16, 0.50), (20, 0.75), (26, 1.00)],
        "position_size_pct": 0.06,
        "max_positions": 12,
    },
}

# Account -> archetype + capital (from universe.yaml, read-only)
ACCOUNTS = {
    "roth_ira":      ("AGGRESSIVE",   7000),
    "rollover_ira":  ("MODERATE",     50000),
    "inherited_ira": ("CONSERVATIVE", 10000),
    "brokerage":     ("AGGRESSIVE",   20000),
    "sofi_invest":   ("AGGRESSIVE",   15000),
}

DEPLOY_DELTA = 0.10
INITIAL_CAPITAL = 100_000.0

_orig_weights = sbt._compute_cash_buffer_weights


def make_graduated_weights(bands):
    """Return a drop-in _compute_cash_buffer_weights using custom graduated bands."""
    sorted_bands = sorted(bands, key=lambda x: x[0])

    def _weights(vix, beta, config):
        v = vix.fillna(0.0)
        cash_w = pd.Series(0.0, index=v.index)
        for j, (lo, w) in enumerate(sorted_bands):
            hi = sorted_bands[j + 1][0] if j + 1 < len(sorted_bands) else float("inf")
            cash_w = cash_w.mask((v >= lo) & (v < hi), w)
        trigger = (cash_w > 0).astype(bool)
        return cash_w.clip(0.0, 1.0), trigger

    return _weights


def _load_universe() -> list[str]:
    cache = OUT / "exp155_universe_cache.json"
    if cache.exists():
        try:
            kept = json.loads(cache.read_text())
            if isinstance(kept, list) and len(kept) >= 5:
                return kept
        except Exception:
            pass
    return [
        "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
        "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
        "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
    ]


def _run_archetype(name: str, window: str, universe: list[str]) -> dict:
    """Run the V4 backtest with archetype-specific bands + sizing. Returns
    {metrics, equity (pd.Series)}."""
    spec = ARCHETYPES[name]
    start, end = WINDOWS[window]
    log.info("=== %s [%s] pos=%.2f max=%d bands=%s ===",
             name, window, spec["position_size_pct"], spec["max_positions"], spec["bands"])
    t0 = time.time()
    sbt._compute_cash_buffer_weights = make_graduated_weights(spec["bands"])
    try:
        cfg = BacktestConfig(
            start_date=start,
            end_date=end,
            universe=universe,
            initial_capital=INITIAL_CAPITAL,
            rebalance_frequency="weekly",
            cash_buffer_enabled=True,
            vix_threshold=18.0,
            cash_buffer_mode="graduated",
            position_size_pct=spec["position_size_pct"],
            max_positions=spec["max_positions"],
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            enable_recovery_mode=True,
            cost_regime_mode="regime_conditioned",
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"exp192_{name}_{window}",
        )
        result = run_strategy_backtest(cfg)
    finally:
        sbt._compute_cash_buffer_weights = _orig_weights
    m = dict(result.metrics)
    m["elapsed_sec"] = round(time.time() - t0, 1)
    log.info("%s [%s] DONE Sharpe=%.2f CAGR=%.2f%% MaxDD=%.2f%% (%.0fs)",
             name, window, m.get("sharpe", float("nan")),
             m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100, m["elapsed_sec"])
    return {"metrics": m, "equity": result.equity_curve}


def _blend(curves: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    """Capital-weighted blend of archetype equity curves into one NAV.
    Blends daily returns then re-cumulates from INITIAL_CAPITAL."""
    # Align on common dates
    common = None
    for c in curves.values():
        idx = c.index
        common = idx if common is None else common.intersection(idx)
    rets = pd.DataFrame({k: curves[k].reindex(common).pct_change().fillna(0.0)
                         for k in curves})
    wsum = sum(weights.values())
    blended_ret = sum((weights[k] / wsum) * rets[k] for k in curves)
    nav = (1.0 + blended_ret).cumprod() * INITIAL_CAPITAL
    nav.iloc[0] = INITIAL_CAPITAL
    return nav


def _metrics_for(curve: pd.Series) -> dict:
    return compute_metrics(curve, trades=[], initial_capital=INITIAL_CAPITAL)


def _capital_weights() -> dict[str, float]:
    """Archetype capital weights across the 5 accounts."""
    w = {"AGGRESSIVE": 0.0, "MODERATE": 0.0, "CONSERVATIVE": 0.0}
    for _acct, (arch, cap) in ACCOUNTS.items():
        w[arch] += cap
    return w


def _run_window(window: str, universe: list[str]) -> dict:
    arch_results = {name: _run_archetype(name, window, universe) for name in ARCHETYPES}
    curves = {name: r["equity"] for name, r in arch_results.items()}

    cap_w = _capital_weights()
    total_cap = sum(cap_w.values())

    # matched: capital-weighted blend of all three archetype curves
    blended_matched = _blend(curves, cap_w)
    # uniform: every account runs MODERATE -> blended == moderate curve
    blended_uniform = curves["MODERATE"]

    m_matched = _metrics_for(blended_matched)
    m_uniform = _metrics_for(blended_uniform)

    return {
        "archetypes": {name: r["metrics"] for name, r in arch_results.items()},
        "capital_weights": {k: round(v / total_cap, 4) for k, v in cap_w.items()},
        "capital_dollars": cap_w,
        "blended_matched": m_matched,
        "blended_uniform": m_uniform,
        "blended_delta_sharpe": round(m_matched.get("sharpe", 0) - m_uniform.get("sharpe", 0), 3),
    }


def _verdict_w6(w6: dict) -> dict:
    matched_s = w6["blended_matched"].get("sharpe", 0)
    uniform_s = w6["blended_uniform"].get("sharpe", 0)
    delta = matched_s - uniform_s
    cons_dd = w6["archetypes"]["CONSERVATIVE"].get("max_drawdown", 0)
    mod_dd = w6["archetypes"]["MODERATE"].get("max_drawdown", 0)
    # MaxDD is negative; "lower DD" = closer to 0 = greater value (cons_dd >= mod_dd)
    risk_ok = cons_dd >= mod_dd
    sharpe_ok = delta >= DEPLOY_DELTA
    if sharpe_ok and risk_ok:
        verdict = "SURVIVES_W6"
        reason = (f"blended Sharpe +{delta:.3f} (>= {DEPLOY_DELTA}) AND "
                  f"conservative MaxDD {cons_dd*100:.2f}% <= moderate {mod_dd*100:.2f}%")
    elif not sharpe_ok:
        verdict = "NO-SHIP"
        reason = f"blended Sharpe delta {delta:+.3f} below {DEPLOY_DELTA} threshold"
    else:
        verdict = "NO-SHIP"
        reason = (f"blended Sharpe +{delta:.3f} OK but conservative MaxDD "
                  f"{cons_dd*100:.2f}% worse than moderate {mod_dd*100:.2f}%")
    return {"verdict": verdict, "reason": reason, "delta_sharpe": round(delta, 3),
            "risk_profile_ok": risk_ok}


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save(summary: dict) -> None:
    (OUT / "exp192_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _fmt_pct(x):
    try:
        return f"{x*100:.2f}%"
    except Exception:
        return "—"


def _write_findings(summary: dict) -> None:
    w6 = summary["windows"]["W6"]
    v = summary["verdict_w6"]
    cap = w6["capital_weights"]
    md = [
        "# exp192 — Per-account V4 parameter tuning",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Universe** ({summary['universe_size']}): {', '.join(summary['universe'])}",
        "**Cost regime**: regime_conditioned + 3bps slippage + 5bps spread",
        "**Cash buffer**: graduated (V4), archetype-specific VIX bands",
        "",
        "## Question",
        "",
        "Does tuning V4 parameters PER ACCOUNT ARCHETYPE beat applying one-size-fits-all",
        "(MODERATE = current V4 defaults) to all 5 accounts? Compared on capital-weighted",
        "blended Sharpe across the configured accounts.",
        "",
        "## Archetype definitions",
        "",
        "| Archetype | VIX bands (cash sleeve %) | position_size | max_pos | Accounts |",
        "|---|---|---:|---:|---|",
    ]
    band_str = {
        name: " / ".join(f"{lo}→{int(w*100)}%" for lo, w in ARCHETYPES[name]["bands"])
        for name in ARCHETYPES
    }
    acct_map = {"AGGRESSIVE": [], "MODERATE": [], "CONSERVATIVE": []}
    for acct, (arch, capd) in ACCOUNTS.items():
        acct_map[arch].append(f"{acct} (${capd:,})")
    for name in ("AGGRESSIVE", "MODERATE", "CONSERVATIVE"):
        spec = ARCHETYPES[name]
        md.append(f"| {name} | {band_str[name]} | {spec['position_size_pct']:.2f} | "
                  f"{spec['max_positions']} | {', '.join(acct_map[name])} |")

    md += [
        "",
        f"Capital weights: AGGRESSIVE {cap['AGGRESSIVE']*100:.1f}% / "
        f"MODERATE {cap['MODERATE']*100:.1f}% / CONSERVATIVE {cap['CONSERVATIVE']*100:.1f}%",
        "",
    ]

    for window in summary["windows"]:
        wd = summary["windows"][window]
        md += [
            f"## {window} ({WINDOWS[window][0]} → {WINDOWS[window][1]})",
            "",
            "### Per-archetype (standalone)",
            "",
            "| Archetype | Sharpe | CAGR | MaxDD | Calmar | Vol | Trades |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name in ("AGGRESSIVE", "MODERATE", "CONSERVATIVE"):
            m = wd["archetypes"][name]
            md.append(
                f"| {name} | {m.get('sharpe', 0):.2f} | {_fmt_pct(m.get('cagr'))} | "
                f"{_fmt_pct(m.get('max_drawdown'))} | {m.get('calmar', 0):.2f} | "
                f"{_fmt_pct(m.get('volatility_ann'))} | {m.get('n_trades', 0)} |"
            )
        mm = wd["blended_matched"]
        mu = wd["blended_uniform"]
        md += [
            "",
            "### Blended (capital-weighted across 5 accounts)",
            "",
            "| Config | Sharpe | CAGR | MaxDD | Calmar | Vol |",
            "|---|---:|---:|---:|---:|---:|",
            f"| UNIFORM (moderate→all) | {mu.get('sharpe', 0):.2f} | {_fmt_pct(mu.get('cagr'))} | "
            f"{_fmt_pct(mu.get('max_drawdown'))} | {mu.get('calmar', 0):.2f} | {_fmt_pct(mu.get('volatility_ann'))} |",
            f"| MATCHED (per-account)  | {mm.get('sharpe', 0):.2f} | {_fmt_pct(mm.get('cagr'))} | "
            f"{_fmt_pct(mm.get('max_drawdown'))} | {mm.get('calmar', 0):.2f} | {_fmt_pct(mm.get('volatility_ann'))} |",
            "",
            f"**Blended Sharpe delta (matched − uniform): {wd['blended_delta_sharpe']:+.3f}**",
            "",
        ]

    md += [
        "## Verdict",
        "",
        f"### **{v['verdict']}**",
        "",
        f"{v['reason']}",
        "",
        f"- Blended Sharpe delta (W6): {v['delta_sharpe']:+.3f} (threshold ≥ {DEPLOY_DELTA})",
        f"- Conservative risk profile appropriate (MaxDD ≤ moderate): {v['risk_profile_ok']}",
        "",
    ]
    if "verdict_w3" in summary:
        v3 = summary["verdict_w3"]
        md += [
            "## OOS (W3) confirmation",
            "",
            f"- W3 blended Sharpe delta: {summary['windows']['W3']['blended_delta_sharpe']:+.3f}",
            f"- W3 verdict: **{v3['verdict']}** — {v3['reason']}",
            "",
        ]
    md += [
        "## Proposal (NOT auto-applied)",
        "",
    ]
    if summary.get("final_verdict", v["verdict"]).startswith("SHIP"):
        md += [
            "Per-account V4 tuning improves the blended risk-adjusted return. PROPOSE adding",
            "an `archetype` field per account in universe.yaml mapping to band/sizing presets:",
            "",
            "- AGGRESSIVE → roth_ira, brokerage, sofi_invest",
            "- MODERATE   → rollover_ira",
            "- CONSERVATIVE → inherited_ira",
            "",
            "Implementation would require runner.py / strategy_backtest.py to read a per-account",
            "band+sizing preset (graduated bands are currently hardcoded — would need to become",
            "config-driven). the operator reviews before any universe.yaml edit.",
        ]
    else:
        md += [
            "Account-matched V4 tuning does NOT clear the reliability bar. Keep uniform V4",
            "(graduated MODERATE defaults) across all accounts. No universe.yaml change.",
            "Adds to the OOS-discipline record: an intuitive idea that did not pay off in the data.",
        ]
    md += [
        "",
        "## Caveats",
        "",
        "- Blended NAV mixes the SAME 30-ticker universe across archetypes; real accounts hold",
        "  different tickers (IRA long-only, brokerage active). This isolates the V4 PARAMETER",
        "  effect, not ticker-selection differences.",
        "- IRA no-shorting is already respected (strategy is long-only; cash buffer floors at 0).",
        "- Universe is yfinance-only (survivorship-biased).",
        "- W6 is in-sample-favorable to vol-aware overlays (2022 selloff + 2023-24 recovery).",
        "",
    ]
    (OUT / "exp192_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp192_findings.md")


def main() -> int:
    log.info("=== exp192 per-account V4 tuning ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp192",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "archetypes": {k: {"bands": v["bands"],
                           "position_size_pct": v["position_size_pct"],
                           "max_positions": v["max_positions"]}
                       for k, v in ARCHETYPES.items()},
        "accounts": {k: {"archetype": a, "capital": c} for k, (a, c) in ACCOUNTS.items()},
        "deploy_delta_threshold": DEPLOY_DELTA,
        "windows": {},
    }

    # W6 primary
    try:
        summary["windows"]["W6"] = _run_window("W6", universe)
    except Exception as e:
        log.error("W6 failed: %s\n%s", e, traceback.format_exc())
        summary["error"] = str(e)
        _save(summary)
        return 1

    summary["verdict_w6"] = _verdict_w6(summary["windows"]["W6"])
    _save(summary)
    w6d = summary["windows"]["W6"]["blended_delta_sharpe"]
    _git_commit(f"exp192 W6: blended Sharpe delta {w6d:+.3f} — {summary['verdict_w6']['verdict']}")

    # W3 OOS only if W6 survives
    final_verdict = "NO-SHIP"
    if summary["verdict_w6"]["verdict"] == "SURVIVES_W6":
        log.info("W6 survives — running W3 OOS (exp192a)")
        try:
            summary["windows"]["W3"] = _run_window("W3", universe)
            w3_delta = summary["windows"]["W3"]["blended_delta_sharpe"]
            w3_ok = w3_delta >= DEPLOY_DELTA
            summary["verdict_w3"] = {
                "verdict": "CONFIRMS" if w3_ok else "OOS_FAIL",
                "reason": f"W3 blended Sharpe delta {w3_delta:+.3f} "
                          f"({'>=' if w3_ok else '<'} {DEPLOY_DELTA})",
            }
            final_verdict = "SHIP" if w3_ok else "NO-SHIP"
        except Exception as e:
            log.error("W3 OOS failed: %s\n%s", e, traceback.format_exc())
            summary["verdict_w3"] = {"verdict": "ERROR", "reason": str(e)}
            final_verdict = "NO-SHIP"
    summary["final_verdict"] = final_verdict

    _save(summary)
    _write_findings(summary)

    uni_s = summary["windows"]["W6"]["blended_uniform"].get("sharpe", 0)
    mat_s = summary["windows"]["W6"]["blended_matched"].get("sharpe", 0)
    _git_commit(
        f"exp192 per-account V4 tuning: blended Sharpe [uniform {uni_s:.2f} → matched {mat_s:.2f}], "
        f"verdict {final_verdict}"
    )

    print("\n=== exp192 headline ===")
    print(f"  W6 blended: uniform={uni_s:.2f}  matched={mat_s:.2f}  "
          f"delta={summary['windows']['W6']['blended_delta_sharpe']:+.3f}")
    if "W3" in summary["windows"]:
        print(f"  W3 blended delta={summary['windows']['W3']['blended_delta_sharpe']:+.3f}")
    print(f"  Final verdict: {final_verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
