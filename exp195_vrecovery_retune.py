"""exp195 — Re-tune the V-recovery rule for V4 (graduated cash-buffer).

The V-recovery rule (exp26) was tuned under V2 (no cash-buffer). V4 adds a
graduated VIX-keyed cash sleeve that REDUCES equity during high-vol selloffs —
the exact regime when V-recovery wants to buy the dip aggressively. This script
tests whether V-recovery still adds value under V4, or whether the cash-buffer
has made it redundant / conflicting, and whether forcing the buffer off during
recovery (V5) resolves the tension.

Window: W6 (2022-04-01 → 2025-04-01) — contains the 2022 selloff + recovery, so
V-recovery should fire. V4 config: graduated cash-buffer + regime_conditioned costs.

Variants:
  V_BASELINE              : current V-recovery (trig -5%, 30d, thr 0.02, size 0.12)
  V_NO_RECOVERY           : V-recovery disabled
  V_RECOVERY_AGGRESSIVE   : trig -4%, size 0.15, 45d
  V_RECOVERY_CONSERVATIVE : trig -7%, size 0.10, 20d
  V_RECOVERY_OVERRIDE_BUF : V_BASELINE + force cash-buffer 0% during recovery (V5)

DECISION: SURVIVES if any variant beats V_BASELINE by Sharpe >= 0.10.
Positive -> W3 OOS as exp195a.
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

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp195")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),
    "W3": ("2019-04-01", "2022-04-01"),  # OOS confirm (exp195a) only if a winner survives W6
}

SURVIVE_DELTA = 0.10  # Sharpe lift vs V_BASELINE required to SURVIVE

# (label, dict of recovery-param overrides on top of the V4 base config)
VARIANTS = [
    ("V_BASELINE", dict(
        enable_recovery_mode=True,
        recovery_trigger_spy_dd=-0.05, recovery_duration_days=30,
        recovery_inst_threshold=0.02, recovery_position_size_pct=0.12,
        recovery_override_cash_buffer=False,
    )),
    ("V_NO_RECOVERY", dict(
        enable_recovery_mode=False,
    )),
    ("V_RECOVERY_AGGRESSIVE", dict(
        enable_recovery_mode=True,
        recovery_trigger_spy_dd=-0.04, recovery_duration_days=45,
        recovery_inst_threshold=0.02, recovery_position_size_pct=0.15,
        recovery_override_cash_buffer=False,
    )),
    ("V_RECOVERY_CONSERVATIVE", dict(
        enable_recovery_mode=True,
        recovery_trigger_spy_dd=-0.07, recovery_duration_days=20,
        recovery_inst_threshold=0.02, recovery_position_size_pct=0.10,
        recovery_override_cash_buffer=False,
    )),
    ("V_RECOVERY_OVERRIDE_BUF", dict(
        enable_recovery_mode=True,
        recovery_trigger_spy_dd=-0.05, recovery_duration_days=30,
        recovery_inst_threshold=0.02, recovery_position_size_pct=0.12,
        recovery_override_cash_buffer=True,  # V5: recovery forces cash-buffer to 0%
    )),
]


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
    fallback = [
        "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
        "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
        "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
    ]
    log.warning("No universe cache — using fallback list (%d)", len(fallback))
    return fallback


def _run_one(label: str, overrides: dict, window: str, universe: list[str]) -> dict:
    start, end = WINDOWS[window]
    log.info("=== %s [%s] (%s→%s) ===", label, window, start, end)
    t0 = time.time()
    try:
        cfg = BacktestConfig(
            start_date=start,
            end_date=end,
            universe=universe,
            initial_capital=100_000.0,
            rebalance_frequency="weekly",
            # ── V4 base config (matches exp158 promotion) ──
            cash_buffer_enabled=True,
            vix_threshold=18.0,
            cash_buffer_mode="graduated",
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            cost_regime_mode="regime_conditioned",
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"exp195_{label}_{window}",
            **overrides,
        )
        result = run_strategy_backtest(cfg)
        m = dict(result.metrics)
        max_dd = m.get("max_drawdown", 0)
        cagr = m.get("cagr", 0)
        try:
            m["calmar"] = round(cagr / abs(max_dd), 3) if max_dd else None
        except Exception:
            m["calmar"] = None
        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.2f CAGR=%.2f%% MaxDD=%.2f%% recDays=%s recRet=%s%% (%.0fs)",
                 label, window, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100,
                 m.get("n_recovery_days"), m.get("recovery_window_return_pct"),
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
    (OUT / "exp195_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _verdict(summary: dict, window: str) -> dict:
    base = summary["results"].get("V_BASELINE", {}).get(window, {}).get("metrics", {})
    base_sharpe = base.get("sharpe")
    rows = []
    best_label, best_delta = None, -999.0
    for label, _ov in VARIANTS:
        r = summary["results"].get(label, {}).get(window, {})
        m = r.get("metrics", {}) if r.get("status") == "ok" else {}
        s = m.get("sharpe")
        delta = (s - base_sharpe) if (s is not None and base_sharpe is not None) else None
        rows.append({"label": label, "sharpe": s, "delta_vs_baseline": delta})
        if label != "V_BASELINE" and delta is not None and delta > best_delta:
            best_delta, best_label = delta, label
    survives = best_delta >= SURVIVE_DELTA
    return {
        "window": window,
        "baseline_sharpe": base_sharpe,
        "rows": rows,
        "best_challenger": best_label,
        "best_delta": round(best_delta, 3) if best_label else None,
        "verdict": "SURVIVES" if survives else "NO-CHANGE",
        "survive_delta": SURVIVE_DELTA,
    }


def _write_findings(summary: dict, w6_verdict: dict, w3_verdict: dict | None) -> None:
    def cell(label, window, key, scale=1.0, pct=False, fmt="{:.2f}"):
        r = summary["results"].get(label, {}).get(window, {})
        if r.get("status") != "ok":
            return "FAIL"
        v = r["metrics"].get(key)
        if v is None:
            return "—"
        v = v * scale
        return (fmt.format(v) + ("%" if pct else ""))

    md = [
        "# exp195 — V-recovery rule re-tune for V4",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Universe** ({summary['universe_size']}): {', '.join(summary['universe'])}",
        "**Base config**: V4 (graduated cash-buffer, regime_conditioned costs, 3bps slippage + 5bps spread)",
        f"**Survive rule**: a challenger beats V_BASELINE by Sharpe ≥ {SURVIVE_DELTA} on W6.",
        "",
        "## Context",
        "",
        "The V-recovery rule (exp26) buys the dip aggressively for 30 days after SPY",
        "drops ≥5% from its 60d peak (inst threshold 0.03→0.02, position size 0.08→0.12,",
        "crash filter bypassed). It was tuned under V2. V4's graduated cash-buffer",
        "simultaneously moves equity into BIL on high-VIX days — the same selloffs that",
        "trigger recovery. This experiment checks whether they cooperate or fight, and",
        "re-tunes the recovery params (incl. a V5 variant that forces the buffer to 0%",
        "during recovery).",
        "",
        "## W6 Results (2022-04-01 → 2025-04-01)",
        "",
        "| Variant | Sharpe | CAGR | MaxDD | Calmar | rec-days | rec-windows | rec-window ret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _ov in VARIANTS:
        md.append(
            f"| {label} "
            f"| {cell(label, 'W6', 'sharpe')} "
            f"| {cell(label, 'W6', 'cagr', scale=100, pct=True)} "
            f"| {cell(label, 'W6', 'max_drawdown', scale=100, pct=True)} "
            f"| {cell(label, 'W6', 'calmar', fmt='{:.3f}')} "
            f"| {cell(label, 'W6', 'n_recovery_days', fmt='{:.0f}')} "
            f"| {cell(label, 'W6', 'n_recovery_windows', fmt='{:.0f}')} "
            f"| {cell(label, 'W6', 'recovery_window_return_pct', fmt='{:.2f}')}% |"
        )
    md += [
        "",
        "## W6 deltas vs V_BASELINE",
        "",
        "| Variant | Sharpe | Δ vs baseline |",
        "|---|---:|---:|",
    ]
    for row in w6_verdict["rows"]:
        d = row["delta_vs_baseline"]
        ds = f"{d:+.3f}" if d is not None else "—"
        ss = f"{row['sharpe']:.2f}" if row["sharpe"] is not None else "FAIL"
        md.append(f"| {row['label']} | {ss} | {ds} |")

    md += [
        "",
        "## Cash-buffer / V-recovery interaction analysis",
        "",
        _interaction_analysis(summary, w6_verdict),
        "",
        "## W6 Verdict",
        "",
        f"### **{w6_verdict['verdict']}**",
        "",
    ]
    if w6_verdict["verdict"] == "SURVIVES":
        md.append(f"Best challenger **{w6_verdict['best_challenger']}** beats V_BASELINE by "
                  f"{w6_verdict['best_delta']:+.3f} Sharpe (≥ {SURVIVE_DELTA}). "
                  f"Confirmed on W3 OOS below before any promotion.")
    else:
        md.append(f"No challenger beats V_BASELINE by ≥ {SURVIVE_DELTA} Sharpe "
                  f"(best = {w6_verdict['best_challenger']} at {w6_verdict['best_delta']}). "
                  f"Keep the current V4 V-recovery params — they remain the best config "
                  f"under the graduated cash-buffer. No OOS run needed.")

    if w3_verdict is not None:
        md += [
            "",
            "## W3 OOS confirm (2019-04-01 → 2022-04-01) — exp195a",
            "",
            "| Variant | Sharpe | Δ vs baseline |",
            "|---|---:|---:|",
        ]
        for row in w3_verdict["rows"]:
            d = row["delta_vs_baseline"]
            ds = f"{d:+.3f}" if d is not None else "—"
            ss = f"{row['sharpe']:.2f}" if row["sharpe"] is not None else "FAIL"
            md.append(f"| {row['label']} | {ss} | {ds} |")
        md += [
            "",
            f"W3 best challenger: **{w3_verdict['best_challenger']}** "
            f"({w3_verdict['best_delta']:+.3f} vs baseline) — "
            f"{'CONFIRMS' if w3_verdict['verdict'] == 'SURVIVES' else 'does NOT confirm'} W6.",
        ]

    md += [
        "",
        "## Caveats",
        "",
        "- W6 contains the 2022 selloff + recovery — favorable to any dip-buying overlay.",
        "- Universe is yfinance-only (survivorship-biased).",
        "- V4 graduated cash-buffer is a post-loop overlay; recovery acts in the per-day",
        "  decision loop. The V5 override couples them by zeroing the sleeve on recovery days.",
        "",
    ]
    (OUT / "exp195_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp195_findings.md")


def _interaction_analysis(summary: dict, w6_verdict: dict) -> str:
    def metric(label, key):
        r = summary["results"].get(label, {}).get("W6", {})
        return r.get("metrics", {}).get(key) if r.get("status") == "ok" else None

    base_s = metric("V_BASELINE", "sharpe")
    norec_s = metric("V_NO_RECOVERY", "sharpe")
    ovr_s = metric("V_RECOVERY_OVERRIDE_BUF", "sharpe")
    rec_days = metric("V_BASELINE", "n_recovery_days")
    rec_ret = metric("V_BASELINE", "recovery_window_return_pct")

    lines = []
    if base_s is not None and norec_s is not None:
        diff = base_s - norec_s
        if abs(diff) < 0.05:
            lines.append(f"- **V-recovery is ~neutral under V4**: baseline {base_s:.2f} vs "
                         f"no-recovery {norec_s:.2f} (Δ {diff:+.2f}). The cash-buffer captures "
                         f"most of the dip-management value, leaving recovery near-redundant.")
        elif diff > 0:
            lines.append(f"- **V-recovery still adds value under V4**: baseline {base_s:.2f} vs "
                         f"no-recovery {norec_s:.2f} (Δ {diff:+.2f}). Recovery and cash-buffer "
                         f"are complementary, not purely redundant.")
        else:
            lines.append(f"- **V-recovery HURTS under V4**: baseline {base_s:.2f} vs "
                         f"no-recovery {norec_s:.2f} (Δ {diff:+.2f}). The cash-buffer already "
                         f"manages the selloff; buying the dip aggressively fights it.")
    if base_s is not None and ovr_s is not None:
        odiff = ovr_s - base_s
        verb = ("HELPS" if odiff >= 0.10 else "neutral" if abs(odiff) < 0.10 else "HURTS")
        lines.append(f"- **Buffer-off-during-recovery (V5) {verb}**: {ovr_s:.2f} vs baseline "
                     f"{base_s:.2f} (Δ {odiff:+.2f}). "
                     + ("Forcing the buffer off lets recovery buys run unhedged — net positive, "
                        "so the two overlays were genuinely fighting." if odiff >= 0.10 else
                        "Keeping the cash-buffer active during recovery is fine — the sleeve's "
                        "downside protection outweighs the diluted dip-buying." if odiff < 0 else
                        "Coupling them makes little difference — they are not materially fighting."))
    if rec_days is not None:
        lines.append(f"- Recovery fired on **{rec_days} trading days** (W6), "
                     f"with a cumulative within-window return of **{rec_ret}%**.")
    lines.append(f"- **Conclusion**: {'a re-tuned variant beats baseline — ' if w6_verdict['verdict']=='SURVIVES' else 'no variant beats baseline — '}"
                 f"under V4 the cooperate/conflict question resolves to "
                 f"{_coop_label(base_s, norec_s, ovr_s)}.")
    return "\n".join(lines)


def _coop_label(base_s, norec_s, ovr_s) -> str:
    if base_s is None or norec_s is None or ovr_s is None:
        return "INCONCLUSIVE"
    # If override (buffer-off) materially beats baseline, they were fighting.
    if (ovr_s - base_s) >= 0.10:
        return "CONFLICTS (buffer-off during recovery wins)"
    # If recovery-on >= recovery-off, recovery still helps -> cooperate.
    if base_s >= norec_s - 0.02:
        return "COOPERATES"
    return "CONFLICTS (recovery hurts; cash-buffer already manages the selloff)"


def main() -> int:
    log.info("=== exp195 V-recovery retune for V4 ===")
    universe = _load_universe()
    log.info("Universe (%d): %s", len(universe), universe)

    summary = {
        "experiment": "exp195",
        "generated": datetime.now().isoformat(),
        "universe": universe,
        "universe_size": len(universe),
        "variants": [v[0] for v in VARIANTS],
        "windows": WINDOWS,
        "survive_delta": SURVIVE_DELTA,
        "results": {label: {} for label, _ in VARIANTS},
    }

    # W6 first — the discovery window.
    for label, overrides in VARIANTS:
        summary["results"][label]["W6"] = _run_one(label, overrides, "W6", universe)
    _save(summary)
    w6_verdict = _verdict(summary, "W6")
    summary["w6_verdict"] = w6_verdict
    _save(summary)
    bs = w6_verdict.get("baseline_sharpe")
    _git_commit(f"exp195 W6: baseline Sharpe {bs} / best challenger "
                f"{w6_verdict['best_challenger']} Δ{w6_verdict['best_delta']} — {w6_verdict['verdict']}")

    # W3 OOS confirm only if a W6 challenger survived.
    w3_verdict = None
    if w6_verdict["verdict"] == "SURVIVES":
        log.info("W6 SURVIVES → running W3 OOS (exp195a)")
        for label, overrides in VARIANTS:
            summary["results"][label]["W3"] = _run_one(label, overrides, "W3", universe)
        _save(summary)
        w3_verdict = _verdict(summary, "W3")
        summary["w3_verdict"] = w3_verdict
        _save(summary)
    else:
        log.info("W6 NO-CHANGE → skipping W3 OOS (nothing to confirm)")

    _write_findings(summary, w6_verdict, w3_verdict)

    def _m(label, key):
        r = summary["results"].get(label, {}).get("W6", {})
        return r.get("metrics", {}).get(key) if r.get("status") == "ok" else None
    coop = _coop_label(_m("V_BASELINE", "sharpe"), _m("V_NO_RECOVERY", "sharpe"),
                       _m("V_RECOVERY_OVERRIDE_BUF", "sharpe"))
    coop_word = "conflicts" if coop.startswith("CONFLICTS") else (
        "cooperates" if coop == "COOPERATES" else "inconclusive")
    w3_str = ""
    if w3_verdict is not None:
        w3_str = (f" | W3 best {w3_verdict['best_challenger']} Δ{w3_verdict['best_delta']} "
                  f"{w3_verdict['verdict']}")
    winner = (w6_verdict['best_challenger'] if w6_verdict['verdict'] == "SURVIVES"
              else "V_BASELINE (no-change)")
    _git_commit(f"exp195 V-recovery retune for V4: winner {winner} "
                f"(W6 Δ{w6_verdict['best_delta']}, {w6_verdict['verdict']}){w3_str}, "
                f"cash-buffer interaction {coop_word}")

    print("\n=== exp195 headline ===")
    print(f"W6 baseline Sharpe: {bs}")
    for row in w6_verdict["rows"]:
        print(f"  {row['label']:26s} Sharpe={row['sharpe']}  d={row['delta_vs_baseline']}")
    print(f"W6 verdict: {w6_verdict['verdict']} (best challenger {w6_verdict['best_challenger']}, Δ{w6_verdict['best_delta']})")
    if w3_verdict:
        print(f"W3 verdict: {w3_verdict['verdict']} (best {w3_verdict['best_challenger']}, Δ{w3_verdict['best_delta']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
