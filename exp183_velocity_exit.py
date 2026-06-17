"""exp183 — Drawdown-velocity as a standalone SELL/exit signal.

compute_velocity_score() (drawdown_alerts.py, added 2026-05-19) z-scores the
3-day drop and flags ACCELERATING_DROP when z<=-2 AND 3d<=-3%. It has only ever
been informational. Hypothesis: exiting a position while drawdown is
*accelerating* (not just deep) captures alpha by getting out before the worst of
a fast decline — complementary to level-based / signal-based exits.

Variants (V4 graduated config, W6 2022-04→2025-04):
  V_BASELINE        : current exits (signal!=BUY i.e. inst-exit/composite + 90d time-exit)
  V_VELOCITY_ADD    : baseline + velocity exit (ACCELERATING_DROP)
  V_VELOCITY_ONLY   : velocity replaces the signal-based exit (90d safety kept)
  V_VELOCITY_REENTRY: velocity exit + re-enter when velocity normalizes (z>=0) within 10d

DECISION: SURVIVES if a velocity variant beats baseline Sharpe by >=0.10, OR
improves MaxDD by >2pp with Sharpe not worse. exp70 set the bar — every SELL
layer was zero-to-marginal edge, so velocity must clear a real hurdle. If a
variant survives W6, it is re-validated on W3 (2019-04→2022-04) as exp183a.

Free-data only. yfinance fetch with retry handled inside the engine.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import (  # noqa: E402
    BacktestConfig,
    run_strategy_backtest,
    _load_price_panel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp183")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# W6 large-cap universe (same as exp102 drawdown-control study).
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),
    "W3": ("2019-04-01", "2022-04-01"),  # OOS (exp183a)
}

SHARPE_DELTA = 0.10   # Sharpe lift to survive
MAXDD_DELTA = 0.02    # 2pp MaxDD improvement (alt survival path)


def _base_config(start: str, end: str, label: str) -> BacktestConfig:
    """V4 graduated production config (matches exp158)."""
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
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
        label=label,
    )


def _apply_variant(cfg: BacktestConfig, variant: str) -> BacktestConfig:
    if variant == "V_BASELINE":
        cfg.enable_velocity_exit = False
    elif variant == "V_VELOCITY_ADD":
        cfg.enable_velocity_exit = True
        cfg.velocity_exit_mode = "add"
        cfg.velocity_exit_reentry = False
    elif variant == "V_VELOCITY_ONLY":
        cfg.enable_velocity_exit = True
        cfg.velocity_exit_mode = "only"
        cfg.velocity_exit_reentry = False
    elif variant == "V_VELOCITY_REENTRY":
        cfg.enable_velocity_exit = True
        cfg.velocity_exit_mode = "add"
        cfg.velocity_exit_reentry = True
        cfg.velocity_reentry_window_days = 10
        cfg.velocity_reentry_z = 0.0
    else:
        raise ValueError(variant)
    return cfg


VARIANTS = ["V_BASELINE", "V_VELOCITY_ADD", "V_VELOCITY_ONLY", "V_VELOCITY_REENTRY"]


def _spy_beat_years(eq: pd.Series, spy_prices: pd.Series | None) -> tuple[int, int]:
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
        if float(yr_eq.iloc[-1] / yr_eq.iloc[0] - 1) > float(yr_spy.iloc[-1] / yr_spy.iloc[0] - 1):
            beats += 1
    return beats, compared


def _loss_avoided(trades, panel: pd.DataFrame, horizon: int = 5) -> dict:
    """For each velocity-exit SELL, compare exit price to close `horizon` trading
    days later. forward_ret < 0 means price fell -> exit avoided that loss.

    Returns avg forward return, avg loss avoided (-min(fwd,0) mean over exits),
    fraction of exits where price fell, and count.
    """
    fwd_rets = []
    for t in trades:
        if t.action != "SELL" or t.reason != "velocity_exit":
            continue
        if t.ticker not in panel.columns:
            continue
        s = panel[t.ticker].dropna()
        try:
            # Normalize both sides to tz-naive dates (panel index from yfinance is tz-aware).
            sidx = s.index
            try:
                sidx = sidx.tz_localize(None)
            except (AttributeError, TypeError):
                pass
            exit_ts = pd.Timestamp(t.date).tz_localize(None) if pd.Timestamp(t.date).tz else pd.Timestamp(t.date)
            idx = sidx.get_indexer([exit_ts], method="nearest")[0]
        except Exception:
            continue
        if idx < 0 or idx + horizon >= len(s):
            continue
        px_exit = float(s.iloc[idx])
        px_fwd = float(s.iloc[idx + horizon])
        if px_exit <= 0:
            continue
        fwd_rets.append(px_fwd / px_exit - 1)
    n = len(fwd_rets)
    if n == 0:
        return {"n_velocity_exits": 0, "avg_fwd_5d_ret": None,
                "avg_loss_avoided": None, "pct_price_fell": None}
    avg_fwd = sum(fwd_rets) / n
    loss_avoided = sum(-r for r in fwd_rets if r < 0) / n  # positive = good exits
    pct_fell = sum(1 for r in fwd_rets if r < 0) / n
    return {
        "n_velocity_exits": n,
        "avg_fwd_5d_ret": round(avg_fwd, 4),
        "avg_loss_avoided": round(loss_avoided, 4),
        "pct_price_fell": round(pct_fell, 3),
    }


def _run_one(variant: str, window: str, panel: pd.DataFrame,
             spy_prices: pd.Series | None) -> dict:
    start, end = WINDOWS[window]
    log.info("=== %s [%s] (%s→%s) ===", variant, window, start, end)
    t0 = time.time()
    try:
        cfg = _apply_variant(_base_config(start, end, f"exp183_{variant}_{window}"), variant)
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)

        n_vel = sum(1 for t in result.trades
                    if t.action == "SELL" and t.reason == "velocity_exit")
        n_reentry = sum(1 for t in result.trades
                        if t.action == "BUY" and t.reason == "velocity_reentry")
        m["n_velocity_exits"] = n_vel
        m["n_velocity_reentries"] = n_reentry
        m["n_sells_total"] = m.get("n_sells", 0)

        m.update(_loss_avoided(result.trades, panel, horizon=5))

        beats, compared = _spy_beat_years(eq, spy_prices)
        m["spy_beat_years"] = beats
        m["total_years_compared"] = compared
        try:
            m["calmar"] = round(m.get("cagr", 0) / abs(m.get("max_drawdown", 0)), 3) \
                if m.get("max_drawdown") else None
        except Exception:
            m["calmar"] = None

        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%% vel_exits=%d (%.0fs)",
                 variant, window, m.get("sharpe", 0), m.get("cagr", 0) * 100,
                 m.get("max_drawdown", 0) * 100, n_vel, m["elapsed_sec"])
        return {"status": "ok", "metrics": m}
    except Exception as e:
        log.error("%s [%s] FAILED: %s\n%s", variant, window, e, traceback.format_exc())
        return {"status": "error", "error": str(e)}


def _verdict_w6(results: dict) -> dict:
    base = results["V_BASELINE"].get("metrics", {})
    bs, bdd = base.get("sharpe"), base.get("max_drawdown")
    out = {"baseline_sharpe": bs, "baseline_maxdd": bdd, "per_variant": {}}
    winner, winner_score = None, -1e9
    for v in VARIANTS:
        if v == "V_BASELINE":
            continue
        m = results[v].get("metrics", {})
        gs, gdd = m.get("sharpe"), m.get("max_drawdown")
        if gs is None or bs is None:
            out["per_variant"][v] = {"survives": False, "reason": "missing"}
            continue
        d_sharpe = gs - bs
        # MaxDD is negative; improvement = gdd - bdd > 0 (less negative)
        dd_improve = (gdd - bdd) if (gdd is not None and bdd is not None) else 0.0
        survives_sharpe = d_sharpe >= SHARPE_DELTA
        survives_dd = (dd_improve > MAXDD_DELTA) and (gs >= bs)
        survives = survives_sharpe or survives_dd
        out["per_variant"][v] = {
            "sharpe": gs, "delta_sharpe": round(d_sharpe, 3),
            "maxdd": gdd, "dd_improve_pp": round(dd_improve * 100, 2),
            "survives_sharpe_path": survives_sharpe,
            "survives_dd_path": survives_dd,
            "survives": survives,
        }
        if survives and d_sharpe > winner_score:
            winner, winner_score = v, d_sharpe
    out["winner"] = winner
    out["verdict"] = "SURVIVES_W6" if winner else "KILL"
    return out


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "exp183_velocity_exit.py",
                        "output/exp183_results.json", "output/exp183_findings.md",
                        "strategy_backtest.py"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save(summary: dict) -> None:
    (OUT / "exp183_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")


def main() -> int:
    log.info("=== exp183 drawdown-velocity exit validation ===")
    start, end = WINDOWS["W6"]
    # Shared price panel for forward-return (loss-avoided) analysis.
    panel = _load_price_panel(UNIVERSE + ["SPY"], start, end)
    spy_w6 = panel["SPY"] if "SPY" in panel.columns else None

    summary = {
        "experiment": "exp183",
        "generated": datetime.now().isoformat(),
        "universe": UNIVERSE,
        "universe_size": len(UNIVERSE),
        "windows": WINDOWS,
        "variants": VARIANTS,
        "survival": {"sharpe_delta": SHARPE_DELTA, "maxdd_delta": MAXDD_DELTA},
        "W6": {},
        "W3": {},
    }

    for v in VARIANTS:
        summary["W6"][v] = _run_one(v, "W6", panel, spy_w6)
        _save(summary)

    verdict = _verdict_w6(summary["W6"])
    summary["w6_verdict"] = verdict
    _save(summary)

    # OOS: if a variant survived W6, re-validate winner + baseline on W3.
    oos = None
    if verdict["winner"]:
        w3_start, w3_end = WINDOWS["W3"]
        panel_w3 = _load_price_panel(UNIVERSE + ["SPY"], w3_start, w3_end)
        spy_w3 = panel_w3["SPY"] if "SPY" in panel_w3.columns else None
        for v in ("V_BASELINE", verdict["winner"]):
            summary["W3"][v] = _run_one(v, "W3", panel_w3, spy_w3)
            _save(summary)
        bm = summary["W3"]["V_BASELINE"].get("metrics", {})
        wm = summary["W3"][verdict["winner"]].get("metrics", {})
        bs, ws = bm.get("sharpe"), wm.get("sharpe")
        bdd, wdd = bm.get("max_drawdown"), wm.get("max_drawdown")
        d_sharpe = (ws - bs) if (ws is not None and bs is not None) else None
        dd_improve = (wdd - bdd) if (wdd is not None and bdd is not None) else None
        oos_survives = (d_sharpe is not None and d_sharpe >= SHARPE_DELTA) or \
                       (dd_improve is not None and dd_improve > MAXDD_DELTA and ws >= bs)
        oos = {
            "winner": verdict["winner"],
            "baseline_sharpe": bs, "winner_sharpe": ws,
            "delta_sharpe": round(d_sharpe, 3) if d_sharpe is not None else None,
            "baseline_maxdd": bdd, "winner_maxdd": wdd,
            "dd_improve_pp": round(dd_improve * 100, 2) if dd_improve is not None else None,
            "verdict": "SURVIVES" if oos_survives else "KILL_OOS",
        }
    summary["oos_verdict"] = oos
    _save(summary)

    _write_findings(summary, verdict, oos)

    final = oos["verdict"] if oos else verdict["verdict"]
    winner = verdict["winner"] or "NONE"
    la = None
    if winner != "NONE":
        la = summary["W6"][winner].get("metrics", {}).get("avg_loss_avoided")
    _git_commit(f"exp183 drawdown-velocity exit: winner {winner}, "
                f"avg loss avoided {la if la is not None else 'n/a'} — verdict {final}")

    print("\n=== exp183 headline ===")
    print(f"W6 verdict: {verdict['verdict']} | winner: {winner}")
    if oos:
        print(f"OOS (W3): {oos['verdict']} | Δsharpe={oos['delta_sharpe']}")
    return 0


def _write_findings(summary: dict, verdict: dict, oos: dict | None) -> None:
    md = [
        "# exp183 — Drawdown-velocity as a standalone SELL/exit signal",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Universe** ({summary['universe_size']}): {', '.join(summary['universe'])}",
        f"**Config**: V4 graduated cash-buffer, regime-conditioned costs + 3bps slip + 5bps spread",
        f"**Velocity rule**: ACCELERATING_DROP = z<=-2.0 AND 3d cum<=-3% (compute_velocity_score)",
        f"**Survival bar**: Sharpe ≥ baseline +{SHARPE_DELTA}, OR MaxDD improves >{MAXDD_DELTA*100:.0f}pp with Sharpe not worse.",
        "",
        "## Context",
        "",
        "exp70 showed every SELL layer (ml_sell, trailing_stop, inst_exit, composite) is",
        "zero-to-marginal edge on absolute returns — SELL is about avoiding the worst tail,",
        "not majority-correct timing. Velocity exit must clear a real Sharpe/MaxDD hurdle to",
        "earn a place. This is a DISCOVERY experiment; OOS validation gates any promotion.",
        "",
        "## W6 results (2022-04 → 2025-04)",
        "",
        "| Variant | Sharpe | CAGR | MaxDD | Calmar | Vel exits | Reentries | SPY beats | avg loss avoided (5d) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in VARIANTS:
        r = summary["W6"].get(v, {})
        if r.get("status") != "ok":
            md.append(f"| {v} | FAIL | — | — | — | — | — | — | — |")
            continue
        m = r["metrics"]
        la = m.get("avg_loss_avoided")
        la_s = f"{la*100:.2f}%" if la is not None else "—"
        md.append(
            f"| {v} | {m.get('sharpe', 0):.2f} | {m.get('cagr', 0)*100:.1f}% "
            f"| {m.get('max_drawdown', 0)*100:.1f}% | {m.get('calmar')} "
            f"| {m.get('n_velocity_exits', 0)} | {m.get('n_velocity_reentries', 0)} "
            f"| {m.get('spy_beat_years')}/{m.get('total_years_compared')} | {la_s} |"
        )

    md += [
        "",
        "### avg-loss-avoided detail (velocity exits only)",
        "",
        "Forward 5-trading-day close-to-close return after each velocity exit. Negative",
        "forward return = price fell after exit = the exit avoided that drop.",
        "",
        "| Variant | n vel exits | avg fwd 5d ret | avg loss avoided | % price fell |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in VARIANTS:
        m = summary["W6"].get(v, {}).get("metrics", {})
        if not m or m.get("n_velocity_exits", 0) == 0:
            continue
        fwd = m.get("avg_fwd_5d_ret")
        la = m.get("avg_loss_avoided")
        pf = m.get("pct_price_fell")
        md.append(
            f"| {v} | {m.get('n_velocity_exits')} "
            f"| {fwd*100:.2f}% | {la*100:.2f}% | {pf*100:.0f}% |"
            if fwd is not None else f"| {v} | {m.get('n_velocity_exits')} | — | — | — |"
        )

    md += ["", "## W6 verdict", "",
           f"Baseline Sharpe: {verdict.get('baseline_sharpe')}, MaxDD: {verdict.get('baseline_maxdd')}", ""]
    for v, info in verdict["per_variant"].items():
        if "delta_sharpe" not in info:
            md.append(f"- **{v}**: {info.get('reason', 'n/a')}")
            continue
        md.append(
            f"- **{v}**: Δsharpe {info['delta_sharpe']:+.3f}, "
            f"MaxDD improve {info['dd_improve_pp']:+.2f}pp → "
            f"{'SURVIVES' if info['survives'] else 'no'}"
        )
    md += ["", f"### **{verdict['verdict']}** — winner: {verdict.get('winner') or 'NONE'}", ""]

    if oos:
        md += [
            "## exp183a — OOS validation (W3 2019-04 → 2022-04)",
            "",
            f"Winner `{oos['winner']}` re-run vs baseline on the canonical OOS window.",
            "",
            "| | Baseline | Winner | Δ |",
            "|---|---:|---:|---:|",
            f"| Sharpe | {oos['baseline_sharpe']} | {oos['winner_sharpe']} | {oos['delta_sharpe']} |",
            f"| MaxDD | {oos['baseline_maxdd']} | {oos['winner_maxdd']} | {oos['dd_improve_pp']}pp |",
            "",
            f"### **{oos['verdict']}**",
            "",
        ]
        if oos["verdict"] == "SURVIVES":
            md.append("- Velocity exit beats baseline on BOTH W6 and W3. Candidate for promotion;")
            md.append("  the operator reviews before flipping any default. Knobs live in BacktestConfig "
                      "(`enable_velocity_exit`, default OFF).")
        else:
            md.append("- W6 winner did NOT replicate OOS. Velocity exit joins the OOS kill list.")
            md.append("- Keep `enable_velocity_exit=False` (research-only).")
    else:
        md += [
            "## exp183a — OOS validation",
            "",
            "Skipped: no variant survived W6, so there was nothing to OOS-validate.",
            "Velocity exit adds no measurable edge over the existing SELL gates on W6.",
            "",
        ]

    md += [
        "## Caveats",
        "",
        "- Universe is yfinance survivorship-biased (today's large caps; no delisted names).",
        "- Composite/ML use price-derived proxies; inst_score uses real 13F cache.",
        "- avg-loss-avoided uses close-to-close (no intraday); 5d horizon is a fixed choice.",
        "- Velocity exit is a risk-management overlay; like other SELL layers it is expected",
        "  to help tails more than mean hit-rate (exp70 framing).",
        "",
        "## Files",
        "- `exp183_velocity_exit.py` — this script",
        "- `output/exp183_results.json` — numeric results",
        "- `output/exp183_findings.md` — this report",
        "- Engine knobs: `strategy_backtest.py::BacktestConfig.enable_velocity_exit` (default OFF)",
    ]
    (OUT / "exp183_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp183_findings.md")


if __name__ == "__main__":
    sys.exit(main())
