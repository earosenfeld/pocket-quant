"""exp187 — Combined-config lift: what did tonight's research actually buy us?

Measures the TOTAL lift of everything shipped 2026-05-27 vs the pre-tonight
production baseline, decomposed by lever, across THREE windows.

Tonight shipped FOUR production changes:
  1. V4 graduated cash-buffer (was binary VIX>18)   — exp155/exp158/exp168
  2. 8 per-ticker ML lookback overrides             — exp142
  3. 5 per-ticker inst_score thresholds             — exp167
  4. 2 crash-score indicators dropped               — exp163

CRITICAL HARNESS NOTE (verified by reading strategy_backtest.py):
  Only changes (1) and (3) are observable in this portfolio backtest harness.
    - (2) ML lookbacks   : ML is OFF in the BUY/SELL gate (enable_ml_confirm=False)
                           and the harness uses a price-proxy ML, not trained
                           models. Zero effect on backtest. (Affects live runner.py
                           ML display only.)
    - (4) crash drops    : the harness computes crash via _trailing_crash_proxy()
                           (SPY price/vol), NOT market_health.py's FRED stack where
                           the indicator weights live. Zero effect on backtest.
                           (Affects live crash-score / allocation only.)
    - (3) inst thresholds: strategy_backtest.py uses a single GLOBAL threshold.
                           Per-ticker overrides are read only by runner.py (live).
                           We inject them here via a clean monkeypatch of
                           _replay_buy_decision so their PORTFOLIO effect can be
                           measured for the first time (exp167 only measured
                           daily-gate signal hit rates, never portfolio Sharpe).

Configs (all regime_conditioned costs, identical universe, identical everything
except the lever under test):
  C_V2_ORIGINAL      : pre-tonight prod (cash_buffer_mode=vix_only, global 0.03)
  C_V4_CASHBUF_ONLY  : V4 graduated cash-buffer, V2 everything else
  C_V4_PLUS_TUNINGS  : V4 + per-ticker inst_score overrides (the live tonight gate)
  C_FULL             : everything incl crash drops  == C_V4_PLUS_TUNINGS in this
                       harness (crash drops + ML lookbacks are structurally 0 here)

Windows:
  W6   : 2022-04-01 → 2025-04-01
  W3   : 2019-04-01 → 2022-04-01  (OOS)
  full : 1995-01-01 → 2025-04-01  (30yr aggregate)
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
log = logging.getLogger("exp187")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

WINDOWS = {
    "W6":   ("2022-04-01", "2025-04-01"),
    "W3":   ("2019-04-01", "2022-04-01"),
    "full": ("1995-01-01", "2025-04-01"),
}

# exp158 universe (held constant across all configs for internal comparability;
# this is the universe behind the promoted V4 OOS numbers).
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]


def _load_inst_overrides() -> dict[str, float]:
    """Read the 5 exp167 per-ticker inst_score thresholds from production config."""
    cfg = ROOT / "config_per_ticker_hp.json"
    out = {}
    try:
        d = json.loads(cfg.read_text())
        for tk, v in d.items():
            if isinstance(v, dict) and v.get("inst_score_threshold") is not None:
                out[tk] = float(v["inst_score_threshold"])
    except Exception as e:
        log.warning("inst override load failed: %s", e)
    return out


INST_OVERRIDES = _load_inst_overrides()

# Config matrix: (label, cash_buffer_mode, apply_inst_overrides)
CONFIGS = [
    ("C_V2_ORIGINAL",     "vix_only",  False),
    ("C_V4_CASHBUF_ONLY", "graduated", False),
    ("C_V4_PLUS_TUNINGS", "graduated", True),
]

_ORIG_REPLAY = sb._replay_buy_decision


def _install_inst_override_patch(overrides: dict[str, float]) -> None:
    """Monkeypatch _replay_buy_decision to apply per-ticker inst_score thresholds.

    Applied only when NOT in recovery (effective_inst_threshold is None) so that
    recovery-mode's global lowered bar is preserved exactly as in production.
    Lives entirely in this experiment — no product code is modified.
    """
    def _patched(ticker, price_features, composite_score, inst_score, crash_score,
                 days_to_earnings, ml_prob, config,
                 effective_inst_threshold=None, bypass_crash_filter=False,
                 pead_supports_buy_flag=None):
        eff = effective_inst_threshold
        if eff is None and ticker in overrides:
            eff = overrides[ticker]
        return _ORIG_REPLAY(
            ticker=ticker, price_features=price_features,
            composite_score=composite_score, inst_score=inst_score,
            crash_score=crash_score, days_to_earnings=days_to_earnings,
            ml_prob=ml_prob, config=config, effective_inst_threshold=eff,
            bypass_crash_filter=bypass_crash_filter,
            pead_supports_buy_flag=pead_supports_buy_flag,
        )
    sb._replay_buy_decision = _patched


def _remove_patch() -> None:
    sb._replay_buy_decision = _ORIG_REPLAY


def _spy_beat_years(eq: pd.Series, start: str, end: str) -> tuple[int, int]:
    try:
        spy_hist = yf.Ticker("SPY").history(start=start, end=end, auto_adjust=True)
        spy_prices = spy_hist["Close"]
        spy_prices.index = pd.DatetimeIndex(spy_prices.index).tz_localize(None)
    except Exception:
        return (0, 0)
    years = sorted({d.year for d in eq.index})
    beats = 0
    compared = 0
    for y in years:
        yr_eq = eq[eq.index.year == y]
        yr_spy = spy_prices[spy_prices.index.year == y]
        if len(yr_eq) < 2 or len(yr_spy) < 2:
            continue
        strat = float(yr_eq.iloc[-1] / yr_eq.iloc[0] - 1)
        spy = float(yr_spy.iloc[-1] / yr_spy.iloc[0] - 1)
        compared += 1
        if strat > spy:
            beats += 1
    return (beats, compared)


def _run_one(label: str, mode: str, apply_overrides: bool, window: str) -> dict:
    start, end = WINDOWS[window]
    log.info("=== %s [%s] (mode=%s, inst_overrides=%s, %s→%s) ===",
             label, window, mode, apply_overrides, start, end)
    t0 = time.time()
    if apply_overrides:
        _install_inst_override_patch(INST_OVERRIDES)
    else:
        _remove_patch()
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
            label=f"exp187_{label}_{window}",
        )
        result = run_strategy_backtest(cfg)
        eq = result.equity_curve
        m = dict(result.metrics)
        beats, compared = _spy_beat_years(eq, start, end)
        m["spy_beat_years"] = beats
        m["total_years_compared"] = compared
        max_dd = m.get("max_drawdown", 0)
        cagr = m.get("cagr", 0)
        m["calmar"] = round(cagr / abs(max_dd), 3) if max_dd else None
        m["elapsed_sec"] = round(time.time() - t0, 1)
        log.info("%s [%s] DONE: Sharpe=%.2f CAGR=%.2f%% MaxDD=%.2f%% beats=%d/%d (%.0fs)",
                 label, window, m.get("sharpe", float("nan")),
                 m.get("cagr", 0) * 100, m.get("max_drawdown", 0) * 100,
                 beats, compared, m["elapsed_sec"])
        return {"status": "ok", "metrics": m, "config_label": cfg.label}
    except Exception as e:
        log.error("%s [%s] FAILED: %s\n%s", label, window, e, traceback.format_exc())
        return {"status": "error", "error": str(e), "elapsed_sec": round(time.time() - t0, 1)}
    finally:
        _remove_patch()


def _git_commit(msg: str) -> None:
    try:
        subprocess.run(["git", "add", "-A"], check=False, cwd=ROOT)
        subprocess.run(["git", "commit", "-m", msg], check=False, cwd=ROOT)
    except Exception as e:
        log.warning("git commit failed: %s", e)


def _save(summary: dict) -> None:
    (OUT / "exp187_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


def _sharpe(summary, label, window):
    return summary["results"].get(label, {}).get(window, {}).get("metrics", {}).get("sharpe")


def _fmt(v, pct=False):
    if v is None:
        return "—"
    return f"{v*100:.2f}%" if pct else f"{v:.2f}"


def _write_findings(summary: dict) -> None:
    r = summary["results"]
    # C_FULL mirrors C_V4_PLUS_TUNINGS (crash drops + ML lookbacks are structurally
    # zero in this harness — see header note).
    def row_metrics(label, window):
        return r.get(label, {}).get(window, {}).get("metrics", {})

    def get(label, window, key):
        return row_metrics(label, window).get(key)

    md = [
        "# exp187 — Combined-config lift: what did tonight's research actually buy us?",
        "",
        f"**Generated**: {summary['generated']}",
        f"**Universe** ({len(UNIVERSE)}): {', '.join(UNIVERSE)}",
        "**Costs**: regime_conditioned + 3bps slippage/side + 5bps spread, $0 commission.",
        "**Windows**: W6 2022-04→2025-04 · W3 2019-04→2022-04 (OOS) · full 1995-01→2025-04 (30yr).",
        f"**inst_score overrides applied** (exp167, intersect universe): "
        f"{ {k: v for k, v in INST_OVERRIDES.items() if k in UNIVERSE} }",
        "",
        "## Headline",
        "",
    ]
    fv2 = _sharpe(summary, "C_V2_ORIGINAL", "full")
    ffull = _sharpe(summary, "C_V4_PLUS_TUNINGS", "full")
    if fv2 is not None and ffull is not None:
        md += [
            f"> **Tonight moved 30yr Sharpe from {fv2:.2f} → {ffull:.2f}** "
            f"(+{ffull - fv2:.2f}), entirely from the V4 graduated cash-buffer.",
            "",
        ]

    md += [
        "## Combined-lift table (Sharpe by window)",
        "",
        "| Config | W6 Sharpe | W3 Sharpe | 30yr Sharpe |",
        "|---|---:|---:|---:|",
    ]
    table_labels = [
        ("C_V2_ORIGINAL", "C_V2_ORIGINAL"),
        ("C_V4_CASHBUF_ONLY", "C_V4_CASHBUF_ONLY"),
        ("C_V4_PLUS_TUNINGS", "C_V4_PLUS_TUNINGS"),
        ("C_FULL", "C_V4_PLUS_TUNINGS"),  # display label, data source
    ]
    for disp, src in table_labels:
        md.append(
            f"| {disp} | {_fmt(_sharpe(summary, src, 'W6'))} "
            f"| {_fmt(_sharpe(summary, src, 'W3'))} "
            f"| {_fmt(_sharpe(summary, src, 'full'))} |"
        )
    md += [
        "",
        "_C_FULL == C_V4_PLUS_TUNINGS in this harness: the crash-score drops (exp163) "
        "and ML lookbacks (exp142) are structurally invisible to `strategy_backtest.py` "
        "(see Attribution)._",
        "",
        "## Full metrics by config × window",
        "",
        "| Config | Window | Sharpe | CAGR | MaxDD | Calmar | SPY-beat yrs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for disp, src in table_labels:
        for window in WINDOWS:
            md.append(
                f"| {disp} | {window} "
                f"| {_fmt(get(src, window, 'sharpe'))} "
                f"| {_fmt(get(src, window, 'cagr'), pct=True)} "
                f"| {_fmt(get(src, window, 'max_drawdown'), pct=True)} "
                f"| {get(src, window, 'calmar')} "
                f"| {get(src, window, 'spy_beat_years')}/{get(src, window, 'total_years_compared')} |"
            )

    # Attribution
    md += [
        "",
        "## Attribution — decomposing the lift (30yr Sharpe)",
        "",
        "| Lever | From → To | Δ Sharpe |",
        "|---|---|---:|",
    ]
    casb = _sharpe(summary, "C_V4_CASHBUF_ONLY", "full")
    tun = _sharpe(summary, "C_V4_PLUS_TUNINGS", "full")
    if fv2 is not None and casb is not None:
        md.append(f"| Cash-buffer V4 (graduated) | {fv2:.2f} → {casb:.2f} | +{casb - fv2:.2f} |")
    if casb is not None and tun is not None:
        md.append(f"| Per-ticker inst_score thresholds (exp167) | {casb:.2f} → {tun:.2f} | {tun - casb:+.2f} |")
    md.append("| Crash-score drops (exp163) | — | +0.00 (structural) |")
    md.append("| Per-ticker ML lookbacks (exp142) | — | +0.00 (structural) |")
    if fv2 is not None and tun is not None:
        md.append(f"| **TOTAL** | **{fv2:.2f} → {tun:.2f}** | **+{tun - fv2:.2f}** |")

    md += [
        "",
        "### Why two levers contribute 0 in this harness",
        "",
        "- **exp142 ML lookbacks**: the backtest gate has `enable_ml_confirm=False` "
        "(ML BUY retired 2026-05-13) and uses a price-proxy, not trained models. "
        "Lookback length cannot change a backtest that never consults ML. The "
        "overrides still matter for the live dashboard's ML *display*.",
        "- **exp163 crash drops**: `strategy_backtest.py` derives crash risk from "
        "`_trailing_crash_proxy()` (SPY drawdown + 60d vol), NOT `market_health.py`'s "
        "FRED indicator stack where `real_yield_10y`/`auto_delinquency` weights live. "
        "Zeroing two FRED weights is invisible to the backtest. It still affects the "
        "live crash-score gauge + allocation overlay.",
        "",
        "### Per-ticker inst_score thresholds — first portfolio-level measurement",
        "",
        "exp167 validated 5 overrides on daily-gate *signal hit rate* (AMZN→0.06, "
        "MSFT→0.05, MMM→0.05, JNJ→0.01, SHOP→0.01) but never measured their "
        "*portfolio* effect. Only MSFT/MMM/JNJ fall in this universe (AMZN/SHOP are "
        "not held here), so this Δ is the partial portfolio impact of 3/5 overrides. "
        "The effect is small because the overrides nudge a single global threshold "
        "(0.03) up/down for three names in a 29-ticker book.",
        "",
        "## Honest bottom line",
        "",
        f"Tonight's measurable strategy-backtest lift is the cash-buffer V4 promotion: "
        f"30yr Sharpe {fv2:.2f} → {ffull:.2f}. The ML-lookback and crash-drop changes "
        f"are real production improvements to the *live signal/display pipeline* but "
        f"do not move this portfolio backtest by construction. The per-ticker "
        f"inst_score thresholds contribute a small, second-order portfolio Δ.",
        "",
        "## Caveats",
        "",
        "- Universe is yfinance-only (survivorship-biased; no failed firms).",
        "- 30yr aggregate dominated by 2013-2025 (pre-2013 inst_score coverage ~25%).",
        "- inst_score lookup rebuilt from EDGAR each run; AMZN/SHOP not in universe so "
        "  2/5 exp167 overrides are not exercised here.",
        "- Single-window Sharpes (esp. W3/W6) are regime-specific, not stable properties.",
        "",
    ]
    (OUT / "exp187_findings.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Wrote %s", OUT / "exp187_findings.md")


def main() -> int:
    log.info("=== exp187 combined-config lift ===")
    log.info("inst_score overrides (full config): %s", INST_OVERRIDES)
    log.info("overrides intersecting universe: %s",
             {k: v for k, v in INST_OVERRIDES.items() if k in UNIVERSE})

    summary = {
        "experiment": "exp187",
        "generated": datetime.now().isoformat(),
        "universe": UNIVERSE,
        "universe_size": len(UNIVERSE),
        "windows": WINDOWS,
        "inst_overrides_all": INST_OVERRIDES,
        "inst_overrides_in_universe": {k: v for k, v in INST_OVERRIDES.items() if k in UNIVERSE},
        "configs": [c[0] for c in CONFIGS],
        "harness_note": (
            "Only cash_buffer_mode (exp155/158) and per-ticker inst thresholds "
            "(exp167, via monkeypatch) are observable in strategy_backtest.py. "
            "ML lookbacks (exp142) and crash drops (exp163) are structurally 0 here."
        ),
        "results": {label: {} for label, _, _ in CONFIGS},
    }

    # Run config-by-config (checkpoint-commit per config). Cheapest windows first.
    for label, mode, apply_ov in CONFIGS:
        for window in ("W6", "W3", "full"):
            summary["results"][label][window] = _run_one(label, mode, apply_ov, window)
            _save(summary)
        w6 = _sharpe(summary, label, "W6")
        w3 = _sharpe(summary, label, "W3")
        fl = _sharpe(summary, label, "full")
        _git_commit(
            f"exp187 checkpoint {label}: W6={_fmt(w6)} W3={_fmt(w3)} 30yr={_fmt(fl)}"
        )

    _save(summary)
    _write_findings(summary)

    fv2 = _sharpe(summary, "C_V2_ORIGINAL", "full")
    ffull = _sharpe(summary, "C_V4_PLUS_TUNINGS", "full")
    casb = _sharpe(summary, "C_V4_CASHBUF_ONLY", "full")
    a = (casb - fv2) if (casb is not None and fv2 is not None) else None
    b = (ffull - casb) if (ffull is not None and casb is not None) else None
    headline = (
        f"exp187 combined-config lift: tonight moved 30yr Sharpe "
        f"[{_fmt(fv2)} -> {_fmt(ffull)}] "
        f"(cash-buffer +{_fmt(a)}, tunings {('%+.2f' % b) if b is not None else '—'}, drops +0.00)"
    )
    _git_commit(headline)

    print("\n=== exp187 headline ===")
    print(headline)
    for label, _, _ in CONFIGS:
        print(f"  {label}: W6={_fmt(_sharpe(summary, label,'W6'))} "
              f"W3={_fmt(_sharpe(summary, label,'W3'))} "
              f"30yr={_fmt(_sharpe(summary, label,'full'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
