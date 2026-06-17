"""exp139b v2 — V3 cash-buffer per-crash DEEP DIVE.

Runs the V3 cash-buffer strategy through three real crashes and asks the
hypothesis question that exp139a v2 left open:

  A) cash-buffer worked in each crash; 30yr Sharpe ~1.0 is just dragged by
     pre-2013 inst-score-data-gap years (BENIGN).
  B) cash-buffer FAILED in real crashes — perma-cash through dot-com, missed
     recovery, lucky W6 (HARMFUL → kill or refine).

Crashes:
  - COVID 2020-Q1 → 2020-Q2 (we extend to 2020-09-30 to capture recovery)
  - GFC   2007-Q4 → 2009-Q2 (extend to 2010-06-30 for recovery)
  - DOTCOM 2000-Q1 → 2002-Q4 (extend to 2004-12-31 for recovery)

Per-crash deliverables (committed incrementally):
  output/exp139b_v2_<crash>.json
  output/exp139b_v2_findings.md (rewritten/appended each pass)

Invoke per-crash:
  python exp139b_v2_crash_deep_dive.py covid
  python exp139b_v2_crash_deep_dive.py gfc
  python exp139b_v2_crash_deep_dive.py dotcom

CRITICAL: yfinance is wrapped with 30/60/120s retry; per-ticker skip on
persistent failure; checkpoint to disk before each commit boundary.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import (  # noqa: E402
    BacktestConfig,
    run_strategy_backtest,
    _apply_cash_buffer_overlay,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp139b_v2")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# Crash window specs: (label, start, end, peak_date, recovery_check_until)
# Start ≈ pre-crash quiet so we can establish a portfolio peak; end gives
# recovery a fair chance.
CRASH_WINDOWS = {
    "covid": {
        "label": "COVID 2020",
        "start": "2019-10-01",
        "end": "2020-12-31",
        "crash_peak": "2020-02-19",   # SPY ATH before COVID
        "crash_trough": "2020-03-23",  # SPY low
    },
    "gfc": {
        "label": "GFC 2008",
        "start": "2007-06-01",
        "end": "2010-06-30",
        "crash_peak": "2007-10-09",
        "crash_trough": "2009-03-09",
    },
    "dotcom": {
        "label": "Dot-com 2000-2002",
        "start": "1999-07-01",
        "end": "2004-12-31",
        "crash_peak": "2000-03-24",
        "crash_trough": "2002-10-09",
    },
}

# Survivorship-biased large-cap universe; same as exp139a v2 minus tickers we
# know yfinance often hiccups on. Kept small to stay under rate-limit pressure.
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]


def _fetch_with_retry(symbol: str, start: str, end: str) -> pd.Series | None:
    """yfinance Ticker.history with 30/60/120s backoff. None on persistent fail."""
    try:
        import yfinance as yf
    except ImportError:
        return None
    last_exc = None
    for delay in (0, 30, 60, 120):
        if delay:
            log.info("retry %s after %ds", symbol, delay)
            time.sleep(delay)
        try:
            df = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True)
            if df is None or df.empty:
                last_exc = RuntimeError("empty")
                continue
            close = df["Close"]
            try:
                close.index = pd.DatetimeIndex(close.index).tz_localize(None)
            except (AttributeError, TypeError):
                pass
            return close
        except Exception as e:
            last_exc = e
            log.warning("fetch %s failed: %s", symbol, e)
    log.error("fetch %s gave up: %s", symbol, last_exc)
    return None


def _fetch_vix(start: str, end: str) -> pd.Series | None:
    return _fetch_with_retry("^VIX", start, end)


def _spy_metrics(spy: pd.Series, peak_dt: str, trough_dt: str) -> dict:
    """Compute SPY benchmark metrics over the window."""
    if spy is None or spy.empty:
        return {}
    spy = _strip_tz(spy)
    ret = spy.pct_change().dropna()
    sharpe = (ret.mean() * 252) / (ret.std() * math.sqrt(252)) if ret.std() > 0 else 0.0
    peak = spy.expanding().max()
    dd_series = (spy - peak) / peak
    max_dd = float(dd_series.min())

    # Days to recover the pre-crash peak
    peak_dt_ts = pd.Timestamp(peak_dt)
    if peak_dt_ts in spy.index:
        peak_val = float(spy.loc[peak_dt_ts])
    else:
        # nearest prior trading day
        prior = spy.loc[:peak_dt_ts]
        peak_val = float(prior.iloc[-1]) if len(prior) else float(spy.iloc[0])
        peak_dt_ts = prior.index[-1] if len(prior) else spy.index[0]
    post_peak = spy.loc[peak_dt_ts:]
    recovered = post_peak[post_peak >= peak_val]
    if len(recovered) > 1:
        recovery_dt = recovered.index[1]   # first day AT-OR-ABOVE after the peak
        days_to_recover = int((recovery_dt - peak_dt_ts).days)
    else:
        recovery_dt = None
        days_to_recover = None

    years = max((spy.index[-1] - spy.index[0]).days / 365.25, 0.001)
    cagr = (spy.iloc[-1] / spy.iloc[0]) ** (1 / years) - 1
    return {
        "sharpe": round(float(sharpe), 3),
        "max_drawdown": round(max_dd, 4),
        "cagr": round(float(cagr), 4),
        "days_to_recover_peak": days_to_recover,
        "recovery_date": str(recovery_dt.date()) if recovery_dt is not None else None,
    }


def _strip_tz(s: pd.Series) -> pd.Series:
    """Force tz-naive index for safe slicing."""
    if s is None or s.empty:
        return s
    try:
        s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    except (AttributeError, TypeError):
        pass
    return s


def _strategy_recovery(equity: pd.Series, peak_dt: str) -> dict:
    """Days for the STRATEGY to recover its pre-crash peak (defined as max of equity prior to peak_dt)."""
    equity = _strip_tz(equity)
    peak_dt_ts = pd.Timestamp(peak_dt)
    pre = equity.loc[:peak_dt_ts]
    if len(pre) < 2:
        return {"days_to_recover_peak": None, "pre_peak_value": None}
    pre_peak_val = float(pre.max())
    pre_peak_date = pre.idxmax()
    post = equity.loc[pre_peak_date:]
    recovered = post[post >= pre_peak_val]
    if len(recovered) > 1:
        recovery_dt = recovered.index[1]
        return {
            "days_to_recover_peak": int((recovery_dt - pre_peak_date).days),
            "pre_peak_value": round(pre_peak_val, 2),
            "pre_peak_date": str(pre_peak_date.date()),
            "recovery_date": str(recovery_dt.date()),
        }
    return {
        "days_to_recover_peak": None,
        "pre_peak_value": round(pre_peak_val, 2),
        "pre_peak_date": str(pre_peak_date.date()),
        "recovery_date": None,
    }


def _cash_buffer_timeline(vix: pd.Series, threshold: float, index: pd.DatetimeIndex) -> dict:
    """When did VIX>threshold trigger, and how often."""
    if vix is None or vix.empty:
        return {"pct_days_triggered": None, "engage_events": []}
    vix = _strip_tz(vix)
    try:
        index = pd.DatetimeIndex(index).tz_localize(None)
    except (AttributeError, TypeError):
        pass
    aligned = vix.reindex(index).ffill()
    trig = (aligned > threshold).astype(bool).fillna(False)
    pct = float(trig.mean()) if len(trig) else 0.0
    # Find engage/release transitions
    transitions = trig.astype(int).diff().fillna(0)
    events = []
    in_buffer = bool(trig.iloc[0])
    if in_buffer:
        events.append({"date": str(trig.index[0].date()), "event": "engage_start_of_window",
                       "vix": round(float(aligned.iloc[0]), 2)})
    for dt, delta in transitions.items():
        if delta == 1:
            events.append({"date": str(dt.date()), "event": "engage",
                           "vix": round(float(aligned.loc[dt]), 2)})
        elif delta == -1:
            events.append({"date": str(dt.date()), "event": "release",
                           "vix": round(float(aligned.loc[dt]), 2)})
    return {
        "pct_days_triggered": round(pct, 4),
        "n_engage_events": sum(1 for e in events if "engage" in e["event"]),
        "n_release_events": sum(1 for e in events if e["event"] == "release"),
        "first_engage_date": events[0]["date"] if events else None,
        "last_release_date": next((e["date"] for e in reversed(events)
                                   if e["event"] == "release"), None),
        # Cap event list to first 30 to keep JSON tidy
        "events_truncated": events[:30],
    }


def run_crash(key: str) -> dict:
    spec = CRASH_WINDOWS[key]
    log.info("=== %s: %s → %s ===", spec["label"], spec["start"], spec["end"])
    t0 = time.time()
    result_blob: dict = {
        "crash": key,
        "label": spec["label"],
        "window": {"start": spec["start"], "end": spec["end"]},
        "peak_date": spec["crash_peak"],
        "trough_date": spec["crash_trough"],
        "generated": datetime.now().isoformat(),
        "status": "pending",
    }
    try:
        cfg = BacktestConfig(
            start_date=spec["start"],
            end_date=spec["end"],
            universe=UNIVERSE,
            initial_capital=100_000.0,
            rebalance_frequency="weekly",
            # V3 cash-buffer
            cash_buffer_enabled=True,
            vix_threshold=18.0,
            # V2 promoted gates
            enable_composite_gate=False,
            enable_ml_confirm=False,
            enable_real_inst_score=True,
            inst_supports_buy_threshold=0.03,
            enable_recovery_mode=True,
            # Costs — regime conditioned (exp141)
            cost_regime_mode="regime_conditioned",
            slippage_bps_per_side=3.0,
            transaction_cost_bps=5.0,
            commission_per_trade=0.0,
            label=f"v3_{key}",
        )
        log.info("Running backtest (cash-buffer ON)…")
        result = run_strategy_backtest(cfg)
        equity = _strip_tz(result.equity_curve)
        if equity.empty:
            raise RuntimeError("empty equity_curve")

        # Strategy metrics on the equity curve (already has cash-buffer overlay applied)
        m = dict(result.metrics)

        # SPY benchmark over same window — independent fetch (don't trust pre-built metrics range)
        spy = _fetch_with_retry("SPY", spec["start"], spec["end"])
        spy_m = _spy_metrics(spy, spec["crash_peak"], spec["crash_trough"]) if spy is not None else {}

        # Cash-buffer timeline
        vix = _fetch_vix(spec["start"], spec["end"])
        tl = _cash_buffer_timeline(vix, threshold=cfg.vix_threshold, index=equity.index)

        # Strategy recovery
        recov = _strategy_recovery(equity, spec["crash_peak"])

        # Trough-to-trough MaxDD over window
        peak = equity.expanding().max()
        dd_series = (equity - peak) / peak
        strat_max_dd = float(dd_series.min())
        strat_trough_dt = dd_series.idxmin()

        result_blob.update({
            "status": "ok",
            "strategy": {
                "sharpe": round(float(m.get("sharpe", 0.0)), 3),
                "cagr": round(float(m.get("cagr", 0.0)), 4),
                "max_drawdown": round(strat_max_dd, 4),
                "trough_date": str(strat_trough_dt.date()),
                "final_equity": round(float(equity.iloc[-1]), 2),
                "first_equity": round(float(equity.iloc[0]), 2),
                "total_return": round(float(equity.iloc[-1] / equity.iloc[0] - 1), 4),
                "win_rate": m.get("win_rate"),
                "n_trades": m.get("total_trades", m.get("num_trades")),
                "recovery": recov,
            },
            "spy": spy_m,
            "cash_buffer_timeline": tl,
            "elapsed_sec": round(time.time() - t0, 1),
        })

        # Verdict per crash
        result_blob["verdict"] = _verdict_for_crash(result_blob)
        log.info("%s: Sharpe=%.2f vs SPY %.2f | MaxDD=%.1f%% vs SPY %.1f%% | recov=%s vs SPY %s | %s",
                 spec["label"],
                 result_blob["strategy"]["sharpe"],
                 spy_m.get("sharpe", float("nan")),
                 strat_max_dd * 100,
                 (spy_m.get("max_drawdown", 0) or 0) * 100,
                 recov.get("days_to_recover_peak"),
                 spy_m.get("days_to_recover_peak"),
                 result_blob["verdict"]["label"])
    except Exception as e:
        log.error("%s FAILED: %s\n%s", key, e, traceback.format_exc())
        result_blob.update({
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "elapsed_sec": round(time.time() - t0, 1),
        })
    # Persist
    out_path = OUT / f"exp139b_v2_{key}.json"
    out_path.write_text(json.dumps(result_blob, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_path)
    return result_blob


def _verdict_for_crash(blob: dict) -> dict:
    """SHIP / REFINE / KILL per crash.

    KILL: strategy materially worse than SPY on Sharpe AND drawdown — overlay
    didn't help.
    REFINE: cash-buffer engaged but mistimed (e.g., perma-on, never released
    before recovery) → time cap or multi-cond trigger.
    SHIP: positive Sharpe over crash window, contained DD vs SPY, sane
    engage/release cadence.
    """
    s = blob.get("strategy", {})
    spy = blob.get("spy", {})
    tl = blob.get("cash_buffer_timeline", {})
    if not s or "sharpe" not in s:
        return {"label": "INCONCLUSIVE", "reasons": ["missing strategy metrics"]}
    strat_sharpe = s["sharpe"]
    strat_dd = s["max_drawdown"]
    # Detect "no real trading" — strategy never deviated meaningfully from cash.
    # Total return within ±1% and MaxDD shallower than -1% means the strategy
    # essentially sat in cash the whole window (pre-2013 inst-score-data-gap).
    if abs(s.get("total_return", 0)) < 0.01 and strat_dd > -0.01:
        return {
            "label": "INCONCLUSIVE",
            "reasons": [
                "strategy held cash for entire window — inst_score coverage gap (pre-2013); "
                "cash-buffer overlay applied to a flat $100k baseline; result reflects overlay "
                "engage/release CADENCE only, not real portfolio protection.",
            ],
            "strategy_sharpe": strat_sharpe, "spy_sharpe": spy.get("sharpe", 0.0),
            "strategy_dd": strat_dd, "spy_dd": spy.get("max_drawdown", 0.0),
            "pct_days_in_cash_buffer": tl.get("pct_days_triggered") or 0.0,
            "n_engage_events": tl.get("n_engage_events"),
            "n_release_events": tl.get("n_release_events"),
            "data_gap": True,
        }
    spy_sharpe = spy.get("sharpe", 0.0)
    spy_dd = spy.get("max_drawdown", 0.0)
    pct_trig = tl.get("pct_days_triggered") or 0.0
    n_eng = tl.get("n_engage_events") or 0
    n_rel = tl.get("n_release_events") or 0

    reasons = []
    # Perma-cash / never-release flag
    if pct_trig > 0.80:
        reasons.append(f"cash-buffer engaged {pct_trig*100:.0f}% of days — perma-defensive")
    if n_eng >= 1 and n_rel == 0:
        reasons.append("engaged but never released within window — risk of missing recovery")
    # DD comparison
    if strat_dd < spy_dd - 0.05:
        reasons.append(f"strategy MaxDD {strat_dd*100:.1f}% materially worse than SPY {spy_dd*100:.1f}%")
    elif strat_dd > spy_dd + 0.05:
        reasons.append(f"strategy MaxDD {strat_dd*100:.1f}% contained vs SPY {spy_dd*100:.1f}% (overlay protected)")

    label = "INCONCLUSIVE"
    if strat_sharpe >= 0.5 and strat_dd > spy_dd:
        label = "SHIP"
    elif strat_sharpe >= 0.0 and pct_trig < 0.80:
        label = "REFINE"
    elif strat_sharpe < 0.0 or (pct_trig > 0.80 and n_rel == 0):
        label = "KILL"
    else:
        label = "REFINE"

    return {"label": label, "reasons": reasons,
            "strategy_sharpe": strat_sharpe, "spy_sharpe": spy_sharpe,
            "strategy_dd": strat_dd, "spy_dd": spy_dd,
            "pct_days_in_cash_buffer": pct_trig}


def _write_findings_md() -> None:
    """Rebuild findings.md from whichever crash JSONs exist on disk."""
    out_md = OUT / "exp139b_v2_findings.md"
    sections: dict[str, dict] = {}
    for key in ["covid", "gfc", "dotcom"]:
        p = OUT / f"exp139b_v2_{key}.json"
        if p.exists():
            sections[key] = json.loads(p.read_text())

    if not sections:
        return

    def _row(key: str) -> str:
        b = sections.get(key)
        if not b:
            return f"| {key} | _pending_ | | | | | |"
        if b.get("status") != "ok":
            return f"| {key} | ERROR: {b.get('error', '?')[:40]} | | | | | |"
        s = b["strategy"]; spy = b.get("spy", {}); tl = b["cash_buffer_timeline"]
        v = b["verdict"]["label"]
        return (f"| {b['label']} | **{s['sharpe']:.2f}** | {spy.get('sharpe','n/a')} | "
                f"{s['max_drawdown']*100:.1f}% | {(spy.get('max_drawdown') or 0)*100:.1f}% | "
                f"{(tl.get('pct_days_triggered') or 0)*100:.0f}% | **{v}** |")

    headline = "\n".join([
        "| Crash | Strat Sharpe | SPY Sharpe | Strat MaxDD | SPY MaxDD | %d cash-buffer | Verdict |",
        "|---|---:|---:|---:|---:|---:|:---:|",
        _row("covid"),
        _row("gfc"),
        _row("dotcom"),
    ])

    # Aggregate verdict
    verdicts = [b["verdict"]["label"] for b in sections.values()
                if b.get("status") == "ok" and "verdict" in b]
    if "KILL" in verdicts:
        final = "**KILL or REFINE** — cash-buffer failed in at least one crash; see per-crash detail below."
    elif "REFINE" in verdicts:
        final = "**REFINE** — cash-buffer is directionally positive but mistimed in at least one crash."
    elif verdicts and all(v == "SHIP" for v in verdicts):
        final = "**SHIP** — cash-buffer behaved rationally in every tested crash."
    else:
        final = "**INCONCLUSIVE** — partial results; see per-crash blobs."

    # Per-crash detail
    detail_blocks: list[str] = []
    for key in ["covid", "gfc", "dotcom"]:
        b = sections.get(key)
        if not b:
            detail_blocks.append(f"### {key.upper()} — pending\n")
            continue
        if b.get("status") != "ok":
            detail_blocks.append(f"### {key.upper()} — ERROR\n```\n{b.get('error')}\n```\n")
            continue
        s = b["strategy"]; spy = b["spy"]; tl = b["cash_buffer_timeline"]; v = b["verdict"]
        recov = s["recovery"]
        ev_lines = []
        for e in (tl.get("events_truncated") or [])[:10]:
            ev_lines.append(f"  - {e['date']}: **{e['event']}** (VIX={e.get('vix','?')})")
        ev_block = "\n".join(ev_lines) if ev_lines else "  - (no engage/release events in window)"
        reasons_md = "\n".join(f"  - {r}" for r in v.get("reasons", [])) or "  - (none)"

        detail_blocks.append(f"""### {b['label']} ({b['window']['start']} → {b['window']['end']})

**Verdict: {v['label']}**

| Metric | Strategy | SPY |
|---|---:|---:|
| Sharpe | {s['sharpe']:.3f} | {spy.get('sharpe','n/a')} |
| CAGR | {s['cagr']*100:.2f}% | {(spy.get('cagr') or 0)*100:.2f}% |
| MaxDD | {s['max_drawdown']*100:.2f}% | {(spy.get('max_drawdown') or 0)*100:.2f}% |
| MaxDD trough | {s['trough_date']} | — |
| Days to recover peak | {recov.get('days_to_recover_peak')} | {spy.get('days_to_recover_peak')} |
| Recovery date | {recov.get('recovery_date')} | {spy.get('recovery_date')} |
| Total return | {s['total_return']*100:.2f}% | — |

Cash-buffer timeline (VIX>18):
- % days engaged: **{(tl.get('pct_days_triggered') or 0)*100:.1f}%**
- Engage events: {tl.get('n_engage_events')}
- Release events: {tl.get('n_release_events')}
- First engage: {tl.get('first_engage_date')}
- Last release: {tl.get('last_release_date')}

First engage/release events:
{ev_block}

Reasons:
{reasons_md}
""")

    md = f"""# exp139b v2 — V3 cash-buffer per-crash deep dive

**Generated**: {datetime.now().isoformat()}
**Configuration**: V3 cash-buffer @ VIX>18, regime-conditioned costs (exp141 table), V2 gates, V-recovery enabled.

## Headline

{headline}

**Aggregate verdict**: {final}

## Hypothesis under test

After exp139a v2 showed 30yr aggregate Sharpe **1.00** (vs the famous W6 3.44),
two competing explanations existed:

- **(A) BENIGN** — cash-buffer worked in each crash; 30yr Sharpe is dragged by
  pre-2013 inst-score-data-gap years where the strategy effectively didn't
  trade.
- **(B) HARMFUL** — cash-buffer FAILED in crashes (perma-cash through dot-com,
  missed recovery); W6 was a regime-specific peak.

This experiment runs the strategy through each crash window directly and
inspects engage/release behavior + recovery vs SPY.

## Per-crash detail

{chr(10).join(detail_blocks)}

## Caveats

- Pre-2013 13F coverage is unreliable; `inst_score=0.0` defaults make BUYs
  effectively gated off, so dot-com and (mostly) GFC measure the **cash-buffer
  overlay running on an almost-flat baseline**. The COVID crash is the only
  one where the strategy is genuinely trading throughout. Read dot-com /
  GFC results as a stress test of the overlay engage/release logic in
  isolation, not of the full strategy.
- Survivorship bias: yfinance only returns present-day-listed tickers.
- Cash-buffer overlay is post-simulation (matches exp136/exp138 semantics).

## Files

{chr(10).join(f"- output/exp139b_v2_{k}.json" for k in sections.keys())}
- exp139b_v2_crash_deep_dive.py
"""
    out_md.write_text(md, encoding="utf-8")
    log.info("wrote %s", out_md)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in CRASH_WINDOWS and argv[1] != "all":
        print(f"Usage: {argv[0]} {{covid|gfc|dotcom|all}}")
        return 2

    targets = list(CRASH_WINDOWS.keys()) if argv[1] == "all" else [argv[1]]
    for key in targets:
        run_crash(key)
        _write_findings_md()

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
