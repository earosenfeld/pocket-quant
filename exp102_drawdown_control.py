"""
exp102: Portfolio-level drawdown control.

Hypothesis (Grossman-Zhou 1993): pausing new BUYs after the portfolio
drops X% from its rolling peak should reduce max drawdown enough to
improve risk-adjusted return (Calmar), at the cost of some CAGR from
skipped opportunities.

Variants
--------
V0  baseline                       — no DD control
V1  -5% / -10% thresholds          — half-size in [-10,-5], halt below -10
V2  -3% / -7%                      — conservative
V3  -7% / -15%                     — aggressive
V4  time-based pause               — after any -3% day, halt new BUYs 5d
V5  VIX-conditional pause          — no new BUYs when VIX > 30
Reset: V1-V3 lift restriction when NAV recovers to 95% of peak.

Strategy core: inst_score > 0.03 long-only weekly rebalance on the
exp96 30-ticker large-cap universe, equal-weight max 16 positions,
3bps/side slippage + 5bps spread.

Window: 2022-04-01 -> 2025-04-01 (W6 holdout).

Verdict rule:
  Calmar > baseline + 0.30                       -> SHIP
  Sharpe >= baseline AND MaxDD shallower         -> SHIP
  Otherwise                                       -> NO-SHIP
"""

from __future__ import annotations

import json
import logging
import math
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp102")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2021-01-01"          # buffer for lookbacks
SLIP_BPS = 3.0
SPREAD_BPS = 5.0
INITIAL_CAPITAL = 100_000.0
MAX_POS = 16
INST_THRESHOLD = 0.03
POS_SIZE_PCT = 0.08

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]


# ── DD-control rules ───────────────────────────────────────────────────────

@dataclass
class DDRule:
    name: str
    kind: str                                       # "threshold" | "time" | "vix"
    half_at: float = -0.05                          # NAV DD where size halves
    halt_at: float = -0.10                          # NAV DD where new BUYs halt
    recover_to: float = 0.95                        # fraction of peak to lift
    daily_loss_trigger: float = -0.03               # V4 trigger
    pause_days: int = 5                             # V4 pause duration
    vix_cap: float = 30.0                           # V5 cap


VARIANTS = [
    DDRule("V0_baseline",         kind="none"),
    DDRule("V1_dd_-5_-10",        kind="threshold", half_at=-0.05, halt_at=-0.10),
    DDRule("V2_dd_-3_-7",         kind="threshold", half_at=-0.03, halt_at=-0.07),
    DDRule("V3_dd_-7_-15",        kind="threshold", half_at=-0.07, halt_at=-0.15),
    DDRule("V4_time_pause_5d",    kind="time",      daily_loss_trigger=-0.03, pause_days=5),
    DDRule("V5_vix_gt_30",        kind="vix",       vix_cap=30.0),
]


# ── Data loading ───────────────────────────────────────────────────────────

def load_prices(tickers: list[str]) -> pd.DataFrame:
    log.info("Loading prices for %d tickers", len(tickers))
    panel = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=DATA_START, end="2025-04-30",
                                      auto_adjust=True)
            if df is not None and not df.empty:
                panel[t] = df["Close"]
        except Exception as e:
            log.debug("price load failed %s: %s", t, e)
    df = pd.DataFrame(panel)
    df.index = df.index.tz_localize(None)
    return df.ffill()


def load_vix() -> pd.Series:
    df = yf.Ticker("^VIX").history(start=DATA_START, end="2025-04-30",
                                   auto_adjust=True)
    s = df["Close"].copy()
    s.index = s.index.tz_localize(None).normalize()
    return s


def load_inst_lookup(tickers: list[str]) -> dict:
    """Build (ticker, iso_date) -> inst_score using inst_score_lookup module."""
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers,
        start_date=DATA_START,
        end_date="2025-04-30",
    )


# ── Backtest engine with DD-control overlay ────────────────────────────────

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    paused_days: int
    half_days: int
    full_days: int
    dd_events: int
    recovery_days_after_events: list = field(default_factory=list)
    n_trades: int = 0


def _action_at_date(rule: DDRule, *, nav: float, peak: float,
                    paused_until: pd.Timestamp | None, today: pd.Timestamp,
                    vix_today: float, restriction_state: str,
                    spy_ret_today: float, prev_day_loss_armed_until: pd.Timestamp | None
                    ) -> tuple[str, str | None, pd.Timestamp | None]:
    """Return (regime, new_state, new_pause_until).

    regime in {"full", "half", "halt"}.
    """
    if rule.kind == "none":
        return "full", restriction_state, paused_until

    if rule.kind == "vix":
        if vix_today > rule.vix_cap:
            return "halt", restriction_state, paused_until
        return "full", restriction_state, paused_until

    if rule.kind == "time":
        # If yesterday's portfolio return was below trigger, arm pause N days.
        new_pause = paused_until
        if spy_ret_today <= rule.daily_loss_trigger:
            new_pause = today + pd.Timedelta(days=rule.pause_days)
        if new_pause is not None and today <= new_pause:
            return "halt", restriction_state, new_pause
        return "full", restriction_state, new_pause

    # threshold rule with hysteresis
    if peak > 0:
        dd = nav / peak - 1.0
    else:
        dd = 0.0
    if restriction_state == "halt":
        # only lift when recovered to recover_to of peak (i.e. dd > -(1-recover_to))
        if dd >= -(1 - rule.recover_to):
            return "full", "full", paused_until
        return "halt", "halt", paused_until
    if restriction_state == "half":
        if dd <= rule.halt_at:
            return "halt", "halt", paused_until
        if dd >= -(1 - rule.recover_to):
            return "full", "full", paused_until
        return "half", "half", paused_until
    # full
    if dd <= rule.halt_at:
        return "halt", "halt", paused_until
    if dd <= rule.half_at:
        return "half", "half", paused_until
    return "full", "full", paused_until


def run_backtest(prices: pd.DataFrame, spy: pd.Series, vix: pd.Series,
                 inst_lookup: dict, rule: DDRule) -> BTResult:
    universe = [t for t in UNIVERSE if t in prices.columns]
    # Trim to test window
    dates = prices.loc[TEST_START:TEST_END].index
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash = INITIAL_CAPITAL
    positions: dict[str, float] = {}
    entry_dates: dict[str, str] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []
    n_trades = 0

    # rebalance: weekly (first day of each ISO week)
    rebal_idx: set[int] = set()
    last_period = None
    for i, d in enumerate(dates):
        key = (d.year, d.isocalendar()[1])
        if key != last_period:
            rebal_idx.add(i)
            last_period = key

    spy_aligned = spy.reindex(dates).ffill()
    spy_ret = spy_aligned.pct_change().fillna(0.0)
    vix_aligned = vix.reindex(dates).ffill()

    paused_until: pd.Timestamp | None = None
    restriction_state = "full"
    peak_nav = INITIAL_CAPITAL
    paused_days = 0
    half_days = 0
    full_days = 0
    dd_events = 0
    in_event = False
    event_trough_date: pd.Timestamp | None = None
    recovery_days: list[int] = []

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    for i, d in enumerate(dates):
        # mark-to-market
        nav = cash
        for tk, sh in positions.items():
            px = prices[tk].iloc[prices.index.get_loc(d)] if d in prices.index else np.nan
            if not np.isnan(px):
                nav += sh * float(px)
        equity_curve.append((d, nav))
        if nav > peak_nav:
            peak_nav = nav
        dd_now = nav / peak_nav - 1.0 if peak_nav > 0 else 0.0

        # DD event tracking (for recovery-time metric)
        if dd_now <= -0.05 and not in_event:
            in_event = True
            event_trough_date = d
        if in_event:
            if event_trough_date is None or nav < float(equity_curve[dates.get_loc(event_trough_date)][1]):
                event_trough_date = d
            if dd_now >= -0.005:
                dd_events += 1
                recovery_days.append((d - event_trough_date).days)
                in_event = False
                event_trough_date = None

        # Decide regime for this day
        regime, restriction_state, paused_until = _action_at_date(
            rule, nav=nav, peak=peak_nav,
            paused_until=paused_until, today=d,
            vix_today=float(vix_aligned.iloc[i]) if not np.isnan(vix_aligned.iloc[i]) else 0.0,
            restriction_state=restriction_state,
            spy_ret_today=float(spy_ret.iloc[i]),
            prev_day_loss_armed_until=paused_until,
        )
        if regime == "halt":
            paused_days += 1
        elif regime == "half":
            half_days += 1
        else:
            full_days += 1

        if i not in rebal_idx:
            continue

        # Build BUY candidate set: inst_score > threshold
        candidates = []
        date_iso = d.date().isoformat()
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score > INST_THRESHOLD:
                try:
                    px = float(prices[tk].iloc[prices.index.get_loc(d)])
                except (KeyError, IndexError):
                    continue
                if px > 0 and not np.isnan(px):
                    candidates.append({"ticker": tk, "score": score, "price": px})
        candidates.sort(key=lambda c: -c["score"])

        # SELL exits: position no longer in inst-score>thr OR held > 90 days
        for tk in list(positions.keys()):
            score = inst_lookup.get((tk, date_iso), 0.0)
            entry = entry_dates.get(tk)
            held_days = (d.date() - pd.Timestamp(entry).date()).days if entry else 0
            try:
                px = float(prices[tk].iloc[prices.index.get_loc(d)])
            except (KeyError, IndexError):
                continue
            if score <= INST_THRESHOLD or held_days > 90:
                sh = positions.pop(tk)
                sell_fill = px * (1 - slip)
                proceeds = sh * sell_fill * (1 - spread)
                cash += proceeds
                entry_dates.pop(tk, None)
                n_trades += 1

        # BUY logic: gated by regime
        if regime == "halt":
            continue
        size_mult = 0.5 if regime == "half" else 1.0
        slots = MAX_POS - len(positions)
        for c in candidates[:slots]:
            target = nav * POS_SIZE_PCT * size_mult
            if target < 100 or target > cash * 0.95:
                target = min(cash * 0.95, target)
            if target < 100:
                continue
            buy_fill = c["price"] * (1 + slip)
            shares = target / buy_fill
            cost = shares * buy_fill * (1 + spread)
            if cost > cash:
                continue
            cash -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = date_iso
            n_trades += 1

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    metrics = compute_metrics(eq)
    return BTResult(
        name=rule.name,
        equity=eq,
        metrics=metrics,
        paused_days=paused_days,
        half_days=half_days,
        full_days=full_days,
        dd_events=dd_events,
        recovery_days_after_events=recovery_days,
        n_trades=n_trades,
    )


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(eq: pd.Series) -> dict:
    if eq.empty or len(eq) < 2:
        return {"error": "insufficient_data"}
    ret = eq.pct_change().dropna()
    days = (eq.index[-1] - eq.index[0]).days
    years = max(days / 365.25, 0.001)
    final = float(eq.iloc[-1])
    init = float(eq.iloc[0])
    cagr = (final / init) ** (1 / years) - 1
    vol = float(ret.std() * math.sqrt(TRADING_DAYS))
    sharpe = (ret.mean() * TRADING_DAYS) / vol if vol > 0 else 0.0
    peak = eq.expanding().max()
    dd = (eq - peak) / peak
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    return {
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "calmar": round(calmar, 2),
        "vol_ann_pct": round(vol * 100, 2),
        "final_value": round(final, 2),
        "years": round(years, 2),
    }


# ── Driver ─────────────────────────────────────────────────────────────────

def run_all() -> dict:
    prices = load_prices(UNIVERSE + ["SPY"])
    if "SPY" not in prices.columns:
        raise RuntimeError("SPY price load failed")
    spy = prices["SPY"]
    vix = load_vix()
    log.info("Loading historical inst_score lookup")
    inst_lookup = load_inst_lookup(UNIVERSE)
    log.info("inst_lookup entries: %d", len(inst_lookup))

    results = {}
    for rule in VARIANTS:
        log.info("Running %s", rule.name)
        r = run_backtest(prices, spy, vix, inst_lookup, rule)
        td = max(r.paused_days + r.half_days + r.full_days, 1)
        years = r.metrics.get("years", 1.0)
        paused_per_yr = r.paused_days / years if years > 0 else 0
        half_per_yr = r.half_days / years if years > 0 else 0
        avg_rec = float(np.mean(r.recovery_days_after_events)) if r.recovery_days_after_events else None
        results[rule.name] = {
            "metrics": r.metrics,
            "paused_days": r.paused_days,
            "half_days": r.half_days,
            "full_days": r.full_days,
            "paused_days_per_year": round(paused_per_yr, 1),
            "half_days_per_year": round(half_per_yr, 1),
            "dd_events_lt_5pct": r.dd_events,
            "avg_recovery_days": round(avg_rec, 1) if avg_rec is not None else None,
            "n_trades": r.n_trades,
        }

    # SPY benchmark
    spy_window = spy.loc[TEST_START:TEST_END]
    spy_eq = (spy_window / float(spy_window.iloc[0])) * INITIAL_CAPITAL
    results["SPY_buyhold"] = {
        "metrics": compute_metrics(spy_eq),
        "paused_days": 0,
        "n_trades": 0,
    }

    return results


def verdict_for(results: dict) -> dict:
    base = results["V0_baseline"]["metrics"]
    out = {}
    for name, r in results.items():
        if name in ("V0_baseline", "SPY_buyhold"):
            out[name] = "BASELINE" if name == "V0_baseline" else "BENCHMARK"
            continue
        m = r["metrics"]
        calmar_lift = m["calmar"] - base["calmar"]
        dd_better = m["max_dd_pct"] > base["max_dd_pct"]  # less negative
        if calmar_lift > 0.30:
            v = f"SHIP (Calmar +{calmar_lift:.2f})"
        elif m["sharpe"] >= base["sharpe"] and dd_better:
            v = f"SHIP (Sharpe ge baseline & DD shallower)"
        else:
            v = "NO-SHIP"
        out[name] = v
    return out


def write_findings(results: dict, verdicts: dict) -> Path:
    path = OUT / "exp102_findings.md"
    lines = [
        "# exp102: Portfolio-level drawdown control",
        "",
        f"Window: {TEST_START.date()} -> {TEST_END.date()} (W6 holdout).",
        f"Universe: 30 large-caps (exp96). Strategy: inst_score>0.03 long-only weekly EW, max {MAX_POS} positions, {SLIP_BPS}bps/side slippage + {SPREAD_BPS}bps spread.",
        "",
        "## Variants",
        "",
        "| Variant | CAGR% | Sharpe | MaxDD% | Calmar | Vol% | Trades | Paused d/yr | Half d/yr | DD>5% events | Avg recovery d | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in results.items():
        m = r["metrics"]
        lines.append(
            f"| {name} | {m.get('cagr_pct',0):.2f} | {m.get('sharpe',0):.2f} | "
            f"{m.get('max_dd_pct',0):.2f} | {m.get('calmar',0):.2f} | "
            f"{m.get('vol_ann_pct',0):.2f} | {r.get('n_trades','-')} | "
            f"{r.get('paused_days_per_year','-')} | {r.get('half_days_per_year','-')} | "
            f"{r.get('dd_events_lt_5pct','-')} | {r.get('avg_recovery_days','-')} | "
            f"{verdicts.get(name,'-')} |"
        )
    base = results["V0_baseline"]["metrics"]
    spy = results["SPY_buyhold"]["metrics"]
    lines += [
        "",
        f"## Baseline vs SPY (W6)",
        f"- Baseline inst_score gate: CAGR {base['cagr_pct']:.2f}% / Sharpe {base['sharpe']:.2f} / MaxDD {base['max_dd_pct']:.2f}% / Calmar {base['calmar']:.2f}",
        f"- SPY buy-and-hold:        CAGR {spy['cagr_pct']:.2f}% / Sharpe {spy['sharpe']:.2f} / MaxDD {spy['max_dd_pct']:.2f}% / Calmar {spy['calmar']:.2f}",
        "",
        "## Verdict rule",
        "- Calmar > baseline + 0.30 -> SHIP",
        "- Sharpe >= baseline AND MaxDD shallower -> SHIP",
        "- Else -> NO-SHIP",
        "",
        "Reset: V1/V2/V3 lift halt/half once NAV recovers to 95% of peak.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    results = run_all()
    verdicts = verdict_for(results)
    json_path = OUT / "exp102_results.json"
    json_path.write_text(json.dumps({"results": results, "verdicts": verdicts},
                                    indent=2), encoding="utf-8")
    md_path = write_findings(results, verdicts)
    log.info("Wrote %s + %s", json_path.name, md_path.name)
    print("\n=== exp102 summary ===")
    for name, r in results.items():
        m = r["metrics"]
        print(f"{name:22s} CAGR {m.get('cagr_pct',0):>6.2f}%  "
              f"Sharpe {m.get('sharpe',0):>5.2f}  "
              f"MaxDD {m.get('max_dd_pct',0):>7.2f}%  "
              f"Calmar {m.get('calmar',0):>5.2f}  "
              f"=> {verdicts.get(name,'-')}")


if __name__ == "__main__":
    main()
