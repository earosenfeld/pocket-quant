"""
exp108: ATR-based dynamic trailing stops vs current vol-conditional stops.

Hypothesis: per-ticker time-domain ATR(N) adapts faster to changing range
than VIX-conditional vol-bucket widths (current production). Test whether
ATR-based trailing stops improve Sharpe by avoiding whipsaw / catching
crashes earlier.

Strategy core: inst_score > 0.03 long-only weekly rebalance on the
exp96/exp102 30-ticker large-cap universe, equal-weight max 16 positions,
3 bps/side slippage + 5 bps spread. Exits: inst_score drops below gate,
or held >90 days, or trailing stop triggered.

Window: 2022-04-01 -> 2025-04-01 (W6 holdout).

Variants
--------
BL_no_stops        -- inst gate + 90d time-exit only (no trailing stop)
BL_vol_tier        -- production vol-tier + VIX widening
V1_atr14_K2.0      -- ATR(14) * 2.0 width
V_atr14_K1.5 ... K3.5 -- K sweep at ATR(14)
V_atr7_K2.5  / V_atr21_K2.5  -- period sweep
V2_atr_vix_cond    -- ATR(14) K=3.0 when VIX>22 else K=2.0 (matches prod widening)
V3_atr_tier_cond   -- ATR(14) K scaled by inst_score (high conviction -> wider)
V4_atr_combined    -- V2 + V3

Verdict rule:
  Best ATR variant Sharpe > BL_vol_tier + 0.10 -> SHIP
  Equal -> NO-SHIP (don't change working code)
  Worse -> NO-SHIP (production stops well-tuned)
"""

from __future__ import annotations

import json
import logging
import math
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp108")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2021-01-01"
SLIP_BPS = 3.0
SPREAD_BPS = 5.0
INITIAL_CAPITAL = 100_000.0
MAX_POS = 16
INST_THRESHOLD = 0.03
POS_SIZE_PCT = 0.08
HOLD_MAX_DAYS = 90

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

# Stop-width clamps (mirror production)
STOP_MIN_PCT = 0.05
STOP_MAX_PCT = 0.30  # widened from prod 25% to allow K=3.5 to express


# Stop spec ------------------------------------------------------------------

@dataclass
class StopSpec:
    name: str
    kind: str                 # "none" | "vol_tier" | "atr"
    atr_period: int = 14
    K: float = 2.5
    vix_conditional: bool = False     # K_high when VIX>22 else K
    K_high: float = 3.0
    tier_conditional: bool = False    # widen by inst_score quantile
    # vol_tier specifics
    vix_widen: bool = True


VARIANTS: list[StopSpec] = [
    StopSpec("BL_no_stops",       kind="none"),
    StopSpec("BL_vol_tier",       kind="vol_tier", vix_widen=True),
    # K sweep at ATR(14)
    StopSpec("V_atr14_K1.5",      kind="atr", atr_period=14, K=1.5),
    StopSpec("V1_atr14_K2.0",     kind="atr", atr_period=14, K=2.0),
    StopSpec("V_atr14_K2.5",      kind="atr", atr_period=14, K=2.5),
    StopSpec("V_atr14_K3.0",      kind="atr", atr_period=14, K=3.0),
    StopSpec("V_atr14_K3.5",      kind="atr", atr_period=14, K=3.5),
    # Period sweep at K=2.5
    StopSpec("V_atr7_K2.5",       kind="atr", atr_period=7,  K=2.5),
    StopSpec("V_atr21_K2.5",      kind="atr", atr_period=21, K=2.5),
    # Conditional variants
    StopSpec("V2_atr_vix_cond",   kind="atr", atr_period=14, K=2.0, vix_conditional=True, K_high=3.0),
    StopSpec("V3_atr_tier_cond",  kind="atr", atr_period=14, K=2.0, tier_conditional=True),
    StopSpec("V4_atr_combined",   kind="atr", atr_period=14, K=2.0, vix_conditional=True, K_high=3.0, tier_conditional=True),
]


# Data loading ---------------------------------------------------------------

def load_ohlc(tickers: list[str]) -> dict[str, pd.DataFrame]:
    log.info("Loading OHLC for %d tickers", len(tickers))
    out = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=DATA_START, end="2025-04-30",
                                      auto_adjust=True)
            if df is not None and not df.empty:
                df.index = df.index.tz_localize(None)
                out[t] = df[["Open", "High", "Low", "Close"]].copy()
        except Exception as e:
            log.debug("ohlc load failed %s: %s", t, e)
    return out


def load_vix() -> pd.Series:
    df = yf.Ticker("^VIX").history(start=DATA_START, end="2025-04-30",
                                   auto_adjust=True)
    s = df["Close"].copy()
    s.index = s.index.tz_localize(None).normalize()
    return s


def load_inst_lookup(tickers: list[str]) -> dict:
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers, start_date=DATA_START, end_date="2025-04-30",
    )


# ATR / vol helpers ----------------------------------------------------------

def compute_atr_series(ohlc: pd.DataFrame, period: int) -> pd.Series:
    """Wilder-style ATR via simple rolling mean of True Range."""
    high = ohlc["High"]
    low = ohlc["Low"]
    close = ohlc["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def vol_tier_width(daily_vol_pct: float) -> float:
    """Production vol-tier bucket; returns trail fraction (e.g. 0.13)."""
    if daily_vol_pct < 1.0: return 0.10
    if daily_vol_pct < 1.8: return 0.13
    if daily_vol_pct < 2.5: return 0.16
    if daily_vol_pct < 3.5: return 0.20
    if daily_vol_pct < 5.0: return 0.25
    return 0.30


def vix_multiplier(vix: float) -> float:
    if vix > 22.0: return 1.25
    if vix < 15.0: return 0.70
    return 1.00


def stop_width_for(spec: StopSpec, *, ohlc: pd.DataFrame, idx: int,
                   vix_today: float, inst_score: float) -> Optional[float]:
    """Return trailing-stop width as fraction of current price, or None
    if insufficient history / spec is no-stops."""
    if spec.kind == "none":
        return None
    close_now = float(ohlc["Close"].iloc[idx])
    if not (close_now > 0) or np.isnan(close_now):
        return None

    if spec.kind == "vol_tier":
        # 30-day daily vol %
        if idx < 30:
            return None
        rets = ohlc["Close"].iloc[max(0, idx - 30):idx].pct_change().dropna()
        if len(rets) < 5:
            return None
        dv = float(rets.std() * 100)
        base = vol_tier_width(dv)
        mult = vix_multiplier(vix_today) if spec.vix_widen else 1.0
        return max(STOP_MIN_PCT, min(STOP_MAX_PCT, base * mult))

    # atr
    period = spec.atr_period
    if idx < period + 1:
        return None
    atr_series = compute_atr_series(ohlc.iloc[max(0, idx - period * 4):idx + 1], period)
    atr = atr_series.iloc[-1]
    if atr is None or np.isnan(atr):
        return None
    K = spec.K_high if (spec.vix_conditional and vix_today > 22.0) else spec.K
    if spec.tier_conditional:
        # widen by inst_score: score in [-1,1]; high conviction -> 1.25× K
        # use sigmoid-ish in [0.85, 1.25] based on score
        s = max(-1.0, min(1.0, inst_score))
        K = K * (1.0 + 0.20 * s)  # score=0 -> K, score=1 -> K*1.20
    width = K * atr / close_now
    return float(max(STOP_MIN_PCT, min(STOP_MAX_PCT, width)))


# Backtest -------------------------------------------------------------------

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    n_trades: int = 0
    n_stop_exits: int = 0
    n_gate_exits: int = 0
    n_time_exits: int = 0
    wise_stops: int = 0       # stop fired and 20d-fwd > entry-trough (saved further loss)
    unwise_stops: int = 0     # stop fired but ticker recovered above stop within 20d


@dataclass
class Pos:
    shares: float
    entry_date: pd.Timestamp
    entry_iso: str
    max_close: float
    last_inst_score: float


def run_backtest(panel: dict[str, pd.DataFrame], spy: pd.Series, vix: pd.Series,
                 inst_lookup: dict, spec: StopSpec) -> BTResult:
    universe = [t for t in UNIVERSE if t in panel]
    dates = sorted(set().union(*[set(panel[t].index) for t in universe]))
    dates = [d for d in dates if TEST_START <= d <= TEST_END]
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash = INITIAL_CAPITAL
    positions: dict[str, Pos] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    rebal_idx: set[int] = set()
    last_period = None
    for i, d in enumerate(dates):
        key = (d.year, d.isocalendar()[1])
        if key != last_period:
            rebal_idx.add(i)
            last_period = key

    vix_aligned = vix.reindex(pd.DatetimeIndex(dates)).ffill()

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    n_trades = 0
    n_stop_exits = 0
    n_gate_exits = 0
    n_time_exits = 0
    wise_stops = 0
    unwise_stops = 0

    # Build per-ticker index lookups once
    ticker_loc: dict[str, dict[pd.Timestamp, int]] = {
        t: {d: i for i, d in enumerate(panel[t].index)} for t in universe
    }

    for i, d in enumerate(dates):
        date_iso = d.date().isoformat()
        vix_today = float(vix_aligned.iloc[i]) if not np.isnan(vix_aligned.iloc[i]) else 20.0

        # mark-to-market + update max_close
        nav = cash
        for tk, pos in positions.items():
            idx = ticker_loc[tk].get(d)
            if idx is None:
                continue
            px = float(panel[tk]["Close"].iloc[idx])
            if not np.isnan(px):
                nav += pos.shares * px
                if px > pos.max_close:
                    pos.max_close = px
        equity_curve.append((d, nav))

        # STOP CHECK (daily) — uses today's LOW vs stop level
        if spec.kind != "none":
            for tk in list(positions.keys()):
                pos = positions[tk]
                idx = ticker_loc[tk].get(d)
                if idx is None:
                    continue
                width = stop_width_for(spec, ohlc=panel[tk], idx=idx,
                                       vix_today=vix_today,
                                       inst_score=pos.last_inst_score)
                if width is None:
                    continue
                stop_level = pos.max_close * (1.0 - width)
                low_today = float(panel[tk]["Low"].iloc[idx])
                if not np.isnan(low_today) and low_today <= stop_level:
                    # fill at stop_level (assume gap-down filled at open if open<stop)
                    open_today = float(panel[tk]["Open"].iloc[idx])
                    fill = min(stop_level, open_today) if not np.isnan(open_today) else stop_level
                    sell_fill = fill * (1 - slip)
                    proceeds = pos.shares * sell_fill * (1 - spread)
                    cash += proceeds
                    n_trades += 1
                    n_stop_exits += 1
                    # win-rate check: 20d forward close vs stop_level
                    fwd_idx = idx + 20
                    if fwd_idx < len(panel[tk]):
                        fwd_close = float(panel[tk]["Close"].iloc[fwd_idx])
                        if fwd_close < stop_level:
                            wise_stops += 1
                        else:
                            unwise_stops += 1
                    positions.pop(tk)

        if i not in rebal_idx:
            continue

        # Rebalance: SELL by gate / time-exit, BUY new candidates
        for tk in list(positions.keys()):
            pos = positions[tk]
            idx = ticker_loc[tk].get(d)
            if idx is None:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            pos.last_inst_score = score
            held_days = (d.date() - pos.entry_date.date()).days
            px = float(panel[tk]["Close"].iloc[idx])
            if np.isnan(px):
                continue
            reason = None
            if score <= INST_THRESHOLD:
                reason = "gate"
            elif held_days > HOLD_MAX_DAYS:
                reason = "time"
            if reason:
                sell_fill = px * (1 - slip)
                proceeds = pos.shares * sell_fill * (1 - spread)
                cash += proceeds
                n_trades += 1
                if reason == "gate":
                    n_gate_exits += 1
                else:
                    n_time_exits += 1
                positions.pop(tk)

        # BUY
        candidates = []
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score > INST_THRESHOLD:
                idx = ticker_loc[tk].get(d)
                if idx is None:
                    continue
                px = float(panel[tk]["Close"].iloc[idx])
                if px > 0 and not np.isnan(px):
                    candidates.append((tk, score, px, idx))
        candidates.sort(key=lambda c: -c[1])
        slots = MAX_POS - len(positions)
        for tk, score, px, idx in candidates[:slots]:
            target = nav * POS_SIZE_PCT
            if target > cash * 0.95:
                target = cash * 0.95
            if target < 100:
                continue
            buy_fill = px * (1 + slip)
            shares = target / buy_fill
            cost = shares * buy_fill * (1 + spread)
            if cost > cash:
                continue
            cash -= cost
            positions[tk] = Pos(shares=shares, entry_date=d, entry_iso=date_iso,
                                max_close=px, last_inst_score=score)
            n_trades += 1

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    return BTResult(
        name=spec.name, equity=eq, metrics=compute_metrics(eq),
        n_trades=n_trades, n_stop_exits=n_stop_exits,
        n_gate_exits=n_gate_exits, n_time_exits=n_time_exits,
        wise_stops=wise_stops, unwise_stops=unwise_stops,
    )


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


# Driver ---------------------------------------------------------------------

def run_all() -> dict:
    panel = load_ohlc(UNIVERSE + ["SPY"])
    if "SPY" not in panel:
        raise RuntimeError("SPY price load failed")
    spy = panel["SPY"]["Close"]
    vix = load_vix()
    log.info("Loading historical inst_score lookup")
    inst_lookup = load_inst_lookup(UNIVERSE)
    log.info("inst_lookup entries: %d", len(inst_lookup))

    results = {}
    for spec in VARIANTS:
        log.info("Running %s", spec.name)
        r = run_backtest(panel, spy, vix, inst_lookup, spec)
        wise_total = r.wise_stops + r.unwise_stops
        win_rate = (r.wise_stops / wise_total * 100) if wise_total > 0 else None
        results[spec.name] = {
            "metrics": r.metrics,
            "n_trades": r.n_trades,
            "n_stop_exits": r.n_stop_exits,
            "n_gate_exits": r.n_gate_exits,
            "n_time_exits": r.n_time_exits,
            "wise_stops": r.wise_stops,
            "unwise_stops": r.unwise_stops,
            "stop_win_rate_pct": round(win_rate, 1) if win_rate is not None else None,
        }

    spy_window = spy.loc[TEST_START:TEST_END]
    spy_eq = (spy_window / float(spy_window.iloc[0])) * INITIAL_CAPITAL
    results["SPY_buyhold"] = {
        "metrics": compute_metrics(spy_eq),
        "n_trades": 0,
    }

    return results


def verdict_for(results: dict) -> dict:
    base = results["BL_vol_tier"]["metrics"]
    out = {"BL_no_stops": "BASELINE_NO_STOPS",
           "BL_vol_tier": "BASELINE_PRODUCTION",
           "SPY_buyhold": "BENCHMARK"}
    best_sharpe = base["sharpe"]
    best_name = None
    for name, r in results.items():
        if name in out:
            continue
        m = r["metrics"]
        delta = m["sharpe"] - base["sharpe"]
        if delta > 0.10:
            out[name] = f"SHIP (Sharpe +{delta:.2f})"
        elif abs(delta) <= 0.10:
            out[name] = f"NO-SHIP (~baseline {delta:+.2f})"
        else:
            out[name] = f"NO-SHIP ({delta:+.2f})"
        if m["sharpe"] > best_sharpe:
            best_sharpe = m["sharpe"]
            best_name = name
    out["_best_variant"] = best_name or "BL_vol_tier"
    out["_best_sharpe"] = best_sharpe
    return out


def write_findings(results: dict, verdicts: dict) -> Path:
    path = OUT / "exp108_findings.md"
    base = results["BL_vol_tier"]["metrics"]
    no_stops = results["BL_no_stops"]["metrics"]
    spy = results["SPY_buyhold"]["metrics"]
    best = verdicts.get("_best_variant", "BL_vol_tier")
    best_metrics = results[best]["metrics"] if best in results else base
    lift_vs_prod = best_metrics["sharpe"] - base["sharpe"]
    final_verdict = ("SHIP" if lift_vs_prod > 0.10 else "NO-SHIP")

    lines = [
        "# exp108: ATR-based dynamic trailing stops",
        "",
        f"Window: {TEST_START.date()} -> {TEST_END.date()} (W6 holdout).",
        f"Universe: 30 large-caps (exp96/exp102). Strategy: inst_score>{INST_THRESHOLD} long-only weekly EW, "
        f"max {MAX_POS} positions, {SLIP_BPS}bps/side slippage + {SPREAD_BPS}bps spread, 90d max hold.",
        "",
        "## Variants",
        "",
        "| Variant | CAGR% | Sharpe | MaxDD% | Calmar | Trades | Stop exits | Gate exits | Time exits | Stop win% | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in results.items():
        m = r["metrics"]
        wr = r.get("stop_win_rate_pct")
        lines.append(
            f"| {name} | {m.get('cagr_pct',0):.2f} | {m.get('sharpe',0):.2f} | "
            f"{m.get('max_dd_pct',0):.2f} | {m.get('calmar',0):.2f} | "
            f"{r.get('n_trades','-')} | {r.get('n_stop_exits','-')} | "
            f"{r.get('n_gate_exits','-')} | {r.get('n_time_exits','-')} | "
            f"{wr if wr is not None else '-'} | {verdicts.get(name,'-')} |"
        )
    lines += [
        "",
        "## Baselines (W6)",
        f"- BL_no_stops:       CAGR {no_stops['cagr_pct']:.2f}% / Sharpe {no_stops['sharpe']:.2f} / MaxDD {no_stops['max_dd_pct']:.2f}% / Calmar {no_stops['calmar']:.2f}",
        f"- BL_vol_tier (prod): CAGR {base['cagr_pct']:.2f}% / Sharpe {base['sharpe']:.2f} / MaxDD {base['max_dd_pct']:.2f}% / Calmar {base['calmar']:.2f}",
        f"- SPY buy-and-hold:  CAGR {spy['cagr_pct']:.2f}% / Sharpe {spy['sharpe']:.2f} / MaxDD {spy['max_dd_pct']:.2f}% / Calmar {spy['calmar']:.2f}",
        "",
        f"## Final verdict: {final_verdict}",
        f"- Best ATR variant: **{best}** (Sharpe {best_metrics['sharpe']:.2f}, lift vs prod {lift_vs_prod:+.2f})",
        "",
        "## Verdict rule",
        "- Best ATR variant Sharpe > BL_vol_tier + 0.10 -> SHIP",
        "- Equal -> NO-SHIP (don't change working code)",
        "- Worse -> NO-SHIP (production stops well-tuned)",
        "",
        "## Notes",
        "- Stop fills assume execution at min(stop_level, today_open) when intraday Low pierces stop; -3 bps slippage applied.",
        "- 'Stop win%' = % of stop exits where 20d forward Close was still below the stop level (i.e. stop saved further loss).",
        "- vol_tier baseline uses 30d daily-vol bucket (10-30%) with VIX widening (1.25x >22, 0.70x <15).",
        "- tier_conditional widens K by inst_score: K_eff = K * (1 + 0.20 * clamp(score, -1, 1)).",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    results = run_all()
    verdicts = verdict_for(results)
    json_path = OUT / "exp108_results.json"
    json_path.write_text(json.dumps({"results": results, "verdicts": verdicts},
                                    indent=2), encoding="utf-8")
    md_path = write_findings(results, verdicts)
    log.info("Wrote %s + %s", json_path.name, md_path.name)
    print("\n=== exp108 summary ===")
    for name, r in results.items():
        m = r["metrics"]
        print(f"{name:22s} CAGR {m.get('cagr_pct',0):>6.2f}%  "
              f"Sharpe {m.get('sharpe',0):>5.2f}  "
              f"MaxDD {m.get('max_dd_pct',0):>7.2f}%  "
              f"Calmar {m.get('calmar',0):>5.2f}  "
              f"=> {verdicts.get(name,'-')}")
    print(f"\nBest variant: {verdicts.get('_best_variant')} (Sharpe {verdicts.get('_best_sharpe')})")


if __name__ == "__main__":
    main()
