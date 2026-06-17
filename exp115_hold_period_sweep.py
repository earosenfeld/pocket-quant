"""
exp115: Hold-period sweep on inst_score BUY gate.

Question
--------
Production exits inst_score>0.03 entries on signal-flip / trailing-stop /
~90d time cap — average hold is open-ended (typically 15-30 trading days).
Would a FIXED-hold rule (always exit at H days) outperform?

Variants
--------
H ∈ {5, 10, 15, 20, 30, 45, 60, 90} trading days.
Plus a PROD-like baseline: signal-flip exit (inst_score<=0.03) + 90-day cap,
no trailing stops (matches strategy_backtest.py default exit logic).

Strategy core: same plumbing as exp111 — inst_score>0.03 weekly rebalance,
30-ticker large-cap universe, equal-weight up to 16 positions, 3bps slippage
+ 5bps spread, $100k initial capital. Window = W6 (2022-04-01 → 2025-04-01).

Verdict rule
------------
H* Sharpe >= prod_baseline + 0.10 → SHIP (recommend fixed H* hold)
All H <= prod_baseline            → trailing/signal exits are right (NO-SHIP)
H* roughly == prod with simpler   → SHIP (simplicity dividend)
                code path
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp115")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRADING_DAYS = 252
TEST_START = pd.Timestamp("2022-04-01")
TEST_END = pd.Timestamp("2025-04-01")
DATA_START = "2021-01-01"
DATA_END = "2025-04-30"
SLIP_BPS = 3.0
SPREAD_BPS = 5.0
INITIAL_CAPITAL = 100_000.0
MAX_POS = 16
INST_THRESHOLD = 0.03
POSITION_SIZE_PCT = 0.08  # production default

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]

# Hold-period variants in TRADING days; None = production baseline (signal-flip + 90d cap)
HOLD_VARIANTS: list[Optional[int]] = [None, 5, 10, 15, 20, 30, 45, 60, 90]


# ── Data loading ───────────────────────────────────────────────────────────

def load_prices(tickers: list[str]) -> pd.DataFrame:
    log.info("Loading prices for %d tickers", len(tickers))
    panel = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=DATA_START, end=DATA_END, auto_adjust=True)
            if df is not None and not df.empty:
                panel[t] = df["Close"]
        except Exception as e:
            log.debug("price load failed %s: %s", t, e)
    df = pd.DataFrame(panel)
    df.index = df.index.tz_localize(None)
    return df.ffill()


def load_inst_lookup(tickers: list[str]) -> dict:
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers,
        start_date=DATA_START,
        end_date=DATA_END,
    )


# ── Backtest engine ────────────────────────────────────────────────────────

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    n_trades: int            # SELLs (= completed round-trips)
    n_buys: int
    n_wins: int              # SELLs that closed at price > entry (after costs ignored)
    avg_hold_days: float     # average actual hold in CALENDAR days


def run_backtest(prices: pd.DataFrame, inst_lookup: dict,
                 hold_days: Optional[int]) -> BTResult:
    """
    If hold_days is None → production baseline:
        exit when inst_score <= INST_THRESHOLD OR held > 90 calendar days.
    Else:
        exit exactly after `hold_days` TRADING days, regardless of signal.
    """
    universe = [t for t in UNIVERSE if t in prices.columns]
    dates = prices.loc[TEST_START:TEST_END].index
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash = INITIAL_CAPITAL
    positions: dict[str, float] = {}        # ticker -> shares
    entry_dates: dict[str, pd.Timestamp] = {}
    entry_idx: dict[str, int] = {}          # trading-day index at entry
    entry_fill: dict[str, float] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []
    holds: list[float] = []
    n_buys = 0
    n_sells = 0
    n_wins = 0

    # Build weekly rebalance index set
    rebal_idx: set[int] = set()
    last_period = None
    for i, d in enumerate(dates):
        key = (d.year, d.isocalendar()[1])
        if key != last_period:
            rebal_idx.add(i)
            last_period = key

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    def _price(tk: str, d: pd.Timestamp) -> Optional[float]:
        try:
            px = float(prices[tk].iloc[prices.index.get_loc(d)])
            if math.isnan(px) or px <= 0:
                return None
            return px
        except (KeyError, IndexError):
            return None

    for i, d in enumerate(dates):
        # Mark-to-market
        nav = cash
        for tk, sh in positions.items():
            px = _price(tk, d)
            if px is not None:
                nav += sh * px
        equity_curve.append((d, nav))

        # ── Time-based exits fire EVERY trading day (not just rebal) ──────
        if hold_days is not None:
            for tk in list(positions.keys()):
                e_i = entry_idx.get(tk)
                if e_i is None:
                    continue
                if (i - e_i) >= hold_days:
                    px = _price(tk, d)
                    if px is None:
                        continue
                    sh = positions.pop(tk)
                    sell_fill = px * (1 - slip)
                    proceeds = sh * sell_fill * (1 - spread)
                    cash += proceeds
                    ed = entry_dates.pop(tk)
                    entry_idx.pop(tk, None)
                    ef = entry_fill.pop(tk, 0.0)
                    holds.append((d - ed).days)
                    n_sells += 1
                    if sell_fill > ef:
                        n_wins += 1

        # Only run signal-flip/buy logic on rebal days
        if i not in rebal_idx:
            continue

        date_iso = d.date().isoformat()

        # ── Signal-flip + 90d cap exits (production baseline only) ───────
        if hold_days is None:
            for tk in list(positions.keys()):
                score = inst_lookup.get((tk, date_iso), 0.0)
                ed = entry_dates.get(tk)
                held_days_cal = (d.date() - ed.date()).days if ed is not None else 0
                if score <= INST_THRESHOLD or held_days_cal > 90:
                    px = _price(tk, d)
                    if px is None:
                        continue
                    sh = positions.pop(tk)
                    sell_fill = px * (1 - slip)
                    proceeds = sh * sell_fill * (1 - spread)
                    cash += proceeds
                    entry_dates.pop(tk, None)
                    entry_idx.pop(tk, None)
                    ef = entry_fill.pop(tk, 0.0)
                    holds.append((d - ed).days if ed is not None else 0)
                    n_sells += 1
                    if sell_fill > ef:
                        n_wins += 1

        # ── BUY candidates ───────────────────────────────────────────────
        candidates = []
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score > INST_THRESHOLD:
                px = _price(tk, d)
                if px is not None:
                    candidates.append({"ticker": tk, "score": score, "price": px})
        candidates.sort(key=lambda c: -c["score"])

        slots = MAX_POS - len(positions)
        for c in candidates[:slots]:
            target = nav * POSITION_SIZE_PCT
            target = min(target, cash * 0.95)
            if target < 100:
                continue
            buy_fill = c["price"] * (1 + slip)
            shares = target / buy_fill
            cost = shares * buy_fill * (1 + spread)
            if cost > cash:
                continue
            cash -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = d
            entry_idx[c["ticker"]] = i
            entry_fill[c["ticker"]] = buy_fill
            n_buys += 1

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    metrics = compute_metrics(eq)
    name = "prod_baseline" if hold_days is None else f"H{hold_days}"
    return BTResult(
        name=name,
        equity=eq,
        metrics=metrics,
        n_trades=n_sells,
        n_buys=n_buys,
        n_wins=n_wins,
        avg_hold_days=float(np.mean(holds)) if holds else 0.0,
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
    log.info("Loading historical inst_score lookup")
    inst_lookup = load_inst_lookup(UNIVERSE)
    log.info("inst_lookup entries: %d", len(inst_lookup))

    results: dict = {}
    for hold in HOLD_VARIANTS:
        label = "prod_baseline" if hold is None else f"H{hold}"
        log.info("Running %s", label)
        r = run_backtest(prices, inst_lookup, hold)
        years = r.metrics.get("years", 1.0) or 1.0
        results[label] = {
            "hold_days": hold,
            "metrics": r.metrics,
            "n_buys": r.n_buys,
            "n_sells": r.n_trades,
            "hit_rate_pct": round((r.n_wins / r.n_trades * 100), 2) if r.n_trades else 0.0,
            "avg_hold_days_cal": round(r.avg_hold_days, 1),
            "turnover_per_yr": round((r.n_buys + r.n_trades) / years, 1),
        }

    spy_window = spy.loc[TEST_START:TEST_END]
    spy_eq = (spy_window / float(spy_window.iloc[0])) * INITIAL_CAPITAL
    results["SPY_buyhold"] = {
        "hold_days": None,
        "metrics": compute_metrics(spy_eq),
        "n_buys": 1,
        "n_sells": 0,
        "hit_rate_pct": 0.0,
        "avg_hold_days_cal": 0.0,
        "turnover_per_yr": 0.0,
    }
    return results


def verdict_for(results: dict) -> tuple[str, str, dict]:
    """
    Returns (overall_verdict, best_variant_name, per_variant_dict).
    """
    prod = results["prod_baseline"]["metrics"]
    prod_sharpe = prod["sharpe"]

    per_variant: dict[str, str] = {}
    best_name = "prod_baseline"
    best_sharpe = prod_sharpe

    for name, r in results.items():
        if name in ("prod_baseline", "SPY_buyhold"):
            per_variant[name] = "BASELINE" if name == "prod_baseline" else "BENCHMARK"
            continue
        m = r["metrics"]
        lift = m["sharpe"] - prod_sharpe
        per_variant[name] = (
            f"Sharpe {m['sharpe']:.2f} vs prod {prod_sharpe:.2f} "
            f"(Δ {lift:+.2f}), CAGR {m['cagr_pct']:.1f}%, MaxDD {m['max_dd_pct']:.1f}%, "
            f"turnover {r['turnover_per_yr']:.0f}/yr, hit {r['hit_rate_pct']:.1f}%"
        )
        if m["sharpe"] > best_sharpe:
            best_sharpe = m["sharpe"]
            best_name = name

    if best_name == "prod_baseline":
        overall = "NO-SHIP"
    elif (best_sharpe - prod_sharpe) >= 0.10:
        overall = "SHIP"
    elif (best_sharpe - prod_sharpe) >= -0.05:
        # within noise: simpler code is a win
        overall = "SHIP_SIMPLIFY"
    else:
        overall = "NO-SHIP"
    return overall, best_name, per_variant


def write_findings(results: dict, overall: str, best_name: str,
                   per_variant: dict) -> Path:
    path = OUT / "exp115_findings.md"
    lines = [
        "# exp115: Hold-period sweep on inst_score gate\n\n",
        "**Window:** 2022-04-01 → 2025-04-01 (W6 holdout)\n",
        f"**Universe:** {len(UNIVERSE)} large-cap, inst_score>{INST_THRESHOLD} gate, weekly rebal\n",
        f"**Costs:** {SLIP_BPS:.0f} bps slippage/side + {SPREAD_BPS:.0f} bps spread\n",
        f"**Sizing:** equal-weight {POSITION_SIZE_PCT*100:.0f}% per position, ≤{MAX_POS} positions\n\n",
        f"## Overall verdict: **{overall}** (best variant: {best_name})\n\n",
        "## Results\n\n",
        "| Variant | HoldDays | Sharpe | CAGR | MaxDD | Calmar | Vol | Buys | Sells | Hit% | AvgHoldCal | Turnover/yr |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ]
    order = ["prod_baseline"] + [f"H{h}" for h in HOLD_VARIANTS if h is not None] + ["SPY_buyhold"]
    for name in order:
        r = results[name]
        m = r["metrics"]
        hd = r.get("hold_days")
        hd_s = "signal+90d" if hd is None and name == "prod_baseline" else (
            "—" if hd is None else f"{hd}"
        )
        lines.append(
            f"| {name} | {hd_s} | {m.get('sharpe','—')} | {m.get('cagr_pct','—')}% | "
            f"{m.get('max_dd_pct','—')}% | {m.get('calmar','—')} | "
            f"{m.get('vol_ann_pct','—')}% | {r.get('n_buys','—')} | "
            f"{r.get('n_sells','—')} | {r.get('hit_rate_pct','—')}% | "
            f"{r.get('avg_hold_days_cal','—')} | {r.get('turnover_per_yr','—')} |\n"
        )
    lines.append("\n## Per-variant verdict\n\n")
    for k, v in per_variant.items():
        lines.append(f"- **{k}** — {v}\n")
    lines.append("\n## Notes\n\n")
    lines.append("- HoldDays counts TRADING days (≈5/week). Avg-hold-cal counts CALENDAR days.\n")
    lines.append("- Hit% = % of completed sells where sell-fill price > entry-fill price (gross of subsequent compounding).\n")
    lines.append("- SHIP rule: best fixed-H Sharpe ≥ prod_baseline + 0.10.\n")
    lines.append("- SHIP_SIMPLIFY: best fixed-H Sharpe within 0.05 of prod — simpler code path wins.\n")
    lines.append("- NO-SHIP otherwise: production exit logic (signal-flip + 90d cap) is right.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return path


def main():
    log.info("exp115 starting")
    results = run_all()
    overall, best_name, per_variant = verdict_for(results)
    json_path = OUT / "exp115_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "verdict": overall,
            "best_variant": best_name,
            "per_variant_verdict": per_variant,
            "results": results,
        }, f, indent=2)
    md_path = write_findings(results, overall, best_name, per_variant)
    log.info("Overall verdict: %s (best=%s)", overall, best_name)
    log.info("Wrote %s", json_path)
    log.info("Wrote %s", md_path)
    print(f"VERDICT={overall} BEST={best_name}")
    order = ["prod_baseline"] + [f"H{h}" for h in HOLD_VARIANTS if h is not None] + ["SPY_buyhold"]
    for name in order:
        m = results[name]["metrics"]
        print(f"  {name:15s} Sharpe={m.get('sharpe','—')} "
              f"CAGR={m.get('cagr_pct','—')}% MaxDD={m.get('max_dd_pct','—')}% "
              f"Calmar={m.get('calmar','—')}")


if __name__ == "__main__":
    main()
