"""
exp111: Kelly multiplier sweep — is half-Kelly better than quarter?

Quarter-Kelly (0.25x) is the just-shipped default sizing for deployment_plan
(opt-in via sizing_mode="kelly_quarter"). Full Kelly is mathematically
optimal but volatile; half-Kelly is the classic "Thorp compromise". This
sweep measures Sharpe, CAGR, MaxDD, and Calmar across 5 multipliers on
the W6 holdout (2022-04-01 -> 2025-04-01).

Variants
--------
V1 Quarter-Kelly    (0.25x)  cap 60% per position
V2 Third-Kelly      (0.33x)  cap 45%
V3 Half-Kelly       (0.50x)  cap 30%
V4 Two-thirds-Kelly (0.67x)  cap 25%
V5 Full-Kelly       (1.00x)  cap 20% (academic only)

Strategy core: inst_score > 0.03 long-only weekly rebalance on a
~30-ticker large-cap universe overlapping ticker_kelly_params.json,
3bps/side slippage + 5bps spread, equal-weight up to 16 positions
BEFORE Kelly scaling — Kelly determines DOLLAR weight per slot.

Verdict rule:
  Half-Kelly Sharpe >= Quarter + 0.10           -> SHIP (UPGRADE_HALF)
  Two-thirds Sharpe >= Quarter + 0.10 best      -> UPGRADE_TWO_THIRDS
  Otherwise                                      -> KEEP_QUARTER
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("exp111")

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

UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "AMD", "AVGO", "TSLA", "NFLX",
    "JPM", "BAC", "GS", "MA", "V",
    "JNJ", "UNH", "PFE", "MRK", "LLY",
    "WMT", "HD", "COST", "KO", "PEP", "MCD",
    "XOM", "CVX",
    "BA", "DIS",
]


@dataclass
class KellyVariant:
    name: str
    multiplier: float
    cap_pct: float                # per-position dollar cap as fraction of NAV


VARIANTS = [
    KellyVariant("V1_quarter_kelly",     0.25, 0.60),
    KellyVariant("V2_third_kelly",       0.33, 0.45),
    KellyVariant("V3_half_kelly",        0.50, 0.30),
    KellyVariant("V4_two_thirds_kelly",  0.67, 0.25),
    KellyVariant("V5_full_kelly",        1.00, 0.20),
]


# ── Kelly params loader ────────────────────────────────────────────────────

def load_kelly_params() -> dict:
    path = OUT / "ticker_kelly_params.json"
    with open(path) as f:
        raw = json.load(f)
    defaults = raw["universe_defaults"]
    out: dict[str, dict] = {}
    for t in raw["tickers"]:
        out[t["ticker"]] = {
            "win_rate": t["win_rate"],
            "avg_win": t["avg_win"],
            "avg_loss": t["avg_loss"],
        }
    out["__default__"] = defaults
    return out


def kelly_fraction(params: dict, ticker: str, multiplier: float) -> float:
    """Return per-position Kelly fraction of NAV (capped to >=0, <=1)."""
    p = params.get(ticker, params["__default__"])
    win_rate = p["win_rate"]
    avg_win = p["avg_win"]
    avg_loss = p["avg_loss"]
    if avg_loss <= 0:
        return 0.0
    b = avg_win / avg_loss
    raw = (win_rate * b - (1.0 - win_rate)) / b
    if raw <= 0:
        return 0.0
    return max(0.0, raw * multiplier)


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


def load_inst_lookup(tickers: list[str]) -> dict:
    from inst_score_lookup import compute_inst_score_history
    return compute_inst_score_history(
        tickers=tickers,
        start_date=DATA_START,
        end_date="2025-04-30",
    )


# ── Backtest engine ────────────────────────────────────────────────────────

@dataclass
class BTResult:
    name: str
    equity: pd.Series
    metrics: dict
    n_trades: int
    avg_kelly_pct: float
    avg_positions: float
    max_position_pct: float


def run_backtest(prices: pd.DataFrame, inst_lookup: dict,
                 kelly_params: dict, variant: KellyVariant) -> BTResult:
    universe = [t for t in UNIVERSE if t in prices.columns]
    dates = prices.loc[TEST_START:TEST_END].index
    if len(dates) < 50:
        raise RuntimeError("Insufficient dates")

    cash = INITIAL_CAPITAL
    positions: dict[str, float] = {}
    entry_dates: dict[str, str] = {}
    equity_curve: list[tuple[pd.Timestamp, float]] = []
    kelly_pct_used: list[float] = []
    pos_count_log: list[int] = []
    max_pos_pct = 0.0
    n_trades = 0

    rebal_idx: set[int] = set()
    last_period = None
    for i, d in enumerate(dates):
        key = (d.year, d.isocalendar()[1])
        if key != last_period:
            rebal_idx.add(i)
            last_period = key

    slip = SLIP_BPS / 10_000
    spread = SPREAD_BPS / 10_000

    for i, d in enumerate(dates):
        nav = cash
        for tk, sh in positions.items():
            try:
                px = float(prices[tk].iloc[prices.index.get_loc(d)])
                if not math.isnan(px):
                    nav += sh * px
            except (KeyError, IndexError):
                continue
        equity_curve.append((d, nav))
        pos_count_log.append(len(positions))

        # Track max single-position % of NAV
        if nav > 0:
            for tk, sh in positions.items():
                try:
                    px = float(prices[tk].iloc[prices.index.get_loc(d)])
                    pct = (sh * px) / nav
                    if pct > max_pos_pct:
                        max_pos_pct = pct
                except (KeyError, IndexError):
                    pass

        if i not in rebal_idx:
            continue

        date_iso = d.date().isoformat()

        # SELL exits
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

        # BUY candidates
        candidates = []
        for tk in universe:
            if tk in positions:
                continue
            score = inst_lookup.get((tk, date_iso), 0.0)
            if score > INST_THRESHOLD:
                try:
                    px = float(prices[tk].iloc[prices.index.get_loc(d)])
                except (KeyError, IndexError):
                    continue
                if px > 0 and not math.isnan(px):
                    candidates.append({"ticker": tk, "score": score, "price": px})
        candidates.sort(key=lambda c: -c["score"])

        slots = MAX_POS - len(positions)
        for c in candidates[:slots]:
            kfrac = kelly_fraction(kelly_params, c["ticker"], variant.multiplier)
            kfrac = min(kfrac, variant.cap_pct)
            if kfrac <= 0:
                continue
            target = nav * kfrac
            if target < 100:
                continue
            # don't spend more cash than we have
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
            entry_dates[c["ticker"]] = date_iso
            kelly_pct_used.append(kfrac)
            n_trades += 1

    eq = pd.Series({d: v for d, v in equity_curve}).sort_index()
    metrics = compute_metrics(eq)
    return BTResult(
        name=variant.name,
        equity=eq,
        metrics=metrics,
        n_trades=n_trades,
        avg_kelly_pct=float(np.mean(kelly_pct_used)) if kelly_pct_used else 0.0,
        avg_positions=float(np.mean(pos_count_log)) if pos_count_log else 0.0,
        max_position_pct=float(max_pos_pct),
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
        "sharpe_dd_ratio": round(sharpe / abs(max_dd), 2) if max_dd != 0 else 0,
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
    kelly_params = load_kelly_params()
    log.info("kelly params loaded: %d tickers (+ defaults)", len(kelly_params) - 1)

    results = {}
    for variant in VARIANTS:
        log.info("Running %s (mult=%.2f cap=%.0f%%)",
                 variant.name, variant.multiplier, variant.cap_pct * 100)
        r = run_backtest(prices, inst_lookup, kelly_params, variant)
        results[variant.name] = {
            "multiplier": variant.multiplier,
            "cap_pct": variant.cap_pct,
            "metrics": r.metrics,
            "n_trades": r.n_trades,
            "avg_kelly_pct_used": round(r.avg_kelly_pct * 100, 2),
            "avg_positions_held": round(r.avg_positions, 1),
            "max_position_pct_of_nav": round(r.max_position_pct * 100, 2),
        }

    spy_window = spy.loc[TEST_START:TEST_END]
    spy_eq = (spy_window / float(spy_window.iloc[0])) * INITIAL_CAPITAL
    results["SPY_buyhold"] = {
        "multiplier": None,
        "metrics": compute_metrics(spy_eq),
        "n_trades": 0,
    }
    return results


def verdict_for(results: dict) -> tuple[str, dict]:
    """Apply verdict rule. Returns (overall_verdict, per_variant_dict)."""
    q = results["V1_quarter_kelly"]["metrics"]
    per_variant = {}
    half = results["V3_half_kelly"]["metrics"]
    two_thirds = results["V4_two_thirds_kelly"]["metrics"]

    for name, r in results.items():
        if name == "SPY_buyhold":
            per_variant[name] = "BENCHMARK"
            continue
        if name == "V1_quarter_kelly":
            per_variant[name] = "BASELINE"
            continue
        m = r["metrics"]
        sharpe_lift = m["sharpe"] - q["sharpe"]
        per_variant[name] = (f"Sharpe {m['sharpe']:.2f} vs Q {q['sharpe']:.2f} "
                             f"(Δ {sharpe_lift:+.2f}), MaxDD {m['max_dd_pct']:.1f}%")

    half_lift = half["sharpe"] - q["sharpe"]
    two_thirds_lift = two_thirds["sharpe"] - q["sharpe"]
    # Heuristic: prefer two-thirds only if its lift is materially better than half
    if two_thirds_lift >= 0.10 and two_thirds_lift > half_lift + 0.05:
        overall = "UPGRADE_TWO_THIRDS"
    elif half_lift >= 0.10:
        overall = "UPGRADE_HALF"
    else:
        overall = "KEEP_QUARTER"
    return overall, per_variant


def write_findings(results: dict, overall: str, per_variant: dict) -> Path:
    path = OUT / "exp111_findings.md"
    lines = [
        "# exp111: Kelly multiplier sweep (quarter → full)\n\n",
        "**Window:** 2022-04-01 → 2025-04-01 (W6 holdout)\n",
        "**Universe:** ~30 large-cap, inst_score>0.03 gate, weekly rebalance, ≤16 positions\n",
        "**Costs:** 3 bps slippage/side + 5 bps spread\n",
        "**Sizing:** per-ticker Kelly fraction × multiplier, capped per variant\n\n",
        f"## Overall verdict: **{overall}**\n\n",
        "## Results\n\n",
        "| Variant | Mult | Cap | Sharpe | CAGR | MaxDD | Calmar | Sharpe/|DD| | Vol | Trades | Avg-K | AvgPos | MaxPos |\n",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    ]
    for name in ["V1_quarter_kelly", "V2_third_kelly", "V3_half_kelly",
                 "V4_two_thirds_kelly", "V5_full_kelly", "SPY_buyhold"]:
        r = results[name]
        m = r["metrics"]
        mult = r.get("multiplier")
        mult_s = f"{mult:.2f}" if mult is not None else "—"
        cap_s = f"{int(r.get('cap_pct', 0)*100)}%" if r.get('cap_pct') else "—"
        avg_k = r.get("avg_kelly_pct_used", "—")
        avg_pos = r.get("avg_positions_held", "—")
        max_pos = r.get("max_position_pct_of_nav", "—")
        lines.append(
            f"| {name} | {mult_s} | {cap_s} | {m.get('sharpe','—')} | "
            f"{m.get('cagr_pct','—')}% | {m.get('max_dd_pct','—')}% | "
            f"{m.get('calmar','—')} | {m.get('sharpe_dd_ratio','—')} | "
            f"{m.get('vol_ann_pct','—')}% | {r.get('n_trades','—')} | "
            f"{avg_k}% | {avg_pos} | {max_pos}% |\n"
        )
    lines.append("\n## Per-variant verdict\n\n")
    for k, v in per_variant.items():
        lines.append(f"- **{k}** — {v}\n")
    lines.append("\n## Notes\n\n")
    lines.append("- Sharpe-lift rule: a variant ships only if it beats quarter-Kelly Sharpe by ≥0.10.\n")
    lines.append("- Two-thirds preferred over half only if its lift exceeds half by ≥0.05 additional.\n")
    lines.append("- Cap-per-position shrinks with multiplier to keep single-name risk reasonable.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return path


def main():
    log.info("exp111 starting")
    results = run_all()
    overall, per_variant = verdict_for(results)
    json_path = OUT / "exp111_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "verdict": overall,
            "per_variant_verdict": per_variant,
            "results": results,
        }, f, indent=2)
    md_path = write_findings(results, overall, per_variant)
    log.info("Overall verdict: %s", overall)
    log.info("Wrote %s", json_path)
    log.info("Wrote %s", md_path)
    print(f"VERDICT={overall}")
    for name in ["V1_quarter_kelly", "V2_third_kelly", "V3_half_kelly",
                 "V4_two_thirds_kelly", "V5_full_kelly", "SPY_buyhold"]:
        m = results[name]["metrics"]
        print(f"  {name:25s} Sharpe={m.get('sharpe','—')} "
              f"CAGR={m.get('cagr_pct','—')}% MaxDD={m.get('max_dd_pct','—')}% "
              f"Calmar={m.get('calmar','—')}")


if __name__ == "__main__":
    main()
