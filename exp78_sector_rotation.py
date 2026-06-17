"""
exp78: Sector Rotation Overlay — Standalone Strategy Backtest

Tests whether the sector momentum signal (already computed by sector_momentum.py)
generates alpha as a standalone rotation strategy. Four variants × three rebalance
frequencies = 12 strategy configurations.

Methodology: no look-ahead. Scores are computed at each rebalance date using ONLY
data available up to (and including) that date. Walk-forward over W6 holdout
(2022-04-01 → 2025-04-01, same window as all other exp* backtests).

Score formula (matches sector_momentum.py):
  score = rel_21d * 0.5 + rel_63d * 0.3 + rel_252d * 0.2
  where rel_Xd = sector return over X days − SPY return over X days

Strategies:
  TOP_2, TOP_3, TOP_5         equal-weight long, rebalance
  LONG_TOP_SHORT_BOTTOM       long top 2 / short bottom 2, market-neutral

Rebalance frequencies: weekly (Monday), monthly (1st trading day), quarterly

Costs: 5 bps slippage round-trip per trade (buy + sell of ETF position = 1 rebalance)

Benchmarks:
  SPY buy-and-hold
  60/40 (SPY+BND equal weight, rebalanced quarterly)
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
TRADING_DAYS_PER_YEAR = 252

# ── Universe ─────────────────────────────────────────────────────────────────
# 11 GICS sector ETFs + thematics from sector_momentum.py (exclude ARKK — too
# thematic + short history; exclude GLD/TLT — not equity sectors)
SECTOR_ETFS = [
    "XLK",   # Tech
    "XLF",   # Financials
    "XLV",   # Healthcare
    "XLE",   # Energy
    "XLI",   # Industrials
    "XLP",   # Cons. Staples
    "XLY",   # Cons. Discretionary
    "XLU",   # Utilities
    "XLB",   # Materials
    "XLC",   # Communication
    "XLRE",  # Real Estate
    "SMH",   # Semiconductors (thematic — large and liquid)
]
# Benchmark tickers
BENCH_TICKERS = ["SPY", "BND"]

BACKTEST_START = "2022-04-01"
BACKTEST_END   = "2025-04-01"
# Extra lookback needed for 252d window
DATA_START     = "2021-01-01"

SLIPPAGE_BPS = 5.0   # round-trip per ticker rebalanced
INITIAL_CAPITAL = 100_000.0

# Walk-forward sub-windows (6 windows, matching strategy_backtest.py convention)
SUBWINDOWS = [
    ("W1", "2022-04-01", "2022-10-01"),
    ("W2", "2022-10-01", "2023-04-01"),
    ("W3", "2023-04-01", "2023-10-01"),
    ("W4", "2023-10-01", "2024-04-01"),
    ("W5", "2024-04-01", "2024-10-01"),
    ("W6", "2024-10-01", "2025-04-01"),
]


# ── Data loading ──────────────────────────────────────────────────────────────

def _download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for all tickers. Returns wide DataFrame."""
    logger.info("Downloading prices for %d tickers (%s → %s)", len(tickers), start, end)
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]] if "Close" in raw.columns else raw
    closes = closes.dropna(how="all")
    # Forward-fill gaps up to 5 days (handles holidays/halts)
    closes = closes.ffill(limit=5)
    return closes


# ── Score computation (no look-ahead) ────────────────────────────────────────

def _compute_scores(prices: pd.DataFrame, spy_prices: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """
    Compute sector momentum composite scores as of `as_of` date.
    Uses only data up to and including `as_of`.
    Returns Series {ticker: score}, higher = stronger.
    """
    sub = prices.loc[:as_of]
    spy_sub = spy_prices.loc[:as_of]

    def _ret(s: pd.Series, days: int) -> float:
        if len(s) < days + 1:
            return 0.0
        return float((s.iloc[-1] / s.iloc[-days - 1] - 1) * 100)

    spy_21  = _ret(spy_sub, 21)
    spy_63  = _ret(spy_sub, 63)
    spy_252 = _ret(spy_sub, 252)

    scores = {}
    for col in prices.columns:
        col_data = sub[col].dropna()
        r21  = _ret(col_data, 21)  - spy_21
        r63  = _ret(col_data, 63)  - spy_63
        r252 = _ret(col_data, 252) - spy_252
        scores[col] = r21 * 0.5 + r63 * 0.3 + r252 * 0.2
    return pd.Series(scores)


# ── Rebalance date generation ─────────────────────────────────────────────────

def _get_rebalance_dates(trading_days: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """Return sorted list of rebalance dates from trading_days for given frequency."""
    dates = sorted(trading_days)
    if freq == "weekly":
        # First trading day of each ISO week
        seen_weeks = set()
        result = []
        for d in dates:
            wk = (d.year, d.isocalendar()[1])
            if wk not in seen_weeks:
                seen_weeks.add(wk)
                result.append(d)
        return result
    elif freq == "monthly":
        seen_months = set()
        result = []
        for d in dates:
            mo = (d.year, d.month)
            if mo not in seen_months:
                seen_months.add(mo)
                result.append(d)
        return result
    elif freq == "quarterly":
        seen_qtrs = set()
        result = []
        for d in dates:
            qtr = (d.year, (d.month - 1) // 3)
            if qtr not in seen_qtrs:
                seen_qtrs.add(qtr)
                result.append(d)
        return result
    else:
        raise ValueError(f"Unknown freq: {freq}")


# ── Core backtest engine ──────────────────────────────────────────────────────

@dataclass
class RunResult:
    label: str
    freq: str
    n_hold: int           # number of longs
    market_neutral: bool
    sharpe_gross: float
    sharpe_net: float
    cagr_gross: float
    cagr_net: float
    max_drawdown: float
    total_return_net: float
    n_rebalances: int
    avg_tickers_changed: float
    turnover_per_year: float
    beats_spy_windows: int   # out of 6
    subwindow_results: list[dict]
    equity_curve: pd.Series  # date → portfolio $ (net)


def _backtest_strategy(
    sector_prices: pd.DataFrame,
    spy_prices: pd.Series,
    bnd_prices: pd.Series,
    strategy: str,   # "TOP_2", "TOP_3", "TOP_5", "LONG_TOP_SHORT_BOTTOM"
    freq: str,       # "weekly", "monthly", "quarterly"
    slippage_bps: float = SLIPPAGE_BPS,
    initial_capital: float = INITIAL_CAPITAL,
) -> RunResult:
    """Run a single strategy × frequency combination."""
    n_map = {"TOP_2": 2, "TOP_3": 3, "TOP_5": 5}
    market_neutral = strategy == "LONG_TOP_SHORT_BOTTOM"
    n_long = 2 if market_neutral else n_map[strategy]
    n_short = 2 if market_neutral else 0

    # Trading day index within backtest window
    all_dates = sector_prices.index
    backtest_dates = all_dates[(all_dates >= BACKTEST_START) & (all_dates <= BACKTEST_END)]
    rebal_dates = _get_rebalance_dates(backtest_dates, freq)

    # State
    cash = initial_capital
    long_positions: dict[str, float] = {}   # ticker → shares
    short_positions: dict[str, float] = {}  # ticker → shares (absolute)
    short_entry_prices: dict[str, float] = {}

    equity_gross_curve = {}
    equity_net_curve = {}

    # Track costs separately
    total_slippage_cost = 0.0

    prev_longs: set[str] = set()
    prev_shorts: set[str] = set()
    n_rebalances = 0
    ticker_changes_list = []

    def _portfolio_value(date: pd.Timestamp, include_shorts=True) -> float:
        """Mark-to-market portfolio value."""
        val = cash
        for tkr, sh in long_positions.items():
            if tkr in sector_prices.columns and date in sector_prices.index:
                val += sh * sector_prices.loc[date, tkr]
        if include_shorts:
            for tkr, sh in short_positions.items():
                if tkr in sector_prices.columns and date in sector_prices.index:
                    # Short P&L: entry_price - current_price (per share)
                    pnl = (short_entry_prices[tkr] - sector_prices.loc[date, tkr]) * sh
                    val += pnl  # short proceeds already in cash at entry
        return val

    slippage_factor = slippage_bps / 10_000

    for i, rb_date in enumerate(rebal_dates):
        prices_at_rb = sector_prices.loc[rb_date]

        # Compute scores
        scores = _compute_scores(sector_prices, spy_prices, rb_date)
        scores = scores.dropna().sort_values(ascending=False)

        new_longs = set(scores.index[:n_long].tolist())
        new_shorts = set(scores.index[-n_short:].tolist()) if n_short > 0 else set()

        # Avoid overlap in market-neutral
        if market_neutral:
            overlap = new_longs & new_shorts
            for t in list(overlap):
                new_shorts.discard(t)
                if len(new_shorts) < n_short:
                    # pick next candidate
                    for candidate in scores.index[::-1]:
                        if candidate not in new_longs and candidate not in new_shorts:
                            new_shorts.add(candidate)
                            break

        n_rebalances += 1
        changed = (new_longs ^ prev_longs) | (new_shorts ^ prev_shorts)
        ticker_changes_list.append(len(changed))

        # ── Liquidate exiting longs ──────────────────────────────────────────
        exiting_longs = prev_longs - new_longs
        for tkr in exiting_longs:
            if tkr in long_positions and tkr in prices_at_rb.index:
                sh = long_positions.pop(tkr)
                sell_price = prices_at_rb[tkr] * (1 - slippage_factor / 2)
                proceeds = sh * sell_price
                cost = sh * prices_at_rb[tkr] * (slippage_factor / 2)
                cash += proceeds
                total_slippage_cost += cost

        # ── Cover exiting shorts ─────────────────────────────────────────────
        exiting_shorts = prev_shorts - new_shorts
        for tkr in exiting_shorts:
            if tkr in short_positions and tkr in prices_at_rb.index:
                sh = short_positions.pop(tkr)
                cover_price = prices_at_rb[tkr] * (1 + slippage_factor / 2)
                pnl = (short_entry_prices.pop(tkr) - cover_price) * sh
                cash += pnl
                total_slippage_cost += sh * prices_at_rb[tkr] * (slippage_factor / 2)

        # ── Determine portfolio value for sizing ────────────────────────────
        portfolio_val = _portfolio_value(rb_date)
        if portfolio_val <= 0:
            prev_longs, prev_shorts = new_longs, new_shorts
            continue

        # ── Enter new longs ──────────────────────────────────────────────────
        entering_longs = new_longs - prev_longs
        if new_longs:
            per_position_val = portfolio_val / len(new_longs)
        else:
            per_position_val = 0.0

        # Rebalance existing longs to equal weight
        for tkr in new_longs:
            if tkr not in prices_at_rb.index or pd.isna(prices_at_rb[tkr]):
                continue
            price = prices_at_rb[tkr]
            target_shares = per_position_val / price
            current_shares = long_positions.get(tkr, 0.0)
            delta = target_shares - current_shares

            if abs(delta) > 0.01:
                slip = abs(delta) * price * slippage_factor / 2
                cost = delta * price  # positive = buy, negative = sell
                cash -= cost + slip
                total_slippage_cost += slip
                long_positions[tkr] = target_shares

        # ── Enter/maintain shorts ────────────────────────────────────────────
        if market_neutral and new_shorts:
            short_size_per = portfolio_val / len(new_shorts)
            for tkr in new_shorts:
                if tkr not in prices_at_rb.index or pd.isna(prices_at_rb[tkr]):
                    continue
                price = prices_at_rb[tkr]
                target_sh = short_size_per / price
                if tkr not in short_positions:
                    # New short: receive proceeds, pay slippage
                    slip = target_sh * price * slippage_factor / 2
                    cash += target_sh * price - slip
                    total_slippage_cost += slip
                    short_positions[tkr] = target_sh
                    short_entry_prices[tkr] = price * (1 - slippage_factor / 2)
                # Existing shorts: skip rebalancing (simplification)

        prev_longs = new_longs
        prev_shorts = new_shorts

    # ── Build equity curve ───────────────────────────────────────────────────
    for d in backtest_dates:
        equity_gross_curve[d] = _portfolio_value(d)
    equity_gross = pd.Series(equity_gross_curve).sort_index()

    # Net curve = gross minus cumulative slippage (approximate; we charged costs
    # inline so equity_gross IS the net curve)
    equity_net = equity_gross  # costs already deducted via cash

    # ── Metrics ─────────────────────────────────────────────────────────────
    def _metrics(curve: pd.Series) -> dict:
        rets = curve.pct_change().dropna()
        if len(rets) < 2:
            return {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0, "total_return": 0.0}
        ann_ret = (curve.iloc[-1] / curve.iloc[0]) ** (TRADING_DAYS_PER_YEAR / len(curve)) - 1
        ann_vol = rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        rolling_max = curve.expanding().max()
        drawdown = (curve - rolling_max) / rolling_max
        max_dd = float(drawdown.min())
        total_ret = float(curve.iloc[-1] / curve.iloc[0] - 1)
        return {"sharpe": round(float(sharpe), 4), "cagr": round(float(ann_ret), 4),
                "max_dd": round(max_dd, 4), "total_return": round(total_ret, 4)}

    # SPY curve for sub-window comparison
    spy_start_val = spy_prices[backtest_dates[0]]
    spy_curve = (spy_prices.loc[backtest_dates] / spy_start_val) * initial_capital

    net_metrics = _metrics(equity_net)
    gross_curve_approx = equity_net  # already net (costs inline)

    # Sub-window analysis
    subwindow_results = []
    beats_spy = 0
    for name, ws, we in SUBWINDOWS:
        sub_mask = (equity_net.index >= ws) & (equity_net.index <= we)
        sub_spy_mask = (spy_curve.index >= ws) & (spy_curve.index <= we)
        sub_net = equity_net[sub_mask]
        sub_spy = spy_curve[sub_spy_mask]
        if len(sub_net) < 5 or len(sub_spy) < 5:
            continue
        strat_ret = float(sub_net.iloc[-1] / sub_net.iloc[0] - 1)
        spy_ret = float(sub_spy.iloc[-1] / sub_spy.iloc[0] - 1)
        beat = strat_ret > spy_ret
        if beat:
            beats_spy += 1
        subwindow_results.append({
            "window": name, "start": ws, "end": we,
            "strategy_return": round(strat_ret, 4),
            "spy_return": round(spy_ret, 4),
            "beats_spy": beat,
        })

    n_years = len(backtest_dates) / TRADING_DAYS_PER_YEAR
    turnover_per_year = (sum(ticker_changes_list) / n_years) if n_years > 0 else 0.0

    return RunResult(
        label=f"{strategy}_{freq}",
        freq=freq,
        n_hold=n_long,
        market_neutral=market_neutral,
        sharpe_gross=net_metrics["sharpe"],  # costs inline → same
        sharpe_net=net_metrics["sharpe"],
        cagr_gross=net_metrics["cagr"],
        cagr_net=net_metrics["cagr"],
        max_drawdown=net_metrics["max_dd"],
        total_return_net=net_metrics["total_return"],
        n_rebalances=n_rebalances,
        avg_tickers_changed=round(float(np.mean(ticker_changes_list)) if ticker_changes_list else 0.0, 1),
        turnover_per_year=round(turnover_per_year, 1),
        beats_spy_windows=beats_spy,
        subwindow_results=subwindow_results,
        equity_curve=equity_net,
    )


# ── Benchmarks ────────────────────────────────────────────────────────────────

def _benchmark_spy(spy_prices: pd.Series) -> dict:
    backtest_dates = spy_prices.index[(spy_prices.index >= BACKTEST_START) & (spy_prices.index <= BACKTEST_END)]
    curve = spy_prices.loc[backtest_dates]
    curve = (curve / curve.iloc[0]) * INITIAL_CAPITAL
    rets = curve.pct_change().dropna()
    ann_ret = (curve.iloc[-1] / curve.iloc[0]) ** (TRADING_DAYS_PER_YEAR / len(curve)) - 1
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    rolling_max = curve.expanding().max()
    max_dd = float(((curve - rolling_max) / rolling_max).min())
    return {
        "label": "SPY_buy_and_hold",
        "sharpe": round(float(sharpe), 4),
        "cagr": round(float(ann_ret), 4),
        "max_drawdown": round(max_dd, 4),
        "total_return": round(float(curve.iloc[-1] / curve.iloc[0] - 1), 4),
    }


def _benchmark_6040(spy_prices: pd.Series, bnd_prices: pd.Series) -> dict:
    """60% SPY / 40% BND, rebalanced quarterly."""
    all_dates = spy_prices.index
    backtest_dates = all_dates[(all_dates >= BACKTEST_START) & (all_dates <= BACKTEST_END)]
    rebal_dates = _get_rebalance_dates(backtest_dates, "quarterly")

    cash = INITIAL_CAPITAL
    spy_sh = 0.0
    bnd_sh = 0.0
    curve = {}

    for rb in rebal_dates:
        pv = cash + spy_sh * spy_prices[rb] + bnd_sh * bnd_prices.get(rb, bnd_prices.asof(rb))
        spy_target = pv * 0.60 / spy_prices[rb]
        bnd_price = bnd_prices.get(rb, bnd_prices.asof(rb))
        bnd_target = pv * 0.40 / bnd_price
        cash = 0.0  # fully allocated
        spy_sh = spy_target
        bnd_sh = bnd_target

    for d in backtest_dates:
        bnd_p = bnd_prices.get(d, bnd_prices.asof(d))
        curve[d] = spy_sh * spy_prices[d] + bnd_sh * bnd_p

    curve_s = pd.Series(curve).sort_index()
    rets = curve_s.pct_change().dropna()
    ann_ret = (curve_s.iloc[-1] / curve_s.iloc[0]) ** (TRADING_DAYS_PER_YEAR / len(curve_s)) - 1
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    rolling_max = curve_s.expanding().max()
    max_dd = float(((curve_s - rolling_max) / rolling_max).min())
    return {
        "label": "60_40_SPY_BND",
        "sharpe": round(float(sharpe), 4),
        "cagr": round(float(ann_ret), 4),
        "max_drawdown": round(max_dd, 4),
        "total_return": round(float(curve_s.iloc[-1] / curve_s.iloc[0] - 1), 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all() -> dict:
    logger.info("=== exp78: Sector Rotation Backtest ===")
    logger.info("W6 holdout: %s → %s", BACKTEST_START, BACKTEST_END)

    # ── Download prices ──────────────────────────────────────────────────────
    all_tickers = SECTOR_ETFS + BENCH_TICKERS
    prices_all = _download_prices(all_tickers, DATA_START, BACKTEST_END)

    missing = [t for t in all_tickers if t not in prices_all.columns]
    if missing:
        logger.warning("Missing tickers (dropped): %s", missing)

    spy_prices = prices_all["SPY"] if "SPY" in prices_all.columns else None
    bnd_prices = prices_all["BND"] if "BND" in prices_all.columns else None
    sector_cols = [t for t in SECTOR_ETFS if t in prices_all.columns]
    sector_prices = prices_all[sector_cols]

    if spy_prices is None:
        raise RuntimeError("SPY data not available")

    logger.info("Sector ETFs available: %s", sector_cols)

    # ── Benchmarks ───────────────────────────────────────────────────────────
    spy_bench = _benchmark_spy(spy_prices)
    logger.info("SPY benchmark — Sharpe %.2f  CAGR %.1f%%  MaxDD %.1f%%",
                spy_bench["sharpe"], spy_bench["cagr"] * 100, spy_bench["max_drawdown"] * 100)

    bench_6040 = None
    if bnd_prices is not None:
        bench_6040 = _benchmark_6040(spy_prices, bnd_prices)
        logger.info("60/40 benchmark — Sharpe %.2f  CAGR %.1f%%  MaxDD %.1f%%",
                    bench_6040["sharpe"], bench_6040["cagr"] * 100, bench_6040["max_drawdown"] * 100)

    # ── Run all strategy variants ────────────────────────────────────────────
    strategies = ["TOP_2", "TOP_3", "TOP_5", "LONG_TOP_SHORT_BOTTOM"]
    frequencies = ["weekly", "monthly", "quarterly"]
    results: list[RunResult] = []

    for strat in strategies:
        for freq in frequencies:
            label = f"{strat}_{freq}"
            logger.info("Running %s ...", label)
            try:
                r = _backtest_strategy(
                    sector_prices=sector_prices,
                    spy_prices=spy_prices,
                    bnd_prices=bnd_prices,
                    strategy=strat,
                    freq=freq,
                )
                results.append(r)
                logger.info(
                    "  %-35s  Sharpe %+.2f  CAGR %+.1f%%  MaxDD %.1f%%  Beats SPY %d/6",
                    label, r.sharpe_net, r.cagr_net * 100, r.max_drawdown * 100, r.beats_spy_windows,
                )
            except Exception as e:
                logger.error("  FAILED %s: %s", label, e)

    # ── Verdicts ─────────────────────────────────────────────────────────────
    def _verdict(r: RunResult) -> str:
        if r.sharpe_net > 1.2 and r.beats_spy_windows >= 4:
            return "SHIP_TIER1"
        elif r.sharpe_net >= 0.8:
            return "ENSEMBLE_CANDIDATE"
        else:
            return "NO_SHIP"

    best = max(results, key=lambda r: r.sharpe_net) if results else None

    # ── Serialize results ────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "backtest_window": {"start": BACKTEST_START, "end": BACKTEST_END},
        "slippage_bps": SLIPPAGE_BPS,
        "sector_etfs_used": sector_cols,
        "benchmarks": {
            "spy": spy_bench,
            "sixty_forty": bench_6040,
            "inst_score_w6_baseline": {"sharpe": 1.67, "cagr": 0.236, "max_drawdown": -0.137},
        },
        "strategies": [
            {
                "label": r.label,
                "freq": r.freq,
                "n_hold": r.n_hold,
                "market_neutral": r.market_neutral,
                "sharpe_net": r.sharpe_net,
                "cagr_net": round(r.cagr_net, 4),
                "max_drawdown": r.max_drawdown,
                "total_return_net": r.total_return_net,
                "n_rebalances": r.n_rebalances,
                "avg_tickers_changed": r.avg_tickers_changed,
                "turnover_per_year": r.turnover_per_year,
                "beats_spy_windows": r.beats_spy_windows,
                "verdict": _verdict(r),
                "subwindow_results": r.subwindow_results,
            }
            for r in results
        ],
        "best_variant": {
            "label": best.label if best else None,
            "sharpe_net": best.sharpe_net if best else None,
            "verdict": _verdict(best) if best else "N/A",
        },
    }

    out_json = OUTPUT_DIR / "exp78_results.json"
    out_json.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    logger.info("Results saved → %s", out_json)

    # ── Findings markdown ────────────────────────────────────────────────────
    _write_findings(results_payload, results)

    return results_payload


def _write_findings(payload: dict, results: list[RunResult]) -> None:
    benchmarks = payload["benchmarks"]
    spy_b = benchmarks["spy"]
    b6040 = benchmarks["sixty_forty"] or {}
    inst_b = benchmarks["inst_score_w6_baseline"]

    best = max(results, key=lambda r: r.sharpe_net) if results else None

    def _verdict(r: RunResult) -> str:
        if r.sharpe_net > 1.2 and r.beats_spy_windows >= 4:
            return "**SHIP_TIER1**"
        elif r.sharpe_net >= 0.8:
            return "_ENSEMBLE_CANDIDATE_"
        else:
            return "NO_SHIP"

    lines = [
        "# exp78: Sector Rotation Backtest — Findings",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}  ",
        f"**Window:** W6 holdout {payload['backtest_window']['start']} → {payload['backtest_window']['end']}  ",
        f"**Slippage:** {payload['slippage_bps']} bps round-trip  ",
        f"**Universe:** {', '.join(payload['sector_etfs_used'])}",
        "",
        "## Benchmarks",
        "",
        "| | Sharpe | CAGR | Max DD |",
        "|---|---|---|---|",
        f"| SPY buy-and-hold | {spy_b['sharpe']:.2f} | {spy_b['cagr']*100:.1f}% | {spy_b['max_drawdown']*100:.1f}% |",
    ]
    if b6040:
        lines.append(f"| 60/40 SPY+BND | {b6040['sharpe']:.2f} | {b6040['cagr']*100:.1f}% | {b6040['max_drawdown']*100:.1f}% |")
    lines += [
        f"| Inst_score strategy (W6 baseline) | {inst_b['sharpe']:.2f} | {inst_b['cagr']*100:.1f}% | {inst_b['max_drawdown']*100:.1f}% |",
        "",
        "## Strategy Results",
        "",
        "| Strategy | Sharpe | CAGR | Max DD | Total Return | Beats SPY | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x.sharpe_net):
        lines.append(
            f"| {r.label} | {r.sharpe_net:.2f} | {r.cagr_net*100:.1f}% | "
            f"{r.max_drawdown*100:.1f}% | {r.total_return_net*100:.1f}% | "
            f"{r.beats_spy_windows}/6 | {_verdict(r)} |"
        )

    lines += ["", "## Best Variant", ""]
    if best:
        lines += [
            f"**{best.label}** — Sharpe {best.sharpe_net:.2f}, CAGR {best.cagr_net*100:.1f}%, "
            f"Max DD {best.max_drawdown*100:.1f}%, Beats SPY {best.beats_spy_windows}/6 windows",
            "",
            f"Verdict: {_verdict(best)}",
            "",
            "### Sub-window breakdown (best variant)",
            "",
            "| Window | Strategy | SPY | Beat? |",
            "|---|---|---|---|",
        ]
        for sw in best.subwindow_results:
            beat_str = "✓" if sw["beats_spy"] else "✗"
            lines.append(
                f"| {sw['window']} ({sw['start']} → {sw['end']}) | "
                f"{sw['strategy_return']*100:.1f}% | {sw['spy_return']*100:.1f}% | {beat_str} |"
            )

    lines += [
        "",
        "## Turnover Summary",
        "",
        "| Strategy | Freq | Rebalances | Avg Tickers Changed | Turnover/yr |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x.sharpe_net)[:6]:
        lines.append(
            f"| {r.label} | {r.freq} | {r.n_rebalances} | "
            f"{r.avg_tickers_changed:.1f} | {r.turnover_per_year:.1f} |"
        )

    lines += [
        "",
        "## Verdict & Recommendation",
        "",
    ]

    ship_tier1 = [r for r in results if r.sharpe_net > 1.2 and r.beats_spy_windows >= 4]
    ensemble = [r for r in results if 0.8 <= r.sharpe_net <= 1.2]
    no_ship  = [r for r in results if r.sharpe_net < 0.8]

    if ship_tier1:
        best_ship = max(ship_tier1, key=lambda r: r.sharpe_net)
        lines += [
            f"**SHIP as Tier 1 overlay.** Recommended variant: `{best_ship.label}`",
            f"(Sharpe {best_ship.sharpe_net:.2f}, beats SPY {best_ship.beats_spy_windows}/6).",
            "",
            "Proposed integration:",
            "- Allocate 20-30% of portfolio to sector rotation overlay",
            "- Rank sector ETFs using existing `compute_sector_momentum()` signal",
            "- Rebalance on schedule; use existing sector tilt multipliers as confirmation",
        ]
    elif ensemble:
        best_ens = max(ensemble, key=lambda r: r.sharpe_net)
        lines += [
            f"**ENSEMBLE CANDIDATE.** Best variant: `{best_ens.label}`",
            f"(Sharpe {best_ens.sharpe_net:.2f} — above SPY, below inst_score baseline).",
            "",
            "Proposed integration:",
            "- Use sector scores as a tilt factor alongside inst_score (current 1.10/1.05/1.00/0.95 system)",
            "- Do NOT replace inst_score strategy; stack as an overlay",
        ]
    else:
        lines += [
            "**NO-SHIP.** Sector rotation standalone strategy does not clear the Sharpe > 0.8 bar.",
            "",
            "Postmortem:",
            "- Sector momentum signals are likely too coarse (weekly/monthly) vs the inst_score edge",
            "- The 11-sector universe is too concentrated; individual sector ETFs have high vol",
            "- Sector rotation alpha may be better accessed via the existing 1.10/1.05/1.00/0.95 DCA tilt",
            "  (enhancing stock picks within sectors rather than rotating into sectors directly)",
        ]

    lines += [
        "",
        "## Caveats",
        "",
        "- **Survivorship bias:** sector ETFs exist throughout the window — no new sectors created or killed",
        "- **Look-ahead free:** scores computed from prices available at each rebalance date only",
        "- **Market-neutral variant:** assumes borrow availability and no borrow cost (conservative upward bias)",
        "- **Short history:** W6 = 3-year window; sector rotation cycles can span 5-7 years",
        "- **Slippage model:** 5 bps round-trip is optimistic for ETF rebalances (liquid instruments)",
    ]

    findings_path = OUTPUT_DIR / "exp78_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Findings saved → %s", findings_path)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_all()
