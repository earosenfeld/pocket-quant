"""
exp98: RSI Extremes — Exhaustion-based mean reversion at extreme RSI levels.

Context: signal_backtest.py found RSI<40 BUYs at 47.7% (noise) but RSI>75 SELLs
at 54% (real edge). exp83 generic z-score mean reversion failed. RSI is bounded
0-100 so extreme tails (<20, >85) may have asymmetric exhaustion dynamics that
linear z-scores don't capture. Test severe oversold/overbought specifically.

Variants:
  V1: severe_oversold_bounce  — BUY RSI(14)<20, hold 5d, exit at close
  V2: severe_oversold_extended — BUY RSI(14)<25 for 3+ consecutive days, hold 10d
  V3: severe_overbought_short  — SHORT RSI(14)>85, hold 5d
  V4: bb_lower_plus_rsi        — BUY close<BB_Lower AND RSI<30 (double confirm)
  V5: rsi_bullish_divergence   — BUY price new-20d-low AND RSI higher-low (div)

W6 holdout 2022-04-01 to 2025-04-01. Equal-weight allocation across active
positions, max 10 concurrent, 3 bps/side slippage. Walk-forward, no lookahead.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from ticker_utils import is_tradeable_symbol

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
TRADING_DAYS = 252

BACKTEST_START = "2022-04-01"
BACKTEST_END   = "2025-04-01"
DATA_START     = "2021-06-01"  # warmup buffer

RSI_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2.0
DIVERGENCE_LOOKBACK = 20
MAX_POSITIONS = 10
INITIAL_CAPITAL = 100_000.0
SLIPPAGE_BPS = 3.0


# ── Universe ──────────────────────────────────────────────────────────────────

def load_watchlist() -> list[str]:
    u = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
    tickers = set()
    for acct in u["accounts"].values():
        for t in acct.get("tickers", []):
            tickers.add(t)
        for t in acct.get("current_holdings", []):
            tickers.add(t)
    for t in u.get("watchlist", []):
        tickers.add(t)
    return sorted(t for t in tickers if is_tradeable_symbol(t))


def download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    logger.info("Downloading %d tickers (%s -> %s)", len(tickers), start, end)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]] if "Close" in raw.columns else raw
    return closes.dropna(how="all").ffill(limit=5)


# ── Indicators ────────────────────────────────────────────────────────────────

def compute_rsi(prices: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """Wilder's RSI (EMA smoothing)."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    # Wilder's smoothing = EMA with alpha=1/period
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_bb_lower(prices: pd.DataFrame, period: int = BB_PERIOD, n_std: float = BB_STD) -> pd.DataFrame:
    sma = prices.rolling(period, min_periods=period).mean()
    std = prices.rolling(period, min_periods=period).std()
    return sma - n_std * std


def compute_rolling_min(prices: pd.DataFrame, lookback: int = DIVERGENCE_LOOKBACK) -> pd.DataFrame:
    return prices.rolling(lookback, min_periods=lookback).min()


# ── Backtest core ─────────────────────────────────────────────────────────────

@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: int = 1  # +1 long, -1 short
    entry_alloc: float = 0.0
    exit_date: pd.Timestamp = None
    exit_price: float = None
    exit_reason: str = ""
    pnl_pct: float = 0.0
    holding_days: int = 0


@dataclass
class VariantResult:
    label: str
    sharpe_gross: float
    sharpe_net: float
    cagr_net: float
    max_dd: float
    total_return_net: float
    n_trades: int
    win_rate: float
    avg_holding_days: float
    signals_per_year: float
    correlation_to_spy: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = None


def _equity_metrics(curve: pd.Series) -> dict:
    rets = curve.pct_change().dropna()
    if len(rets) < 2 or curve.iloc[0] <= 0:
        return {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0, "total_return": 0.0}
    ann_ret = (curve.iloc[-1] / curve.iloc[0]) ** (TRADING_DAYS / len(curve)) - 1
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    roll_max = curve.expanding().max()
    max_dd = float(((curve - roll_max) / roll_max).min())
    return {
        "sharpe": float(sharpe),
        "cagr": float(ann_ret),
        "max_dd": max_dd,
        "total_return": float(curve.iloc[-1] / curve.iloc[0] - 1),
    }


def _entry_signal(label: str, t: str, today: pd.Timestamp,
                  prices: pd.DataFrame, rsi: pd.DataFrame,
                  bb_lower: pd.DataFrame, rolling_min: pd.DataFrame,
                  rsi_history_oversold_3d: pd.DataFrame) -> tuple[bool, int]:
    """Return (enter, direction). direction=+1 long, -1 short."""
    if t not in rsi.columns:
        return False, 0
    r = rsi.loc[today, t]
    p = prices.loc[today, t]
    if pd.isna(r) or pd.isna(p):
        return False, 0

    if label.startswith("V1"):
        return (r < 20), 1
    if label.startswith("V2"):
        # 3+ consecutive days RSI < 25
        v = rsi_history_oversold_3d.loc[today, t] if t in rsi_history_oversold_3d.columns else False
        return bool(v), 1
    if label.startswith("V3"):
        return (r > 85), -1
    if label.startswith("V4"):
        if t not in bb_lower.columns:
            return False, 0
        bb = bb_lower.loc[today, t]
        if pd.isna(bb):
            return False, 0
        return (p < bb and r < 30), 1
    if label.startswith("V5"):
        # New 20d low in price AND RSI higher than RSI at prior 20d low
        if t not in rolling_min.columns:
            return False, 0
        rmin = rolling_min.loc[today, t]
        if pd.isna(rmin) or p > rmin * 1.001:  # not at new low
            return False, 0
        # Find RSI at the prior 20d low (within last 40d window, excluding today)
        loc = prices.index.get_loc(today)
        if loc < 40:
            return False, 0
        prior_window = prices.iloc[loc - 40: loc][t]
        if prior_window.dropna().empty:
            return False, 0
        prior_low_date = prior_window.idxmin()
        prior_rsi = rsi.loc[prior_low_date, t] if prior_low_date in rsi.index else np.nan
        if pd.isna(prior_rsi):
            return False, 0
        # Bullish divergence: today's RSI > prior low's RSI
        return (r > prior_rsi + 2.0), 1
    return False, 0


def backtest_variant(label: str, hold_days: int, prices: pd.DataFrame,
                     rsi: pd.DataFrame, bb_lower: pd.DataFrame,
                     rolling_min: pd.DataFrame,
                     rsi_history_oversold_3d: pd.DataFrame,
                     spy_prices: pd.Series) -> VariantResult:
    backtest_dates = prices.index[(prices.index >= BACKTEST_START) & (prices.index <= BACKTEST_END)]
    if len(backtest_dates) < 2:
        return VariantResult(label, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    open_positions: dict[str, Trade] = {}
    closed_trades: list[Trade] = []
    cash = INITIAL_CAPITAL
    equity_gross = {}
    cum_slippage = 0.0
    tickers = prices.columns.tolist()
    n_signals = 0

    for today in backtest_dates:
        # mark-to-market
        pv = cash
        for t, tr in open_positions.items():
            if t in prices.columns and not pd.isna(prices.loc[today, t]):
                shares = tr.entry_alloc / tr.entry_price
                cur = prices.loc[today, t]
                # for shorts: pnl = (entry - current) * shares; value = entry_alloc + pnl_dollars
                if tr.direction == 1:
                    pv += shares * cur
                else:
                    pnl_dollars = (tr.entry_price - cur) * shares
                    pv += tr.entry_alloc + pnl_dollars
        equity_gross[today] = pv

        # ── Exits: fixed holding period ────────────────────────────────────
        to_exit = []
        for t, tr in open_positions.items():
            if t not in prices.columns or pd.isna(prices.loc[today, t]):
                continue
            held = (today - tr.entry_date).days
            if held >= hold_days:
                to_exit.append(t)
        for t in to_exit:
            tr = open_positions.pop(t)
            exit_price = float(prices.loc[today, t])
            shares = tr.entry_alloc / tr.entry_price
            if tr.direction == 1:
                proceeds = shares * exit_price
                cash += proceeds
                slip = abs(proceeds) * (SLIPPAGE_BPS / 10_000)
            else:
                pnl_dollars = (tr.entry_price - exit_price) * shares
                cash += tr.entry_alloc + pnl_dollars
                slip = abs(shares * exit_price) * (SLIPPAGE_BPS / 10_000)
            cum_slippage += slip
            tr.exit_date = today
            tr.exit_price = exit_price
            tr.exit_reason = "timeout"
            if tr.direction == 1:
                tr.pnl_pct = exit_price / tr.entry_price - 1
            else:
                tr.pnl_pct = tr.entry_price / exit_price - 1
            tr.holding_days = held
            closed_trades.append(tr)

        # ── Entries ────────────────────────────────────────────────────────
        slots = MAX_POSITIONS - len(open_positions)
        if slots <= 0:
            continue
        candidates: list[tuple[str, int, float]] = []
        for t in tickers:
            if t in open_positions:
                continue
            enter, direction = _entry_signal(
                label, t, today, prices, rsi, bb_lower, rolling_min, rsi_history_oversold_3d
            )
            if enter:
                r = rsi.loc[today, t]
                candidates.append((t, direction, r))
        if not candidates:
            continue
        n_signals += len(candidates)
        # rank: for long signals pick lowest RSI, for shorts pick highest
        if label.startswith("V3"):
            candidates.sort(key=lambda x: -x[2])
        else:
            candidates.sort(key=lambda x: x[2])
        candidates = candidates[:slots]
        alloc_per = pv / MAX_POSITIONS
        if alloc_per <= 0:
            continue
        for t, direction, _ in candidates:
            price = float(prices.loc[today, t])
            if price <= 0:
                continue
            if cash < alloc_per * 0.5:
                break
            this_alloc = min(alloc_per, cash)
            slip = this_alloc * (SLIPPAGE_BPS / 10_000)
            cum_slippage += slip
            cash -= this_alloc
            tr = Trade(ticker=t, entry_date=today, entry_price=price,
                       direction=direction, entry_alloc=this_alloc)
            open_positions[t] = tr

    # ── Close stragglers at end ─────────────────────────────────────────────
    if backtest_dates.size:
        last = backtest_dates[-1]
        for t, tr in list(open_positions.items()):
            if t in prices.columns and not pd.isna(prices.loc[last, t]):
                exit_price = float(prices.loc[last, t])
                shares = tr.entry_alloc / tr.entry_price
                if tr.direction == 1:
                    proceeds = shares * exit_price
                    cash += proceeds
                    slip = abs(proceeds) * (SLIPPAGE_BPS / 10_000)
                    tr.pnl_pct = exit_price / tr.entry_price - 1
                else:
                    pnl_dollars = (tr.entry_price - exit_price) * shares
                    cash += tr.entry_alloc + pnl_dollars
                    slip = abs(shares * exit_price) * (SLIPPAGE_BPS / 10_000)
                    tr.pnl_pct = tr.entry_price / exit_price - 1
                cum_slippage += slip
                tr.exit_date = last
                tr.exit_price = exit_price
                tr.exit_reason = "eob"
                tr.holding_days = (last - tr.entry_date).days
                closed_trades.append(tr)
                open_positions.pop(t)

    gross_curve = pd.Series(equity_gross).sort_index()
    net_curve = gross_curve - cum_slippage
    gm = _equity_metrics(gross_curve)
    nm = _equity_metrics(net_curve)

    wins = sum(1 for t in closed_trades if t.pnl_pct > 0)
    win_rate = wins / len(closed_trades) if closed_trades else 0.0
    avg_hold = float(np.mean([t.holding_days for t in closed_trades])) if closed_trades else 0.0
    years = len(backtest_dates) / TRADING_DAYS
    sigs_per_year = (n_signals / years) if years > 0 else 0.0

    strat_rets = net_curve.pct_change().dropna()
    spy_rets = spy_prices.reindex(net_curve.index).pct_change().dropna()
    common = strat_rets.index.intersection(spy_rets.index)
    corr = float(strat_rets.loc[common].corr(spy_rets.loc[common])) if len(common) > 5 and strat_rets.std() > 0 else 0.0

    return VariantResult(
        label=label,
        sharpe_gross=round(gm["sharpe"], 4),
        sharpe_net=round(nm["sharpe"], 4),
        cagr_net=round(nm["cagr"], 4),
        max_dd=round(nm["max_dd"], 4),
        total_return_net=round(nm["total_return"], 4),
        n_trades=len(closed_trades),
        win_rate=round(win_rate, 4),
        avg_holding_days=round(avg_hold, 1),
        signals_per_year=round(sigs_per_year, 1),
        correlation_to_spy=round(corr, 4),
        trades=closed_trades,
        equity_curve=net_curve,
    )


def benchmark_spy(spy: pd.Series) -> dict:
    s = spy[(spy.index >= BACKTEST_START) & (spy.index <= BACKTEST_END)]
    curve = (s / s.iloc[0]) * INITIAL_CAPITAL
    m = _equity_metrics(curve)
    return {"label": "SPY", **{k: round(v, 4) for k, v in m.items()}}


# ── Verdict ───────────────────────────────────────────────────────────────────

def _verdict(label: str, r: VariantResult) -> str:
    s = r.sharpe_net
    if label.startswith(("V1", "V2")):
        if s > 0.8:
            return "SHIP_CRASH_BOUNCE_DIVERSIFIER"
        return "NO_SHIP"
    if label.startswith("V3"):
        if s > 0.5:
            return "SHIP_HEDGE_IN_OVERVALUED_REGIME"
        return "NO_SHIP"
    if label.startswith("V4"):
        if s > 1.0:
            return "SHIP_STRONGEST_VARIANT"
        if s > 0.5:
            return "BORDERLINE"
        return "NO_SHIP"
    if label.startswith("V5"):
        if s > 0.8:
            return "SHIP_DIVERGENCE_SLEEVE"
        return "NO_SHIP"
    return "NO_SHIP"


def run_all() -> dict:
    logger.info("=== exp98: RSI Extremes Backtest ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    watchlist = load_watchlist()
    logger.info("Watchlist: %d tickers", len(watchlist))

    all_tickers = sorted(set(watchlist + ["SPY"]))
    closes = download(all_tickers, DATA_START, BACKTEST_END)
    spy = closes["SPY"] if "SPY" in closes.columns else None
    if spy is None:
        raise RuntimeError("SPY missing")

    trade_cols = [t for t in watchlist if t in closes.columns]
    missing = [t for t in watchlist if t not in closes.columns]
    if missing:
        logger.warning("Missing: %s", missing[:20])
    prices = closes[trade_cols]
    logger.info("Trading universe: %d", len(trade_cols))

    rsi = compute_rsi(prices)
    bb_lower = compute_bb_lower(prices)
    rolling_min = compute_rolling_min(prices)
    # 3-day streak of RSI < 25
    oversold_25 = rsi < 25
    rsi_streak_3d = oversold_25.rolling(3, min_periods=3).sum() >= 3

    variants = [
        ("V1_severe_oversold_bounce", 5),
        ("V2_severe_oversold_extended", 10),
        ("V3_severe_overbought_short", 5),
        ("V4_bb_lower_plus_rsi", 5),
        ("V5_rsi_bullish_divergence", 10),
    ]

    results: list[VariantResult] = []
    for label, hold in variants:
        logger.info("Running %s (hold=%dd) ...", label, hold)
        r = backtest_variant(label, hold, prices, rsi, bb_lower, rolling_min, rsi_streak_3d, spy)
        results.append(r)
        logger.info(
            "  %-32s Sharpe %+.2f (gross %+.2f)  CAGR %+.1f%%  MaxDD %.1f%%  N %d  Win%% %.1f  Hold %.1fd  Sigs/yr %.0f",
            label, r.sharpe_net, r.sharpe_gross, r.cagr_net * 100, r.max_dd * 100,
            r.n_trades, r.win_rate * 100, r.avg_holding_days, r.signals_per_year,
        )

    spy_b = benchmark_spy(spy)
    inst_b = {"label": "inst_score_W6", "sharpe": 1.67, "cagr": 0.236, "max_dd": -0.137}
    exp83_b = {"label": "exp83_meanrev_best", "sharpe": -0.23, "note": "z-score MR baseline"}

    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "backtest_window": {"start": BACKTEST_START, "end": BACKTEST_END},
        "config": {
            "rsi_period": RSI_PERIOD,
            "bb_period": BB_PERIOD,
            "bb_std": BB_STD,
            "divergence_lookback": DIVERGENCE_LOOKBACK,
            "max_positions": MAX_POSITIONS,
            "slippage_bps_per_side": SLIPPAGE_BPS,
            "n_tickers_universe": len(trade_cols),
        },
        "benchmarks": {"spy": spy_b, "inst_score_w6": inst_b, "exp83_meanrev": exp83_b},
        "variants": [
            {
                "label": r.label,
                "sharpe_gross": r.sharpe_gross,
                "sharpe_net": r.sharpe_net,
                "cagr_net": r.cagr_net,
                "max_dd": r.max_dd,
                "total_return_net": r.total_return_net,
                "n_trades": r.n_trades,
                "win_rate": r.win_rate,
                "avg_holding_days": r.avg_holding_days,
                "signals_per_year": r.signals_per_year,
                "correlation_to_spy": r.correlation_to_spy,
                "verdict": _verdict(r.label, r),
            }
            for r in results
        ],
    }

    out_json = OUTPUT_DIR / "exp98_results.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    logger.info("Results -> %s", out_json)

    _write_findings(payload, results)
    return payload


def _write_findings(payload: dict, results: list[VariantResult]) -> None:
    spy_b = payload["benchmarks"]["spy"]
    inst = payload["benchmarks"]["inst_score_w6"]
    exp83 = payload["benchmarks"]["exp83_meanrev"]
    best = max(results, key=lambda r: r.sharpe_net) if results else None

    lines = [
        "# exp98: RSI Extremes — Findings",
        "",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d')}  ",
        f"**Window:** W6 holdout {payload['backtest_window']['start']} → {payload['backtest_window']['end']}  ",
        f"**Universe:** {payload['config']['n_tickers_universe']} watchlist tickers (CUSIP/CVR filtered)  ",
        f"**Cost model:** {payload['config']['slippage_bps_per_side']} bps/side slippage",
        "",
        "## Hypothesis",
        "",
        "RSI is bounded 0-100. Extreme tails (RSI<20 oversold, RSI>85 overbought)",
        "may show asymmetric exhaustion dynamics that linear z-scores miss. The 54%",
        "edge documented for RSI>75 SELLs in signal_backtest.py motivates testing the",
        "extreme tails specifically as standalone strategies.",
        "",
        "## Benchmarks",
        "",
        "| | Sharpe | CAGR | Max DD |",
        "|---|---|---|---|",
        f"| SPY buy-and-hold | {spy_b['sharpe']:.2f} | {spy_b['cagr']*100:.1f}% | {spy_b['max_dd']*100:.1f}% |",
        f"| Inst_score (W6 prod) | {inst['sharpe']:.2f} | {inst['cagr']*100:.1f}% | {inst['max_dd']*100:.1f}% |",
        f"| exp83 z-score MR (best) | {exp83['sharpe']:.2f} | — | — |",
        "",
        "## Variant Results",
        "",
        "| Variant | Sharpe (net) | CAGR | Max DD | Trades | Win% | Avg hold | Sigs/yr | Corr SPY | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x.sharpe_net):
        v = next(v["verdict"] for v in payload["variants"] if v["label"] == r.label)
        lines.append(
            f"| {r.label} | {r.sharpe_net:.2f} | {r.cagr_net*100:.1f}% | {r.max_dd*100:.1f}% | "
            f"{r.n_trades} | {r.win_rate*100:.1f}% | {r.avg_holding_days:.1f}d | "
            f"{r.signals_per_year:.0f} | {r.correlation_to_spy:.2f} | {v} |"
        )

    lines += ["", "## Verdict", ""]
    if best:
        bv = next(v for v in payload["variants"] if v["label"] == best.label)
        lines += [
            f"**Best variant: `{best.label}` — Sharpe {best.sharpe_net:.2f} ({bv['verdict']})**",
            "",
        ]
        ships = [v for v in payload["variants"] if v["verdict"].startswith("SHIP")]
        if ships:
            lines.append("**SHIP candidates:**")
            for v in ships:
                lines.append(f"- `{v['label']}` ({v['verdict']}): Sharpe {v['sharpe_net']:.2f}, "
                             f"trades {v['n_trades']}, win {v['win_rate']*100:.1f}%")
        else:
            lines += [
                "**NO-SHIP for all variants.** RSI extremes on this 100+ ticker universe do not",
                "produce a tradable Sharpe edge after 3bps costs. Consistent with exp83 (z-score",
                "mean reversion: Sharpe -0.23) — directional mean-reversion on individual names",
                "fails on a momentum/institution-driven watchlist regardless of trigger style.",
                "",
                "Likely cause: watchlist is concentrated in institution-loved names whose extreme",
                "RSI moves are usually broken-thesis selloffs (BABA, INTC, NIO style) rather than",
                "transient overshoot. True mean-reversion strategies trade hundreds of cross-sectional",
                "names, not a 100-ticker conviction watchlist.",
            ]

    lines += [
        "",
        "## Caveats",
        "",
        "- No-lookahead: RSI/BB/divergence at day t use prices ≤ t; entry at t close (proxy for t+1 open).",
        "- Slippage applied as cumulative drag (3 bps/side); commission omitted.",
        "- Win rate counts closed trades only.",
        "- Wilder's RSI (EMA smoothing) — most common convention.",
        "- V3 short returns ignore borrow cost (would be additional drag in production).",
        "- V5 divergence detects RSI > prior_low_RSI + 2 (small buffer to avoid noise).",
    ]
    findings = OUTPUT_DIR / "exp98_findings.md"
    findings.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Findings -> %s", findings)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_all()
