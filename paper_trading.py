"""
paper_trading.py
Virtual portfolio that "executes" every signal from output/signals_*.json.
Used to:
  (a) build n>=100 live outcomes for calibration (live_calibration.py needs n>=100)
  (b) measure live edge vs backtest expectation

Each executed signal becomes a fill record with open price + 5bps slippage.
Positions are closed via SELL signals or held open (marked to market daily for NAV).
State persisted to output/paper_portfolio.json; resume-safe (idempotent on replay).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
PAPER_PORTFOLIO_PATH = OUTPUT_DIR / "paper_portfolio.json"
PAPER_DASHBOARD_PATH = OUTPUT_DIR / "paper_dashboard.json"

SLIPPAGE_BPS = 5.0          # one-way slippage in basis points
COMMISSION = 0.0            # per-trade commission (no Schwab commission)
STARTING_CASH = 100_000.0   # initial virtual cash


# ──────────────────────────────────────────────────────────────
# Core portfolio class
# ──────────────────────────────────────────────────────────────

class PaperPortfolio:
    """Virtual portfolio that executes signals at market-open prices."""

    def __init__(self, starting_cash: float = STARTING_CASH):
        self.cash = starting_cash
        self.starting_cash = starting_cash
        # ticker -> {qty, avg_cost, fills: [{date, price, qty, signal_id}]}
        self.positions: dict[str, dict] = {}
        # list of fill records (all executed trades)
        self.fills: list[dict] = []
        # list of NAV snapshots: {date, nav, cash, positions_value, n_positions}
        self.nav_history: list[dict] = []
        # set of signal_ids already executed (idempotency)
        self._executed_ids: set[str] = set()

    # ── Execution ────────────────────────────────────────────

    def execute_signal(self, signal: dict, date_str: str) -> Optional[dict]:
        """
        Execute a single signal dict.  Returns fill record or None if skipped.
        signal_id = "<date>:<ticker>:<account>:<signal>" — deduplicates replay.
        """
        ticker = signal.get("ticker", "")
        action = signal.get("signal", "")
        if action not in ("BUY", "SELL", "SELL_REVIEW"):
            return None

        signal_id = f"{date_str}:{ticker}:{signal.get('account','')}:{action}"
        if signal_id in self._executed_ids:
            return None  # already executed — idempotent

        # Use current_price from signal as the fill proxy (close from signal day)
        # Market open price is what we'd ideally use; current_price is a proxy.
        raw_price = float(signal.get("current_price", 0) or 0)
        if raw_price <= 0:
            return None

        slip_factor = SLIPPAGE_BPS / 10_000.0

        if action == "BUY":
            fill_price = raw_price * (1 + slip_factor)
            # Use dollar_amount from signal, capped at available cash
            dollar_amount = float(signal.get("dollar_amount", 0) or 0)
            if dollar_amount <= 0:
                return None
            if dollar_amount > self.cash:
                dollar_amount = self.cash  # partial fill with available cash
            if dollar_amount <= 0:
                return None
            shares = int(dollar_amount / fill_price)
            if shares <= 0:
                return None
            cost = shares * fill_price + COMMISSION
            if cost > self.cash:
                shares = int((self.cash - COMMISSION) / fill_price)
            if shares <= 0:
                return None
            cost = shares * fill_price + COMMISSION
            self.cash -= cost

            if ticker not in self.positions:
                self.positions[ticker] = {"qty": 0, "avg_cost": 0.0, "fills": []}
            pos = self.positions[ticker]
            total_cost = pos["qty"] * pos["avg_cost"] + shares * fill_price
            pos["qty"] += shares
            pos["avg_cost"] = total_cost / pos["qty"]
            pos["fills"].append({"date": date_str, "price": fill_price, "qty": shares})

            fill = {
                "signal_id": signal_id,
                "date": date_str,
                "ticker": ticker,
                "action": "BUY",
                "qty": shares,
                "fill_price": fill_price,
                "raw_price": raw_price,
                "cost": cost,
                "confidence_pct": signal.get("confidence_pct"),
                "inst_score": signal.get("inst_score"),
                "composite_score": signal.get("composite_score"),
            }

        else:  # SELL or SELL_REVIEW
            fill_price = raw_price * (1 - slip_factor)
            pos = self.positions.get(ticker)
            if not pos or pos["qty"] <= 0:
                return None  # nothing to sell
            shares = pos["qty"]
            proceeds = shares * fill_price - COMMISSION
            self.cash += proceeds
            del self.positions[ticker]

            fill = {
                "signal_id": signal_id,
                "date": date_str,
                "ticker": ticker,
                "action": "SELL",
                "qty": shares,
                "fill_price": fill_price,
                "raw_price": raw_price,
                "proceeds": proceeds,
                "confidence_pct": signal.get("confidence_pct"),
                "inst_score": signal.get("inst_score"),
                "composite_score": signal.get("composite_score"),
            }

        self._executed_ids.add(signal_id)
        self.fills.append(fill)
        return fill

    # ── Mark-to-market ────────────────────────────────────────

    def mark_to_market(self, prices: dict[str, float]) -> dict:
        """
        Snapshot NAV given a {ticker: price} dict.
        Returns {date, nav, cash, positions_value, n_positions}.
        """
        positions_value = 0.0
        for ticker, pos in self.positions.items():
            price = prices.get(ticker, pos["avg_cost"])
            positions_value += pos["qty"] * price
        nav = self.cash + positions_value
        return {
            "nav": nav,
            "cash": self.cash,
            "positions_value": positions_value,
            "n_positions": len(self.positions),
        }

    # ── Persistence ───────────────────────────────────────────

    def get_state(self) -> dict:
        """Serialize full state for persistence."""
        current_nav = self.cash + sum(
            p["qty"] * p.get("avg_cost", 0) for p in self.positions.values()
        )
        if self.nav_history:
            # Use last recorded nav which reflects mark-to-market prices
            current_nav = self.nav_history[-1]["nav"]
        cum_return_pct = (current_nav / self.starting_cash - 1) * 100 if self.starting_cash else 0.0
        return {
            "starting_cash": self.starting_cash,
            "cash": self.cash,
            "positions": self.positions,
            "fills": self.fills,
            "nav_history": self.nav_history,
            "executed_ids": list(self._executed_ids),
            "cumulative_return_pct": round(cum_return_pct, 4),
        }

    def from_state(self, state: dict) -> "PaperPortfolio":
        """Restore state in-place. Returns self."""
        self.starting_cash = state.get("starting_cash", STARTING_CASH)
        self.cash = state.get("cash", STARTING_CASH)
        self.positions = state.get("positions", {})
        self.fills = state.get("fills", [])
        self.nav_history = state.get("nav_history", [])
        self._executed_ids = set(state.get("executed_ids", []))
        return self


# ──────────────────────────────────────────────────────────────
# Replay helpers
# ──────────────────────────────────────────────────────────────

def _signal_files_since(start_date: str) -> list[Path]:
    """Return sorted list of signals_*.json files >= start_date."""
    files = sorted(OUTPUT_DIR.glob("signals_*.json"))
    result = []
    for f in files:
        stem = f.stem  # e.g. "signals_2026-05-01"
        parts = stem.split("_", 1)
        if len(parts) == 2 and parts[1] >= start_date:
            result.append(f)
    return result


def _fetch_prices_for_date(tickers: list[str], date_str: str) -> dict[str, float]:
    """
    Fetch market-open prices for given tickers on date_str.
    Falls back to close if Open is not available.
    Returns {ticker: price}; missing tickers are omitted.
    """
    if not tickers:
        return {}
    try:
        import yfinance as yf
        dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        # Fetch a 3-day window to catch weekends/holidays
        start = (dt - timedelta(days=1)).strftime("%Y-%m-%d")
        end = (dt + timedelta(days=3)).strftime("%Y-%m-%d")
        raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
        prices = {}
        if raw.empty:
            return {}
        # Use Open if available; else Close
        price_col = "Open" if "Open" in raw.columns.get_level_values(0) else "Close"
        for t in tickers:
            try:
                if len(tickers) == 1:
                    series = raw[price_col]
                else:
                    series = raw[price_col][t]
                series = series.dropna()
                if series.empty:
                    continue
                # Get the row on or after date_str
                valid = series[series.index >= date_str]
                if valid.empty:
                    prices[t] = float(series.iloc[-1])
                else:
                    prices[t] = float(valid.iloc[0])
            except Exception:
                pass
        return prices
    except Exception as e:
        logger.warning("_fetch_prices_for_date failed: %s", e)
        return {}


def replay_all_signals(start_date: str = "2026-05-01") -> PaperPortfolio:
    """
    Walk every signals_<date>.json >= start_date, execute each signal,
    record daily NAV snapshots.  Returns final PaperPortfolio.
    """
    portfolio = PaperPortfolio()
    files = _signal_files_since(start_date)
    logger.info("Replaying %d signal files from %s", len(files), start_date)

    for f in files:
        date_str = f.stem.split("_", 1)[1]
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Could not read %s: %s", f, e)
            continue

        signals = data.get("signals", [])
        n_exec = 0
        for sig in signals:
            fill = portfolio.execute_signal(sig, date_str)
            if fill:
                n_exec += 1

        # Fetch prices for all held positions to compute NAV
        held = list(portfolio.positions.keys())
        prices = _fetch_prices_for_date(held, date_str) if held else {}
        snap = portfolio.mark_to_market(prices)
        snap["date"] = date_str
        snap["signals_executed"] = n_exec
        portfolio.nav_history.append(snap)
        logger.info("[%s] executed=%d  NAV=%.2f  cash=%.2f  positions=%d",
                    date_str, n_exec, snap["nav"], snap["cash"], snap["n_positions"])

    return portfolio


# ──────────────────────────────────────────────────────────────
# Daily run (called from runner.py)
# ──────────────────────────────────────────────────────────────

def daily_paper_run(date_str: str, signals: list[dict]) -> dict:
    """
    Execute today's signals into the persistent paper portfolio.
    Loads current state from paper_portfolio.json, appends today's fills,
    writes updated state + dashboard metrics back.
    Returns dashboard metrics dict.
    """
    portfolio = PaperPortfolio()

    # Load existing state if present
    if PAPER_PORTFOLIO_PATH.exists():
        try:
            state = json.loads(PAPER_PORTFOLIO_PATH.read_text(encoding="utf-8"))
            portfolio.from_state(state)
        except Exception as e:
            logger.warning("Could not load paper portfolio state: %s", e)

    n_exec = 0
    for sig in signals:
        fill = portfolio.execute_signal(sig, date_str)
        if fill:
            n_exec += 1

    # Mark to market
    held = list(portfolio.positions.keys())
    prices = _fetch_prices_for_date(held, date_str) if held else {}
    snap = portfolio.mark_to_market(prices)
    snap["date"] = date_str
    snap["signals_executed"] = n_exec
    portfolio.nav_history.append(snap)

    # Persist state
    state = portfolio.get_state()
    PAPER_PORTFOLIO_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Build dashboard metrics
    metrics = _compute_dashboard_metrics(portfolio)
    PAPER_DASHBOARD_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("[paper] date=%s executed=%d NAV=%.2f cum_return=%.2f%%",
                date_str, n_exec, snap["nav"], metrics.get("cumulative_return_pct", 0))
    return metrics


# ──────────────────────────────────────────────────────────────
# Dashboard metrics
# ──────────────────────────────────────────────────────────────

def _compute_dashboard_metrics(portfolio: PaperPortfolio) -> dict:
    """Compute summary metrics for paper_dashboard.json."""
    import math

    history = portfolio.nav_history
    starting = portfolio.starting_cash

    if not history:
        nav = portfolio.cash
        return {
            "cumulative_return_pct": 0.0,
            "sharpe_30d": None,
            "sharpe_90d": None,
            "hit_rate_5d": None,
            "hit_rate_20d": None,
            "n_signals_executed": 0,
            "max_drawdown": 0.0,
            "positions_held": list(portfolio.positions.keys()),
            "nav": nav,
            "updated_at": datetime.now().isoformat(),
        }

    navs = [s["nav"] for s in history]
    current_nav = navs[-1]
    cumulative_return_pct = (current_nav / starting - 1) * 100

    # Daily returns
    daily_returns = []
    for i in range(1, len(navs)):
        if navs[i - 1] > 0:
            daily_returns.append(navs[i] / navs[i - 1] - 1)

    def _sharpe(returns: list[float]) -> Optional[float]:
        if len(returns) < 5:
            return None
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
        std = math.sqrt(variance) if variance > 0 else 0
        if std == 0:
            return None
        return (mean / std) * math.sqrt(252)

    sharpe_30d = _sharpe(daily_returns[-30:])
    sharpe_90d = _sharpe(daily_returns[-90:])

    # Max drawdown
    peak = navs[0]
    max_dd = 0.0
    for n in navs:
        if n > peak:
            peak = n
        dd = (n - peak) / peak
        if dd < max_dd:
            max_dd = dd

    # Hit rates — BUY fills with enough forward history
    # 5d hit: price up 5 trading days after fill
    # 20d hit: price up 20 trading days after fill
    buy_fills = [f for f in portfolio.fills if f["action"] == "BUY"]
    hit_5d = _compute_hit_rate(buy_fills, horizon=5)
    hit_20d = _compute_hit_rate(buy_fills, horizon=20)

    return {
        "cumulative_return_pct": round(cumulative_return_pct, 4),
        "sharpe_30d": round(sharpe_30d, 4) if sharpe_30d is not None else None,
        "sharpe_90d": round(sharpe_90d, 4) if sharpe_90d is not None else None,
        "hit_rate_5d": hit_5d,
        "hit_rate_20d": hit_20d,
        "n_signals_executed": len(portfolio.fills),
        "max_drawdown": round(max_dd * 100, 4),
        "positions_held": list(portfolio.positions.keys()),
        "nav": round(current_nav, 2),
        "updated_at": datetime.now().isoformat(),
    }


def _compute_hit_rate(buy_fills: list[dict], horizon: int) -> Optional[float]:
    """
    For each BUY fill, look up the forward price horizon days later.
    Hit = price rose.  Returns pct of hits, or None if insufficient data.
    """
    if not buy_fills:
        return None

    cutoff = (datetime.now() - timedelta(days=horizon + 2)).strftime("%Y-%m-%d")
    eligible = [f for f in buy_fills if f["date"] <= cutoff]
    if not eligible:
        return None

    try:
        import yfinance as yf
        tickers = list({f["ticker"] for f in eligible})
        min_date = min(f["date"] for f in eligible)
        max_date = (datetime.strptime(max(f["date"] for f in eligible), "%Y-%m-%d")
                    + timedelta(days=horizon + 5)).strftime("%Y-%m-%d")
        raw = yf.download(tickers, start=min_date, end=max_date,
                          progress=False, auto_adjust=True)
        if raw.empty:
            return None
        close_col = "Close"
        hits = 0
        total = 0
        for fill in eligible:
            t = fill["ticker"]
            fill_date = fill["date"]
            fill_price = fill["fill_price"]
            try:
                if len(tickers) == 1:
                    series = raw[close_col]
                else:
                    series = raw[close_col][t]
                series = series.dropna()
                # Find close on or after fill_date + horizon
                fwd_date = (datetime.strptime(fill_date, "%Y-%m-%d")
                            + timedelta(days=horizon)).strftime("%Y-%m-%d")
                fwd = series[series.index >= fwd_date]
                if fwd.empty:
                    continue
                fwd_price = float(fwd.iloc[0])
                hits += 1 if fwd_price > fill_price else 0
                total += 1
            except Exception:
                pass
        if total == 0:
            return None
        return round(hits / total * 100, 1)
    except Exception as e:
        logger.warning("_compute_hit_rate failed: %s", e)
        return None
