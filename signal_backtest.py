"""
Walk-forward backtest for the rule-based triage/DCA signal logic.

Different from backtest.py (which simulates the ML model directly) —
this evaluates whether our RULE-BASED wrapper (triage on RSI, DCA on
oversold + factor) actually produces edge over SPY buy-and-hold.

Methodology:
  - Walk-forward: signals only fire on data we'd actually have at that point
  - Hold period: 21 trading days (1 month) for forward-return measurement
  - Compare to SPY benchmark over same windows
  - Compute: avg outperformance, hit rate, total signal count

What this answers:
  - "Did SELL signals (overbought) actually precede underperformance?"
  - "Did BUY signals (oversold) actually precede outperformance?"
  - "Does the rule wrapper add edge or is it noise?"

Outputs cached to output/signal_backtest_results.json.
"""

import json
import logging
import sys
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"

BUY_RSI_THRESHOLD = 40
SELL_RSI_THRESHOLD = 75
HOLD_PERIOD_DAYS = 21


@dataclass
class TickerBacktest:
    ticker: str
    n_buy_signals: int
    n_sell_signals: int
    avg_21d_return_after_buy: float
    avg_21d_return_after_sell: float
    spy_baseline_21d: float
    buy_hit_rate: float
    sell_hit_rate: float


@dataclass
class BacktestSummary:
    start_date: str
    end_date: str
    tickers_tested: int
    total_buy_signals: int
    total_sell_signals: int
    avg_buy_outperformance: float
    avg_sell_underperformance: float
    overall_buy_hit_rate: float
    overall_sell_hit_rate: float
    note: str
    per_ticker: list[dict] = field(default_factory=list)


def _compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _backtest_ticker(ticker: str, prices: pd.DataFrame, spy_prices: pd.DataFrame) -> Optional[TickerBacktest]:
    if prices.empty or len(prices) < 100:
        return None

    close = prices["Close"].squeeze()
    rsi = _compute_rsi(close)

    buy_dates = []
    sell_dates = []
    for i in range(15, len(close) - HOLD_PERIOD_DAYS):
        if pd.isna(rsi.iloc[i]):
            continue
        # Trigger only on threshold crossings (avoid signal spam during long extreme regimes)
        if rsi.iloc[i] < BUY_RSI_THRESHOLD and rsi.iloc[i - 1] >= BUY_RSI_THRESHOLD:
            buy_dates.append(close.index[i])
        if rsi.iloc[i] > SELL_RSI_THRESHOLD and rsi.iloc[i - 1] <= SELL_RSI_THRESHOLD:
            sell_dates.append(close.index[i])

    if not buy_dates and not sell_dates:
        return None

    spy_close = spy_prices["Close"].squeeze()

    def _fwd_returns(dates):
        ticker_rets, spy_rets = [], []
        for date in dates:
            try:
                if date not in close.index:
                    continue
                entry = float(close.loc[date])
                idx = close.index.get_indexer([date])[0] + HOLD_PERIOD_DAYS
                if idx >= len(close):
                    continue
                exit_p = float(close.iloc[idx])
                ticker_rets.append((exit_p - entry) / entry * 100)
                if date in spy_close.index:
                    spy_entry = float(spy_close.loc[date])
                    spy_idx = spy_close.index.get_indexer([date])[0] + HOLD_PERIOD_DAYS
                    if spy_idx < len(spy_close):
                        spy_exit = float(spy_close.iloc[spy_idx])
                        spy_rets.append((spy_exit - spy_entry) / spy_entry * 100)
                    else:
                        spy_rets.append(0.0)
                else:
                    spy_rets.append(0.0)
            except Exception:
                continue
        return ticker_rets, spy_rets

    buy_rets, spy_buy_rets = _fwd_returns(buy_dates)
    sell_rets, spy_sell_rets = _fwd_returns(sell_dates)

    buy_hit = sum(1 for tr, sr in zip(buy_rets, spy_buy_rets) if tr > sr)
    sell_hit = sum(1 for tr, sr in zip(sell_rets, spy_sell_rets) if tr < sr)

    spy_combined = spy_buy_rets + spy_sell_rets

    return TickerBacktest(
        ticker=ticker,
        n_buy_signals=len(buy_rets),
        n_sell_signals=len(sell_rets),
        avg_21d_return_after_buy=round(float(np.mean(buy_rets)) if buy_rets else 0.0, 2),
        avg_21d_return_after_sell=round(float(np.mean(sell_rets)) if sell_rets else 0.0, 2),
        spy_baseline_21d=round(float(np.mean(spy_combined)) if spy_combined else 0.0, 2),
        buy_hit_rate=round(buy_hit / max(len(buy_rets), 1) * 100, 1),
        sell_hit_rate=round(sell_hit / max(len(sell_rets), 1) * 100, 1),
    )


def run_backtest(tickers: list[str], lookback_years: int = 3) -> BacktestSummary:
    from data_pipeline import fetch_ohlcv

    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * lookback_years)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    logger.info("Backtest window: %s to %s", start_str, end_str)
    spy_prices = fetch_ohlcv("SPY", start_str, end_str)
    if spy_prices is None or spy_prices.empty:
        logger.error("SPY benchmark unavailable")
        return BacktestSummary(start_date=start_str, end_date=end_str, tickers_tested=0,
                               total_buy_signals=0, total_sell_signals=0,
                               avg_buy_outperformance=0.0, avg_sell_underperformance=0.0,
                               overall_buy_hit_rate=0.0, overall_sell_hit_rate=0.0,
                               note="SPY data unavailable", per_ticker=[])

    results = []
    all_buy_outperf, all_sell_underperf = [], []
    all_buy_hits, all_sell_hits = [], []

    for ticker in tickers:
        try:
            prices = fetch_ohlcv(ticker, start_str, end_str)
            if prices is None or prices.empty:
                continue
            tb = _backtest_ticker(ticker, prices, spy_prices)
            if tb is None:
                continue
            results.append(tb)
            if tb.n_buy_signals > 0:
                all_buy_outperf.append(tb.avg_21d_return_after_buy - tb.spy_baseline_21d)
                all_buy_hits.append(tb.buy_hit_rate)
            if tb.n_sell_signals > 0:
                all_sell_underperf.append(tb.spy_baseline_21d - tb.avg_21d_return_after_sell)
                all_sell_hits.append(tb.sell_hit_rate)
            logger.info("  %s: %d buy / %d sell signals",
                        ticker, tb.n_buy_signals, tb.n_sell_signals)
        except Exception as e:
            logger.warning("Backtest failed for %s: %s", ticker, e)

    avg_buy_outperf = round(float(np.mean(all_buy_outperf)), 2) if all_buy_outperf else 0.0
    avg_sell_underperf = round(float(np.mean(all_sell_underperf)), 2) if all_sell_underperf else 0.0
    buy_hit = round(float(np.mean(all_buy_hits)), 1) if all_buy_hits else 0.0
    sell_hit = round(float(np.mean(all_sell_hits)), 1) if all_sell_hits else 0.0

    if abs(avg_buy_outperf) < 0.5 and abs(avg_sell_underperf) < 0.5:
        note = "⚠️ No meaningful edge over SPY buy-and-hold. Rules are essentially noise."
    elif avg_buy_outperf > 1.5 and buy_hit > 55:
        note = f"✓ BUY signals show edge: {avg_buy_outperf:+.1f}pp avg outperformance, {buy_hit:.0f}% hit rate."
    elif avg_sell_underperf > 1.5 and sell_hit > 55:
        note = f"✓ SELL signals show edge: tickers underperformed SPY by {avg_sell_underperf:+.1f}pp."
    else:
        note = "Mixed: directional edge in some cases. See per-ticker detail."

    summary = BacktestSummary(
        start_date=start_str, end_date=end_str,
        tickers_tested=len(results),
        total_buy_signals=sum(r.n_buy_signals for r in results),
        total_sell_signals=sum(r.n_sell_signals for r in results),
        avg_buy_outperformance=avg_buy_outperf,
        avg_sell_underperformance=avg_sell_underperf,
        overall_buy_hit_rate=buy_hit,
        overall_sell_hit_rate=sell_hit,
        note=note,
        per_ticker=[asdict(r) for r in results],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "signal_backtest_results.json", "w") as f:
        json.dump(asdict(summary), f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml
    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)

    tickers = set()
    for acct in universe.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            tickers.add(t)
        for t in acct.get("current_holdings", []):
            tickers.add(t)
    tickers = sorted(tickers)
    print(f"Backtesting {len(tickers)} tickers over 3 years (this takes a few minutes)...")

    summary = run_backtest(tickers, lookback_years=3)

    print()
    print("=" * 60)
    print("SIGNAL BACKTEST RESULTS")
    print("=" * 60)
    print(f"Window: {summary.start_date} -> {summary.end_date}")
    print(f"Tickers tested: {summary.tickers_tested}")
    print(f"Total signals: {summary.total_buy_signals} buys, {summary.total_sell_signals} sells")
    print()
    print(f"Avg BUY outperformance vs SPY: {summary.avg_buy_outperformance:+.2f}pp / 21 days")
    print(f"Avg SELL underperformance:     {summary.avg_sell_underperformance:+.2f}pp / 21 days")
    print(f"BUY hit rate (vs SPY):         {summary.overall_buy_hit_rate:.1f}%  (>50% = edge)")
    print(f"SELL hit rate (vs SPY):        {summary.overall_sell_hit_rate:.1f}%  (>50% = edge)")
    print()
    print(f"VERDICT: {summary.note}")
