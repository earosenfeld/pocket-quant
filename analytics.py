"""
Advanced trade and strategy analytics.

Provides time-based return analysis (day-of-week, monthly seasonality),
benchmark comparison (rolling alpha/beta, information ratio), holding
period analysis, and trade P&L decomposition.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from backtest import BacktestResult
from data_pipeline import fetch_ohlcv

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkComparison:
    """Comparison of strategy vs benchmark."""

    benchmark_ticker: str
    benchmark_returns: pd.Series
    strategy_returns: pd.Series
    rolling_alpha: pd.Series
    rolling_beta: pd.Series
    information_ratio: float
    tracking_error: float
    up_capture: float
    down_capture: float
    alpha: float
    beta: float


@dataclass
class TradeAnalytics:
    """Time-based trade and return analytics."""

    day_of_week_returns: pd.DataFrame
    monthly_returns: pd.DataFrame
    seasonality_heatmap: pd.DataFrame
    holding_periods: pd.Series
    cumulative_pnl: pd.Series
    trade_returns: pd.Series
    streak_data: list[dict]


def compare_to_benchmark(
    result: BacktestResult,
    benchmark_ticker: str = "SPY",
    start: Optional[str] = None,
    end: Optional[str] = None,
    rolling_window: int = 63,  # ~3 months
) -> BenchmarkComparison:
    """Compare strategy performance against a benchmark.

    Args:
        result: BacktestResult from backtesting.
        benchmark_ticker: Benchmark to compare against (default: SPY).
        start: Start date (inferred from result if not provided).
        end: End date.
        rolling_window: Window for rolling alpha/beta computation.

    Returns:
        BenchmarkComparison with all metrics.
    """
    start = start or str(result.dates[0].date())
    end = end or str(result.dates[-1].date())

    # Fetch benchmark data
    bench_df = fetch_ohlcv(benchmark_ticker, start, end)
    bench_returns = bench_df["Close"].pct_change().dropna()

    # Align dates
    strategy_returns = pd.Series(result.daily_returns, index=result.dates[1:])
    common_dates = strategy_returns.index.intersection(bench_returns.index)

    if len(common_dates) < 20:
        logger.warning("Only %d common dates between strategy and benchmark", len(common_dates))

    strat = strategy_returns.reindex(common_dates).fillna(0)
    bench = bench_returns.reindex(common_dates).fillna(0)

    # Full-period alpha and beta (CAPM regression)
    cov_matrix = np.cov(strat, bench)
    beta = cov_matrix[0, 1] / (cov_matrix[1, 1] + 1e-10)
    alpha = (strat.mean() - beta * bench.mean()) * 252  # Annualized

    # Rolling alpha and beta
    rolling_beta = strat.rolling(rolling_window).cov(bench) / bench.rolling(rolling_window).var()
    rolling_alpha = (strat.rolling(rolling_window).mean() - rolling_beta * bench.rolling(rolling_window).mean()) * 252

    # Information ratio
    active_returns = strat - bench
    tracking_error = active_returns.std() * np.sqrt(252)
    information_ratio = active_returns.mean() * 252 / (tracking_error + 1e-10)

    # Up/down capture ratios
    up_days = bench > 0
    down_days = bench < 0

    up_capture = (strat[up_days].mean() / (bench[up_days].mean() + 1e-10)) * 100 if up_days.sum() > 0 else 0
    down_capture = (strat[down_days].mean() / (bench[down_days].mean() + 1e-10)) * 100 if down_days.sum() > 0 else 0

    return BenchmarkComparison(
        benchmark_ticker=benchmark_ticker,
        benchmark_returns=bench,
        strategy_returns=strat,
        rolling_alpha=rolling_alpha,
        rolling_beta=rolling_beta,
        information_ratio=float(information_ratio),
        tracking_error=float(tracking_error),
        up_capture=float(up_capture),
        down_capture=float(down_capture),
        alpha=float(alpha),
        beta=float(beta),
    )


def compute_trade_analytics(result: BacktestResult) -> TradeAnalytics:
    """Compute time-based trade analytics.

    Args:
        result: BacktestResult from backtesting.

    Returns:
        TradeAnalytics with seasonality, holding periods, streaks, etc.
    """
    dates = result.dates
    daily_returns = pd.Series(result.daily_returns, index=dates[1:])

    # Day-of-week returns
    dow_returns = daily_returns.groupby(daily_returns.index.dayofweek).agg(["mean", "std", "count"])
    dow_returns.index = ["Mon", "Tue", "Wed", "Thu", "Fri"]

    # Monthly returns
    monthly_returns = daily_returns.resample("ME").sum()
    monthly_df = monthly_returns.to_frame("return")
    monthly_df["year"] = monthly_df.index.year
    monthly_df["month"] = monthly_df.index.month

    # Seasonality heatmap (year × month)
    seasonality = monthly_df.pivot_table(values="return", index="year", columns="month", aggfunc="sum")
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasonality.columns = [month_names[m - 1] for m in seasonality.columns]

    # Trade-level analytics
    sells = [t for t in result.trades if t["type"] == "SELL"]

    holding_periods = pd.Series([t.get("hold_days", 0) for t in sells], name="hold_days")
    trade_returns = pd.Series([t.get("return_pct", 0) for t in sells], name="return_pct")
    trade_pnl = pd.Series([t.get("pnl", 0) for t in sells], name="pnl")
    cumulative_pnl = trade_pnl.cumsum()

    # Streaks
    streaks = _compute_streak_data(sells)

    return TradeAnalytics(
        day_of_week_returns=dow_returns,
        monthly_returns=monthly_df,
        seasonality_heatmap=seasonality,
        holding_periods=holding_periods,
        cumulative_pnl=cumulative_pnl,
        trade_returns=trade_returns,
        streak_data=streaks,
    )


def _compute_streak_data(sells: list[dict]) -> list[dict]:
    """Compute win/loss streaks with dates and P&L."""
    if not sells:
        return []

    streaks = []
    current_type = None
    current_count = 0
    current_pnl = 0.0
    streak_start = None

    for t in sells:
        pnl = t.get("pnl", 0)
        is_win = pnl > 0

        if (is_win and current_type == "win") or (not is_win and current_type == "loss"):
            current_count += 1
            current_pnl += pnl
        else:
            if current_type is not None:
                streaks.append({
                    "type": current_type,
                    "count": current_count,
                    "total_pnl": current_pnl,
                    "start_date": streak_start,
                    "end_date": t.get("date"),
                })
            current_type = "win" if is_win else "loss"
            current_count = 1
            current_pnl = pnl
            streak_start = t.get("date")

    if current_type:
        streaks.append({
            "type": current_type,
            "count": current_count,
            "total_pnl": current_pnl,
            "start_date": streak_start,
            "end_date": sells[-1].get("date") if sells else None,
        })

    return streaks


def compute_rolling_metrics(
    result: BacktestResult,
    window: int = 63,
) -> pd.DataFrame:
    """Compute rolling performance metrics.

    Args:
        result: BacktestResult.
        window: Rolling window in trading days (~63 = 3 months).

    Returns:
        DataFrame with rolling Sharpe, volatility, return.
    """
    daily_returns = pd.Series(result.daily_returns, index=result.dates[1:])

    rolling_return = daily_returns.rolling(window).mean() * 252
    rolling_vol = daily_returns.rolling(window).std() * np.sqrt(252)
    rolling_sharpe = rolling_return / (rolling_vol + 1e-10)

    return pd.DataFrame({
        "Rolling Return (ann.)": rolling_return,
        "Rolling Vol (ann.)": rolling_vol,
        "Rolling Sharpe": rolling_sharpe,
    })


def print_benchmark_comparison(comp: BenchmarkComparison) -> None:
    """Print benchmark comparison report."""
    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPARISON (vs {comp.benchmark_ticker})")
    print("=" * 70)
    print(f"  Alpha (ann.):          {comp.alpha:+.2%}")
    print(f"  Beta:                  {comp.beta:.3f}")
    print(f"  Information Ratio:     {comp.information_ratio:.3f}")
    print(f"  Tracking Error:        {comp.tracking_error:.2%}")
    print(f"  Up Capture:            {comp.up_capture:.1f}%")
    print(f"  Down Capture:          {comp.down_capture:.1f}%")
    print("=" * 70)
