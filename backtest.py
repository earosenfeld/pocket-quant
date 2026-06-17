"""
Backtesting engine for evaluating model-driven trading strategies.

Simulates trading with prediction-based signals, Kelly criterion position
sizing, stop-loss/take-profit risk management, walk-forward optimization,
and comprehensive performance metrics.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest outputs and performance metrics."""

    portfolio_values: np.ndarray
    benchmark_values: np.ndarray
    dates: pd.DatetimeIndex
    trades: list[dict]
    daily_returns: np.ndarray
    total_return: float
    benchmark_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration: int  # trading days
    win_rate: float
    total_trades: int
    avg_win: float
    avg_loss: float
    avg_hold_days: float
    profit_factor: float
    kelly_fraction: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    exposure_pct: float  # fraction of time in market


def kelly_criterion(win_prob: float, win_loss_ratio: float) -> float:
    """Compute optimal position fraction via Kelly criterion.

    f* = (p * b - q) / b
    where p = win probability, q = 1-p, b = win/loss ratio.

    Returns:
        Optimal fraction of capital to risk (clamped to [0, 0.25]).
    """
    if win_loss_ratio <= 0:
        return 0.0
    q = 1.0 - win_prob
    f = (win_prob * win_loss_ratio - q) / win_loss_ratio
    return float(np.clip(f, 0.0, 0.25))


def run_backtest(
    df: pd.DataFrame,
    predictions: np.ndarray,
    initial_capital: float = 100_000.0,
    confidence_threshold: float = 0.55,
    commission: float = 0.001,
    slippage: float = 0.0005,
    stop_loss: Optional[float] = None,
    take_profit: Optional[float] = None,
    max_position_pct: float = 0.25,
    trailing_stop: Optional[float] = None,
) -> BacktestResult:
    """Simulate trading based on model predictions with risk management.

    Strategy: Go long when P(up) > threshold, flat otherwise.
    Position size determined by Kelly criterion scaled by prediction confidence.

    Risk management:
    - Stop-loss: Exit if position drops below entry by this fraction.
    - Take-profit: Exit if position gains this fraction above entry.
    - Trailing stop: Exit if price drops this fraction from peak since entry.
    - Max position: Cap position size as fraction of portfolio.

    Args:
        df: DataFrame with 'Close' and 'Return' columns.
        predictions: Array of P(up) probabilities from the model.
        initial_capital: Starting portfolio value.
        confidence_threshold: Minimum P(up) to trigger a long entry.
        commission: Per-trade commission as fraction of trade value.
        slippage: Estimated slippage as fraction of price.
        stop_loss: Stop-loss fraction (e.g., 0.05 = 5% stop).
        take_profit: Take-profit fraction (e.g., 0.10 = 10% target).
        max_position_pct: Maximum position as fraction of portfolio value.
        trailing_stop: Trailing stop fraction from peak price.

    Returns:
        BacktestResult with all performance metrics.
    """
    close = df["Close"].values.astype(np.float64)
    high = df["High"].values.astype(np.float64) if "High" in df.columns else close
    low = df["Low"].values.astype(np.float64) if "Low" in df.columns else close
    n = len(close)

    if len(predictions) != n:
        raise ValueError(f"Predictions length ({len(predictions)}) != data length ({n})")

    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    peak_since_entry = 0.0
    portfolio_values = np.zeros(n)
    benchmark_values = np.zeros(n)
    trades = []
    in_market_days = 0

    wins = []
    losses = []

    for i in range(n):
        portfolio_values[i] = capital + position * close[i]
        benchmark_values[i] = initial_capital * (close[i] / close[0])

        if position > 0:
            in_market_days += 1
            peak_since_entry = max(peak_since_entry, high[i])

        if i >= n - 1:
            break

        # ── Risk management checks (while in position) ──────────
        if position > 0:
            current_return = (close[i] - entry_price) / entry_price
            exit_reason = None

            if stop_loss is not None and current_return <= -stop_loss:
                exit_reason = "STOP_LOSS"
            elif take_profit is not None and current_return >= take_profit:
                exit_reason = "TAKE_PROFIT"
            elif trailing_stop is not None:
                trailing_return = (close[i] - peak_since_entry) / peak_since_entry
                if trailing_return <= -trailing_stop:
                    exit_reason = "TRAILING_STOP"

            if exit_reason:
                sell_price = close[i] * (1.0 - slippage)
                proceeds = position * sell_price * (1.0 - commission)
                last_buy = next(t for t in reversed(trades) if t["type"] == "BUY")
                pnl = proceeds - last_buy["value"]
                hold_days = (df.index[i] - last_buy["date"]).days

                if pnl > 0:
                    wins.append(pnl)
                else:
                    losses.append(abs(pnl))

                trades.append({
                    "type": "SELL",
                    "reason": exit_reason,
                    "date": df.index[i],
                    "price": sell_price,
                    "shares": position,
                    "value": proceeds,
                    "pnl": pnl,
                    "return_pct": current_return,
                    "hold_days": hold_days,
                })

                capital += proceeds
                position = 0.0
                entry_price = 0.0
                peak_since_entry = 0.0
                continue

        pred = predictions[i]
        signal = pred > confidence_threshold

        if signal and position == 0:
            # Entry
            win_prob = pred
            wl_ratio = np.mean(wins) / (np.mean(losses) + 1e-10) if losses else 1.5
            kelly_f = kelly_criterion(win_prob, wl_ratio)

            confidence_scale = (pred - confidence_threshold) / (1.0 - confidence_threshold)
            adjusted_f = kelly_f * confidence_scale

            # Cap position size
            adjusted_f = min(adjusted_f, max_position_pct)
            invest_amount = capital * max(adjusted_f, 0.02)
            buy_price = close[i] * (1.0 + slippage)
            shares = invest_amount / buy_price
            cost = shares * buy_price * (1.0 + commission)

            if cost <= capital:
                position = shares
                capital -= cost
                entry_price = buy_price
                peak_since_entry = high[i]
                trades.append({
                    "type": "BUY",
                    "reason": "SIGNAL",
                    "date": df.index[i],
                    "price": buy_price,
                    "shares": shares,
                    "value": cost,
                    "kelly_f": adjusted_f,
                    "confidence": pred,
                })

        elif not signal and position > 0:
            # Signal-based exit
            sell_price = close[i] * (1.0 - slippage)
            proceeds = position * sell_price * (1.0 - commission)
            last_buy = next(t for t in reversed(trades) if t["type"] == "BUY")
            pnl = proceeds - last_buy["value"]
            hold_days = (df.index[i] - last_buy["date"]).days
            current_return = (close[i] - entry_price) / entry_price

            if pnl > 0:
                wins.append(pnl)
            else:
                losses.append(abs(pnl))

            trades.append({
                "type": "SELL",
                "reason": "SIGNAL",
                "date": df.index[i],
                "price": sell_price,
                "shares": position,
                "value": proceeds,
                "pnl": pnl,
                "return_pct": current_return,
                "hold_days": hold_days,
            })

            capital += proceeds
            position = 0.0
            entry_price = 0.0
            peak_since_entry = 0.0

    # Final portfolio value
    portfolio_values[-1] = capital + position * close[-1]
    benchmark_values[-1] = initial_capital * (close[-1] / close[0])

    # ── Compute metrics ──────────────────────────────────────────
    total_return = (portfolio_values[-1] / initial_capital) - 1.0
    benchmark_return = (benchmark_values[-1] / initial_capital) - 1.0

    daily_returns = np.diff(portfolio_values) / (portfolio_values[:-1] + 1e-10)
    n_years = n / 252.0
    annualized_return = (1.0 + total_return) ** (1.0 / max(n_years, 0.01)) - 1.0

    sharpe = _compute_sharpe(daily_returns)
    sortino = _compute_sortino(daily_returns)
    max_dd = _compute_max_drawdown(portfolio_values)
    max_dd_duration = _compute_max_drawdown_duration(portfolio_values)
    calmar = annualized_return / (max_dd + 1e-10)

    sell_trades = [t for t in trades if t["type"] == "SELL"]
    total_trades = len(sell_trades)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = win_count / (win_count + loss_count) if (win_count + loss_count) > 0 else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    profit_factor = sum(wins) / (sum(losses) + 1e-10) if losses else float("inf")
    avg_hold = float(np.mean([t.get("hold_days", 0) for t in sell_trades])) if sell_trades else 0.0

    max_consec_w, max_consec_l = _compute_streaks(trades)
    exposure = in_market_days / max(n, 1)

    kelly_f = kelly_criterion(win_rate, avg_win / (avg_loss + 1e-10))

    return BacktestResult(
        portfolio_values=portfolio_values,
        benchmark_values=benchmark_values,
        dates=df.index,
        trades=trades,
        daily_returns=daily_returns,
        total_return=total_return,
        benchmark_return=benchmark_return,
        annualized_return=annualized_return,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        max_drawdown_duration=max_dd_duration,
        win_rate=win_rate,
        total_trades=total_trades,
        avg_win=avg_win,
        avg_loss=avg_loss,
        avg_hold_days=avg_hold,
        profit_factor=profit_factor,
        kelly_fraction=kelly_f,
        max_consecutive_wins=max_consec_w,
        max_consecutive_losses=max_consec_l,
        exposure_pct=exposure,
    )


def walk_forward_backtest(
    df: pd.DataFrame,
    train_fn,
    predict_fn,
    n_splits: int = 5,
    initial_capital: float = 100_000.0,
    confidence_threshold: float = 0.55,
    **backtest_kwargs,
) -> list[BacktestResult]:
    """Walk-forward backtesting: rolling train/test windows.

    For each split, trains on the training window and tests on the
    out-of-sample window. Returns a list of BacktestResult per window.

    Args:
        df: Full feature DataFrame.
        train_fn: Callable(df_train) -> trained_model.
        predict_fn: Callable(model, df_test) -> predictions.
        n_splits: Number of walk-forward windows.
        initial_capital: Starting capital per window.
        confidence_threshold: Signal threshold.

    Returns:
        List of BacktestResult, one per walk-forward window.
    """
    from sklearn.model_selection import TimeSeriesSplit

    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
        logger.info("Walk-forward fold %d/%d: train=%d, test=%d",
                     fold + 1, n_splits, len(train_idx), len(test_idx))

        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        model = train_fn(df_train)
        predictions = predict_fn(model, df_test)

        result = run_backtest(
            df_test,
            predictions,
            initial_capital=initial_capital,
            confidence_threshold=confidence_threshold,
            **backtest_kwargs,
        )
        results.append(result)

    return results


def monte_carlo_simulation(
    result: BacktestResult,
    n_simulations: int = 1000,
    random_state: int = 42,
) -> dict:
    """Run Monte Carlo simulation by resampling daily returns.

    Generates n_simulations synthetic equity curves by bootstrapping
    the strategy's daily returns. Reports confidence intervals.

    Args:
        result: BacktestResult from run_backtest.
        n_simulations: Number of random paths to simulate.
        random_state: Random seed.

    Returns:
        Dict with percentile statistics for final return, max drawdown, sharpe.
    """
    rng = np.random.RandomState(random_state)
    daily_returns = result.daily_returns
    n_days = len(daily_returns)

    final_returns = np.zeros(n_simulations)
    max_drawdowns = np.zeros(n_simulations)
    sharpes = np.zeros(n_simulations)

    for i in range(n_simulations):
        # Bootstrap: resample daily returns with replacement
        sampled = rng.choice(daily_returns, size=n_days, replace=True)
        equity = np.cumprod(1.0 + sampled)

        final_returns[i] = equity[-1] - 1.0
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / (peak + 1e-10)
        max_drawdowns[i] = np.max(dd)
        sharpes[i] = _compute_sharpe(sampled)

    return {
        "final_return": {
            "mean": float(np.mean(final_returns)),
            "median": float(np.median(final_returns)),
            "p5": float(np.percentile(final_returns, 5)),
            "p25": float(np.percentile(final_returns, 25)),
            "p75": float(np.percentile(final_returns, 75)),
            "p95": float(np.percentile(final_returns, 95)),
        },
        "max_drawdown": {
            "mean": float(np.mean(max_drawdowns)),
            "median": float(np.median(max_drawdowns)),
            "p95": float(np.percentile(max_drawdowns, 95)),
        },
        "sharpe": {
            "mean": float(np.mean(sharpes)),
            "median": float(np.median(sharpes)),
            "p5": float(np.percentile(sharpes, 5)),
            "p95": float(np.percentile(sharpes, 95)),
        },
        "simulations": n_simulations,
        "equity_curves": np.cumprod(1.0 + np.array([
            rng.choice(daily_returns, size=n_days, replace=True)
            for _ in range(min(100, n_simulations))
        ]) + 1e-10, axis=1),  # Keep 100 curves for plotting
    }


def _compute_sharpe(daily_returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Compute annualized Sharpe ratio."""
    excess = daily_returns - risk_free_rate / 252.0
    if np.std(excess) < 1e-10:
        return 0.0
    return float(np.mean(excess) / np.std(excess) * np.sqrt(252))


def _compute_sortino(daily_returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Compute annualized Sortino ratio (downside deviation only)."""
    excess = daily_returns - risk_free_rate / 252.0
    downside = excess[excess < 0]
    if len(downside) == 0 or np.std(downside) < 1e-10:
        return 0.0
    return float(np.mean(excess) / np.std(downside) * np.sqrt(252))


def _compute_max_drawdown(portfolio_values: np.ndarray) -> float:
    """Compute maximum drawdown from peak as a fraction."""
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (peak - portfolio_values) / (peak + 1e-10)
    return float(np.max(drawdowns))


def _compute_max_drawdown_duration(portfolio_values: np.ndarray) -> int:
    """Compute max drawdown duration in trading days."""
    peak = np.maximum.accumulate(portfolio_values)
    in_drawdown = portfolio_values < peak
    max_duration = 0
    current = 0
    for d in in_drawdown:
        if d:
            current += 1
            max_duration = max(max_duration, current)
        else:
            current = 0
    return max_duration


def _compute_streaks(trades: list[dict]) -> tuple[int, int]:
    """Compute max consecutive wins and losses."""
    sells = [t for t in trades if t["type"] == "SELL"]
    if not sells:
        return 0, 0

    max_wins = max_losses = 0
    cur_wins = cur_losses = 0
    for t in sells:
        if t.get("pnl", 0) > 0:
            cur_wins += 1
            cur_losses = 0
            max_wins = max(max_wins, cur_wins)
        else:
            cur_losses += 1
            cur_wins = 0
            max_losses = max(max_losses, cur_losses)
    return max_wins, max_losses


def plot_backtest(
    result: BacktestResult,
    title: str = "Strategy vs Buy-and-Hold",
    save_path: Optional[str] = None,
    mc_results: Optional[dict] = None,
) -> None:
    """Plot equity curve with drawdown shading vs buy-and-hold benchmark.

    Optionally overlays Monte Carlo simulation paths.
    """
    n_subplots = 3 if mc_results else 2
    height_ratios = [3, 1, 2] if mc_results else [3, 1]
    fig, axes = plt.subplots(n_subplots, 1, figsize=(14, 4 * n_subplots),
                              height_ratios=height_ratios, sharex=False)

    ax1 = axes[0]
    ax2 = axes[1]
    dates = result.dates

    # ── Equity curves ────────────────────────────────────────────
    ax1.plot(dates, result.portfolio_values, label="ML Strategy", color="#2196F3", linewidth=1.5)
    ax1.plot(dates, result.benchmark_values, label="Buy & Hold", color="#9E9E9E", linewidth=1.0, linestyle="--")

    peak = np.maximum.accumulate(result.portfolio_values)
    drawdown_mask = result.portfolio_values < peak * 0.98
    if np.any(drawdown_mask):
        ax1.fill_between(dates, result.portfolio_values, peak,
                         where=drawdown_mask, alpha=0.15, color="red", label="Drawdown")

    # Trade markers
    buys = [t for t in result.trades if t["type"] == "BUY"]
    sells = [t for t in result.trades if t["type"] == "SELL"]

    if buys:
        buy_dates = [t["date"] for t in buys]
        buy_vals = []
        for d in buy_dates:
            idx = np.searchsorted(dates, d)
            if idx < len(result.portfolio_values):
                buy_vals.append(result.portfolio_values[idx])
        if buy_vals:
            ax1.scatter(buy_dates[:len(buy_vals)], buy_vals,
                       marker="^", color="green", s=40, alpha=0.7, zorder=5, label="Buy")

    if sells:
        sell_dates = [t["date"] for t in sells]
        sell_vals = []
        for d in sell_dates:
            idx = np.searchsorted(dates, d)
            if idx < len(result.portfolio_values):
                sell_vals.append(result.portfolio_values[idx])
        if sell_vals:
            # Color by exit reason
            for t in sells:
                idx = np.searchsorted(dates, t["date"])
                if idx < len(result.portfolio_values):
                    color = {"STOP_LOSS": "red", "TAKE_PROFIT": "gold", "TRAILING_STOP": "orange"}.get(
                        t.get("reason", ""), "red")
                    ax1.scatter(t["date"], result.portfolio_values[idx],
                               marker="v", color=color, s=40, alpha=0.7, zorder=5)

    ax1.set_ylabel("Portfolio Value ($)")
    ax1.set_title(title)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Drawdown subplot ─────────────────────────────────────────
    drawdown_pct = (peak - result.portfolio_values) / (peak + 1e-10) * 100
    ax2.fill_between(dates, 0, drawdown_pct, color="red", alpha=0.3)
    ax2.plot(dates, drawdown_pct, color="red", linewidth=0.8)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.set_ylim(bottom=0)
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3)

    # ── Monte Carlo subplot ──────────────────────────────────────
    if mc_results and "equity_curves" in mc_results:
        ax3 = axes[2]
        curves = mc_results["equity_curves"]
        for curve in curves:
            ax3.plot(curve, color="#2196F3", alpha=0.05, linewidth=0.5)
        ax3.axhline(1.0, color="black", linestyle="--", linewidth=0.5)
        ax3.set_ylabel("Cumulative Return (x)")
        ax3.set_xlabel("Trading Days")
        ax3.set_title(f"Monte Carlo Simulation ({mc_results['simulations']} paths)")
        ax3.grid(True, alpha=0.3)

        # Add percentile bands
        p5 = mc_results["final_return"]["p5"]
        p95 = mc_results["final_return"]["p95"]
        median = mc_results["final_return"]["median"]
        ax3.text(0.02, 0.95, f"P5: {p5:+.1%}  Median: {median:+.1%}  P95: {p95:+.1%}",
                transform=ax3.transAxes, fontsize=9, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Backtest plot saved to %s", save_path)
        plt.close(fig)
    else:
        plt.show()


def print_backtest_report(result: BacktestResult, mc_results: Optional[dict] = None) -> None:
    """Print formatted backtest performance report."""
    print("\n" + "=" * 70)
    print("BACKTEST PERFORMANCE REPORT")
    print("=" * 70)
    print(f"  Total Return:          {result.total_return:+.2%}")
    print(f"  Annualized Return:     {result.annualized_return:+.2%}")
    print(f"  Benchmark Return:      {result.benchmark_return:+.2%}")
    print(f"  Alpha:                 {result.total_return - result.benchmark_return:+.2%}")
    print(f"  Sharpe Ratio:          {result.sharpe_ratio:.3f}")
    print(f"  Sortino Ratio:         {result.sortino_ratio:.3f}")
    print(f"  Calmar Ratio:          {result.calmar_ratio:.3f}")
    print(f"  Max Drawdown:          {result.max_drawdown:.2%}")
    print(f"  Max DD Duration:       {result.max_drawdown_duration} days")
    print(f"  Market Exposure:       {result.exposure_pct:.1%}")
    print()
    print(f"  Total Trades:          {result.total_trades}")
    print(f"  Win Rate:              {result.win_rate:.2%}")
    print(f"  Avg Win:               ${result.avg_win:,.2f}")
    print(f"  Avg Loss:              ${result.avg_loss:,.2f}")
    print(f"  Avg Hold Duration:     {result.avg_hold_days:.1f} days")
    print(f"  Profit Factor:         {result.profit_factor:.2f}")
    print(f"  Kelly Fraction:        {result.kelly_fraction:.2%}")
    print(f"  Max Consec. Wins:      {result.max_consecutive_wins}")
    print(f"  Max Consec. Losses:    {result.max_consecutive_losses}")

    if mc_results:
        print()
        print("  ── Monte Carlo Analysis ──")
        print(f"  Simulations:           {mc_results['simulations']}")
        fr = mc_results["final_return"]
        print(f"  Return (P5/Med/P95):   {fr['p5']:+.1%} / {fr['median']:+.1%} / {fr['p95']:+.1%}")
        dd = mc_results["max_drawdown"]
        print(f"  Max DD (Med/P95):      {dd['median']:.1%} / {dd['p95']:.1%}")
        sh = mc_results["sharpe"]
        print(f"  Sharpe (P5/Med/P95):   {sh['p5']:.2f} / {sh['median']:.2f} / {sh['p95']:.2f}")

    print("=" * 70)
