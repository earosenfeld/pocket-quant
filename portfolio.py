"""
Multi-ticker portfolio analysis and optimization.

Supports correlation analysis, mean-variance optimization, relative
strength ranking, and portfolio-level backtesting across multiple assets.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data_pipeline import build_feature_matrix, fetch_ohlcv

logger = logging.getLogger(__name__)


@dataclass
class PortfolioAnalysis:
    """Container for multi-ticker portfolio analysis."""

    tickers: list[str]
    returns: pd.DataFrame  # Daily returns per ticker
    correlation: pd.DataFrame
    covariance: pd.DataFrame
    optimal_weights: np.ndarray
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float
    relative_strength: pd.DataFrame
    beta: pd.Series  # Beta to first ticker (proxy for market)


def fetch_multi_ticker(
    tickers: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers.

    Args:
        tickers: List of ticker symbols.
        start: Start date.
        end: End date.

    Returns:
        Dict mapping ticker to its OHLCV DataFrame.
    """
    data = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end)
            data[ticker] = df
            logger.info("Fetched %s: %d rows", ticker, len(df))
        except ValueError as e:
            logger.warning("Failed to fetch %s: %s", ticker, e)
    return data


def compute_returns(
    data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute daily returns for all tickers, aligned by date.

    Args:
        data: Dict of ticker → OHLCV DataFrame.

    Returns:
        DataFrame with daily returns, columns = tickers.
    """
    closes = {}
    for ticker, df in data.items():
        closes[ticker] = df["Close"]

    close_df = pd.DataFrame(closes)
    close_df.dropna(inplace=True)
    returns = close_df.pct_change().dropna()
    return returns


def compute_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise correlation matrix."""
    return returns.corr()


def compute_relative_strength(
    data: dict[str, pd.DataFrame],
    windows: list[int] = [20, 60, 120],
) -> pd.DataFrame:
    """Compute relative strength (momentum) rankings.

    For each window, ranks tickers by cumulative return.

    Args:
        data: Dict of ticker → OHLCV DataFrame.
        windows: Lookback windows in trading days.

    Returns:
        DataFrame with relative strength scores per ticker per window.
    """
    closes = {}
    for ticker, df in data.items():
        closes[ticker] = df["Close"]

    close_df = pd.DataFrame(closes).dropna()
    results = {}

    for window in windows:
        momentum = close_df.pct_change(periods=window).iloc[-1]
        results[f"RS_{window}d"] = momentum.rank(ascending=False)

    rs_df = pd.DataFrame(results, index=close_df.columns)
    rs_df["Composite_Rank"] = rs_df.mean(axis=1).rank()
    return rs_df


def compute_beta(
    returns: pd.DataFrame,
    benchmark_ticker: Optional[str] = None,
) -> pd.Series:
    """Compute beta of each ticker relative to benchmark.

    Args:
        returns: Daily returns DataFrame.
        benchmark_ticker: Ticker to use as benchmark. Defaults to first column.

    Returns:
        Series of beta values per ticker.
    """
    if benchmark_ticker is None:
        benchmark_ticker = returns.columns[0]

    benchmark = returns[benchmark_ticker]
    betas = {}

    for ticker in returns.columns:
        if ticker == benchmark_ticker:
            betas[ticker] = 1.0
            continue
        cov = np.cov(returns[ticker], benchmark)[0, 1]
        var = np.var(benchmark)
        betas[ticker] = cov / (var + 1e-10)

    return pd.Series(betas)


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    method: str = "max_sharpe",
) -> tuple[np.ndarray, float, float, float]:
    """Mean-variance portfolio optimization.

    Args:
        returns: Daily returns DataFrame.
        risk_free_rate: Annualized risk-free rate.
        method: 'max_sharpe', 'min_variance', or 'equal_weight'.

    Returns:
        Tuple of (weights, expected_return, expected_vol, sharpe).
    """
    n = len(returns.columns)
    mean_returns = returns.mean() * 252  # Annualize
    cov_matrix = returns.cov() * 252  # Annualize

    if method == "equal_weight":
        weights = np.ones(n) / n
    elif method == "min_variance":
        weights = _optimize_weights(mean_returns, cov_matrix, risk_free_rate, maximize_sharpe=False)
    else:  # max_sharpe
        weights = _optimize_weights(mean_returns, cov_matrix, risk_free_rate, maximize_sharpe=True)

    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (port_return - risk_free_rate) / (port_vol + 1e-10)

    return weights, float(port_return), float(port_vol), float(sharpe)


def _optimize_weights(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float,
    maximize_sharpe: bool,
) -> np.ndarray:
    """Numerical optimization for portfolio weights."""
    n = len(mean_returns)

    def neg_sharpe(weights):
        port_return = np.dot(weights, mean_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return -(port_return - risk_free_rate) / (port_vol + 1e-10)

    def portfolio_variance(weights):
        return np.dot(weights.T, np.dot(cov_matrix, weights))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((0.0, 1.0) for _ in range(n))
    initial = np.ones(n) / n

    objective = neg_sharpe if maximize_sharpe else portfolio_variance

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result.x if result.success else initial


def analyze_portfolio(
    tickers: list[str],
    start: str,
    end: str,
    method: str = "max_sharpe",
) -> PortfolioAnalysis:
    """Run full multi-ticker portfolio analysis.

    Args:
        tickers: List of ticker symbols.
        start: Start date.
        end: End date.
        method: Optimization method.

    Returns:
        PortfolioAnalysis with all computed metrics.
    """
    logger.info("Analyzing portfolio: %s", tickers)

    data = fetch_multi_ticker(tickers, start, end)
    if len(data) < 2:
        raise ValueError(f"Need at least 2 tickers, got {len(data)}")

    returns = compute_returns(data)
    correlation = compute_correlation(returns)
    covariance = returns.cov() * 252

    weights, exp_ret, exp_vol, sharpe = optimize_portfolio(returns, method=method)
    rel_strength = compute_relative_strength(data)
    beta = compute_beta(returns)

    return PortfolioAnalysis(
        tickers=list(returns.columns),
        returns=returns,
        correlation=correlation,
        covariance=covariance,
        optimal_weights=weights,
        expected_return=exp_ret,
        expected_volatility=exp_vol,
        sharpe_ratio=sharpe,
        relative_strength=rel_strength,
        beta=beta,
    )


def efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute the efficient frontier.

    Args:
        returns: Daily returns DataFrame.
        n_points: Number of points on the frontier.

    Returns:
        Tuple of (volatilities, returns, list of weight arrays).
    """
    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252
    n = len(returns.columns)

    target_returns = np.linspace(mean_returns.min(), mean_returns.max(), n_points)
    frontier_vols = []
    frontier_rets = []
    frontier_weights = []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: np.dot(w, mean_returns) - t},
        ]
        bounds = tuple((0.0, 1.0) for _ in range(n))
        initial = np.ones(n) / n

        result = minimize(
            lambda w: np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))),
            initial,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        if result.success:
            vol = np.sqrt(np.dot(result.x.T, np.dot(cov_matrix, result.x)))
            ret = np.dot(result.x, mean_returns)
            frontier_vols.append(vol)
            frontier_rets.append(ret)
            frontier_weights.append(result.x)

    return np.array(frontier_vols), np.array(frontier_rets), frontier_weights


def print_portfolio_summary(analysis: PortfolioAnalysis) -> None:
    """Print portfolio analysis summary."""
    print("\n" + "=" * 70)
    print("PORTFOLIO ANALYSIS")
    print("=" * 70)
    print(f"  Tickers: {', '.join(analysis.tickers)}")
    print(f"  Expected Return:   {analysis.expected_return:+.2%}")
    print(f"  Expected Vol:      {analysis.expected_volatility:.2%}")
    print(f"  Sharpe Ratio:      {analysis.sharpe_ratio:.3f}")

    print("\n  Optimal Weights:")
    for ticker, weight in zip(analysis.tickers, analysis.optimal_weights):
        print(f"    {ticker:8s} {weight:.1%}")

    print("\n  Correlation Matrix:")
    print(analysis.correlation.round(3).to_string(index=True))

    print("\n  Beta (vs {})".format(analysis.tickers[0]))
    for ticker, b in analysis.beta.items():
        print(f"    {ticker:8s} {b:.3f}")

    print("\n  Relative Strength Rankings:")
    print(analysis.relative_strength.round(1).to_string(index=True))

    print("=" * 70)
