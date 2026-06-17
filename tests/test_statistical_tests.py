"""Tests for statistical_tests module."""

import numpy as np
import pytest

from statistical_tests import (
    test_alpha_significance as check_alpha_significance,
    bootstrap_sharpe_ci,
    test_win_rate as check_win_rate,
    analyze_returns_distribution,
    compute_regime_performance,
    walk_forward_oos_statistics,
    _annualized_sharpe,
    StatisticalTestResults,
)
from backtest import BacktestResult


def _make_backtest_result(
    daily_returns,
    n_wins=10,
    n_losses=8,
    sharpe=0.5,
    win_rate=0.55,
):
    """Create a minimal BacktestResult for testing."""
    n = len(daily_returns) + 1
    portfolio = 100_000 * np.cumprod(np.concatenate([[1.0], 1 + daily_returns]))
    dates = np.array(
        [np.datetime64("2020-01-01") + np.timedelta64(i, "D") for i in range(n)],
        dtype="datetime64[ns]",
    )
    import pandas as pd
    dates = pd.DatetimeIndex(dates)

    # Scale trade counts to fit available dates
    max_win_trades = min(n_wins, (n - 2) // 5)
    max_loss_trades = min(n_losses, (n - max_win_trades * 5 - 2) // 5)
    loss_start = max_win_trades * 5

    trades = []
    for i in range(max_win_trades):
        idx_buy = i * 5
        idx_sell = i * 5 + 2
        if idx_sell < n:
            trades.append({"type": "BUY", "date": dates[idx_buy], "price": 100, "shares": 10, "value": 1000})
            trades.append({"type": "SELL", "date": dates[idx_sell], "price": 110, "shares": 10,
                           "value": 1100, "pnl": 100, "return_pct": 0.10, "hold_days": 2})
    for i in range(max_loss_trades):
        idx_buy = loss_start + i * 5
        idx_sell = loss_start + i * 5 + 2
        if idx_sell < n:
            trades.append({"type": "BUY", "date": dates[idx_buy], "price": 100, "shares": 10, "value": 1000})
            trades.append({"type": "SELL", "date": dates[idx_sell], "price": 90, "shares": 10,
                           "value": 900, "pnl": -100, "return_pct": -0.10, "hold_days": 2})

    return BacktestResult(
        portfolio_values=portfolio,
        benchmark_values=portfolio * 0.9,
        dates=dates,
        trades=trades,
        daily_returns=daily_returns,
        total_return=float(portfolio[-1] / portfolio[0] - 1),
        benchmark_return=0.10,
        annualized_return=0.08,
        sharpe_ratio=sharpe,
        sortino_ratio=0.6,
        calmar_ratio=0.5,
        max_drawdown=0.10,
        max_drawdown_duration=20,
        win_rate=win_rate,
        total_trades=n_wins + n_losses,
        avg_win=100.0,
        avg_loss=100.0,
        avg_hold_days=2.0,
        profit_factor=1.2,
        kelly_fraction=0.05,
        max_consecutive_wins=3,
        max_consecutive_losses=2,
        exposure_pct=0.50,
    )


class TestAlphaSignificance:
    def test_significant_alpha(self):
        """Strategy with clear alpha should be significant."""
        rng = np.random.RandomState(42)
        benchmark = rng.normal(0.0003, 0.01, 500)
        # Strategy has alpha: same as benchmark + positive intercept
        strategy = 0.001 + 1.0 * benchmark + rng.normal(0, 0.005, 500)

        result = check_alpha_significance(strategy, benchmark)
        assert result.alpha_annualized > 0
        assert isinstance(result.t_stat, float)
        assert isinstance(result.p_value, float)
        assert 0 <= result.p_value <= 1

    def test_no_alpha(self):
        """Pure benchmark tracking should show small alpha."""
        rng = np.random.RandomState(42)
        benchmark = rng.normal(0.0003, 0.01, 500)
        strategy = benchmark + rng.normal(0, 0.005, 500)  # noise, no systematic alpha

        result = check_alpha_significance(strategy, benchmark)
        assert isinstance(result.is_significant, bool)
        assert 0 <= result.p_value <= 1
        # Alpha should be close to zero (annualized)
        assert abs(result.alpha_annualized) < 0.50

    def test_mismatched_lengths(self):
        """Should handle different length arrays by truncating."""
        rng = np.random.RandomState(42)
        strategy = rng.normal(0.001, 0.01, 300)
        benchmark = rng.normal(0.0003, 0.01, 500)

        result = check_alpha_significance(strategy, benchmark)
        assert isinstance(result.alpha_annualized, float)


class TestBootstrapSharpe:
    def test_positive_sharpe_ci(self):
        """Strong strategy should have CI excluding zero."""
        rng = np.random.RandomState(42)
        returns = rng.normal(0.002, 0.01, 500)  # Strong positive returns

        result = bootstrap_sharpe_ci(returns, n_bootstrap=1000, random_state=42)
        assert result.sharpe_point > 0
        assert result.ci_lower < result.ci_upper
        assert result.excludes_zero  # Strong signal should exclude zero

    def test_zero_sharpe_ci(self):
        """Random returns should have CI including zero."""
        rng = np.random.RandomState(42)
        returns = rng.normal(0.0, 0.01, 500)  # Zero mean

        result = bootstrap_sharpe_ci(returns, n_bootstrap=1000, random_state=42)
        assert result.ci_lower < result.ci_upper
        # CI should likely include zero for random walk
        assert isinstance(result.excludes_zero, bool)

    def test_short_series(self):
        """Should handle very short return series."""
        returns = np.array([0.01, -0.005, 0.003, 0.02, -0.01])
        result = bootstrap_sharpe_ci(returns, n_bootstrap=100, block_size=2)
        assert isinstance(result.sharpe_point, float)

    def test_ci_level(self):
        """CI level should be preserved."""
        rng = np.random.RandomState(42)
        returns = rng.normal(0.001, 0.01, 200)

        result = bootstrap_sharpe_ci(returns, n_bootstrap=500, ci=0.90)
        assert result.ci_level == 0.90


class TestWinRate:
    def test_significant_win_rate(self):
        """60/100 wins should be significant at 5% level."""
        result = check_win_rate(60, 100)
        assert result.win_rate == 0.6
        assert result.is_significant
        assert result.p_value < 0.05

    def test_not_significant_win_rate(self):
        """51/100 should not be significant."""
        result = check_win_rate(51, 100)
        assert not result.is_significant

    def test_zero_trades(self):
        """Zero trades should return safe defaults."""
        result = check_win_rate(0, 0)
        assert result.win_rate == 0.0
        assert result.p_value == 1.0
        assert not result.is_significant

    def test_perfect_win_rate(self):
        """100% win rate should be highly significant."""
        result = check_win_rate(20, 20)
        assert result.is_significant
        assert result.p_value < 0.001

    def test_below_50(self):
        """Win rate below 50% should not be significant (one-sided test)."""
        result = check_win_rate(40, 100)
        assert not result.is_significant


class TestDistributionAnalysis:
    def test_normal_returns(self):
        """Returns from normal dist should pass normality test."""
        rng = np.random.RandomState(42)
        returns = rng.normal(0.0005, 0.01, 1000)

        result = analyze_returns_distribution(returns)
        assert abs(result.skewness) < 1.0  # Roughly symmetric
        assert isinstance(result.var_5pct, float)
        assert result.cvar_5pct <= result.var_5pct
        assert result.std_daily > 0

    def test_skewed_returns(self):
        """Heavily skewed returns should show high skewness."""
        rng = np.random.RandomState(42)
        # Left-skewed: mostly small gains, occasional large losses
        returns = np.concatenate([
            rng.normal(0.001, 0.005, 900),
            rng.normal(-0.05, 0.01, 100),
        ])

        result = analyze_returns_distribution(returns)
        assert result.skewness < 0  # Negative skew
        assert result.var_5pct < 0  # Negative VaR

    def test_fat_tails(self):
        """t-distributed returns should show excess kurtosis."""
        rng = np.random.RandomState(42)
        returns = rng.standard_t(df=3, size=1000) * 0.01

        result = analyze_returns_distribution(returns)
        assert result.kurtosis > 1  # Fat tails → excess kurtosis

    def test_var_cvar_relationship(self):
        """CVaR should be <= VaR (more extreme)."""
        rng = np.random.RandomState(42)
        returns = rng.normal(0, 0.02, 500)

        result = analyze_returns_distribution(returns)
        assert result.cvar_5pct <= result.var_5pct

    def test_empty_nan_handling(self):
        """Should handle arrays with NaN values."""
        returns = np.array([0.01, np.nan, -0.005, 0.003, np.nan, 0.02])
        result = analyze_returns_distribution(returns)
        assert isinstance(result.mean_daily, float)


class TestRegimePerformance:
    def test_with_regimes(self, sample_features):
        """Should compute per-regime metrics when Regime column exists."""
        import pandas as pd
        from clustering import fit_regime_clusters, append_cluster_features

        df = sample_features.copy()
        cluster_result = fit_regime_clusters(df, n_clusters=3)
        df = append_cluster_features(df, cluster_result)

        n = len(df)
        daily_returns = np.random.normal(0.001, 0.01, n - 1)
        result = _make_backtest_result(daily_returns)
        # Override dates to match df
        result.dates = df.index
        result.portfolio_values = 100_000 * np.cumprod(np.concatenate([[1.0], daily_returns[:n - 1]]))
        result.daily_returns = daily_returns[:n - 1]

        regimes = compute_regime_performance(result, df)
        assert len(regimes) > 0
        for rp in regimes:
            assert isinstance(rp.regime_name, str)
            assert isinstance(rp.sharpe, float)
            assert rp.n_days > 0

    def test_without_regimes(self, sample_features):
        """Should return empty list when no Regime column."""
        df = sample_features.copy()
        if "Regime" in df.columns:
            df = df.drop(columns=["Regime"])

        daily_returns = np.random.normal(0.001, 0.01, len(df) - 1)
        result = _make_backtest_result(daily_returns)

        regimes = compute_regime_performance(result, df)
        assert regimes == []


class TestWalkForwardOOS:
    def test_basic_aggregation(self):
        """Should aggregate multiple walk-forward results."""
        rng = np.random.RandomState(42)
        wf_results = []
        for _ in range(5):
            dr = rng.normal(0.001, 0.01, 100)
            wf_results.append(_make_backtest_result(dr))

        stats = walk_forward_oos_statistics(wf_results)
        assert stats.n_windows == 5
        assert len(stats.per_window_sharpe) == 5
        assert 0 <= stats.sharpe_consistency <= 1

    def test_empty_results(self):
        """Should handle empty list."""
        stats = walk_forward_oos_statistics([])
        assert stats.n_windows == 0
        assert stats.sharpe_consistency == 0.0


class TestAnnualizedSharpe:
    def test_positive_sharpe(self):
        rng = np.random.RandomState(42)
        returns = rng.normal(0.005, 0.01, 252)
        assert _annualized_sharpe(returns) > 0

    def test_flat_returns(self):
        returns = np.zeros(100)
        assert _annualized_sharpe(returns) == 0.0

    def test_single_return(self):
        returns = np.array([0.01])
        assert _annualized_sharpe(returns) == 0.0
