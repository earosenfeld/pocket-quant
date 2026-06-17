"""Tests for portfolio module."""

import numpy as np
import pandas as pd
import pytest

from portfolio import (
    compute_returns,
    compute_correlation,
    compute_beta,
    optimize_portfolio,
)


@pytest.fixture
def multi_ticker_data():
    """Create synthetic multi-ticker data."""
    np.random.seed(42)
    n = 200
    dates = pd.bdate_range(start="2022-01-01", periods=n)

    data = {}
    for ticker in ["AAPL", "MSFT", "GOOGL"]:
        returns = np.random.normal(0.0005, 0.02, n)
        close = 100.0 * np.cumprod(1 + returns)
        df = pd.DataFrame({
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": np.random.randint(1e6, 5e7, n).astype(float),
        }, index=dates)
        data[ticker] = df

    return data


class TestPortfolio:
    def test_compute_returns(self, multi_ticker_data):
        returns = compute_returns(multi_ticker_data)
        assert returns.shape[1] == 3
        assert not returns.isna().any().any()

    def test_correlation(self, multi_ticker_data):
        returns = compute_returns(multi_ticker_data)
        corr = compute_correlation(returns)
        assert corr.shape == (3, 3)
        # Diagonal should be 1
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)

    def test_beta(self, multi_ticker_data):
        returns = compute_returns(multi_ticker_data)
        beta = compute_beta(returns)
        assert len(beta) == 3
        assert beta.iloc[0] == 1.0  # Self-beta

    def test_optimize_max_sharpe(self, multi_ticker_data):
        returns = compute_returns(multi_ticker_data)
        weights, ret, vol, sharpe = optimize_portfolio(returns, method="max_sharpe")
        assert len(weights) == 3
        assert abs(weights.sum() - 1.0) < 1e-6
        assert all(w >= 0 for w in weights)

    def test_optimize_equal_weight(self, multi_ticker_data):
        returns = compute_returns(multi_ticker_data)
        weights, _, _, _ = optimize_portfolio(returns, method="equal_weight")
        np.testing.assert_allclose(weights, [1 / 3] * 3, atol=1e-10)
