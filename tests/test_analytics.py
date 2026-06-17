"""Tests for analytics module."""

import numpy as np
import pytest

from backtest import run_backtest
from analytics import compute_trade_analytics, compute_rolling_metrics


class TestTradeAnalytics:
    def test_compute_analytics(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)
        analytics = compute_trade_analytics(result)

        assert analytics.day_of_week_returns is not None
        assert len(analytics.day_of_week_returns) == 5  # Mon-Fri

    def test_rolling_metrics(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)

        rolling = compute_rolling_metrics(result, window=20)
        assert "Rolling Sharpe" in rolling.columns
        assert "Rolling Return (ann.)" in rolling.columns
        assert len(rolling) == len(result.daily_returns)

    def test_seasonality(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)
        analytics = compute_trade_analytics(result)

        # Seasonality heatmap should have year rows and month columns
        assert analytics.seasonality_heatmap is not None
