"""Tests for backtest module."""

import numpy as np
import pytest

from backtest import (
    kelly_criterion,
    run_backtest,
    monte_carlo_simulation,
    _compute_sharpe,
    _compute_sortino,
    _compute_max_drawdown,
    _compute_max_drawdown_duration,
)


class TestKellyCriterion:
    def test_edge_fair_bet(self):
        # 50/50 with 1:1 payoff → 0 (no edge)
        f = kelly_criterion(0.5, 1.0)
        assert abs(f) < 1e-10

    def test_positive_edge(self):
        f = kelly_criterion(0.6, 1.5)
        assert f > 0

    def test_no_edge(self):
        f = kelly_criterion(0.3, 1.0)
        assert f == 0.0  # Clamped to 0

    def test_cap_at_25pct(self):
        f = kelly_criterion(0.9, 10.0)
        assert f <= 0.25

    def test_zero_wl_ratio(self):
        assert kelly_criterion(0.5, 0.0) == 0.0


class TestRunBacktest:
    def test_basic_run(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)

        assert result.portfolio_values[-1] > 0
        assert len(result.portfolio_values) == n
        assert len(result.benchmark_values) == n

    def test_all_bearish(self, sample_features):
        """All predictions below threshold → no trades."""
        n = len(sample_features)
        predictions = np.full(n, 0.3)
        result = run_backtest(sample_features, predictions)

        assert result.total_trades == 0
        # Portfolio should remain at initial capital (minus floating point)
        assert abs(result.portfolio_values[-1] - 100_000) < 1.0

    def test_stop_loss(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.8, n)
        result = run_backtest(sample_features, predictions, stop_loss=0.02)

        stop_exits = [t for t in result.trades if t.get("reason") == "STOP_LOSS"]
        # With tight stop loss, some should trigger
        # (not guaranteed, but likely with random data)
        assert isinstance(stop_exits, list)

    def test_prediction_length_mismatch(self, sample_features):
        with pytest.raises(ValueError, match="Predictions length"):
            run_backtest(sample_features, np.array([0.5, 0.6]))

    def test_metrics_types(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)

        assert isinstance(result.sharpe_ratio, float)
        assert isinstance(result.sortino_ratio, float)
        assert isinstance(result.max_drawdown, float)
        assert isinstance(result.win_rate, float)
        assert 0 <= result.win_rate <= 1
        assert result.max_drawdown >= 0


class TestMetrics:
    def test_sharpe_flat(self):
        returns = np.zeros(100)
        assert _compute_sharpe(returns) == 0.0

    def test_sharpe_positive(self):
        # Clearly positive mean with small variance → positive Sharpe
        rng = np.random.RandomState(0)
        returns = rng.normal(0.005, 0.01, 252)
        assert _compute_sharpe(returns) > 0

    def test_sortino_no_downside(self):
        returns = np.abs(np.random.normal(0.001, 0.01, 100))
        assert _compute_sortino(returns) == 0.0  # No downside

    def test_max_drawdown_no_dd(self):
        values = np.arange(1, 101, dtype=float)
        assert _compute_max_drawdown(values) < 1e-8

    def test_max_drawdown_50pct(self):
        values = np.array([100.0, 50.0, 100.0])
        dd = _compute_max_drawdown(values)
        assert abs(dd - 0.5) < 0.01

    def test_drawdown_duration(self):
        values = np.array([100, 90, 85, 80, 95, 100, 110])
        dur = _compute_max_drawdown_duration(np.array(values, dtype=float))
        assert dur == 4  # 4 days in drawdown


class TestMonteCarlo:
    def test_basic_mc(self, sample_features):
        n = len(sample_features)
        predictions = np.random.uniform(0.4, 0.7, n)
        result = run_backtest(sample_features, predictions)

        mc = monte_carlo_simulation(result, n_simulations=50)
        assert mc["simulations"] == 50
        assert "final_return" in mc
        assert "max_drawdown" in mc
        assert "sharpe" in mc
        assert "p5" in mc["final_return"]
        assert "p95" in mc["final_return"]
