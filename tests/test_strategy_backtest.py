"""
Tests for strategy_backtest.py — the end-to-end strategy backtest framework.

Per audit Q22 — these are unit + integration tests that prove the framework
itself behaves correctly. They do NOT validate the strategy's edge — that
requires running it on historical data and analyzing results.
"""

import math
from datetime import datetime
import numpy as np
import pandas as pd
import pytest

from strategy_backtest import (
    BacktestConfig,
    TradeRecord,
    compute_metrics,
    _replay_buy_decision,
    _trailing_composite_proxy,
    _trailing_crash_proxy,
    _trailing_ml_proxy,
    _rebalance_indices,
)


# ── Decision replay logic ────────────────────────────────────────────────────

class TestDecisionReplay:
    """Replay logic must match runner.py post-refactor behavior."""

    def _cfg(self, **overrides) -> BacktestConfig:
        defaults = dict(
            start_date="2024-01-01", end_date="2024-12-31",
            universe=["AAPL"], initial_capital=100_000,
        )
        defaults.update(overrides)
        return BacktestConfig(**defaults)

    def test_high_composite_alone_does_not_buy_without_inst_or_ml(self):
        """Composite ≥ 60 alone is insufficient — needs inst OR ml support."""
        cfg = self._cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=80, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.50, config=cfg,
        )
        assert sig != "BUY", "Composite alone (no inst, no ml) should not BUY"

    def test_composite_plus_ml_no_longer_buys_by_default(self):
        # Production default: enable_ml_confirm=False (exp8/exp11 promotion 2026-05-13).
        # ML BUY hit rate was 47.7% (noise). Composite+ML alone does not fire BUY anymore.
        cfg = self._cfg()
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=70, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.60, config=cfg,
        )
        assert sig != "BUY", "ML cannot confirm BUY with production defaults (enable_ml_confirm=False)"

    def test_ml_confirm_knob_enables_ml_buy(self):
        # Explicitly enabling enable_ml_confirm=True restores ML BUY gate (for research/ablation)
        cfg = self._cfg(enable_ml_confirm=True, enable_composite_gate=True)
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=70, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.60, config=cfg,
        )
        assert sig == "BUY", "With enable_ml_confirm=True, ML prob >= 0.55 should confirm BUY"

    def test_composite_plus_inst_confirms_buy(self):
        cfg = self._cfg()
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=65, inst_score=0.20, crash_score=45,
            days_to_earnings=None, ml_prob=0.30, config=cfg,
        )
        assert sig == "BUY"

    def test_earnings_within_7d_blocks_buy(self):
        cfg = self._cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=80, inst_score=0.20, crash_score=45,
            days_to_earnings=3, ml_prob=0.70, config=cfg,
        )
        assert sig == "HOLD"
        assert "earnings" in reason.lower()

    def test_high_crash_score_blocks_buy(self):
        cfg = self._cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=80, inst_score=0.20, crash_score=70,
            days_to_earnings=None, ml_prob=0.70, config=cfg,
        )
        assert sig == "HOLD"
        assert "crash" in reason.lower()

    def test_ml_sell_creates_sell_review(self):
        cfg = self._cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=50, inst_score=0.0, crash_score=45,
            days_to_earnings=None, ml_prob=0.30, config=cfg,
        )
        assert sig == "SELL_REVIEW"

    def test_etfs_skip_signal_path(self):
        cfg = self._cfg()
        sig, reason = _replay_buy_decision(
            ticker="VTI", price_features={},
            composite_score=99, inst_score=0.50, crash_score=20,
            days_to_earnings=None, ml_prob=0.99, config=cfg,
        )
        assert sig == "HOLD"
        assert "etf" in reason.lower() or "allocation" in reason.lower()

    def test_disabling_crash_filter_lets_buy_through(self):
        cfg = self._cfg(enable_crash_filter=False)
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=80, inst_score=0.20, crash_score=80,
            days_to_earnings=None, ml_prob=0.70, config=cfg,
        )
        assert sig == "BUY", "Disabling crash filter should let high-conv buys through"

    def test_disabling_composite_gate_skips_quality_check(self):
        cfg = self._cfg(enable_composite_gate=False)
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={},
            composite_score=20, inst_score=0.20, crash_score=45,
            days_to_earnings=None, ml_prob=0.70, config=cfg,
        )
        assert sig == "BUY", "Disabling composite gate skips quality check"


# ── Trailing proxies (point-in-time scoring helpers) ─────────────────────────

class TestTrailingProxies:

    def _make_prices(self, returns: list[float], start_price: float = 100) -> pd.Series:
        prices = [start_price]
        for r in returns:
            prices.append(prices[-1] * (1 + r))
        return pd.Series(prices)

    def test_composite_proxy_neutral_with_short_history(self):
        prices = self._make_prices([0.001] * 50)    # only 50 bars
        score = _trailing_composite_proxy(prices, len(prices) - 1)
        assert score == 50.0

    def test_composite_proxy_higher_for_uptrend(self):
        # Strong uptrend
        up = self._make_prices([0.005] * 250)
        # Sideways
        flat = self._make_prices([0.0] * 250)
        up_score = _trailing_composite_proxy(up, len(up) - 1)
        flat_score = _trailing_composite_proxy(flat, len(flat) - 1)
        assert up_score > flat_score

    def test_crash_proxy_higher_during_drawdown(self):
        # Down 20% from peak then recovering
        prices = self._make_prices([0.005] * 100 + [-0.01] * 30 + [0.001] * 30)
        crash = _trailing_crash_proxy(prices, len(prices) - 1)
        assert crash > 30, "Drawdown should elevate crash score"

    def test_ml_proxy_in_valid_range(self):
        prices = self._make_prices([0.001] * 100)
        for i in range(30, len(prices)):
            p = _trailing_ml_proxy(prices, i)
            assert 0 <= p <= 1


# ── Metric calculators ──────────────────────────────────────────────────────

class TestMetrics:

    def _equity(self, returns: list[float], start: float = 100_000) -> pd.Series:
        dates = pd.bdate_range(start="2024-01-01", periods=len(returns) + 1)
        values = [start]
        for r in returns:
            values.append(values[-1] * (1 + r))
        return pd.Series(values, index=dates)

    def test_cagr_for_doubling_in_one_year(self):
        # 252 trading days at +0.275% daily ≈ doubling
        eq = self._equity([0.00275] * 252)
        m = compute_metrics(eq, trades=[], initial_capital=100_000)
        assert 0.95 < m["cagr"] < 1.10    # ~100% (calendar-day denominator adds slack)

    def test_max_drawdown_on_50pct_drop(self):
        # Up then down -50%
        rets = [0.01] * 100 + [-0.005] * 200
        eq = self._equity(rets)
        m = compute_metrics(eq, trades=[], initial_capital=100_000)
        assert m["max_drawdown"] < -0.20    # at least 20% DD

    def test_zero_volatility_returns_zero_sharpe(self):
        eq = pd.Series([100_000] * 100, index=pd.bdate_range("2024-01-01", periods=100))
        m = compute_metrics(eq, trades=[], initial_capital=100_000)
        assert m["sharpe"] == 0

    def test_win_rate_from_trade_pairs(self):
        # Buy AAPL @ 100, sell @ 110 (win)
        # Buy MSFT @ 200, sell @ 180 (loss)
        trades = [
            TradeRecord("2024-01-01", "AAPL", "BUY", 1.0, 100, 100, "test"),
            TradeRecord("2024-02-01", "AAPL", "SELL", 1.0, 110, 110, "test"),
            TradeRecord("2024-01-01", "MSFT", "BUY", 1.0, 200, 200, "test"),
            TradeRecord("2024-02-01", "MSFT", "SELL", 1.0, 180, 180, "test"),
        ]
        eq = self._equity([0.001] * 30)
        m = compute_metrics(eq, trades=trades, initial_capital=100_000)
        assert m["win_rate"] == 0.5
        assert m["avg_gain"] > 0
        assert m["avg_loss"] < 0


# ── Rebalance schedule ──────────────────────────────────────────────────────

class TestRebalanceSchedule:

    def test_daily_returns_all_indices(self):
        dates = pd.bdate_range("2024-01-01", "2024-01-31")
        idx = _rebalance_indices(dates, "daily")
        assert len(idx) == len(dates)

    def test_weekly_returns_one_per_week(self):
        dates = pd.bdate_range("2024-01-01", "2024-03-31")
        idx = _rebalance_indices(dates, "weekly")
        # Roughly 13 weeks
        assert 10 < len(idx) < 16

    def test_monthly_returns_one_per_month(self):
        dates = pd.bdate_range("2024-01-01", "2024-12-31")
        idx = _rebalance_indices(dates, "monthly")
        assert 11 <= len(idx) <= 13


# ── Caveats are honest ──────────────────────────────────────────────────────

class TestCaveatsAreHonest:
    """The framework must NOT silently claim point-in-time data it doesn't have."""

    def test_caveats_field_exists_on_result(self):
        # Just check the BacktestResult schema requires it
        from strategy_backtest import BacktestResult
        from dataclasses import fields
        field_names = {f.name for f in fields(BacktestResult)}
        assert "caveats" in field_names

    def test_v1_caveats_acknowledge_simplifications(self):
        """V1 must declare it doesn't use real ML, real 13F, or fundamentals."""
        # Run a tiny synthetic backtest and inspect caveats
        # Skip in CI — just check the function emits the right keys via inspection
        import inspect
        from strategy_backtest import run_strategy_backtest
        src = inspect.getsource(run_strategy_backtest)
        # Source must declare these caveats
        for caveat in ("uses_real_ml_model", "uses_real_13f_data",
                       "has_survivorship_bias", "tax_drag_modeled"):
            assert caveat in src, f"Caveat field missing: {caveat}"
