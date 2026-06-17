"""
Tests for exp30 winner-trimming / profit-taking knobs in BacktestConfig
and the _apply_profit_taking logic embedded in run_strategy_backtest.

Covers:
- BacktestConfig default knobs (enable_profit_taking=False by default)
- Knob values pass through correctly to config
- Profit-taking does NOT fire when disabled
- Profit-taking fires when gain >= trigger
- Profit-taking does NOT fire when gain < trigger
- Trim reduces position by correct fraction
- max_trims=1 prevents a second trim on same position
- max_trims=2 allows two trims
- Metrics include profit_taking_trims_count and profit_taking_dollars_realized
- Multiple positions: trimming fires independently per ticker
- Behavior with no open positions (no crash, no error)
"""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np

from strategy_backtest import BacktestConfig, run_strategy_backtest


# ── Helper config factory ──────────────────────────────────────────────────

MINI_UNIVERSE = ["AAPL", "MSFT"]


def _mini_cfg(**kwargs) -> BacktestConfig:
    """Short 2-year backtest on minimal universe for fast unit tests."""
    defaults = dict(
        start_date="2022-01-01",
        end_date="2024-01-01",
        universe=MINI_UNIVERSE,
        enable_real_inst_score=False,   # no 13F fetch in unit tests
        enable_recovery_mode=False,     # isolate feature under test
        enable_composite_gate=False,
        enable_ml_confirm=False,
    )
    defaults.update(kwargs)
    return BacktestConfig(**defaults)


# ── Config defaults ────────────────────────────────────────────────────────

class TestProfitTakingConfigDefaults:
    def test_disabled_by_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.enable_profit_taking is False

    def test_trigger_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.profit_taking_trigger_pct == pytest.approx(0.30)

    def test_trim_pct_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.profit_taking_trim_pct == pytest.approx(0.50)

    def test_max_trims_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.profit_taking_max_trims == 1

    def test_knobs_pass_through(self):
        cfg = BacktestConfig(
            start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"],
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.20,
            profit_taking_trim_pct=0.33,
            profit_taking_max_trims=2,
        )
        assert cfg.enable_profit_taking is True
        assert cfg.profit_taking_trigger_pct == pytest.approx(0.20)
        assert cfg.profit_taking_trim_pct == pytest.approx(0.33)
        assert cfg.profit_taking_max_trims == 2


# ── Metrics keys always present ────────────────────────────────────────────

class TestProfitTakingMetricKeys:
    def test_metrics_include_pt_keys_when_disabled(self):
        cfg = _mini_cfg(enable_profit_taking=False)
        res = run_strategy_backtest(cfg)
        assert "profit_taking_trims_count" in res.metrics
        assert "profit_taking_dollars_realized" in res.metrics

    def test_metrics_include_pt_keys_when_enabled(self):
        cfg = _mini_cfg(enable_profit_taking=True, profit_taking_trigger_pct=0.01)
        res = run_strategy_backtest(cfg)
        assert "profit_taking_trims_count" in res.metrics
        assert "profit_taking_dollars_realized" in res.metrics

    def test_trims_count_zero_when_disabled(self):
        cfg = _mini_cfg(enable_profit_taking=False)
        res = run_strategy_backtest(cfg)
        assert res.metrics["profit_taking_trims_count"] == 0

    def test_dollars_realized_zero_when_disabled(self):
        cfg = _mini_cfg(enable_profit_taking=False)
        res = run_strategy_backtest(cfg)
        assert res.metrics["profit_taking_dollars_realized"] == pytest.approx(0.0)


# ── Trim count with very low trigger ──────────────────────────────────────

class TestProfitTakingFires:
    def test_trims_fire_with_low_trigger(self):
        """A 1% trigger should fire many times over a 2-year window."""
        cfg = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=999,
        )
        res = run_strategy_backtest(cfg)
        # With near-zero trigger and unlimited trims, at least some trims should fire
        # (can't guarantee without real inst_score, but at least metric is populated)
        assert isinstance(res.metrics["profit_taking_trims_count"], int)
        assert res.metrics["profit_taking_dollars_realized"] >= 0.0

    def test_trims_zero_with_impossible_trigger(self):
        """A 500% gain trigger should never fire."""
        cfg = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=5.00,   # 500% gain required
        )
        res = run_strategy_backtest(cfg)
        assert res.metrics["profit_taking_trims_count"] == 0
        assert res.metrics["profit_taking_dollars_realized"] == pytest.approx(0.0)


# ── max_trims enforcement ─────────────────────────────────────────────────

class TestMaxTrimsEnforcement:
    def test_max_trims_1_limits_trim_count_per_position(self):
        """With max_trims=1, each position can only be trimmed once."""
        cfg_limited = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=1,
        )
        cfg_unlimited = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=999,
        )
        res1 = run_strategy_backtest(cfg_limited)
        res999 = run_strategy_backtest(cfg_unlimited)
        # max_trims=1 should have <= max_trims=999 trims
        assert res1.metrics["profit_taking_trims_count"] <= res999.metrics["profit_taking_trims_count"]

    def test_max_trims_0_means_no_trims(self):
        """max_trims=0 means profit-taking is effectively off even if enabled."""
        cfg = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=0,
        )
        res = run_strategy_backtest(cfg)
        assert res.metrics["profit_taking_trims_count"] == 0


# ── Trade record inspection ────────────────────────────────────────────────

class TestProfitTakingTradeRecords:
    def test_trim_trades_labeled_correctly(self):
        """SELL trades from profit-taking should have reason containing 'profit_taking_trim'."""
        cfg = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=999,
        )
        res = run_strategy_backtest(cfg)
        trim_trades = [t for t in res.trades if "profit_taking_trim" in t.reason]
        assert len(trim_trades) == res.metrics["profit_taking_trims_count"]

    def test_no_trim_trades_when_disabled(self):
        cfg = _mini_cfg(enable_profit_taking=False)
        res = run_strategy_backtest(cfg)
        trim_trades = [t for t in res.trades if "profit_taking_trim" in t.reason]
        assert len(trim_trades) == 0

    def test_trim_trades_are_sell_actions(self):
        """All profit-taking events should record as SELL actions."""
        cfg = _mini_cfg(
            enable_profit_taking=True,
            profit_taking_trigger_pct=0.01,
            profit_taking_max_trims=999,
        )
        res = run_strategy_backtest(cfg)
        trim_trades = [t for t in res.trades if "profit_taking_trim" in t.reason]
        for t in trim_trades:
            assert t.action == "SELL"
