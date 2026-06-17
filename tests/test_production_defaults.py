"""Assert exp8/exp11 winner config is locked in as production defaults (promoted 2026-05-13)."""

import pytest
from strategy_backtest import BacktestConfig


def test_production_defaults():
    # Instantiate with minimal required fields; all other fields should be production defaults
    config = BacktestConfig(
        start_date="2022-01-01",
        end_date="2026-04-30",
        universe=["SPY"],
    )

    # exp8/exp11 winner: composite gate OFF — inst_score is the primary BUY gate
    assert config.enable_composite_gate is False, "enable_composite_gate must be False (exp8/exp11 winner)"

    # exp8/exp11 winner: ML confirm OFF — 47.7% BUY hit rate is noise; ML stays in SELL path only
    assert config.enable_ml_confirm is False, "enable_ml_confirm must be False (exp8/exp11 winner)"

    # exp8/exp11 winner: real 13F inst_score ON — synthetic score replaced by real filing data
    assert config.enable_real_inst_score is True, "enable_real_inst_score must be True (exp8/exp11 winner)"

    # exp8/exp11 winner: lower inst threshold captures more filing signal (was 0.10)
    assert config.inst_supports_buy_threshold == 0.03, "inst_supports_buy_threshold must be 0.03 (exp8/exp11 winner)"

    # exp8/exp11 winner: larger positions (was 0.06)
    assert config.position_size_pct == 0.08, "position_size_pct must be 0.08 (exp8/exp11 winner)"

    # exp8/exp11 winner: more concurrent positions (was 12)
    assert config.max_positions == 16, "max_positions must be 16 (exp8/exp11 winner)"

    # exp26 winner (promoted 2026-05-13): V-recovery config — +0.640 W2+W3 alpha delta
    assert config.enable_recovery_mode is True, "enable_recovery_mode must be True (exp26 winner)"
    assert config.recovery_position_size_pct == pytest.approx(0.12), "recovery_position_size_pct must be 0.12 (exp26 winner)"
    assert config.recovery_inst_threshold == pytest.approx(0.020), "recovery_inst_threshold must be 0.020 (exp26 winner)"
    assert config.recovery_duration_days == 30, "recovery_duration_days must be 30 (exp26 winner)"
    assert config.recovery_trigger_spy_dd == pytest.approx(-0.05), "recovery_trigger_spy_dd must be -0.05 (exp26 winner)"
    assert config.recovery_trigger_vix_delta_5d == pytest.approx(-999.0), "recovery_trigger_vix_delta_5d must be -999.0 (VIX cond disabled, exp26)"
    assert config.recovery_bypass_crash_filter is True, "recovery_bypass_crash_filter must be True (exp26 winner)"
