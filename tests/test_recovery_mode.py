"""
Tests for exp21b recovery-mode state machine in strategy_backtest.

Covers:
- BacktestConfig has all new recovery knobs with correct defaults
- Default (enable_recovery_mode=False) config values are unchanged
- _replay_buy_decision respects effective_inst_threshold override
- Recovery knobs accept full param range without error
"""

import pytest
from strategy_backtest import BacktestConfig, _replay_buy_decision


# ── BacktestConfig default knobs ────────────────────────────────────────────

class TestRecoveryConfigDefaults:
    # exp26 winner promoted 2026-05-13: recovery ON by default, VIX condition disabled,
    # duration 30d, inst_threshold 0.02, pos_size 0.12, bypass_crash_filter True.
    def test_recovery_mode_on_by_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.enable_recovery_mode is True

    def test_recovery_trigger_spy_dd_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_trigger_spy_dd == pytest.approx(-0.05)

    def test_recovery_trigger_vix_delta_default(self):
        # VIX condition disabled (set to -999) so SPY-DD alone triggers recovery (exp26)
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_trigger_vix_delta_5d == pytest.approx(-999.0)

    def test_recovery_duration_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_duration_days == 30

    def test_recovery_inst_threshold_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_inst_threshold == pytest.approx(0.020)

    def test_recovery_position_size_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_position_size_pct == pytest.approx(0.12)

    def test_recovery_bypass_crash_filter_default(self):
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.recovery_bypass_crash_filter is True

    def test_baseline_config_unchanged(self):
        """Production knobs must not regress."""
        cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
        assert cfg.inst_supports_buy_threshold == pytest.approx(0.03)
        assert cfg.position_size_pct == pytest.approx(0.08)
        assert cfg.max_positions == 16
        assert cfg.enable_ml_confirm is False
        assert cfg.enable_composite_gate is False
        assert cfg.enable_real_inst_score is True


# ── _replay_buy_decision: effective_inst_threshold override ─────────────────

def _make_cfg(**overrides) -> BacktestConfig:
    kwargs = dict(
        start_date="2022-01-01",
        end_date="2023-01-01",
        universe=["AAPL"],
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_13f=True,
        enable_crash_filter=True,
        crash_filter_threshold=65.0,
        inst_supports_buy_threshold=0.03,
        enable_etf_routing=False,
        enable_earnings_filter=False,
    )
    kwargs.update(overrides)
    return BacktestConfig(**kwargs)


class TestReplayBuyDecisionRecovery:
    def test_normal_mode_blocked_at_low_inst_score(self):
        """inst_score=0.005 < threshold=0.03 -> HOLD in normal mode."""
        cfg = _make_cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.005, crash_score=30.0, days_to_earnings=None,
            ml_prob=0.5, config=cfg,
        )
        assert sig == "HOLD"

    def test_recovery_override_unblocks_low_inst_score(self):
        """inst_score=0.005 > recovery_threshold=0.001 -> BUY with override."""
        cfg = _make_cfg()
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.005, crash_score=30.0, days_to_earnings=None,
            ml_prob=0.5, config=cfg,
            effective_inst_threshold=0.001,  # recovery: much lower bar
        )
        assert sig == "BUY"
        assert "recovery" in reason

    def test_recovery_override_none_uses_config_threshold(self):
        """effective_inst_threshold=None falls back to config value."""
        cfg = _make_cfg(inst_supports_buy_threshold=0.03)
        # inst_score=0.05 > 0.03 -> BUY even without override
        sig, _ = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.05, crash_score=30.0, days_to_earnings=None,
            ml_prob=0.5, config=cfg,
            effective_inst_threshold=None,
        )
        assert sig == "BUY"

    def test_crash_filter_still_blocks_in_recovery(self):
        """Crash filter takes priority over recovery override."""
        cfg = _make_cfg(crash_filter_threshold=65.0)
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.005, crash_score=80.0, days_to_earnings=None,
            ml_prob=0.5, config=cfg,
            effective_inst_threshold=0.001,  # recovery
        )
        assert sig == "HOLD"
        assert "crash_score" in reason

    def test_recovery_sell_review_still_fires(self):
        """SELL_REVIEW fires when inst_score below even the recovery threshold + ml_prob bearish."""
        cfg = _make_cfg(enable_ml_confirm=False)
        # inst_score=0.0 is below even recovery threshold=0.001 -> inst_supports_buy=False
        # ml_prob=0.38 < 0.42 -> SELL_REVIEW
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.0, crash_score=30.0, days_to_earnings=None,
            ml_prob=0.38, config=cfg,
            effective_inst_threshold=0.001,
        )
        assert sig == "SELL_REVIEW"

    def test_recovery_tag_not_present_without_override(self):
        """No 'recovery' tag in reason when effective_inst_threshold is None."""
        cfg = _make_cfg(inst_supports_buy_threshold=0.001)
        sig, reason = _replay_buy_decision(
            ticker="AAPL", price_features={}, composite_score=70.0,
            inst_score=0.005, crash_score=30.0, days_to_earnings=None,
            ml_prob=0.5, config=cfg,
            effective_inst_threshold=None,
        )
        assert sig == "BUY"
        assert "recovery" not in reason


# ── Recovery config param range ─────────────────────────────────────────────

class TestRecoveryConfigParamRange:
    @pytest.mark.parametrize("inst_thr", [0.005, 0.01, 0.02])
    def test_inst_threshold_accepted(self, inst_thr):
        cfg = BacktestConfig(
            start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"],
            enable_recovery_mode=True,
            recovery_inst_threshold=inst_thr,
        )
        assert cfg.recovery_inst_threshold == pytest.approx(inst_thr)

    @pytest.mark.parametrize("pos_size", [0.10, 0.12, 0.15])
    def test_position_size_accepted(self, pos_size):
        cfg = BacktestConfig(
            start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"],
            enable_recovery_mode=True,
            recovery_position_size_pct=pos_size,
        )
        assert cfg.recovery_position_size_pct == pytest.approx(pos_size)

    @pytest.mark.parametrize("dur", [10, 20, 30])
    def test_duration_accepted(self, dur):
        cfg = BacktestConfig(
            start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"],
            enable_recovery_mode=True,
            recovery_duration_days=dur,
        )
        assert cfg.recovery_duration_days == dur
