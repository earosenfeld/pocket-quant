"""Tests for hysa_tier_monitor module."""

import pandas as pd
import pytest
from unittest.mock import patch, MagicMock


# Minimal config matching universe.yaml structure for tests
MOCK_CONFIG = {
    "dry_powder": {"ufb_savings": 200_000, "sofi_savings": 50_000},
    "hysa_tiering": {"emergency_reserve": 100_000, "home_reserve": 35_000},
    "accounts": {"rollover_ira": {"capital": 50_000}},
}
# crash_dry_powder = 200000 + 50000 - 100000 - 35000 = 115000
# personal_cash 115000 >= PERSONAL_CASH_FLOOR (100000) so Tier 3 gate passes


def _make_spy_series(peak: float, current_pct_of_peak: float, n: int = 65) -> pd.DataFrame:
    """Build a synthetic SPY price DataFrame for mocking yf.download."""
    import numpy as np
    dates = pd.bdate_range(end="2026-05-14", periods=n)
    prices = [peak] * (n - 1) + [round(peak * current_pct_of_peak, 2)]
    closes = pd.Series(prices, index=dates, name="Close")
    return pd.DataFrame({"Close": closes})


def _patch_spy(pct_of_peak: float):
    """Return a patch for yf.download returning SPY at pct_of_peak of its peak."""
    df = _make_spy_series(peak=500.0, current_pct_of_peak=pct_of_peak)
    return patch("hysa_tier_monitor.yf.download", return_value=df)


def _patch_fred_green():
    """FRED values where all Tier 3 conditions are GREEN."""
    def side_effect(series_id):
        return {"ICSA": 220_000.0, "BAMLH0A0HYM2": 3.5}.get(series_id)
    return patch("hysa_tier_monitor._latest_fred", side_effect=side_effect)


def _patch_fred_red_jobless():
    """FRED values where jobless claims fail Tier 3."""
    def side_effect(series_id):
        return {"ICSA": 310_000.0, "BAMLH0A0HYM2": 3.5}.get(series_id)
    return patch("hysa_tier_monitor._latest_fred", side_effect=side_effect)


class TestComputeSpyDrawdown:
    def test_returns_negative_drawdown_when_below_peak(self):
        with _patch_spy(0.92):  # current is 92% of peak → -8% drawdown
            from hysa_tier_monitor import compute_spy_drawdown
            result = compute_spy_drawdown()
        assert result["drawdown_pct"] < 0
        assert abs(result["drawdown_pct"] + 0.08) < 0.01
        assert result["peak_close"] is not None
        assert result["current_close"] is not None

    def test_empty_data_returns_error(self):
        with patch("hysa_tier_monitor.yf.download", return_value=pd.DataFrame()):
            from hysa_tier_monitor import compute_spy_drawdown
            result = compute_spy_drawdown()
        assert "error" in result
        assert result["drawdown_pct"] == 0.0


class TestComputeHysaTierStatus:
    def test_spy_minus_8pct_no_tier(self):
        """SPY at -8% → below Tier 1, no deployment."""
        with _patch_spy(0.92), patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 0
        assert status["unlocked_amount"] == 0
        assert status["conditions_met"] == []

    def test_spy_minus_15pct_tier1(self):
        """SPY at -15% → Tier 1 unlocked (Rollover IRA cash)."""
        with _patch_spy(0.85), patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 1
        assert status["unlocked_amount"] == 20_000
        assert any("Tier 1" in c for c in status["conditions_met"])

    def test_spy_minus_22pct_tier2(self):
        """SPY at -22% → Tier 2 unlocked (HYSA crash dry powder)."""
        with _patch_spy(0.78), patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 2
        assert status["unlocked_amount"] == pytest.approx(115_000, abs=1)
        assert any("Tier 2" in c for c in status["conditions_met"])

    def test_spy_minus_32pct_all_green_tier3(self):
        """SPY at -32% with all Tier 3 conditions green → Tier 3."""
        with (
            _patch_spy(0.68),
            patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG),
            _patch_fred_green(),
        ):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 3
        assert status["unlocked_amount"] == pytest.approx(115_000, abs=1)
        assert status["conditions_failed"] == []
        assert any("Tier 3" in c for c in status["conditions_met"])

    def test_spy_minus_32pct_red_conditions_caps_at_tier2(self):
        """SPY at -32% but jobless claims too high → capped at Tier 2."""
        with (
            _patch_spy(0.68),
            patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG),
            _patch_fred_red_jobless(),
        ):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 2
        assert len(status["conditions_failed"]) > 0
        assert any("jobless" in f for f in status["conditions_failed"])

    def test_empty_spy_data_safe_fallback(self):
        """Empty SPY data → safe fallback, no tier, no crash."""
        with (
            patch("hysa_tier_monitor.yf.download", return_value=pd.DataFrame()),
            patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG),
        ):
            from hysa_tier_monitor import compute_hysa_tier_status
            status = compute_hysa_tier_status()
        assert status["tier"] == 0
        assert status["unlocked_amount"] == 0
        assert len(status["conditions_failed"]) > 0


class TestShouldDeployToday:
    def test_hold_dry_when_no_tier(self):
        with _patch_spy(0.95), patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG):
            from hysa_tier_monitor import should_deploy_today
            result = should_deploy_today()
        assert result["recommend"] == "HOLD_DRY"
        assert result["amount_eligible"] == 0

    def test_deploy_tier1_recommendation(self):
        with _patch_spy(0.85), patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG):
            from hysa_tier_monitor import should_deploy_today
            result = should_deploy_today()
        assert result["recommend"] == "DEPLOY_TIER_1"
        assert result["amount_eligible"] == 20_000

    def test_deploy_tier3_recommendation(self):
        with (
            _patch_spy(0.68),
            patch("hysa_tier_monitor._load_config", return_value=MOCK_CONFIG),
            _patch_fred_green(),
        ):
            from hysa_tier_monitor import should_deploy_today
            result = should_deploy_today()
        assert result["recommend"] == "DEPLOY_TIER_3"
        assert result["amount_eligible"] > 0
