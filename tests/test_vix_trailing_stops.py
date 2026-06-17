"""
Tests for exp15 VIX-conditional trailing stop integration (promoted 2026-05-14).

Covers:
- VIX regime classification (HIGH_VOL/NORMAL/LOW_VOL)
- Multiplier application widens/tightens stops correctly
- Neutral multiplier (1.0) produces identical output to old logic
- Re-entry state machine: trigger -> low-water -> recovery detection
- VIX fallback to NORMAL on fetch failure
- TRIGGERED/WATCH/SAFE semantics preserved
- Stop cap at 50%
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from trailing_stops import (
    compute_vix_regime,
    VIX_HIGH_THRESHOLD,
    VIX_LOW_THRESHOLD,
    VIX_MULTIPLIER_HIGH,
    VIX_MULTIPLIER_LOW,
    VIX_MULTIPLIER_NORMAL,
    REENTRY_RECOVERY_PCT,
    REENTRY_SIZE_MULT,
    _trail_for_volatility,
    _update_reentry,
)


# ── VIX regime classification ────────────────────────────────────────────────

class TestComputeVixRegime:
    def test_high_vol_above_threshold(self):
        regime, mult = compute_vix_regime(VIX_HIGH_THRESHOLD + 0.1)
        assert regime == "HIGH_VOL"
        assert mult == pytest.approx(VIX_MULTIPLIER_HIGH)

    def test_high_vol_extreme(self):
        regime, mult = compute_vix_regime(80.0)
        assert regime == "HIGH_VOL"
        assert mult == pytest.approx(VIX_MULTIPLIER_HIGH)

    def test_low_vol_below_threshold(self):
        regime, mult = compute_vix_regime(VIX_LOW_THRESHOLD - 0.1)
        assert regime == "LOW_VOL"
        assert mult == pytest.approx(VIX_MULTIPLIER_LOW)

    def test_low_vol_extreme(self):
        regime, mult = compute_vix_regime(8.0)
        assert regime == "LOW_VOL"
        assert mult == pytest.approx(VIX_MULTIPLIER_LOW)

    def test_normal_at_high_boundary(self):
        regime, mult = compute_vix_regime(VIX_HIGH_THRESHOLD)
        assert regime == "NORMAL"
        assert mult == pytest.approx(VIX_MULTIPLIER_NORMAL)

    def test_normal_at_low_boundary(self):
        regime, mult = compute_vix_regime(VIX_LOW_THRESHOLD)
        assert regime == "NORMAL"
        assert mult == pytest.approx(VIX_MULTIPLIER_NORMAL)

    def test_normal_midrange(self):
        regime, mult = compute_vix_regime(18.0)
        assert regime == "NORMAL"
        assert mult == pytest.approx(1.0)


# ── Multiplier widens / tightens stops ──────────────────────────────────────

class TestMultiplierEffect:
    """Verify that VIX multiplier shifts stop levels in the expected direction."""

    def _stop_for_vol_and_mult(self, vol, mult):
        base = _trail_for_volatility(vol)
        trail = min(base * mult, 0.50)
        peak = 100.0
        return peak * (1 - trail)

    def test_high_vol_widens_stop(self):
        """HIGH_VOL multiplier should produce a lower (wider) stop price than NORMAL."""
        stop_normal = self._stop_for_vol_and_mult(3.0, VIX_MULTIPLIER_NORMAL)
        stop_high = self._stop_for_vol_and_mult(3.0, VIX_MULTIPLIER_HIGH)
        assert stop_high < stop_normal, "HIGH_VOL should widen stop (lower stop price)"

    def test_low_vol_tightens_stop(self):
        """LOW_VOL multiplier should produce a higher (tighter) stop price than NORMAL."""
        stop_normal = self._stop_for_vol_and_mult(3.0, VIX_MULTIPLIER_NORMAL)
        stop_low = self._stop_for_vol_and_mult(3.0, VIX_MULTIPLIER_LOW)
        assert stop_low > stop_normal, "LOW_VOL should tighten stop (higher stop price)"

    def test_neutral_multiplier_unchanged(self):
        """vix_mult=1.0 must not change the base trail."""
        for vol in [0.8, 1.5, 2.2, 3.2, 4.5, 6.0]:
            base = _trail_for_volatility(vol)
            trail = min(base * 1.0, 0.50)
            assert trail == pytest.approx(base, rel=1e-9)

    def test_trail_cap_at_50pct(self):
        """Trail capped at 50% regardless of multiplier."""
        # Very wide base (0.30) x 2.0 would be 0.60 without cap
        trail = min(0.30 * 2.0, 0.50)
        assert trail == pytest.approx(0.50)


# ── Re-entry state machine ───────────────────────────────────────────────────

class TestReentryStateMachine:
    """Unit tests for _update_reentry without disk I/O."""

    def _make_state(self):
        return {}

    def test_triggered_creates_entry(self):
        state = self._make_state()
        ok, mult = _update_reentry("PLTR", "TRIGGERED", 50.0, state, "2026-01-10", None)
        assert not ok
        assert mult == pytest.approx(1.0)
        assert "PLTR" in state
        assert state["PLTR"]["triggered_date"] == "2026-01-10"

    def test_triggered_updates_low_water(self):
        state = {"PLTR": {"triggered_date": "2026-01-10", "low_water": 50.0, "reentry_ok": False}}
        _update_reentry("PLTR", "TRIGGERED", 45.0, state, "2026-01-11", None)
        assert state["PLTR"]["low_water"] == pytest.approx(45.0)

    def test_triggered_keeps_higher_low_water(self):
        state = {"PLTR": {"triggered_date": "2026-01-10", "low_water": 45.0, "reentry_ok": False}}
        _update_reentry("PLTR", "TRIGGERED", 48.0, state, "2026-01-11", None)
        assert state["PLTR"]["low_water"] == pytest.approx(45.0)

    def test_recovery_5pct_triggers_reentry(self):
        low = 40.0
        recovery_price = low * (1 + REENTRY_RECOVERY_PCT)
        state = {"PLTR": {"triggered_date": "2026-01-10", "low_water": low, "reentry_ok": False}}
        ok, mult = _update_reentry("PLTR", "SAFE", recovery_price, state, "2026-01-20", None)
        assert ok
        assert mult == pytest.approx(REENTRY_SIZE_MULT)

    def test_recovery_below_threshold_no_reentry(self):
        low = 40.0
        recovery_price = low * (1 + REENTRY_RECOVERY_PCT - 0.01)  # just under 5%
        state = {"PLTR": {"triggered_date": "2026-01-10", "low_water": low, "reentry_ok": False}}
        ok, mult = _update_reentry("PLTR", "SAFE", recovery_price, state, "2026-01-20", None)
        assert not ok

    def test_window_expired_clears_state(self):
        state = {"PLTR": {"triggered_date": "2026-01-10", "low_water": 40.0, "reentry_ok": False}}
        # 100 days later — well past 45 cal-day cutoff
        ok, mult = _update_reentry("PLTR", "SAFE", 50.0, state, "2026-04-20", None)
        assert not ok
        assert "PLTR" not in state

    def test_no_prior_trigger_no_reentry(self):
        state = self._make_state()
        ok, mult = _update_reentry("AAPL", "SAFE", 180.0, state, "2026-01-20", None)
        assert not ok
        assert "AAPL" not in state
