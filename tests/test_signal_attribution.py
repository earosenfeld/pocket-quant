"""Tests for signal_attribution.py"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from signal_attribution import (
    attribute_sell,
    attribute_buy,
    SELL_ML_THRESHOLD_PCT,
    INST_EXIT_THRESHOLD,
    COMPOSITE_SELL_THRESHOLD,
    INST_BUY_THRESHOLD,
    ML_BUY_THRESHOLD_PCT,
)


# ── attribute_sell ─────────────────────────────────────────────────────────────

class TestAttributeSell:
    def test_ml_sell_flags_when_confidence_at_threshold(self):
        sig = {"signal": "SELL", "confidence_pct": SELL_ML_THRESHOLD_PCT}
        result = attribute_sell(sig)
        assert result["ml_sell"] is True

    def test_ml_sell_flags_when_confidence_below_threshold(self):
        sig = {"signal": "SELL", "confidence_pct": 30.0}
        result = attribute_sell(sig)
        assert result["ml_sell"] is True

    def test_ml_sell_false_when_confidence_above_threshold(self):
        sig = {"signal": "SELL", "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["ml_sell"] is False

    def test_trailing_stop_triggered_flags_when_triggered(self):
        sig = {"signal": "SELL", "trailing_stop_status": "TRIGGERED", "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["trailing_stop_triggered"] is True

    def test_trailing_stop_triggered_false_when_watch(self):
        sig = {"signal": "SELL", "trailing_stop_status": "WATCH", "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["trailing_stop_triggered"] is False

    def test_trailing_stop_triggered_false_when_safe(self):
        sig = {"signal": "SELL", "trailing_stop_status": "SAFE", "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["trailing_stop_triggered"] is False

    def test_inst_exit_flags_when_score_at_threshold(self):
        sig = {"signal": "SELL", "inst_score": INST_EXIT_THRESHOLD, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["inst_exit"] is True

    def test_inst_exit_flags_when_score_below_threshold(self):
        sig = {"signal": "SELL", "inst_score": -0.5, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["inst_exit"] is True

    def test_inst_exit_false_when_score_above_threshold(self):
        sig = {"signal": "SELL", "inst_score": 0.1, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["inst_exit"] is False

    def test_composite_below_40_flags_when_score_below_threshold(self):
        sig = {"signal": "SELL", "composite_score": 30.0, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["composite_below_40"] is True

    def test_composite_below_40_false_when_score_above_threshold(self):
        sig = {"signal": "SELL", "composite_score": 55.0, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["composite_below_40"] is False

    def test_composite_below_40_at_boundary(self):
        sig = {"signal": "SELL", "composite_score": COMPOSITE_SELL_THRESHOLD, "confidence_pct": 60.0}
        result = attribute_sell(sig)
        assert result["composite_below_40"] is False  # strict <, not <=

    def test_primary_driver_trailing_stop_takes_precedence(self):
        sig = {
            "signal": "SELL",
            "confidence_pct": 30.0,        # ml_sell=True
            "trailing_stop_status": "TRIGGERED",
            "inst_score": -0.5,             # inst_exit=True
            "composite_score": 20.0,        # composite_below_40=True
        }
        result = attribute_sell(sig)
        assert result["primary_driver"] == "trailing_stop"

    def test_primary_driver_inst_exit_over_composite(self):
        sig = {
            "signal": "SELL",
            "confidence_pct": 30.0,
            "trailing_stop_status": "SAFE",
            "inst_score": -0.5,             # inst_exit=True
            "composite_score": 20.0,        # composite_below_40=True
        }
        result = attribute_sell(sig)
        assert result["primary_driver"] == "inst_exit"

    def test_primary_driver_composite_over_ml(self):
        sig = {
            "signal": "SELL",
            "confidence_pct": 30.0,
            "trailing_stop_status": None,
            "inst_score": 0.1,
            "composite_score": 20.0,        # composite_below_40=True
        }
        result = attribute_sell(sig)
        assert result["primary_driver"] == "composite_below_40"

    def test_primary_driver_ml_sell_when_only_layer(self):
        sig = {
            "signal": "SELL",
            "confidence_pct": 30.0,         # ml_sell=True
            "trailing_stop_status": None,
            "inst_score": 0.1,
            "composite_score": 55.0,
        }
        result = attribute_sell(sig)
        assert result["primary_driver"] == "ml_sell"

    def test_primary_driver_none_when_no_layers_fire(self):
        sig = {
            "signal": "SELL",
            "confidence_pct": 70.0,
            "trailing_stop_status": None,
            "inst_score": 0.1,
            "composite_score": 55.0,
        }
        result = attribute_sell(sig)
        assert result["primary_driver"] == "none"

    def test_handles_missing_keys_gracefully(self):
        result = attribute_sell({})
        assert result["ml_sell"] is False          # 50.0 default > threshold
        assert result["trailing_stop_triggered"] is False
        assert result["inst_exit"] is False
        assert result["composite_below_40"] is False
        assert result["primary_driver"] == "none"

    def test_handles_none_values_gracefully(self):
        sig = {
            "confidence_pct": None,
            "trailing_stop_status": None,
            "inst_score": None,
            "composite_score": None,
        }
        result = attribute_sell(sig)
        assert isinstance(result["ml_sell"], bool)
        assert isinstance(result["inst_exit"], bool)
        assert isinstance(result["composite_below_40"], bool)


# ── attribute_buy ─────────────────────────────────────────────────────────────

class TestAttributeBuy:
    def test_inst_score_passed_flags_when_score_above_threshold(self):
        sig = {"signal": "BUY", "inst_score": 0.1}
        result = attribute_buy(sig)
        assert result["inst_score_passed"] is True

    def test_inst_score_passed_false_when_score_below_threshold(self):
        sig = {"signal": "BUY", "inst_score": 0.01}
        result = attribute_buy(sig)
        assert result["inst_score_passed"] is False

    def test_inst_score_passed_at_threshold_boundary(self):
        # > not >=; at threshold should be False
        sig = {"signal": "BUY", "inst_score": INST_BUY_THRESHOLD}
        result = attribute_buy(sig)
        assert result["inst_score_passed"] is False

    def test_ml_supported_flags_when_confidence_above_55(self):
        sig = {"signal": "BUY", "confidence_pct": 65.0, "inst_score": 0.0}
        result = attribute_buy(sig)
        assert result["ml_supported"] is True

    def test_ml_supported_false_when_confidence_below_55(self):
        sig = {"signal": "BUY", "confidence_pct": 50.0, "inst_score": 0.0}
        result = attribute_buy(sig)
        assert result["ml_supported"] is False

    def test_composite_above_50_flags_correctly(self):
        sig = {"signal": "BUY", "composite_score": 65.0}
        result = attribute_buy(sig)
        assert result["composite_above_50"] is True

    def test_composite_above_50_false_at_boundary(self):
        sig = {"signal": "BUY", "composite_score": 50.0}
        result = attribute_buy(sig)
        assert result["composite_above_50"] is False  # strict >

    def test_primary_driver_inst_score_when_passed(self):
        sig = {"signal": "BUY", "inst_score": 0.1, "confidence_pct": 65.0, "composite_score": 60.0}
        result = attribute_buy(sig)
        assert result["primary_driver"] == "inst_score"

    def test_primary_driver_ml_when_inst_fails(self):
        sig = {"signal": "BUY", "inst_score": 0.0, "confidence_pct": 65.0, "composite_score": 40.0}
        result = attribute_buy(sig)
        assert result["primary_driver"] == "ml_supported"

    def test_primary_driver_composite_when_only_that_fires(self):
        sig = {"signal": "BUY", "inst_score": 0.0, "confidence_pct": 50.0, "composite_score": 60.0}
        result = attribute_buy(sig)
        assert result["primary_driver"] == "composite_above_50"

    def test_primary_driver_none_when_nothing_fires(self):
        sig = {"signal": "BUY", "inst_score": 0.0, "confidence_pct": 50.0, "composite_score": 40.0}
        result = attribute_buy(sig)
        assert result["primary_driver"] == "none"

    def test_handles_missing_keys_gracefully(self):
        result = attribute_buy({})
        assert result["inst_score_passed"] is False
        assert result["ml_supported"] is False
        assert result["composite_above_50"] is False
        assert result["primary_driver"] == "none"

    def test_handles_none_values_gracefully(self):
        sig = {"inst_score": None, "confidence_pct": None, "composite_score": None}
        result = attribute_buy(sig)
        assert isinstance(result["inst_score_passed"], bool)
        assert isinstance(result["ml_supported"], bool)
        assert isinstance(result["composite_above_50"], bool)
