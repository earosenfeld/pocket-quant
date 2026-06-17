"""
Tests for today_recommendation.py integration of alpha decay, regime drift,
PEAD badges, signal attribution, and posture modifiers.
"""

import pytest
from unittest.mock import patch

import today_recommendation as tr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _payload(signals=None, crash_score=40.0, regime="BULL"):
    return {
        "market_health": {
            "crash_risk_score": crash_score,
            "spy_regime": regime,
        },
        "signals": signals or [],
    }


def _universe():
    return {"accounts": {}}


def _run(payload=None, universe=None, health=None, live_perf=None,
         triage=0, dca_high=0, dca_new=0):
    payload = payload or _payload()
    universe = universe or _universe()
    health = health if health is not None else {}
    live_perf = live_perf or {}
    with patch.object(tr, "_load_strategy_health", return_value=health), \
         patch.object(tr, "_load_live_performance", return_value=live_perf):
        return tr.generate_recommendation(payload, universe, triage, dca_high, dca_new)


# ---------------------------------------------------------------------------
# Health fixtures
# ---------------------------------------------------------------------------

DECAY_HEALTH = {
    "alpha_decay": {
        "decay_flag": True,
        "slope_per_week": -1.5,
        "t_stat": -2.3,
        "lookback_weeks": 8,
        "insufficient_data": False,
    },
    "regime_drift": {
        "drift_flag": False,
        "out_of_range": [],
        "current_values": {},
        "training_ranges": {},
    },
}

DRIFT_HEALTH = {
    "alpha_decay": {
        "decay_flag": False,
        "slope_per_week": 0.2,
        "t_stat": 0.5,
        "lookback_weeks": 8,
        "insufficient_data": False,
    },
    "regime_drift": {
        "drift_flag": True,
        "out_of_range": ["vix"],
        "current_values": {"vix": 95.0, "t10y3m": 1.0, "epu": 152.0, "hy": 2.8},
        "training_ranges": {"vix": {"min": 9.1, "max": 85.47}},
    },
}

NORMAL_HEALTH = {
    "alpha_decay": {
        "decay_flag": False,
        "slope_per_week": 0.3,
        "t_stat": 0.7,
        "lookback_weeks": 8,
        "insufficient_data": False,
    },
    "regime_drift": {
        "drift_flag": False,
        "out_of_range": [],
        "current_values": {},
        "training_ranges": {},
    },
}

BOTH_FLAGS_HEALTH = {
    "alpha_decay": {
        "decay_flag": True,
        "slope_per_week": -2.0,
        "t_stat": -3.1,
        "lookback_weeks": 8,
        "insufficient_data": False,
    },
    "regime_drift": {
        "drift_flag": True,
        "out_of_range": ["vix", "epu"],
        "current_values": {"vix": 95.0, "t10y3m": 1.0, "epu": 700.0, "hy": 2.8},
        "training_ranges": {},
    },
}


# ---------------------------------------------------------------------------
# Test 1: alpha_decay True → posture forced to DEFENSIVE
# ---------------------------------------------------------------------------

def test_alpha_decay_forces_defensive():
    # Use LOW crash band (score=15) so normal logic would give AGGRESSIVE_BUY
    result = _run(payload=_payload(crash_score=15.0), health=DECAY_HEALTH)
    assert result["posture"] == "DEFENSIVE"
    assert "⚠️" in result["headline"]
    assert any("Alpha decaying" in a for a in result["actions"])
    assert "-1.5" in " ".join(result["actions"])   # slope surfaced


# ---------------------------------------------------------------------------
# Test 2: regime_drift True with VIX out of range → posture DEFENSIVE + VIX mentioned
# ---------------------------------------------------------------------------

def test_regime_drift_forces_defensive_with_vix():
    result = _run(payload=_payload(crash_score=15.0), health=DRIFT_HEALTH)
    assert result["posture"] == "DEFENSIVE"
    assert "⚠️" in result["headline"]
    # VIX should appear in the warning action (uppercased from "vix")
    assert any("VIX" in a for a in result["actions"])
    assert any("Regime drift" in a for a in result["actions"])


# ---------------------------------------------------------------------------
# Test 3: Both flags False → existing posture logic unchanged
# ---------------------------------------------------------------------------

def test_no_flags_posture_follows_crash_band():
    # LOW band
    result_low = _run(payload=_payload(crash_score=15.0), health=NORMAL_HEALTH)
    assert result_low["posture"] == "AGGRESSIVE_BUY"

    # MODERATE band
    result_mod = _run(payload=_payload(crash_score=40.0), health=NORMAL_HEALTH)
    assert result_mod["posture"] == "NORMAL"

    # HIGH band
    result_high = _run(payload=_payload(crash_score=75.0), health=NORMAL_HEALTH)
    assert result_high["posture"] == "DEFENSIVE"


# ---------------------------------------------------------------------------
# Test 4: BUY with pead_score=0.5 → enriched with 🟢 PEAD+ label
# ---------------------------------------------------------------------------

def test_buy_pead_positive_badge():
    buy_sig = {
        "ticker": "NVDA",
        "signal": "BUY",
        "pead_score": 0.5,
        "confidence_pct": 65.0,
        "inst_score": 0.05,
        "composite_score": 60.0,
    }
    result = _run(payload=_payload(signals=[buy_sig], crash_score=40.0), health=NORMAL_HEALTH)
    buy_actions = [a for a in result["actions"] if "BUY NVDA" in a]
    assert buy_actions, f"Expected BUY NVDA in actions, got: {result['actions']}"
    assert "🟢 PEAD+" in buy_actions[0]


def test_buy_pead_negative_badge():
    buy_sig = {
        "ticker": "META",
        "signal": "BUY",
        "pead_score": -0.6,
        "confidence_pct": 65.0,
        "inst_score": 0.05,
        "composite_score": 60.0,
    }
    result = _run(payload=_payload(signals=[buy_sig], crash_score=40.0), health=NORMAL_HEALTH)
    buy_actions = [a for a in result["actions"] if "BUY META" in a]
    assert buy_actions
    assert "🔴 PEAD-" in buy_actions[0]


def test_buy_pead_zero_no_badge():
    buy_sig = {
        "ticker": "AAPL",
        "signal": "BUY",
        "pead_score": 0.0,
        "confidence_pct": 65.0,
        "inst_score": 0.05,
        "composite_score": 60.0,
    }
    result = _run(payload=_payload(signals=[buy_sig], crash_score=40.0), health=NORMAL_HEALTH)
    buy_actions = [a for a in result["actions"] if "BUY AAPL" in a]
    assert buy_actions
    assert "PEAD" not in buy_actions[0]


# ---------------------------------------------------------------------------
# Test 5: SELL with trailing_stop_triggered → primary driver = TRAILING_STOP
# ---------------------------------------------------------------------------

def test_sell_trailing_stop_primary_driver():
    sell_sig = {
        "ticker": "PLTR",
        "signal": "SELL",
        "trailing_stop_status": "TRIGGERED",
        "confidence_pct": 50.0,
        "inst_score": 0.0,
        "composite_score": 45.0,
    }
    result = _run(payload=_payload(signals=[sell_sig], crash_score=40.0), health=NORMAL_HEALTH)
    sell_actions = [a for a in result["actions"] if "SELL/REVIEW PLTR" in a]
    assert sell_actions, f"Expected SELL/REVIEW PLTR, got: {result['actions']}"
    assert "TRAILING_STOP" in sell_actions[0]


def test_sell_inst_exit_primary_driver():
    sell_sig = {
        "ticker": "TSLA",
        "signal": "SELL_REVIEW",
        "trailing_stop_status": "SAFE",
        "confidence_pct": 50.0,
        "inst_score": -0.15,
        "composite_score": 50.0,
    }
    result = _run(payload=_payload(signals=[sell_sig], crash_score=40.0), health=NORMAL_HEALTH)
    sell_actions = [a for a in result["actions"] if "SELL/REVIEW TSLA" in a]
    assert sell_actions
    assert "INST_EXIT" in sell_actions[0]


# ---------------------------------------------------------------------------
# Test 6: Mock empty strategy_health.json → no crash, no flags applied
# ---------------------------------------------------------------------------

def test_empty_health_no_crash():
    result = _run(payload=_payload(crash_score=15.0), health={})
    assert result is not None
    assert result["posture"] == "AGGRESSIVE_BUY"
    # No warning actions
    assert not any("Alpha decaying" in a for a in result["actions"])
    assert not any("Regime drift" in a for a in result["actions"])


def test_empty_health_posture_modifiers_present():
    result = _run(payload=_payload(crash_score=40.0), health={})
    assert "posture_modifiers" in result
    pm = result["posture_modifiers"]
    assert "calibration_status" in pm
    assert pm["calibration_status"] == "UNCALIBRATED"  # live_n_signals=0 < 100


# ---------------------------------------------------------------------------
# Test 7: posture_modifiers section populated correctly
# ---------------------------------------------------------------------------

def test_posture_modifiers_live_hit_rate():
    live = {"live_buy_hit_rate_5d": 55.3, "signals_with_5d_return": 42}
    result = _run(health=NORMAL_HEALTH, live_perf=live)
    pm = result["posture_modifiers"]
    assert pm["live_hit_rate_5d"] == 55.3
    assert pm["live_n_signals"] == 42
    assert pm["calibration_status"] == "UNCALIBRATED"  # 42 < 100


def test_posture_modifiers_calibrated_when_100_signals():
    live = {"live_buy_hit_rate_5d": 55.3, "signals_with_5d_return": 120}
    result = _run(health=NORMAL_HEALTH, live_perf=live)
    pm = result["posture_modifiers"]
    assert pm["calibration_status"] == "CALIBRATED"


def test_posture_modifiers_decay_fields():
    result = _run(health=DECAY_HEALTH)
    pm = result["posture_modifiers"]
    assert pm.get("alpha_decay_flag") is True
    assert pm.get("alpha_decay_slope_per_week") == -1.5
    assert pm.get("alpha_decay_t_stat") == -2.3


def test_posture_modifiers_drift_indicators():
    result = _run(health=DRIFT_HEALTH)
    pm = result["posture_modifiers"]
    assert pm.get("regime_drift_flag") is True
    assert "vix" in pm.get("regime_drift_indicators", [])


# ---------------------------------------------------------------------------
# Test 8: both flags True → both warnings in actions, posture DEFENSIVE
# ---------------------------------------------------------------------------

def test_both_flags_both_warnings_defensive():
    result = _run(payload=_payload(crash_score=15.0), health=BOTH_FLAGS_HEALTH)
    assert result["posture"] == "DEFENSIVE"
    actions_text = " ".join(result["actions"])
    assert "Alpha decaying" in actions_text
    assert "Regime drift" in actions_text
    assert "VIX" in actions_text or "EPU" in actions_text


# ---------------------------------------------------------------------------
# Test 9: signal attribution driver for BUY with no inst_score (driver=none)
# ---------------------------------------------------------------------------

def test_buy_no_inst_score_driver_shown():
    buy_sig = {
        "ticker": "XYZ",
        "signal": "BUY",
        "pead_score": 0.0,
        "confidence_pct": 40.0,   # not ml_supported either
        "inst_score": 0.0,        # not passed
        "composite_score": 40.0,  # not above 50
    }
    result = _run(payload=_payload(signals=[buy_sig], crash_score=40.0), health=NORMAL_HEALTH)
    buy_actions = [a for a in result["actions"] if "BUY XYZ" in a]
    assert buy_actions
    assert "Driver:" in buy_actions[0]
    assert "NONE" in buy_actions[0]


# ---------------------------------------------------------------------------
# Test 10: signals absent from payload → no enrichment crash
# ---------------------------------------------------------------------------

def test_no_signals_in_payload_no_crash():
    payload = _payload(crash_score=40.0)
    # Remove signals key entirely
    del payload["signals"]
    result = _run(payload=payload, health=NORMAL_HEALTH)
    assert result is not None
    assert result["posture"] == "NORMAL"
