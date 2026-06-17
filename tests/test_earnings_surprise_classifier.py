#!/usr/bin/env python3
"""Tests for earnings_surprise_classifier."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from earnings_surprise_classifier import (
    LABEL_THRESHOLD,
    SIGNAL_WEIGHTS,
    build_earnings_surprise_outlook,
    classify,
    classify_one,
    compute_beat_history,
    compute_estimate_momentum,
    compute_insider_buys,
    compute_options_skew,
)


# -- Helpers --

def _fake_yf_with(eps_trend=None, earnings_history=None, options=(), chain=None,
                  recommendations=None):
    """Build a stand-in yfinance module exposing .Ticker(ticker)."""
    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker
            self.eps_trend = eps_trend
            self.earnings_history = earnings_history
            self.options = options
            self.recommendations = recommendations

        def option_chain(self, _exp):
            return chain

    return SimpleNamespace(Ticker=FakeTicker)


# -- compute_estimate_momentum --

def test_estimate_momentum_positive_revision():
    trend = pd.DataFrame(
        {"q0": [2.10, 2.00]},
        index=["current", "30daysAgo"],
    )
    yf = _fake_yf_with(eps_trend=trend)
    score = compute_estimate_momentum("AAPL", yf_module=yf)
    # +5% revision saturates to +1
    assert score == pytest.approx(1.0)


def test_estimate_momentum_negative_revision():
    trend = pd.DataFrame(
        {"q0": [1.95, 2.00]},
        index=["current", "30daysAgo"],
    )
    yf = _fake_yf_with(eps_trend=trend)
    score = compute_estimate_momentum("AAPL", yf_module=yf)
    # -2.5% revision -> -0.5
    assert -0.6 < score < -0.4


def test_estimate_momentum_no_data_returns_none():
    yf = _fake_yf_with(eps_trend=None)
    assert compute_estimate_momentum("XYZ", yf_module=yf) is None


# -- compute_insider_buys --

def test_insider_buys_positive_when_form4_score_present():
    fake_f4 = MagicMock()
    fake_f4.compute_form4_intensity.return_value = {
        "status": "ok", "form4_score": 30.0,
    }
    assert compute_insider_buys("INTC", "2026-05-14", form4_module=fake_f4) == pytest.approx(1.0)


def test_insider_buys_returns_none_on_missing_status():
    fake_f4 = MagicMock()
    fake_f4.compute_form4_intensity.return_value = {"status": "no_cik", "form4_score": 0.0}
    assert compute_insider_buys("XYZ", "2026-05-14", form4_module=fake_f4) is None


def test_insider_buys_saturates_at_one():
    fake_f4 = MagicMock()
    fake_f4.compute_form4_intensity.return_value = {"status": "ok", "form4_score": 90.0}
    assert compute_insider_buys("INTC", "2026-05-14", form4_module=fake_f4) == 1.0


# -- compute_options_skew --

def test_options_skew_call_heavy_is_bullish():
    chain = SimpleNamespace(
        calls=pd.DataFrame({"openInterest": [1000, 500]}),
        puts=pd.DataFrame({"openInterest": [200, 100]}),
    )
    yf = _fake_yf_with(options=("2026-05-23",), chain=chain)
    score, note = compute_options_skew("AAPL", yf_module=yf)
    assert note is None
    assert score is not None and score > 0


def test_options_skew_put_heavy_is_bearish():
    chain = SimpleNamespace(
        calls=pd.DataFrame({"openInterest": [100, 50]}),
        puts=pd.DataFrame({"openInterest": [800, 400]}),
    )
    yf = _fake_yf_with(options=("2026-05-23",), chain=chain)
    score, _ = compute_options_skew("AAPL", yf_module=yf)
    assert score is not None and score < 0


def test_options_skew_missing_chain_documents_gap():
    yf = _fake_yf_with(options=())
    score, note = compute_options_skew("XYZ", yf_module=yf)
    assert score is None
    assert note == "no options chain"


# -- compute_beat_history --

def test_beat_history_three_beats_one_miss():
    hist = pd.DataFrame({
        "epsActual":   [1.10, 1.05, 0.90, 1.20],
        "epsEstimate": [1.00, 1.00, 1.00, 1.00],
    })
    yf = _fake_yf_with(earnings_history=hist)
    score = compute_beat_history("AAPL", yf_module=yf)
    # 3 beats, 1 miss -> (3-1)/4 = 0.5
    assert score == pytest.approx(0.5)


def test_beat_history_no_data_returns_none():
    yf = _fake_yf_with(earnings_history=None)
    assert compute_beat_history("XYZ", yf_module=yf) is None


# -- classify (composite) --

def test_classify_all_bullish_signals():
    out = classify({
        "estimate_momentum": 0.8,
        "insider_buys": 0.6,
        "options_skew": 0.5,
        "beat_history": 1.0,
    })
    assert out["label"] == "BULLISH"
    assert out["composite_score"] > LABEL_THRESHOLD
    assert out["coverage"] == pytest.approx(1.0)
    assert 0 < out["confidence"] <= 1.0


def test_classify_all_bearish_signals():
    out = classify({
        "estimate_momentum": -1.0,
        "insider_buys": -1.0,
        "options_skew": -1.0,
        "beat_history": -1.0,
    })
    assert out["label"] == "BEARISH"
    assert out["composite_score"] <= -LABEL_THRESHOLD


def test_classify_missing_signals_renormalises():
    # Only estimate_momentum present -> coverage = its weight / total
    out = classify({
        "estimate_momentum": 1.0,
        "insider_buys": None,
        "options_skew": None,
        "beat_history": None,
    })
    expected_coverage = SIGNAL_WEIGHTS["estimate_momentum"] / sum(SIGNAL_WEIGHTS.values())
    assert out["coverage"] == pytest.approx(expected_coverage, rel=1e-3)
    assert out["composite_score"] == pytest.approx(1.0)
    # Confidence dampened by partial coverage
    assert out["confidence"] == pytest.approx(expected_coverage, rel=1e-3)


def test_classify_all_missing_is_neutral_zero_confidence():
    out = classify({k: None for k in SIGNAL_WEIGHTS})
    assert out["label"] == "NEUTRAL"
    assert out["composite_score"] == 0.0
    assert out["confidence"] == 0.0
    assert out["coverage"] == 0.0


def test_classify_mixed_near_zero_is_neutral():
    out = classify({
        "estimate_momentum": 0.3,
        "insider_buys": -0.3,
        "options_skew": 0.1,
        "beat_history": -0.1,
    })
    assert out["label"] == "NEUTRAL"
    assert abs(out["composite_score"]) < LABEL_THRESHOLD


# -- classify_one + outlook --

def test_classify_one_with_no_external_data_is_safe():
    # No yfinance, no form4 -> all signals None, NEUTRAL block emitted.
    fake_yf = SimpleNamespace(Ticker=lambda t: SimpleNamespace(
        eps_trend=None, earnings_history=None, options=(), recommendations=None,
        option_chain=lambda e: None,
    ))
    fake_f4 = MagicMock()
    fake_f4.compute_form4_intensity.return_value = {"status": "no_cik", "form4_score": 0.0}
    block = classify_one(
        "XYZ", next_date="2026-05-21", days_until=7, asof_date="2026-05-14",
        yf_module=fake_yf, form4_module=fake_f4,
    )
    assert block["label"] == "NEUTRAL"
    assert block["coverage"] == 0.0
    assert block["confidence"] == 0.0
    assert "estimate_momentum unavailable" in block["notes"]


def test_build_outlook_filters_horizon():
    cal = {
        "AAPL": {"next_date": "2026-05-20", "days_until": 6},
        "MSFT": {"next_date": "2026-06-30", "days_until": 47},   # outside 14d horizon
        "OLD":  {"next_date": "2026-05-01", "days_until": -5},   # past
    }
    fake_yf = SimpleNamespace(Ticker=lambda t: SimpleNamespace(
        eps_trend=None, earnings_history=None, options=(), recommendations=None,
        option_chain=lambda e: None,
    ))
    fake_f4 = MagicMock()
    fake_f4.compute_form4_intensity.return_value = {"status": "no_cik", "form4_score": 0.0}
    outlook = build_earnings_surprise_outlook(
        cal, asof_date="2026-05-14", horizon_days=14,
        yf_module=fake_yf, form4_module=fake_f4,
    )
    assert set(outlook["tickers"].keys()) == {"AAPL"}
    assert outlook["asof_date"] == "2026-05-14"
    assert outlook["horizon_days"] == 14
