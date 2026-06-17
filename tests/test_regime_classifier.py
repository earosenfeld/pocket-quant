"""Tests for rule-based SPY regime classifier in clustering.py."""

import numpy as np
import pandas as pd
import pytest

from clustering import (
    ALL_REGIME_LABELS,
    classify_regime,
    regime_transition_probabilities,
)


def _make_vix(n: int, level: float = 20.0) -> pd.Series:
    return pd.Series([level] * n)


def _make_yc(n: int, spread: float = 0.9) -> pd.Series:
    return pd.Series([spread] * n)


class TestClassifyRegime:
    def test_bear_crisis(self):
        """Big drawdown + high vol returns BEAR_CRISIS."""
        # 300 prior days: steady low-vol drift (two constant blocks → rolling std ≈ 0)
        prior = [0.0010] * 150 + [-0.0009] * 150
        # Last 63 days: crash then bounce (high vol + >10% drawdown)
        # cumulative of 30 × (-0.006): (0.994)^30 - 1 ≈ -16.5%
        crisis = [-0.006] * 30 + [0.012] * 15 + [-0.007] * 18
        spy = pd.Series(prior + crisis)
        vix = _make_vix(363, 35.0)
        yc = _make_yc(363, -0.5)
        assert classify_regime(spy, vix, yc) == "BEAR_CRISIS"

    def test_bull_calm(self):
        """Steady positive drift + low vol returns BULL_CALM."""
        # Prior 200 days: alternating ±vol so rolling std is established
        prior = [0.001 if i % 2 == 0 else -0.0005 for i in range(200)]
        # Last 63 days: constant small positive drift → vol = 0 (< p60 of prior)
        calm = [0.0012] * 63
        spy = pd.Series(prior + calm)
        vix = _make_vix(263, 12.0)
        yc = _make_yc(263, 1.5)
        assert classify_regime(spy, vix, yc) == "BULL_CALM"

    def test_neutral(self):
        """Very small positive drift (below +0.05%/day threshold) → NEUTRAL."""
        # avg_return ≈ 0.0001 < 0.0005 (not BULL)
        # drawdown near 0 (not BEAR_CRISIS)
        # not negative enough for BEAR_GRINDING
        returns = pd.Series([0.0001] * 200)
        vix = _make_vix(200, 20.0)
        yc = _make_yc(200, 0.0)
        assert classify_regime(returns, vix, yc) == "NEUTRAL"

    def test_insufficient_data_short_series(self):
        """Fewer than lookback_days entries returns INSUFFICIENT_DATA."""
        spy = pd.Series([0.001] * 30)
        vix = _make_vix(30)
        yc = _make_yc(30)
        assert classify_regime(spy, vix, yc) == "INSUFFICIENT_DATA"

    def test_insufficient_data_empty(self):
        """Empty series returns INSUFFICIENT_DATA."""
        spy = pd.Series([], dtype=float)
        vix = pd.Series([], dtype=float)
        yc = pd.Series([], dtype=float)
        assert classify_regime(spy, vix, yc) == "INSUFFICIENT_DATA"


class TestRegimeTransitionProbabilities:
    def test_probs_sum_to_one(self):
        """Transition probabilities always sum to 1.0."""
        history = [
            ("2025-01-01", "NEUTRAL"),
            ("2025-01-08", "NEUTRAL"),
            ("2025-01-15", "BULL_CALM"),
            ("2025-01-22", "NEUTRAL"),
            ("2025-01-29", "BEAR_CRISIS"),
        ]
        probs = regime_transition_probabilities(history, "NEUTRAL")
        assert abs(sum(probs.values()) - 1.0) < 1e-9

    def test_repeated_neutral_has_highest_probability(self):
        """NEUTRAL→NEUTRAL is most common when most transitions are self-loops."""
        # 11 NEUTRAL→NEUTRAL transitions, 1 NEUTRAL→BULL_CALM
        history = [("2025-01-01", "NEUTRAL")] * 12 + [("2025-12-08", "BULL_CALM")]
        probs = regime_transition_probabilities(history, "NEUTRAL")
        # From 12 NEUTRAL entries: 11 → NEUTRAL, 1 → BULL_CALM
        assert probs["NEUTRAL"] == pytest.approx(11 / 12)
        assert probs["NEUTRAL"] > probs["BULL_CALM"]

    def test_empty_history_returns_uniform(self):
        """No historical data returns uniform distribution."""
        probs = regime_transition_probabilities([], "BEAR_CRISIS")
        expected = 1.0 / len(ALL_REGIME_LABELS)
        for v in probs.values():
            assert abs(v - expected) < 1e-9

    def test_no_transitions_from_current_regime_returns_uniform(self):
        """Current regime never seen in history → uniform distribution."""
        history = [
            ("2025-01-01", "BULL_CALM"),
            ("2025-01-08", "NEUTRAL"),
        ]
        probs = regime_transition_probabilities(history, "BEAR_CRISIS")
        expected = 1.0 / len(ALL_REGIME_LABELS)
        for v in probs.values():
            assert abs(v - expected) < 1e-9

    def test_all_regime_labels_present_in_output(self):
        """Output dict always has all 5 regime keys."""
        history = [("2025-01-01", "NEUTRAL"), ("2025-01-08", "BULL_CALM")]
        probs = regime_transition_probabilities(history, "NEUTRAL")
        assert set(probs.keys()) == set(ALL_REGIME_LABELS)
