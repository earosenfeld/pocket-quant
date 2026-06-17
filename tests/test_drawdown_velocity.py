"""Tests for drawdown velocity / acceleration tier logic."""

import math

import pandas as pd
import pytest

from drawdown_alerts import _classify_acceleration, compute_velocity_score


def _flat_then_move(flat_days: int = 21, move_total_pct: float = -0.05) -> pd.Series:
    """Flat price series followed by a total move split evenly across 3 days."""
    prices = [100.0] * flat_days
    p = 100.0
    for _ in range(3):
        p = p * (1 + move_total_pct / 3)
        prices.append(p)
    return pd.Series(prices, dtype=float)


def _smooth_decline_then_steady(
    daily_pct: float = -0.03,
    decline_days: int = 21,
    recent_total_pct: float = -0.03,
) -> pd.Series:
    """Smooth daily decline for decline_days, then recent_total_pct total over 3 days."""
    prices = [100.0]
    for _ in range(decline_days):
        prices.append(prices[-1] * (1 + daily_pct))
    base = prices[-1]
    for i in range(1, 4):
        prices.append(base * (1 + recent_total_pct * i / 3))
    return pd.Series(prices, dtype=float)


def _recent_3d(s: pd.Series) -> float:
    return float(s.iloc[-1] / s.iloc[-4] - 1)


# ── velocity score tests ──────────────────────────────────────────────────────

def test_velocity_flat_then_drop_is_strongly_negative():
    """21 flat days + -5% over 3 days → velocity << -2."""
    s = _flat_then_move(flat_days=21, move_total_pct=-0.05)
    v = compute_velocity_score(s)
    assert v < -2.0, f"Expected velocity < -2 (got {v:.2f})"


def test_velocity_flat_then_bounce_is_strongly_positive():
    """21 flat days + +5% over 3 days → velocity >> +2."""
    s = _flat_then_move(flat_days=21, move_total_pct=0.05)
    v = compute_velocity_score(s)
    assert v > 2.0, f"Expected velocity > +2 (got {v:.2f})"


def test_velocity_smooth_decline_not_accelerating():
    """Steady -3%/day for 21d then -3% total over 3d → velocity between -2 and 0."""
    s = _smooth_decline_then_steady(daily_pct=-0.03, recent_total_pct=-0.03)
    v = compute_velocity_score(s)
    assert -2.0 < v < 0.0, f"Expected -2 < velocity < 0 (got {v:.2f})"


def test_velocity_zero_variance_no_div_zero():
    """Constant price → velocity is finite, no exception."""
    s = pd.Series([100.0] * 30)
    v = compute_velocity_score(s)
    assert math.isfinite(v), "Velocity should be finite for zero-variance series"
    assert v == 0.0


def test_velocity_insufficient_history_returns_zero():
    """n<10 → velocity == 0.0."""
    s = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0, 93.0])  # n=8
    v = compute_velocity_score(s)
    assert v == 0.0


# ── tier classification tests ─────────────────────────────────────────────────

def test_tier_accelerating_drop_fires():
    """velocity < -2 AND recent_3d < -3% → ACCELERATING_DROP."""
    s = _flat_then_move(flat_days=21, move_total_pct=-0.05)
    v = compute_velocity_score(s)
    r3 = _recent_3d(s)
    tier = _classify_acceleration(v, r3)
    assert tier == "ACCELERATING_DROP"


def test_tier_smooth_decline_no_fire():
    """Steady decline → tier == NONE."""
    s = _smooth_decline_then_steady(daily_pct=-0.03, recent_total_pct=-0.03)
    v = compute_velocity_score(s)
    r3 = _recent_3d(s)
    tier = _classify_acceleration(v, r3)
    assert tier == "NONE"


def test_tier_accelerating_bounce_fires():
    """velocity > +2 AND recent_3d > +3% → ACCELERATING_BOUNCE."""
    s = _flat_then_move(flat_days=21, move_total_pct=0.05)
    v = compute_velocity_score(s)
    r3 = _recent_3d(s)
    tier = _classify_acceleration(v, r3)
    assert tier == "ACCELERATING_BOUNCE"


def test_tier_zero_variance_is_none():
    """Constant price → tier == NONE."""
    s = pd.Series([100.0] * 30)
    v = compute_velocity_score(s)
    r3 = _recent_3d(s)
    tier = _classify_acceleration(v, r3)
    assert tier == "NONE"


def test_tier_insufficient_history_is_none():
    """n<10 → velocity == 0 → tier == NONE regardless of recent move."""
    s = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0, 93.0])  # n=8
    v = compute_velocity_score(s)
    assert v == 0.0
    # Even if we fake a big 3d drop, tier stays NONE because velocity==0
    tier = _classify_acceleration(v, -0.10)
    assert tier == "NONE"


# ── boundary condition tests ──────────────────────────────────────────────────

def test_velocity_just_meets_drop_threshold_needs_both_conditions():
    """velocity just below -2.0 but recent_3d only -2% → should NOT fire ACCELERATING_DROP."""
    tier = _classify_acceleration(velocity=-2.5, recent_3d_cum=-0.02)
    assert tier == "NONE"


def test_velocity_above_threshold_but_small_3d_move_no_fire():
    """velocity < -2 but recent_3d only -1% → should NOT fire."""
    tier = _classify_acceleration(velocity=-3.0, recent_3d_cum=-0.01)
    assert tier == "NONE"
