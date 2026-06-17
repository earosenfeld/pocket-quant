"""Tests for glide_targets() and rebalance_deltas() in allocation_framework."""
import pytest
from allocation_framework import glide_targets, rebalance_deltas, GLIDE_TARGETS_BY_BAND


# ── glide_targets ─────────────────────────────────────────────────────────────

def test_deep_low_equity():
    """score=25 is at the edge of the LOW|MODERATE transition zone (t=0) → pure LOW."""
    result = glide_targets(25)
    assert abs(result["equity"] - 0.80) < 1e-6


def test_deep_low_pure_band():
    """score=10 is well inside LOW → should return pure LOW targets."""
    result = glide_targets(10)
    assert abs(result["equity"] - GLIDE_TARGETS_BY_BAND["LOW"]["equity"]) < 1e-6


def test_boundary_critical_50_50():
    """score=85 is at the HIGH|CRITICAL boundary center → exactly 50/50."""
    result = glide_targets(85)
    expected_equity = 0.5 * GLIDE_TARGETS_BY_BAND["HIGH"]["equity"] + 0.5 * GLIDE_TARGETS_BY_BAND["CRITICAL"]["equity"]
    assert abs(result["equity"] - expected_equity) < 1e-6


def test_deep_critical_equity():
    """score=90 is at the top edge of HIGH|CRITICAL transition zone (t=1) → pure CRITICAL."""
    result = glide_targets(90)
    assert abs(result["equity"] - 0.10) < 1e-6


def test_pure_critical_far():
    """score=100 is well past all transitions → pure CRITICAL."""
    result = glide_targets(100)
    assert abs(result["equity"] - GLIDE_TARGETS_BY_BAND["CRITICAL"]["equity"]) < 1e-6


def test_sum_to_one_pure_bands():
    """Glide targets always sum to 1.0 for scores squarely inside each band."""
    for score in [5, 40, 60, 77, 95]:
        result = glide_targets(score)
        total = sum(result.values())
        assert abs(total - 1.0) < 1e-9, f"score={score} total={total}"


def test_sum_to_one_boundary_scores():
    """Glide targets always sum to 1.0 for scores at boundaries."""
    for score in [25, 30, 35, 45, 50, 55, 65, 70, 75, 80, 85, 90]:
        result = glide_targets(score)
        total = sum(result.values())
        assert abs(total - 1.0) < 1e-9, f"score={score} total={total}"


def test_moderate_elevated_transition_midpoint():
    """score=50 is at the MODERATE|ELEVATED boundary center → 50/50 blend."""
    result = glide_targets(50)
    expected_eq = 0.5 * GLIDE_TARGETS_BY_BAND["MODERATE"]["equity"] + 0.5 * GLIDE_TARGETS_BY_BAND["ELEVATED"]["equity"]
    assert abs(result["equity"] - expected_eq) < 1e-6


def test_transition_monotonically_defensive():
    """As crash score rises equity fraction falls monotonically."""
    scores = range(0, 101, 5)
    equities = [glide_targets(float(s))["equity"] for s in scores]
    for i in range(len(equities) - 1):
        assert equities[i] >= equities[i + 1] - 1e-9, (
            f"Equity non-monotone at score={list(scores)[i]}: {equities[i]:.4f} > {equities[i+1]:.4f}"
        )


def test_custom_transition_width():
    """Narrower transition_width=4 → boundary zone only ±2 pts."""
    # score=52 is outside ±2 of the 50 boundary → pure ELEVATED
    result = glide_targets(52, transition_width=4)
    assert abs(result["equity"] - GLIDE_TARGETS_BY_BAND["ELEVATED"]["equity"]) < 1e-6


# ── rebalance_deltas ──────────────────────────────────────────────────────────

def test_rebalance_deltas_filters_small_moves():
    """Moves smaller than 3% of portfolio should be omitted."""
    current = {"equity": 0.80, "bonds": 0.10, "cash": 0.05, "hedge": 0.05}
    target  = {"equity": 0.81, "bonds": 0.10, "cash": 0.05, "hedge": 0.04}
    deltas = rebalance_deltas(current, target, 100_000)
    # equity delta = +1pp, hedge delta = -1pp → both < 3% → filtered out
    assert "equity" not in deltas
    assert "hedge" not in deltas


def test_rebalance_deltas_shows_large_moves():
    """Moves at or above 3% threshold should appear."""
    current = {"equity": 0.80, "bonds": 0.05, "cash": 0.10, "hedge": 0.05}
    target  = {"equity": 0.65, "bonds": 0.20, "cash": 0.10, "hedge": 0.05}
    deltas = rebalance_deltas(current, target, 100_000)
    assert "equity" in deltas
    assert "bonds" in deltas
    assert abs(deltas["equity"] - (-15_000)) < 1
    assert abs(deltas["bonds"] - 15_000) < 1


def test_rebalance_deltas_cash_omitted_when_aligned():
    """Asset classes already at target should not appear in deltas."""
    current = {"equity": 0.65, "bonds": 0.20, "cash": 0.10, "hedge": 0.05}
    target  = {"equity": 0.65, "bonds": 0.20, "cash": 0.10, "hedge": 0.05}
    deltas = rebalance_deltas(current, target, 500_000)
    assert deltas == {}


def test_rebalance_deltas_hysteresis_prevents_churn():
    """Small consecutive score changes that stay within the hysteresis band do not trigger rebalance."""
    portfolio_value = 200_000
    # baseline target at score=47 (inside ELEVATED band, no transition)
    t1 = glide_targets(47)
    # slightly different score=48 — still in same band zone, essentially identical targets
    t2 = glide_targets(48)
    # current matches t1 exactly
    current = t1.copy()
    deltas = rebalance_deltas(current, t2, portfolio_value)
    # Any equity shift should be < 3% → filtered out
    assert "equity" not in deltas, f"Unexpected rebalance triggered: {deltas}"


def test_rebalance_deltas_custom_threshold():
    """A 5% min_delta_pct threshold suppresses more moves."""
    current = {"equity": 0.80, "bonds": 0.08, "cash": 0.07, "hedge": 0.05}
    target  = {"equity": 0.76, "bonds": 0.12, "cash": 0.07, "hedge": 0.05}
    # equity delta = -4pp, bonds delta = +4pp — both above 3% but below 5%
    deltas_3pct = rebalance_deltas(current, target, 100_000, min_delta_pct=0.03)
    deltas_5pct = rebalance_deltas(current, target, 100_000, min_delta_pct=0.05)
    assert "equity" in deltas_3pct
    assert "equity" not in deltas_5pct
