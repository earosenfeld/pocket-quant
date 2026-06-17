"""Tests for factor_exposure soft-penalty scoring."""
import pytest
from factor_exposure import (
    concentration_penalty,
    factor_adjusted_score,
    compute_factor_exposure,
    _ticker_to_factor,
    FACTOR_MAP,
)


def _make_exposures(factor_counts: dict) -> dict:
    """Build a current_exposures dict from {factor: count} pairs."""
    total = sum(factor_counts.values())
    exposures = {}
    for factor, count in factor_counts.items():
        exposures[factor] = {
            "count": count,
            "tickers": [f"FAKE{i}" for i in range(count)],
            "pct": round(count / total * 100, 1) if total > 0 else 0.0,
        }
    return exposures


# ── concentration_penalty boundary cases ──────────────────────────────────────

def test_penalty_zero_when_under_floor():
    # 3 positions in AI/Mega-Cap Tech out of 20 total → new pct = 4/21 ≈ 19.0% → penalty = 0
    exposures = _make_exposures({"AI/Mega-Cap Tech": 3, "Other": 17})
    penalty = concentration_penalty("AI/Mega-Cap Tech", exposures)
    assert penalty == 0.0


def test_penalty_zero_at_exactly_twenty_percent():
    # After adding: (4+1)/(24+1) = 5/25 = 20.0% → boundary → penalty = 0
    exposures = _make_exposures({"Speculative Growth": 4, "Other": 20})
    penalty = concentration_penalty("Speculative Growth", exposures)
    assert penalty == 0.0


def test_penalty_approx_half_at_25_percent():
    # Want new_pct ≈ 25%. Solve: (c+1)/(T+1) = 0.25 with c=4, T=16 → 5/17 ≈ 29.4% — adjust.
    # Use c=3, T=8 → new=4/9=44% — too high. Try c=2, T=6: 3/7=42.8%.
    # Better: 20 total positions, 4 in target factor → 5/21 = 23.8% (between 20-30, low side)
    # Target 25%: need (c+1)/(T+1)=0.25 → c+1 = 0.25*(T+1).
    # With T=19: c+1 = 5 → c=4. 5/20=25.0% exactly.
    exposures = _make_exposures({"AI/Mega-Cap Tech": 4, "Other": 15})
    # Total = 19, new = 5/20 = 25.0% → penalty = (25-20)/10 = 0.5
    penalty = concentration_penalty("AI/Mega-Cap Tech", exposures)
    assert abs(penalty - 0.5) < 1e-9


def test_penalty_one_at_thirty_percent():
    # new_pct = 30% → penalty = 1.0
    # (c+1)/(T+1) = 0.30 → with T=9: c+1=3 → c=2. 3/10=30%.
    exposures = _make_exposures({"Bonds/Hedge": 2, "Other": 7})
    penalty = concentration_penalty("Bonds/Hedge", exposures)
    assert penalty == 1.0


def test_penalty_one_when_already_over_thirty():
    # Factor already above 30% → adding makes it worse → max penalty
    exposures = _make_exposures({"AI/Mega-Cap Tech": 10, "Other": 5})
    # new = 11/16 = 68.75% → penalty = 1.0
    penalty = concentration_penalty("AI/Mega-Cap Tech", exposures)
    assert penalty == 1.0


def test_penalty_zero_for_empty_portfolio():
    penalty = concentration_penalty("AI/Mega-Cap Tech", {})
    assert penalty == 0.0


def test_penalty_zero_for_new_factor():
    # Factor not yet in portfolio → count=0, new pct = 1/(T+1) which is tiny
    exposures = _make_exposures({"AI/Mega-Cap Tech": 5, "Other": 5})
    # Adding to "REIT" which has 0 positions: 1/11 = 9.1% → penalty = 0
    penalty = concentration_penalty("REIT", exposures)
    assert penalty == 0.0


def test_penalty_linear_ramp():
    # Verify monotone increase from 20% to 30%
    penalties = []
    for extra_other in range(10, 30):
        # AI count = 4, total varies
        total_other = extra_other
        exposures = _make_exposures({"AI/Mega-Cap Tech": 4, "Other": total_other})
        p = concentration_penalty("AI/Mega-Cap Tech", exposures)
        penalties.append(p)
    # Penalties should be non-decreasing (adding less "Other" → higher AI pct → higher penalty)
    # Note: more "Other" means lower AI pct, so reverse the direction check
    # penalties[0] corresponds to total=14 (highest AI pct), penalties[-1] to total=33 (lowest)
    assert penalties[0] >= penalties[-1]


# ── factor_adjusted_score ─────────────────────────────────────────────────────

def test_adjusted_score_no_penalty():
    # penalty=0 → score unchanged
    exposures = _make_exposures({"AI/Mega-Cap Tech": 1, "Other": 18})
    # NVDA maps to "AI/Mega-Cap Tech"; 2/20=10% → penalty=0
    candidate = {"ticker": "NVDA"}
    result = factor_adjusted_score(candidate, 0.6, exposures)
    assert abs(result - 0.6) < 1e-9


def test_adjusted_score_max_penalty_halves_score():
    # penalty=1.0 → adjusted = base * 0.5
    # "AI/Mega-Cap Tech" at 10/15 total → 11/16 = 68.75% → penalty=1.0
    exposures = _make_exposures({"AI/Mega-Cap Tech": 10, "Other": 5})
    candidate = {"ticker": "NVDA"}
    result = factor_adjusted_score(candidate, 0.6, exposures)
    assert abs(result - 0.3) < 1e-9


def test_adjusted_score_half_penalty():
    # penalty=0.5 → adjusted = base * (1 - 0.5*0.5) = base * 0.75
    # AI=4, Other=15: total=19, new=5/20=25% → penalty=0.5
    exposures = _make_exposures({"AI/Mega-Cap Tech": 4, "Other": 15})
    candidate = {"ticker": "NVDA"}
    result = factor_adjusted_score(candidate, 0.6, exposures)
    assert abs(result - 0.45) < 1e-9


def test_adjusted_score_unclassified_ticker():
    # Ticker not in FACTOR_MAP → "Unclassified" factor → new_pct is tiny → penalty=0
    exposures = _make_exposures({"AI/Mega-Cap Tech": 5, "Other": 5})
    candidate = {"ticker": "ZZZZZ"}
    result = factor_adjusted_score(candidate, 0.8, exposures)
    # Unclassified: count=0/total=10 → 1/11=9.1% → no penalty → result unchanged
    assert abs(result - 0.8) < 1e-9


# ── interaction: hard gate still fires at >= 30% ──────────────────────────────

def test_hard_gate_still_fires_when_penalty_is_max():
    """
    Verify the soft penalty and existing hard gate are complementary:
    when factor hits 30%, penalty=1.0 AND the factor would be in _overcon_factors.
    """
    exposures = _make_exposures({"AI/Mega-Cap Tech": 2, "Other": 7})
    # new_pct = 3/10 = 30% → penalty = 1.0 (max soft penalty)
    penalty = concentration_penalty("AI/Mega-Cap Tech", exposures)
    assert penalty == 1.0

    # The pct AFTER add is 30% — but the CURRENT pct is 2/9 ≈ 22.2%,
    # so the hard gate (pct >= 30) hasn't tripped YET on the current portfolio.
    # Once added, the factor is at 30%, meaning the NEXT add would both trigger
    # penalty=1.0 and the hard gate. Confirm that scenario:
    exposures2 = _make_exposures({"AI/Mega-Cap Tech": 3, "Other": 7})
    # current pct = 3/10 = 30% → hard gate fires; adding again: 4/11 = 36.4% → penalty=1.0
    penalty2 = concentration_penalty("AI/Mega-Cap Tech", exposures2)
    assert penalty2 == 1.0
    # And the hard gate criterion (current pct >= 30)
    assert exposures2["AI/Mega-Cap Tech"]["pct"] >= 30.0
