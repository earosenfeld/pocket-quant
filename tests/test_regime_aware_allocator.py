"""Tests for regime_aware_allocator: smooth transitions, recovery boost, HYSA tier, drift."""

import math
import pytest

from regime_aware_allocator import (
    compute_target_allocation,
    compute_drift,
    build_regime_payload,
)


def _sums_to_one(alloc):
    total = alloc["equity_pct"] + alloc["bond_pct"] + alloc["cash_pct"] + alloc["hedge_pct"]
    assert math.isclose(total, 1.0, abs_tol=1e-6), f"alloc sums to {total}: {alloc}"


def test_alloc_sums_to_one_across_regimes():
    for cs in (0, 10, 25, 50, 60, 75, 90, 100):
        _sums_to_one(compute_target_allocation(cs))


def test_low_crash_is_equity_heavy():
    a = compute_target_allocation(crash_score=10, vix=15, recovery_active=False, hysa_tier=1)
    assert a["equity_pct"] > 0.65
    assert a["cash_pct"] < 0.15


def test_high_crash_is_defensive():
    a = compute_target_allocation(crash_score=90, vix=30, recovery_active=False, hysa_tier=1)
    assert a["equity_pct"] < 0.35
    assert a["cash_pct"] > 0.15
    assert a["hedge_pct"] >= 0.08


def test_equity_monotonically_decreasing_with_crash():
    eq_vals = [compute_target_allocation(cs)["equity_pct"] for cs in range(0, 101, 5)]
    # Equity should be (weakly) monotonically decreasing as crash score rises.
    for prev, nxt in zip(eq_vals, eq_vals[1:]):
        assert nxt <= prev + 1e-6, f"equity rose: {prev} -> {nxt}"


def test_smooth_no_band_jumps():
    """No 5pp jump within a 1-point crash-score nudge -- this is what smooth means."""
    for cs in range(1, 100):
        before = compute_target_allocation(cs - 0.5)["equity_pct"]
        after = compute_target_allocation(cs + 0.5)["equity_pct"]
        assert abs(after - before) < 0.04, f"discontinuity near crash={cs}: {before} -> {after}"


def test_recovery_boosts_equity():
    base = compute_target_allocation(crash_score=70, vix=20, recovery_active=False, hysa_tier=1)
    rec = compute_target_allocation(crash_score=70, vix=20, recovery_active=True, hysa_tier=1)
    assert rec["equity_pct"] > base["equity_pct"]
    assert rec["cash_pct"] < base["cash_pct"]


def test_hysa_tier_couples_to_equity():
    low = compute_target_allocation(crash_score=40, vix=18, recovery_active=False, hysa_tier=0)
    mid = compute_target_allocation(crash_score=40, vix=18, recovery_active=False, hysa_tier=1)
    hi = compute_target_allocation(crash_score=40, vix=18, recovery_active=False, hysa_tier=2)
    assert low["equity_pct"] < mid["equity_pct"] < hi["equity_pct"]


def test_high_vix_reduces_equity():
    calm = compute_target_allocation(crash_score=50, vix=12, recovery_active=False, hysa_tier=1)
    panic = compute_target_allocation(crash_score=50, vix=35, recovery_active=False, hysa_tier=1)
    assert panic["equity_pct"] < calm["equity_pct"]


def test_clamps_inputs_out_of_range():
    # Crash > 100 and < 0 are clamped, not exploded.
    a = compute_target_allocation(crash_score=200)
    b = compute_target_allocation(crash_score=-50)
    _sums_to_one(a)
    _sums_to_one(b)
    assert 0.0 <= a["equity_pct"] <= 1.0
    assert 0.0 <= b["equity_pct"] <= 1.0


def test_drift_basic():
    target = {"equity_pct": 0.60, "bond_pct": 0.20, "cash_pct": 0.15, "hedge_pct": 0.05}
    current = {"equity": 80_000, "bonds": 10_000, "cash": 8_000, "hedge": 2_000}
    d = compute_drift(current, target)
    assert d["total_value"] == 100_000.0
    assert math.isclose(d["actual"]["equity_pct"], 0.80, abs_tol=1e-6)
    # equity is 20pp over target -> sell ~$20k equity, buy bonds + cash + hedge
    assert d["drift"]["equity_pct"] > 0.15
    assert d["rebalance_dollars"]["equity"] < 0
    assert d["rebalance_dollars"]["bonds"] > 0


def test_drift_zero_portfolio():
    target = {"equity_pct": 0.60, "bond_pct": 0.20, "cash_pct": 0.15, "hedge_pct": 0.05}
    d = compute_drift({"equity": 0, "bonds": 0, "cash": 0, "hedge": 0}, target)
    assert d["total_value"] == 0.0
    for v in d["drift"].values():
        assert v == 0.0


def test_drift_rebalance_sums_to_zero():
    target = {"equity_pct": 0.50, "bond_pct": 0.30, "cash_pct": 0.10, "hedge_pct": 0.10}
    current = {"equity": 50_000, "bonds": 20_000, "cash": 20_000, "hedge": 10_000}
    d = compute_drift(current, target)
    s = sum(d["rebalance_dollars"].values())
    assert math.isclose(s, 0.0, abs_tol=1.0)  # round-off slop


def test_build_regime_payload_shape():
    universe = {
        "accounts": {
            "schwab_taxable": {"capital": 50_000, "current_holdings": ["AAPL", "BND", "GLD"]},
            "roth": {"capital": 25_000, "current_holdings": ["NVDA", "TLT"]},
        },
        "dry_powder": {"ufb_savings": 100_000, "sofi_savings": 50_000},
    }
    p = build_regime_payload(universe, crash_score=55, vix=20, recovery_active=False, hysa_tier=2)
    assert "target_allocation" in p
    assert "portfolio_drift" in p
    assert "per_account_drift" in p
    assert len(p["per_account_drift"]) == 2
    _sums_to_one(p["target_allocation"])
    # cash should be a meaningful chunk since dry powder dwarfs invested capital
    assert p["current_buckets"]["cash"] == 150_000


def test_recovery_plus_high_crash_still_sane():
    """Recovery boost should not push equity above clamp even at crash=80."""
    a = compute_target_allocation(crash_score=80, vix=28, recovery_active=True, hysa_tier=2)
    _sums_to_one(a)
    assert 0.15 <= a["equity_pct"] <= 0.85


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
