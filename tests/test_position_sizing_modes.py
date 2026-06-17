"""Unit tests for conviction-weighted position sizing helper.

Covers all 4 modes (flat, linear, rank, sqrt), bound enforcement, sum cap,
missing inst_score handling, and tie behavior.
"""
from __future__ import annotations

import math

import pytest

from strategy_backtest import BacktestConfig, compute_position_sizes


def _cfg(mode: str, **overrides) -> BacktestConfig:
    defaults = dict(
        start_date="2022-01-01",
        end_date="2022-02-01",
        universe=["AAPL"],
        position_sizing_mode=mode,
        position_sizing_min=0.04,
        position_sizing_max=0.16,
        position_sizing_k_linear=2.5,
        position_sizing_k_sqrt=0.45,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


def _cands(scores):
    return [{"ticker": f"T{i}", "inst_score": s} for i, s in enumerate(scores)]


def test_flat_returns_base_size_for_each_candidate():
    sizes = compute_position_sizes(_cands([0.05, 0.20, 0.01]), _cfg("flat"), 0.08)
    assert sizes == [0.08, 0.08, 0.08]


def test_empty_candidates_returns_empty():
    assert compute_position_sizes([], _cfg("linear"), 0.08) == []
    assert compute_position_sizes([], _cfg("flat"), 0.08) == []


def test_linear_clipped_to_min_and_max():
    # 0.001 * 2.5 = 0.0025 -> min(0.04); 0.20 * 2.5 = 0.50 -> max(0.16)
    sizes = compute_position_sizes(_cands([0.001, 0.05, 0.20]), _cfg("linear"), 0.08)
    assert sizes[0] == pytest.approx(0.04)
    assert sizes[1] == pytest.approx(0.125)
    assert sizes[2] == pytest.approx(0.16)
    for s in sizes:
        assert 0.04 - 1e-9 <= s <= 0.16 + 1e-9


def test_sqrt_clipped_to_min_and_max():
    # sqrt(0.10)*0.45 = 0.142; sqrt(0.0001)*0.45 = 0.0045 -> min; sqrt(1.0)*0.45=0.45 -> max
    sizes = compute_position_sizes(_cands([0.10, 0.0001, 1.0]), _cfg("sqrt"), 0.08)
    assert sizes[0] == pytest.approx(0.45 * math.sqrt(0.10))
    assert sizes[1] == pytest.approx(0.04)
    assert sizes[2] == pytest.approx(0.16)


def test_rank_top_gets_max_bottom_gets_min():
    sizes = compute_position_sizes(
        _cands([0.05, 0.20, 0.10, 0.02]),
        _cfg("rank"),
        0.08,
    )
    # Order by inst desc: T1(0.20), T2(0.10), T0(0.05), T3(0.02)
    # ranks 0..3 -> sizes max, ..., min
    # T1 -> rank 0 -> 0.16; T3 -> rank 3 -> 0.04
    assert sizes[1] == pytest.approx(0.16)
    assert sizes[3] == pytest.approx(0.04)
    # Middle positions strictly between min and max
    assert 0.04 < sizes[0] < 0.16
    assert 0.04 < sizes[2] < 0.16
    # T2 (rank 1) should be larger than T0 (rank 2)
    assert sizes[2] > sizes[0]


def test_rank_single_candidate_gets_max():
    sizes = compute_position_sizes(_cands([0.05]), _cfg("rank"), 0.08)
    assert sizes == [pytest.approx(0.16)]


def test_rank_handles_ties_deterministically():
    # All-equal inst_scores: rank should still produce a valid spread without error.
    sizes = compute_position_sizes(_cands([0.05, 0.05, 0.05, 0.05]), _cfg("rank"), 0.08)
    # All sizes within bounds and sorted by index (deterministic tiebreak)
    for s in sizes:
        assert 0.04 - 1e-9 <= s <= 0.16 + 1e-9
    # Tiebreak is by original index, so first index should be top-ranked
    assert sizes[0] >= sizes[-1]


def test_sum_cap_enforced_for_non_flat():
    # 10 candidates with high inst_scores would otherwise sum to 1.6
    cands = _cands([0.20] * 10)
    sizes = compute_position_sizes(cands, _cfg("linear"), 0.08, leverage_cap=0.95)
    assert sum(sizes) <= 0.95 + 1e-9


def test_flat_does_not_renormalize_above_cap():
    # Flat mode must never alter base_size — caller's existing 0.95 cash check handles it.
    cands = _cands([0.0] * 20)
    sizes = compute_position_sizes(cands, _cfg("flat"), 0.10)
    assert all(s == 0.10 for s in sizes)


def test_missing_inst_score_treated_as_zero():
    # No inst_score key at all -> treated as 0.0 -> min size for linear/sqrt.
    cands = [{"ticker": "T0"}, {"ticker": "T1", "inst_score": 0.10}]
    sizes_lin = compute_position_sizes(cands, _cfg("linear"), 0.08)
    assert sizes_lin[0] == pytest.approx(0.04)
    sizes_sqrt = compute_position_sizes(cands, _cfg("sqrt"), 0.08)
    assert sizes_sqrt[0] == pytest.approx(0.04)


def test_negative_inst_score_treated_as_zero():
    sizes = compute_position_sizes(_cands([-0.5, 0.10]), _cfg("linear"), 0.08)
    assert sizes[0] == pytest.approx(0.04)


def test_unknown_mode_falls_back_to_flat():
    sizes = compute_position_sizes(_cands([0.05, 0.20]), _cfg("nonsense"), 0.08)
    assert sizes == [0.08, 0.08]
