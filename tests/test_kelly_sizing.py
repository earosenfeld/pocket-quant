"""Tests for Kelly criterion sizing in deployment_plan.py."""

import pytest
from deployment_plan import (
    kelly_fraction,
    kelly_size_per_candidate,
    _compute_portfolio_win_loss_stats,
)


# ── kelly_fraction ────────────────────────────────────────────────────────────

class TestKellyFraction:
    def test_quarter_kelly_symmetric_edge(self):
        # p=0.55, b=1 (win=loss) → raw=0.10, quarter=0.025
        result = kelly_fraction(0.55, 2.0, 2.0)
        assert abs(result - 0.025) < 1e-9

    def test_quarter_kelly_good_edge_in_range(self):
        # p=0.7, avg_win=3%, avg_loss=1% → b=3, raw=0.6, quarter=0.15
        result = kelly_fraction(0.7, 3.0, 1.0)
        assert 0.0 < result < 0.3

    def test_good_edge_exact(self):
        # p=0.7, b=3 → raw=(0.7*3 - 0.3)/3 = 1.8/3 = 0.6, quarter=0.15
        result = kelly_fraction(0.7, 3.0, 1.0)
        assert abs(result - 0.15) < 1e-9

    def test_losing_edge_clamps_to_zero(self):
        # p=0.4, b=1 → raw=-0.2 → clamp to 0
        result = kelly_fraction(0.4, 2.0, 2.0)
        assert result == 0.0

    def test_strong_losing_edge_clamps_to_zero(self):
        # p=0.1 → definitely negative Kelly
        result = kelly_fraction(0.1, 2.0, 2.0)
        assert result == 0.0

    def test_extreme_hits_cap(self):
        # kelly_multiplier=0.5 with p=0.99, b=10:
        # raw = (0.99*10 - 0.01)/10 = 0.9899, half = 0.495 → clamped to 0.3
        result = kelly_fraction(0.99, 10.0, 1.0, kelly_multiplier=0.5)
        assert result == 0.3

    def test_full_kelly_cap(self):
        # kelly_multiplier=1.0 with high edge → raw ≈ 0.99 → clamped to 0.3
        result = kelly_fraction(0.99, 5.0, 0.5, kelly_multiplier=1.0)
        assert result == 0.3

    def test_zero_avg_loss_returns_zero(self):
        # Division by zero guard: avg_loss=0 → graceful fallback
        result = kelly_fraction(0.8, 5.0, 0.0)
        assert result == 0.0

    def test_negative_avg_loss_returns_zero(self):
        result = kelly_fraction(0.7, 3.0, -1.0)
        assert result == 0.0

    def test_breakeven_edge_zero(self):
        # p=0.5, b=1 → raw=0 → quarter=0
        result = kelly_fraction(0.5, 2.0, 2.0)
        assert result == 0.0

    def test_custom_multiplier(self):
        # p=0.6, b=2 → raw=(1.2-0.4)/2=0.4, half-Kelly=0.2
        result = kelly_fraction(0.6, 2.0, 1.0, kelly_multiplier=0.5)
        assert abs(result - 0.2) < 1e-9

    def test_default_multiplier_is_quarter(self):
        result_default = kelly_fraction(0.6, 2.0, 1.0)
        result_quarter = kelly_fraction(0.6, 2.0, 1.0, kelly_multiplier=0.25)
        assert result_default == result_quarter

    def test_result_always_nonnegative(self):
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            assert kelly_fraction(p, 1.0, 1.0) >= 0.0

    def test_result_never_exceeds_cap(self):
        for p in [0.5, 0.7, 0.9, 0.99]:
            for mult in [0.25, 0.5, 1.0, 2.0]:
                assert kelly_fraction(p, 5.0, 0.5, kelly_multiplier=mult) <= 0.3


# ── _compute_portfolio_win_loss_stats ─────────────────────────────────────────

class TestPortfolioWinLossStats:
    def test_basic_computation(self):
        stats = {
            "raw_signals": [
                {"return_5d": 0.05},   # +5% win
                {"return_5d": -0.02},  # -2% loss
                {"return_5d": 0.03},   # +3% win
                {"return_5d": -0.04},  # -4% loss
            ]
        }
        avg_win, avg_loss = _compute_portfolio_win_loss_stats(stats)
        assert abs(avg_win - 4.0) < 1e-9    # (5+3)/2
        assert abs(avg_loss - 3.0) < 1e-9   # (2+4)/2

    def test_no_raw_signals_uses_defaults(self):
        avg_win, avg_loss = _compute_portfolio_win_loss_stats({})
        assert avg_win == 2.5
        assert avg_loss == 2.0

    def test_all_winners_loss_defaults(self):
        stats = {"raw_signals": [{"return_5d": 0.05}]}
        avg_win, avg_loss = _compute_portfolio_win_loss_stats(stats)
        assert avg_win == 5.0
        assert avg_loss == 2.0

    def test_all_losers_win_defaults(self):
        stats = {"raw_signals": [{"return_5d": -0.03}]}
        avg_win, avg_loss = _compute_portfolio_win_loss_stats(stats)
        assert avg_win == 2.5
        assert avg_loss == 3.0

    def test_none_returns_excluded(self):
        stats = {
            "raw_signals": [
                {"return_5d": None},
                {"return_5d": 0.04},
            ]
        }
        avg_win, avg_loss = _compute_portfolio_win_loss_stats(stats)
        assert abs(avg_win - 4.0) < 1e-9


# ── kelly_size_per_candidate ──────────────────────────────────────────────────

class TestKellySizePerCandidate:
    _live_stats = {
        "raw_signals": [
            {"return_5d": 0.03},   # +3% win
            {"return_5d": 0.02},   # +2% win
            {"return_5d": -0.02},  # -2% loss
        ]
    }

    def test_returns_nonnegative_dollars(self):
        candidate = {"ml_conf": 60.0, "inst_score": 0.05}
        result = kelly_size_per_candidate(candidate, 5000.0, self._live_stats)
        assert result >= 0.0

    def test_proportional_to_budget(self):
        candidate = {"ml_conf": 65.0, "inst_score": 0.05}
        r1 = kelly_size_per_candidate(candidate, 5000.0, self._live_stats)
        r2 = kelly_size_per_candidate(candidate, 10000.0, self._live_stats)
        assert abs(r2 - 2 * r1) < 1e-6

    def test_fallback_no_ml_conf_uses_inst_score(self):
        candidate_ml = {"ml_conf": 60.0, "inst_score": 0.05}
        candidate_no_ml = {"inst_score": 0.05}
        r_ml = kelly_size_per_candidate(candidate_ml, 5000.0, self._live_stats)
        r_no_ml = kelly_size_per_candidate(candidate_no_ml, 5000.0, self._live_stats)
        # Both should be non-negative; exact values differ by source
        assert r_ml >= 0.0
        assert r_no_ml >= 0.0

    def test_none_live_stats_uses_defaults(self):
        candidate = {"ml_conf": 60.0}
        result = kelly_size_per_candidate(candidate, 5000.0, None)
        assert result >= 0.0

    def test_losing_prob_returns_zero(self):
        candidate = {"ml_conf": 30.0}   # 30% win prob → negative Kelly
        result = kelly_size_per_candidate(candidate, 5000.0, self._live_stats)
        assert result == 0.0

    def test_cap_respected(self):
        # Even with very high confidence, can't exceed 30% of budget
        candidate = {"ml_conf": 99.0, "inst_score": 0.5}
        result = kelly_size_per_candidate(
            candidate, 5000.0, self._live_stats, kelly_multiplier=1.0
        )
        assert result <= 5000.0 * 0.3 + 1e-6
