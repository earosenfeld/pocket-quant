"""Tests for recommender module."""

import numpy as np
import pytest

from recommender import (
    _classify_confidence,
    _compute_composite_score,
    _build_rationale,
    compute_allocation,
    RiskTolerance,
    Confidence,
    TickerAnalysis,
    PositionRecommendation,
    InvestmentRecommendation,
    RISK_PROFILES,
)


def _make_ticker_analysis(
    ticker="AAPL",
    sharpe=0.8,
    win_rate=0.56,
    profit_factor=1.5,
    total_return=0.20,
    max_drawdown=0.10,
    stat_significant=True,
    current_price=150.0,
    atr=3.0,
    confidence=None,
):
    """Create a TickerAnalysis for testing."""
    if confidence is None:
        confidence = _classify_confidence(sharpe, stat_significant, win_rate)

    composite = _compute_composite_score(sharpe, win_rate, stat_significant, profit_factor)

    return TickerAnalysis(
        ticker=ticker,
        composite_score=composite,
        sharpe_ratio=sharpe,
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_return=total_return,
        max_drawdown=max_drawdown,
        total_trades=50,
        stat_significant=stat_significant,
        sharpe_ci_excludes_zero=True,
        confidence=confidence,
        current_price=current_price,
        atr=atr,
    )


class TestClassifyConfidence:
    def test_high_confidence(self):
        """High Sharpe + significant + good win rate → HIGH."""
        assert _classify_confidence(1.0, True, 0.60) == Confidence.HIGH

    def test_medium_confidence(self):
        """Moderate Sharpe → MEDIUM."""
        assert _classify_confidence(0.5, False, 0.52) == Confidence.MEDIUM

    def test_low_confidence(self):
        """Positive but weak Sharpe → LOW."""
        assert _classify_confidence(0.1, False, 0.48) == Confidence.LOW

    def test_avoid(self):
        """Negative Sharpe → AVOID."""
        assert _classify_confidence(-0.5, False, 0.45) == Confidence.AVOID

    def test_borderline_high(self):
        """Just below HIGH thresholds → MEDIUM."""
        # Sharpe > 0.8 but win_rate < 0.55
        assert _classify_confidence(0.9, True, 0.54) == Confidence.MEDIUM


class TestCompositeScore:
    def test_perfect_score(self):
        """Best-case scenario should approach 1.0."""
        score = _compute_composite_score(3.0, 1.0, True, 3.0)
        assert 0.9 <= score <= 1.0

    def test_zero_score(self):
        """Worst-case should be near 0."""
        score = _compute_composite_score(0.0, 0.0, False, 0.0)
        assert score == 0.0

    def test_weights_sum(self):
        """Verify weight components are reasonable."""
        # All components at 0.5 normalized
        score = _compute_composite_score(1.5, 0.5, False, 1.5)
        # 0.4*0.5 + 0.3*0.5 + 0.2*0.0 + 0.1*0.5 = 0.40
        assert abs(score - 0.40) < 0.01

    def test_stat_significance_boost(self):
        """Stat significance should add 0.2 to score."""
        score_no = _compute_composite_score(1.0, 0.55, False, 1.5)
        score_yes = _compute_composite_score(1.0, 0.55, True, 1.5)
        assert abs(score_yes - score_no - 0.2) < 0.01

    def test_infinite_profit_factor(self):
        """Infinite profit factor (no losses) should cap at 1.0 component."""
        score = _compute_composite_score(1.0, 0.55, True, float("inf"))
        assert score > 0


class TestComputeAllocation:
    def test_basic_allocation(self):
        """Should allocate across multiple tickers."""
        analyses = [
            _make_ticker_analysis("AAPL", sharpe=1.0, win_rate=0.58, stat_significant=True),
            _make_ticker_analysis("MSFT", sharpe=0.7, win_rate=0.54, stat_significant=True, current_price=300.0),
            _make_ticker_analysis("GOOGL", sharpe=0.5, win_rate=0.52, stat_significant=False, current_price=120.0),
        ]

        rec = compute_allocation(analyses, capital=100_000, risk_tolerance=RiskTolerance.MODERATE)
        assert rec.total_invested > 0
        assert rec.cash_reserve > 0
        assert rec.total_invested + rec.cash_reserve <= rec.capital + 1  # rounding
        assert len(rec.positions) > 0

    def test_cash_reserve_conservative(self):
        """Conservative should reserve 20% cash."""
        analyses = [
            _make_ticker_analysis("AAPL", sharpe=1.0, stat_significant=True),
        ]
        rec = compute_allocation(analyses, 100_000, RiskTolerance.CONSERVATIVE)
        assert rec.cash_reserve >= 100_000 * 0.19  # at least ~20% (minus rounding)

    def test_cash_reserve_aggressive(self):
        """Aggressive should reserve 5% cash."""
        analyses = [
            _make_ticker_analysis("AAPL", sharpe=1.0, stat_significant=True),
        ]
        rec = compute_allocation(analyses, 100_000, RiskTolerance.AGGRESSIVE)
        # Cash should be at most ~10% (5% reserve + unallocated)
        assert rec.cash_reserve >= 100_000 * 0.04

    def test_avoid_excluded(self):
        """AVOID-rated tickers should not get positions."""
        analyses = [
            _make_ticker_analysis("BAD", sharpe=-0.5, win_rate=0.40,
                                  stat_significant=False, confidence=Confidence.AVOID),
            _make_ticker_analysis("GOOD", sharpe=1.0, win_rate=0.58, stat_significant=True),
        ]
        rec = compute_allocation(analyses, 50_000, RiskTolerance.MODERATE)
        tickers = [p.ticker for p in rec.positions]
        assert "BAD" not in tickers
        assert len(rec.warnings) > 0  # Should warn about excluded tickers

    def test_all_avoid(self):
        """All AVOID → no positions, full cash."""
        analyses = [
            _make_ticker_analysis("BAD1", sharpe=-0.5, confidence=Confidence.AVOID),
            _make_ticker_analysis("BAD2", sharpe=-0.3, confidence=Confidence.AVOID),
        ]
        rec = compute_allocation(analyses, 50_000, RiskTolerance.MODERATE)
        assert len(rec.positions) == 0
        assert rec.cash_reserve == 50_000
        assert rec.total_invested == 0

    def test_empty_analyses(self):
        """Empty input → no positions."""
        rec = compute_allocation([], 50_000, RiskTolerance.MODERATE)
        assert len(rec.positions) == 0
        assert rec.cash_reserve == 50_000

    def test_position_has_stop_and_target(self):
        """Each position should have stop-loss and take-profit."""
        analyses = [
            _make_ticker_analysis("AAPL", sharpe=1.0, stat_significant=True, atr=3.0),
        ]
        rec = compute_allocation(analyses, 50_000, RiskTolerance.MODERATE)
        assert len(rec.positions) > 0
        for p in rec.positions:
            assert p.stop_loss_price < p.entry_price
            assert p.take_profit_price > p.entry_price
            assert p.shares >= 1
            assert p.dollar_amount > 0

    def test_max_position_cap(self):
        """No position should exceed max_position_pct."""
        analyses = [
            _make_ticker_analysis("AAPL", sharpe=2.0, win_rate=0.65,
                                  stat_significant=True, current_price=10.0),
        ]
        rec = compute_allocation(analyses, 100_000, RiskTolerance.MODERATE)
        max_pct = RISK_PROFILES[RiskTolerance.MODERATE]["max_position"]
        for p in rec.positions:
            # Allow some tolerance for rounding
            assert p.weight_pct <= max_pct + 0.05

    def test_total_invested_within_capital(self):
        """Total invested should never exceed capital."""
        analyses = [
            _make_ticker_analysis(f"T{i}", sharpe=0.8 + i * 0.1,
                                  stat_significant=True, current_price=50.0)
            for i in range(5)
        ]
        rec = compute_allocation(analyses, 100_000, RiskTolerance.AGGRESSIVE)
        assert rec.total_invested <= rec.capital


class TestBuildRationale:
    def test_strong_ticker(self):
        a = _make_ticker_analysis(sharpe=1.2, win_rate=0.60, stat_significant=True, profit_factor=2.0)
        rationale = _build_rationale(a)
        assert "strong" in rationale.lower() or "Sharpe" in rationale
        assert "significant" in rationale.lower()

    def test_weak_ticker(self):
        a = _make_ticker_analysis(sharpe=0.2, win_rate=0.48, stat_significant=False, profit_factor=0.9)
        rationale = _build_rationale(a)
        assert isinstance(rationale, str)
        assert len(rationale) > 0


class TestRiskProfiles:
    def test_all_profiles_exist(self):
        """All risk tolerance levels should have profiles."""
        for rt in RiskTolerance:
            assert rt in RISK_PROFILES
            profile = RISK_PROFILES[rt]
            assert "kelly_mult" in profile
            assert "max_position" in profile
            assert "cash_reserve" in profile

    def test_conservative_is_safest(self):
        """Conservative should have lowest exposure."""
        cons = RISK_PROFILES[RiskTolerance.CONSERVATIVE]
        agg = RISK_PROFILES[RiskTolerance.AGGRESSIVE]
        assert cons["kelly_mult"] < agg["kelly_mult"]
        assert cons["max_position"] < agg["max_position"]
        assert cons["cash_reserve"] > agg["cash_reserve"]
