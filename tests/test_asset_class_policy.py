"""
Tests for asset_class_policy.py — the ETF/stock split layer.

These tests verify the policy module BEFORE it's wired into runner.py,
so that wiring it doesn't introduce regressions.
"""

import pytest
from asset_class_policy import (
    is_etf,
    _ETF_SET,
    equity_deployment_multiplier,
    hedge_deployment_multiplier,
    near_high_penalty,
)


# ── ETF classification ───────────────────────────────────────────────────────

class TestETFClassification:
    """Q5 audit: ETFs vs single stocks must be routed differently."""

    def test_broad_market_etfs_classified(self):
        for tk in ("VTI", "VOO", "SPY", "QQQ"):
            assert is_etf(tk), f"{tk} should classify as ETF"

    def test_bond_etfs_classified(self):
        for tk in ("BND", "TLT", "BIL", "VTIP", "AGG"):
            assert is_etf(tk), f"{tk} should classify as ETF"

    def test_hedge_etfs_classified(self):
        for tk in ("GLDM", "GLD", "EDV", "USMV"):
            assert is_etf(tk), f"{tk} should classify as ETF"

    def test_sector_etfs_classified(self):
        for tk in ("XLE", "XLU", "XLP", "XLV", "XLK"):
            assert is_etf(tk), f"{tk} should classify as ETF"

    def test_individual_stocks_not_etfs(self):
        for tk in ("AAPL", "MSFT", "GOOGL", "NVDA", "INTC", "POET", "BABA"):
            assert not is_etf(tk), f"{tk} is a stock, not an ETF"

    def test_case_insensitive(self):
        assert is_etf("vti") == is_etf("VTI") == True
        assert is_etf("aapl") == is_etf("AAPL") == False


# ── Crash-score sizing multipliers ───────────────────────────────────────────

class TestCrashSizingMultipliers:
    """Sizing scales smoothly with crash regime (replaces binary thresholds)."""

    def test_equity_multiplier_low_crash_aggressive(self):
        assert equity_deployment_multiplier(20) == 1.25

    def test_equity_multiplier_moderate_crash_normal(self):
        assert equity_deployment_multiplier(40) == 1.0
        assert equity_deployment_multiplier(45) == 1.0

    def test_equity_multiplier_elevated_starter_only(self):
        assert equity_deployment_multiplier(55) == 0.4
        assert equity_deployment_multiplier(64) == 0.4

    def test_equity_multiplier_high_minimal(self):
        assert equity_deployment_multiplier(70) == 0.15

    def test_equity_multiplier_critical_zero(self):
        assert equity_deployment_multiplier(75) == 0.0
        assert equity_deployment_multiplier(80) == 0.0

    def test_hedge_multiplier_inverts(self):
        # Hedges should grow with crash risk, opposite of equity
        assert hedge_deployment_multiplier(20) < hedge_deployment_multiplier(45)
        assert hedge_deployment_multiplier(45) < hedge_deployment_multiplier(60)
        assert hedge_deployment_multiplier(60) < hedge_deployment_multiplier(75)

    def test_multipliers_are_complementary(self):
        # At score 50 (boundary), equity = 1.0, hedge = 1.0 (balanced)
        assert equity_deployment_multiplier(45) == 1.0
        assert hedge_deployment_multiplier(45) == 1.0


# ── Near-high penalty ────────────────────────────────────────────────────────

class TestNearHighPenalty:
    """Don't lump-sum at all-time highs in elevated crash regimes."""

    def test_no_penalty_when_far_from_high(self):
        # 80% of 52w high, low crash
        mult, reason = near_high_penalty(price=80, w52_high=100, rsi=45, crash_score=30)
        assert mult >= 0.8

    def test_penalty_at_ath_high_crash(self):
        # At 52w high in elevated crash regime
        mult, reason = near_high_penalty(price=100, w52_high=100, rsi=72, crash_score=60)
        assert mult < 1.0
        assert "high" in reason.lower() or "ath" in reason.lower() or "rsi" in reason.lower()
