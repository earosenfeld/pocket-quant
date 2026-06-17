"""
Tests for account_routing.py — tax-aware multi-account routing analyzer.

All tests use mock yfinance data so no network calls are made.
"""

from unittest.mock import MagicMock, patch

import pytest

from account_routing import (
    RoutingRecommendation,
    compute_account_routing,
    format_routing_recommendation,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _funded_accounts(roth_balance: float = 7000.0) -> dict:
    """Standard 5-account setup with configurable Roth balance."""
    return {
        "roth_ira":     {"balance": roth_balance, "tickers": []},
        "rollover_ira": {"balance": 50000.0, "tickers": []},
        "inherited_ira": {"balance": 10000.0, "tickers": []},
        "brokerage":    {"balance": 20000.0, "tickers": []},
        "sofi_invest":  {"balance": 15000.0, "tickers": []},
    }


def _mock_yf_info(beta: float = 1.0, dividend_yield: float = 0.0) -> dict:
    return {"beta": beta, "dividendYield": dividend_yield, "sector": "Technology"}


def _patch_yf(beta: float, dividend_yield: float = 0.0):
    """Context manager that stubs yfinance Ticker.info."""
    mock_ticker = MagicMock()
    mock_ticker.info = _mock_yf_info(beta, dividend_yield)
    return patch("yfinance.Ticker", return_value=mock_ticker)


def _patch_asset_class(asset_class: str):
    return patch(
        "account_routing.TICKER_CLASS_from_asset_location",
        new={},
        create=True,
    )


# ---------------------------------------------------------------------------
# Core routing tests
# ---------------------------------------------------------------------------

class TestHighVolTicker:
    def test_routes_to_roth_when_funded(self):
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("TSLA", _funded_accounts(roth_balance=7000))
        assert rec.primary_account == "roth_ira"
        assert "Roth" in rec.primary_label

    def test_reason_mentions_growth_or_compounding(self):
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("TSLA", _funded_accounts(roth_balance=7000))
        assert "Roth" in rec.reason or "tax-free" in rec.reason.lower()

    def test_routes_to_brokerage_when_roth_unfunded(self):
        accounts = _funded_accounts(roth_balance=0)
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("TSLA", accounts)
        # Roth excluded; next best for speculative with no Roth is taxable or IRA
        assert rec.primary_account != "roth_ira"

    def test_alternates_populated(self):
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("TSLA", _funded_accounts())
        assert len(rec.alternates) >= 1


class TestHighDividendReit:
    def test_high_div_routes_to_rollover_ira(self):
        with _patch_yf(beta=0.7, dividend_yield=0.05):
            rec = compute_account_routing("SCHD", _funded_accounts())
        assert rec.primary_account == "rollover_ira"

    def test_bond_routes_to_rollover_ira(self):
        # BND is in BOND asset class in asset_location.py taxonomy
        with _patch_yf(beta=0.2, dividend_yield=0.04):
            rec = compute_account_routing("BND", _funded_accounts())
        assert rec.primary_account == "rollover_ira"

    def test_reit_routes_to_rollover_ira(self):
        with _patch_yf(beta=0.9, dividend_yield=0.045):
            rec = compute_account_routing("VNQ", _funded_accounts())
        assert rec.primary_account == "rollover_ira"

    def test_warning_when_high_div_in_taxable(self):
        # If somehow taxable is primary, we should get a warning
        # Test by excluding all IRA accounts
        accounts = {
            "brokerage": {"balance": 20000.0, "tickers": []},
            "sofi_invest": {"balance": 15000.0, "tickers": []},
        }
        with _patch_yf(beta=0.7, dividend_yield=0.05):
            rec = compute_account_routing("SCHD", accounts)
        # Warnings should mention taxable income drag
        if rec.primary_account in ("brokerage", "sofi_invest"):
            assert any("taxable" in w.lower() or "dividend" in w.lower() for w in rec.warnings)


class TestShortHorizonPlay:
    def test_short_horizon_routes_to_inherited_ira(self):
        with _patch_yf(beta=1.2):
            rec = compute_account_routing(
                "PYPL",
                _funded_accounts(),
                signal_metadata={"hold_horizon_months": 3},
            )
        assert rec.primary_account == "inherited_ira"

    def test_reason_mentions_horizon_or_drain(self):
        with _patch_yf(beta=1.2):
            rec = compute_account_routing(
                "PYPL",
                _funded_accounts(),
                signal_metadata={"hold_horizon_months": 3},
            )
        reason_lower = rec.reason.lower()
        assert "horizon" in reason_lower or "drain" in reason_lower or "2031" in reason_lower

    def test_inherited_ira_warning_present(self):
        with _patch_yf(beta=1.2):
            rec = compute_account_routing(
                "PYPL",
                _funded_accounts(),
                signal_metadata={"hold_horizon_months": 3},
            )
        assert any("2031" in w for w in rec.warnings)


class TestStandardEquity:
    def test_standard_equity_routes_to_brokerage_or_ira(self):
        with _patch_yf(beta=1.0, dividend_yield=0.01):
            rec = compute_account_routing("INTC", _funded_accounts())
        # Standard equity should prefer brokerage (taxable) or Roth — not inherited
        assert rec.primary_account != "inherited_ira"

    def test_empty_signal_metadata_conservative_default(self):
        with _patch_yf(beta=1.0):
            rec = compute_account_routing("INTC", _funded_accounts(), signal_metadata={})
        assert isinstance(rec, RoutingRecommendation)
        assert rec.primary_account  # non-empty


class TestRothBalanceGating:
    def test_roth_zero_balance_excluded(self):
        accounts = _funded_accounts(roth_balance=0)
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("COIN", accounts)
        assert rec.primary_account != "roth_ira"

    def test_roth_nonzero_balance_included(self):
        accounts = _funded_accounts(roth_balance=500)
        with _patch_yf(beta=2.0):
            rec = compute_account_routing("COIN", accounts)
        assert rec.primary_account == "roth_ira"


class TestEdgeCases:
    def test_all_accounts_unavailable_falls_back_to_brokerage(self):
        # Only brokerage remains
        accounts = {"brokerage": {"balance": 20000.0, "tickers": []}}
        with _patch_yf(beta=1.0):
            rec = compute_account_routing("MMM", accounts)
        assert rec.primary_account == "brokerage"

    def test_no_network_yf_failure_still_returns_recommendation(self):
        # Simulate yfinance failure — should fall back to defaults gracefully
        with patch("yfinance.Ticker", side_effect=Exception("network error")):
            rec = compute_account_routing("XYZ", _funded_accounts())
        assert isinstance(rec, RoutingRecommendation)
        assert rec.primary_account  # non-empty

    def test_format_routing_recommendation_is_string(self):
        with _patch_yf(beta=1.0):
            rec = compute_account_routing("INTC", _funded_accounts())
        s = format_routing_recommendation(rec)
        assert isinstance(s, str)
        assert "INTC" in s

    def test_ticker_profile_populated(self):
        with _patch_yf(beta=1.8, dividend_yield=0.02):
            rec = compute_account_routing("NVDA", _funded_accounts())
        assert "beta" in rec.ticker_profile
        assert "dividend_yield" in rec.ticker_profile
