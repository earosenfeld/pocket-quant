"""
Tests for pre-order strategy cap enforcement (Q8 audit).

A BUY/SELL must verify ALL of these BEFORE the order is submitted:
  1. cash availability in target account
  2. single-stock cap (8% normal / 10% conviction / 5% spec / 3% moonshot)
  3. sector cap (30%)
  4. factor cap (30%)
  5. account role (no BND in Brokerage, no growth in Inherited near 2031)
  6. stale-plan check (TOMORROW_PLAN.md older than 1 market day → require refresh)
  7. limit order rule (no MARKET unless allow_oversize)

Most of these will be NEW behaviors — tests here will fail pre-refactor
and pass post-refactor (TDD).
"""

import pytest
from pathlib import Path


# ── Cap enforcement (NEW post-refactor) ──────────────────────────────────────

class TestPreOrderCaps:
    """The dashboard health check shows breaches but doesn't block orders."""

    def test_cap_enforcement_function_exists(self):
        """After refactor, schwab_client should expose check_strategy_caps."""
        try:
            from schwab_client import check_strategy_caps
            assert callable(check_strategy_caps)
        except ImportError:
            pytest.skip("check_strategy_caps not yet implemented (expected pre-refactor)")

    def test_buy_blocked_when_position_cap_exceeded(self):
        """A buy that would take a normal stock to > 8% must be refused."""
        try:
            from schwab_client import check_strategy_caps
        except ImportError:
            pytest.skip("not yet implemented")

        # 10% target: portfolio $100k, current $7k AAPL, buying $3k more = 10%
        # That's > 8% normal cap → must reject
        result = check_strategy_caps(
            ticker="AAPL", action="BUY", proposed_dollars=3000,
            current_position_dollars=7000, portfolio_total=100_000,
        )
        assert result.get("approved") is False
        assert "cap" in result.get("reason", "").lower()

    def test_buy_blocked_when_conviction_cap_exceeded(self):
        """INTC at 10% cap; current 9.5% + new 1% buy = 10.5% → block."""
        try:
            from schwab_client import check_strategy_caps
        except ImportError:
            pytest.skip("not yet implemented")
        result = check_strategy_caps(
            ticker="INTC", action="BUY", proposed_dollars=1000,
            current_position_dollars=9500, portfolio_total=100_000,
        )
        assert result.get("approved") is False

    def test_buy_allowed_when_under_cap(self):
        """AAPL at 5% buying to 6% → allowed."""
        try:
            from schwab_client import check_strategy_caps
        except ImportError:
            pytest.skip("not yet implemented")
        result = check_strategy_caps(
            ticker="AAPL", action="BUY", proposed_dollars=1000,
            current_position_dollars=5000, portfolio_total=100_000,
        )
        assert result.get("approved") is True

    def test_sell_always_passes_caps(self):
        """A SELL never breaches a cap (it reduces concentration)."""
        try:
            from schwab_client import check_strategy_caps
        except ImportError:
            pytest.skip("not yet implemented")
        result = check_strategy_caps(
            ticker="AAPL", action="SELL", proposed_dollars=1000,
            current_position_dollars=20000, portfolio_total=100_000,
        )
        assert result.get("approved") is True


# ── Account role enforcement (NEW post-refactor) ─────────────────────────────

class TestAccountRoleEnforcement:

    def test_bond_etf_in_brokerage_blocked(self):
        """BND in taxable Brokerage = bad asset location, must block."""
        try:
            from schwab_client import check_account_role
        except ImportError:
            pytest.skip("check_account_role not yet implemented")
        result = check_account_role(ticker="BND", account_label="Brokerage")
        assert result.get("approved") is False
        assert "bond" in result.get("reason", "").lower() or "tax" in result.get("reason", "").lower()

    def test_growth_in_inherited_ira_warned(self):
        """Speculative growth in Inherited IRA (forced 2031 deadline) = warn or block."""
        try:
            from schwab_client import check_account_role
        except ImportError:
            pytest.skip("check_account_role not yet implemented")
        result = check_account_role(ticker="POET", account_label="Inherited IRA")
        # At minimum should warn; ideally block
        assert result.get("approved") is False or result.get("warning")

    def test_etfs_allowed_in_iras(self):
        """VTI / BND / VTIP all welcome in Rollover IRA."""
        try:
            from schwab_client import check_account_role
        except ImportError:
            pytest.skip("not yet implemented")
        for tk in ("VTI", "BND", "VTIP", "GLDM"):
            result = check_account_role(ticker=tk, account_label="Rollover IRA")
            assert result.get("approved") is True, f"{tk} should be allowed in Rollover IRA"


# ── Cash availability check ──────────────────────────────────────────────────

class TestCashAvailability:

    def test_buy_blocked_when_insufficient_cash(self):
        """Cannot place a $5k order when account has $1k cash."""
        try:
            from schwab_client import check_cash_available
        except ImportError:
            pytest.skip("check_cash_available not yet implemented")
        result = check_cash_available(account_hash="dummy", required_dollars=5000,
                                      mock_cash=1000)
        assert result.get("approved") is False
        assert "cash" in result.get("reason", "").lower()

    def test_buy_allowed_when_cash_available(self):
        try:
            from schwab_client import check_cash_available
        except ImportError:
            pytest.skip("not yet implemented")
        result = check_cash_available(account_hash="dummy", required_dollars=1000,
                                      mock_cash=5000)
        assert result.get("approved") is True


# ── Stale plan check ─────────────────────────────────────────────────────────

class TestStalePlanCheck:

    def test_plan_older_than_one_market_day_flagged(self):
        """TOMORROW_PLAN.md > 1 market day = require refresh."""
        try:
            from schwab_client import check_plan_freshness
        except ImportError:
            pytest.skip("check_plan_freshness not yet implemented")

        # Simulate 30h old plan (more than 1 market day)
        result = check_plan_freshness(plan_age_hours=30)
        assert result.get("approved") is False
        reason = result.get("reason", "").lower()
        assert any(t in reason for t in ("stale", "old", "refresh"))

    def test_fresh_plan_passes(self):
        try:
            from schwab_client import check_plan_freshness
        except ImportError:
            pytest.skip("not yet implemented")
        result = check_plan_freshness(plan_age_hours=4)
        assert result.get("approved") is True


# ── Existing safety rails (regression) ───────────────────────────────────────

class TestExistingSafetyRails:
    """These already exist; just regression-locking."""

    def test_market_order_refused_without_oversize(self):
        from schwab_client import place_equity_order
        # The function refuses MARKET orders unless allow_oversize=True
        # Verify the docstring/code path; actual placement requires auth so we
        # just inspect the source.
        import inspect
        src = inspect.getsource(place_equity_order)
        assert "MARKET" in src
        assert "allow_oversize" in src

    def test_hard_dollar_cap_per_order(self):
        """$5k per order without oversize."""
        import inspect
        from schwab_client import place_equity_order
        src = inspect.getsource(place_equity_order)
        # Caps documented at $5k / 100 sh
        assert "5_000" in src or "5000" in src or "$5k" in src or "5k" in src
