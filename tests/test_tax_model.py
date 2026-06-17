"""
Tests for tax_model.py — federal + state + NIIT + collectibles + wash sale +
TLH scoring + backtest tax-drag aggregation.

Per audit Q14. These tests prove the math, not the strategy.
"""

from datetime import date, timedelta
import pytest

from tax_model import (
    TaxProfile, calculate_sell_tax, calculate_dividend_tax,
    calculate_bond_interest_tax, detect_wash_sale,
    score_tlh_candidate, estimate_backtest_tax_drag,
    _effective_ltcg_rate, _effective_stcg_rate, _effective_state_rate,
    _niit_applies, NIIT_RATE, COLLECTIBLES_LTCG_MAX,
)


# ── Tax profile + brackets ──────────────────────────────────────────────────

class TestBrackets:

    def test_low_income_single_zero_ltcg(self):
        p = TaxProfile(filing_status="single", estimated_agi=40_000)
        assert _effective_ltcg_rate(p) == 0.00

    def test_mid_income_single_15pct_ltcg(self):
        p = TaxProfile(filing_status="single", estimated_agi=200_000)
        assert _effective_ltcg_rate(p) == 0.15

    def test_high_income_single_20pct_ltcg(self):
        p = TaxProfile(filing_status="single", estimated_agi=600_000)
        assert _effective_ltcg_rate(p) == 0.20

    def test_mfj_brackets_higher_than_single(self):
        p_mfj = TaxProfile(filing_status="mfj", estimated_agi=70_000)
        p_single = TaxProfile(filing_status="single", estimated_agi=70_000)
        assert _effective_ltcg_rate(p_mfj) <= _effective_ltcg_rate(p_single)

    def test_niit_applies_above_threshold(self):
        p = TaxProfile(filing_status="single", estimated_agi=300_000)
        assert _niit_applies(p) is True
        p_low = TaxProfile(filing_status="single", estimated_agi=150_000)
        assert _niit_applies(p_low) is False

    def test_state_rate_zero_for_non_ca(self):
        p = TaxProfile(state="TX", estimated_agi=200_000)
        assert _effective_state_rate(p) == 0.0

    def test_state_rate_ca_progressive(self):
        p_low = TaxProfile(state="CA", estimated_agi=50_000)
        p_high = TaxProfile(state="CA", estimated_agi=500_000)
        assert _effective_state_rate(p_low) < _effective_state_rate(p_high)


# ── Sell-tax calculation ────────────────────────────────────────────────────

class TestSellTax:

    def test_long_term_gain_at_15pct(self):
        # CA single $200k AGI + $10k LTCG → 15% fed + 9.3% state, no NIIT (AGI not > $200k)
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        calc = calculate_sell_tax("AAPL", shares=100, sell_price=200,
                                  cost_basis_per_share=100, holding_period_days=400,
                                  profile=p)
        assert calc.gain_loss == 10_000
        assert calc.holding_term == "LONG_TERM"
        assert calc.federal_rate == 0.15
        # Federal 15% + state 9.3% = $2430 (NIIT does not apply at exactly threshold)
        assert 2300 < calc.total_tax < 2500

    def test_long_term_gain_with_niit_above_threshold(self):
        # AGI $250k single → NIIT applies
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=250_000)
        calc = calculate_sell_tax("AAPL", shares=100, sell_price=200,
                                  cost_basis_per_share=100, holding_period_days=400,
                                  profile=p)
        assert calc.niit_rate == 0.038
        # Federal 15% + state ~9.3% + NIIT 3.8% ≈ 28% on $10k
        assert 2700 < calc.total_tax < 3000

    def test_short_term_gain_taxed_as_ordinary(self):
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        calc = calculate_sell_tax("AAPL", shares=100, sell_price=200,
                                  cost_basis_per_share=100, holding_period_days=200,
                                  profile=p)
        assert calc.holding_term == "SHORT_TERM"
        # Ordinary rate at $200k AGI = 32% federal
        assert calc.federal_rate >= 0.24
        # Federal alone ≥ ordinary marginal
        assert calc.federal_tax >= 2400

    def test_loss_has_no_positive_tax(self):
        p = TaxProfile()
        calc = calculate_sell_tax("PYPL", shares=10, sell_price=46,
                                  cost_basis_per_share=66, holding_period_days=400,
                                  profile=p)
        assert calc.gain_loss < 0
        assert calc.total_tax == 0
        assert "harvest" in " ".join(calc.notes).lower()

    def test_gold_etf_collectibles_28pct_cap(self):
        # IRS rule: collectibles taxed at LOWER of (ordinary, 28%).
        # High-income filer (AGI $600k single) is in 35% ordinary bracket,
        # so collectibles cap binds → 28% federal rate.
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=600_000)
        calc = calculate_sell_tax("GLDM", shares=30, sell_price=93,
                                  cost_basis_per_share=80, holding_period_days=400,
                                  profile=p)
        assert calc.asset_class == "GOLD"
        assert calc.federal_rate == COLLECTIBLES_LTCG_MAX    # 28% cap binds
        # Should be HIGHER than the regular 20% LTCG for the same income
        assert calc.federal_rate > 0.20

    def test_gold_etf_low_income_uses_lower_rate(self):
        # Low-income filer pays ordinary (lower than collectibles cap)
        p = TaxProfile(filing_status="single", estimated_agi=40_000)
        calc = calculate_sell_tax("GLDM", shares=10, sell_price=93,
                                  cost_basis_per_share=80, holding_period_days=400,
                                  profile=p)
        assert calc.federal_rate < COLLECTIBLES_LTCG_MAX

    def test_holding_period_boundary_at_365_days(self):
        p = TaxProfile()
        calc_short = calculate_sell_tax("X", 1, 100, 80, 364, p)
        calc_long = calculate_sell_tax("X", 1, 100, 80, 365, p)
        assert calc_short.holding_term == "SHORT_TERM"
        assert calc_long.holding_term == "LONG_TERM"


# ── Dividend & interest ─────────────────────────────────────────────────────

class TestDividendAndInterest:

    def test_qualified_dividend_uses_ltcg_rate(self):
        p = TaxProfile(filing_status="single", estimated_agi=200_000)
        calc = calculate_dividend_tax("KO", 1000, qualified=True, profile=p)
        assert calc.federal_rate == 0.15

    def test_non_qualified_dividend_uses_ordinary(self):
        p = TaxProfile(filing_status="single", estimated_agi=200_000)
        calc = calculate_dividend_tax("XYZ", 1000, qualified=False, profile=p)
        assert calc.federal_rate >= 0.24

    def test_treasury_bond_interest_state_exempt(self):
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        calc = calculate_bond_interest_tax("BIL", 500, profile=p)
        assert calc.state_rate == 0.0    # Treasury exempt from state
        assert calc.federal_rate > 0

    def test_corporate_bond_interest_state_taxed(self):
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        calc = calculate_bond_interest_tax("LQD", 500, profile=p)
        assert calc.state_rate > 0


# ── Wash sale ───────────────────────────────────────────────────────────────

class TestWashSale:

    def test_no_wash_when_no_recent_buys(self):
        result = detect_wash_sale(
            ticker="AAPL", sell_date=date(2026, 5, 8), buy_history=[],
        )
        assert result["is_wash_sale"] is False

    def test_wash_sale_detected_within_30_days_after(self):
        result = detect_wash_sale(
            ticker="AAPL", sell_date=date(2026, 5, 8),
            buy_history=[("AAPL", date(2026, 5, 20))],    # 12 days after
        )
        assert result["is_wash_sale"] is True
        assert len(result["matching_buys"]) == 1

    def test_wash_sale_detected_within_30_days_before(self):
        result = detect_wash_sale(
            ticker="AAPL", sell_date=date(2026, 5, 8),
            buy_history=[("AAPL", date(2026, 4, 20))],    # 18 days before
        )
        assert result["is_wash_sale"] is True

    def test_no_wash_sale_outside_30_day_window(self):
        result = detect_wash_sale(
            ticker="AAPL", sell_date=date(2026, 5, 8),
            buy_history=[("AAPL", date(2026, 6, 15))],    # 38 days after
        )
        assert result["is_wash_sale"] is False

    def test_different_ticker_not_wash(self):
        result = detect_wash_sale(
            ticker="AAPL", sell_date=date(2026, 5, 8),
            buy_history=[("MSFT", date(2026, 5, 10))],
        )
        assert result["is_wash_sale"] is False


# ── Tax-loss harvest scoring ────────────────────────────────────────────────

class TestTLHScoring:

    def test_position_at_gain_not_harvestable(self):
        p = TaxProfile()
        result = score_tlh_candidate(
            ticker="AAPL", current_price=200, cost_basis_per_share=100,
            shares=10, holding_period_days=400, profile=p,
        )
        assert result["harvestable"] is False

    def test_position_at_loss_is_harvestable(self):
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        result = score_tlh_candidate(
            ticker="PYPL", current_price=46, cost_basis_per_share=66,
            shares=5, holding_period_days=400, profile=p,
        )
        assert result["harvestable"] is True
        assert result["unrealized_loss"] < 0
        assert result["estimated_tax_savings"] > 0
        assert "wash" in result["warning"].lower()

    def test_tlh_savings_scales_with_loss_size(self):
        p = TaxProfile()
        small = score_tlh_candidate("X", 90, 100, 1, 400, p)
        large = score_tlh_candidate("Y", 90, 100, 100, 400, p)
        assert large["estimated_tax_savings"] > small["estimated_tax_savings"]


# ── Backtest tax-drag aggregation ───────────────────────────────────────────

class TestBacktestTaxDrag:

    def test_no_trades_returns_zero(self):
        result = estimate_backtest_tax_drag(trades=[])
        assert result["n_taxable_sells"] == 0
        assert result["estimated_total_tax"] == 0

    def test_single_round_trip_taxed(self):
        trades = [
            {"action": "BUY", "ticker": "AAPL", "shares": 10, "price": 100,
             "dollars": 1000, "date": "2024-01-15"},
            {"action": "SELL", "ticker": "AAPL", "shares": 10, "price": 150,
             "dollars": 1500, "date": "2025-02-01"},     # > 1yr held = LTCG
        ]
        p = TaxProfile(filing_status="single", state="CA", estimated_agi=200_000)
        result = estimate_backtest_tax_drag(trades, p)
        assert result["n_taxable_sells"] == 1
        assert result["n_long_term"] == 1
        assert result["n_short_term"] == 0
        assert result["total_gross_gains"] == 500
        assert result["estimated_total_tax"] > 0

    def test_short_term_taxed_higher_than_long_term(self):
        # ST trade
        st_trades = [
            {"action": "BUY", "ticker": "X", "shares": 10, "price": 100,
             "dollars": 1000, "date": "2024-01-15"},
            {"action": "SELL", "ticker": "X", "shares": 10, "price": 150,
             "dollars": 1500, "date": "2024-04-01"},     # 3 mo = ST
        ]
        # LT trade
        lt_trades = [
            {"action": "BUY", "ticker": "Y", "shares": 10, "price": 100,
             "dollars": 1000, "date": "2024-01-15"},
            {"action": "SELL", "ticker": "Y", "shares": 10, "price": 150,
             "dollars": 1500, "date": "2025-04-01"},     # > 1yr = LT
        ]
        p = TaxProfile(estimated_agi=200_000)
        st_result = estimate_backtest_tax_drag(st_trades, p)
        lt_result = estimate_backtest_tax_drag(lt_trades, p)
        # Same gain, but ST taxed at higher rate
        assert st_result["estimated_total_tax"] > lt_result["estimated_total_tax"]

    def test_losses_offset_gains(self):
        trades = [
            {"action": "BUY", "ticker": "WIN", "shares": 10, "price": 100,
             "dollars": 1000, "date": "2024-01-15"},
            {"action": "SELL", "ticker": "WIN", "shares": 10, "price": 150,
             "dollars": 1500, "date": "2025-04-01"},
            {"action": "BUY", "ticker": "LOSE", "shares": 10, "price": 200,
             "dollars": 2000, "date": "2024-01-15"},
            {"action": "SELL", "ticker": "LOSE", "shares": 10, "price": 150,
             "dollars": 1500, "date": "2025-04-01"},
        ]
        p = TaxProfile(estimated_agi=200_000)
        result = estimate_backtest_tax_drag(trades, p)
        # Net taxable = 500 gain - 500 loss = 0
        assert result["net_taxable_gains"] == 0
        assert result["estimated_total_tax_post_offset"] == 0
