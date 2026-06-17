"""Tests for tax_loss_harvest_candidates and check_wash_sale_risk."""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from cost_basis import (
    TLHCandidate,
    check_wash_sale_risk,
    load_recent_orders,
    tax_loss_harvest_candidates,
)


def _make_universe(ticker, account_key, shares, avg_cost, account_label=None):
    """Build a minimal universe dict with one cost_basis entry."""
    label = account_label or account_key
    return {
        "accounts": {
            account_key: {
                "label": label,
                "current_holdings": [ticker],
            }
        },
        "cost_basis": {
            ticker: {
                "shares": shares,
                "avg_cost": avg_cost,
                "account": account_key,
            }
        },
    }


def _order(symbol, action, days_ago):
    ts = (datetime.now() - timedelta(days=days_ago)).isoformat(timespec="seconds")
    return {"symbol": symbol, "action": action, "timestamp": ts}


# ─── tax_loss_harvest_candidates ────────────────────────────────────────────

class TestTaxLossHarvestCandidates:
    def test_roth_position_excluded(self):
        """Roth IRA positions are NOT candidates even with large losses."""
        universe = _make_universe("AAPL", "roth_ira", shares=10, avg_cost=50.0)
        # $50 cost, $5 current = $450 loss on 10sh = $450 > $200 and ~90% loss
        prices = {"PTON": 5.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == [], "Roth positions should never be TLH candidates"

    def test_taxable_loss_is_candidate(self):
        """Taxable account with -8% / ~$400 loss IS a candidate."""
        # 10 shares @ $50 cost = $500 basis; current $46 → $40 loss on 10sh = $40
        # Need bigger position: 100 shares @ $50 = $5000; at $46 → -$400 loss, -8%
        universe = _make_universe("PYPL", "brokerage", shares=100, avg_cost=50.0)
        prices = {"PYPL": 46.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.ticker == "PYPL"
        assert c.unrealized_loss_pct < -5.0
        assert c.unrealized_loss_dollars < -200.0

    def test_taxable_sofi_invest_included(self):
        """sofi_invest is taxable and should surface candidates."""
        universe = _make_universe("PLTR", "sofi_invest", shares=200, avg_cost=30.0)
        prices = {"PLTR": 25.0}  # -16.7%, $1000 loss
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert len(candidates) == 1
        assert candidates[0].ticker == "PLTR"

    def test_rollover_ira_excluded(self):
        """Traditional/rollover IRA positions are excluded from TLH."""
        universe = _make_universe("MSFT", "rollover_ira", shares=50, avg_cost=200.0)
        prices = {"ILMN": 100.0}  # huge loss
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == []

    def test_inherited_ira_excluded(self):
        universe = _make_universe("EEM", "inherited_ira", shares=100, avg_cost=50.0)
        prices = {"EEM": 30.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == []

    def test_loss_below_threshold_pct_excluded(self):
        """Position with only -2% loss is below the 5% threshold."""
        universe = _make_universe("BAC", "brokerage", shares=1000, avg_cost=40.0)
        prices = {"BAC": 39.2}  # -2%
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == []

    def test_loss_below_min_dollars_excluded(self):
        """Meets pct threshold but absolute loss < $200."""
        # 3 shares @ $50 = $150 basis; at $40 = -$30 loss (just -20% but < $200)
        universe = _make_universe("ZM", "brokerage", shares=3, avg_cost=50.0)
        prices = {"ZM": 40.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == []

    def test_ranked_by_largest_loss_first(self):
        """Candidates are sorted by absolute loss (largest first)."""
        universe = {
            "accounts": {
                "brokerage": {"label": "Brokerage", "current_holdings": ["AAA", "BBB"]},
            },
            "cost_basis": {
                "AAA": {"shares": 10, "avg_cost": 100.0, "account": "brokerage"},  # -$200 loss
                "BBB": {"shares": 100, "avg_cost": 50.0, "account": "brokerage"},  # -$1000 loss
            },
        }
        prices = {"AAA": 80.0, "BBB": 40.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert len(candidates) == 2
        # BBB has larger absolute loss → first
        assert candidates[0].ticker == "BBB"
        assert candidates[1].ticker == "AAA"

    def test_suggested_replacement_for_known_ticker(self):
        universe = _make_universe("PLTR", "brokerage", shares=200, avg_cost=30.0)
        prices = {"PLTR": 25.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates[0].suggested_replacement == "QQQ"

    def test_suggested_replacement_default_for_unknown_ticker(self):
        universe = _make_universe("XYZ", "brokerage", shares=100, avg_cost=50.0)
        prices = {"XYZ": 40.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates[0].suggested_replacement == "IVV"

    def test_winner_position_excluded(self):
        """Positions with gains are never candidates."""
        universe = _make_universe("INTC", "brokerage", shares=100, avg_cost=20.0)
        prices = {"INTC": 25.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates == []

    def test_wash_sale_safe_default_true(self):
        """wash_sale_safe starts True; callers update it via check_wash_sale_risk."""
        universe = _make_universe("NIO", "brokerage", shares=500, avg_cost=10.0)
        prices = {"NIO": 4.0}
        candidates = tax_loss_harvest_candidates(universe, prices)
        assert candidates[0].wash_sale_safe is True


# ─── check_wash_sale_risk ───────────────────────────────────────────────────

class TestCheckWashSaleRisk:
    def test_same_ticker_bought_5_days_ago_is_risk(self):
        orders = [_order("PTON", "BUY", days_ago=5)]
        assert check_wash_sale_risk("PTON", orders) is True

    def test_last_buy_35_days_ago_is_safe(self):
        # The 35-day-old order should be excluded by load_recent_orders (30-day window),
        # leaving an empty list so no wash-sale risk remains.
        old_order = [_order("PTON", "BUY", days_ago=35)]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(old_order, f)
            fpath = f.name
        recent = load_recent_orders(fpath, lookback_days=30)
        assert check_wash_sale_risk("PTON", recent) is False

    def test_sell_order_does_not_trigger(self):
        """A SELL of the same ticker does not trigger wash-sale."""
        orders = [_order("PTON", "SELL", days_ago=5)]
        assert check_wash_sale_risk("PTON", orders) is False

    def test_different_ticker_is_safe(self):
        orders = [_order("NVDA", "BUY", days_ago=5)]
        assert check_wash_sale_risk("PTON", orders) is False

    def test_empty_orders_is_safe(self):
        assert check_wash_sale_risk("SPY", []) is False

    def test_spy_substantially_identical_to_ivv(self):
        """Buying IVV when you hold SPY loss triggers wash-sale."""
        orders = [_order("IVV", "BUY", days_ago=10)]
        assert check_wash_sale_risk("SPY", orders) is True

    def test_ivv_substantially_identical_to_spy(self):
        orders = [_order("SPY", "BUY", days_ago=10)]
        assert check_wash_sale_risk("IVV", orders) is True

    def test_voo_substantially_identical_to_spy(self):
        orders = [_order("VOO", "BUY", days_ago=10)]
        assert check_wash_sale_risk("SPY", orders) is True

    def test_qqq_substantially_identical_to_qqqm(self):
        orders = [_order("QQQM", "BUY", days_ago=10)]
        assert check_wash_sale_risk("QQQ", orders) is True

    def test_spy_not_identical_to_qqq(self):
        """SPY and QQQ are different groups — not substantially identical."""
        orders = [_order("QQQ", "BUY", days_ago=5)]
        assert check_wash_sale_risk("SPY", orders) is False

    def test_case_insensitive(self):
        orders = [_order("pton", "buy", days_ago=5)]
        assert check_wash_sale_risk("PTON", orders) is True


# ─── load_recent_orders ──────────────────────────────────────────────────────

class TestLoadRecentOrders:
    def test_returns_empty_for_missing_file(self):
        result = load_recent_orders("/nonexistent/path/order_history.json")
        assert result == []

    def test_filters_to_lookback_window(self):
        orders = [
            {"symbol": "F", "action": "BUY", "timestamp": (datetime.now() - timedelta(days=5)).isoformat()},
            {"symbol": "G", "action": "BUY", "timestamp": (datetime.now() - timedelta(days=35)).isoformat()},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(orders, f)
            fpath = f.name
        result = load_recent_orders(fpath, lookback_days=30)
        assert len(result) == 1
        assert result[0]["symbol"] == "F"

    def test_returns_empty_for_malformed_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not json")
            fpath = f.name
        result = load_recent_orders(fpath)
        assert result == []
