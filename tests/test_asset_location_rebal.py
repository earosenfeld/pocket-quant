"""Tests for compute_rebalance_actions in asset_location.py."""

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from asset_location import compute_rebalance_actions, load_rebalance_actions


# ── Helpers ───────────────────────────────────────────────────────────────────

def _base_universe(
    ticker: str = "PLTR",
    source_acct: str = "brokerage",
    target_capital: float = 7000.0,
    shares: float = 10.0,
    avg_cost: float = 50.0,
    purchase_date: str | None = None,
    asset_class_ticker: str | None = None,
) -> dict:
    """Build a minimal universe dict for a single mislocated HIGH_GROWTH ticker."""
    # PLTR is HIGH_GROWTH → ROTH_OPTIMAL; in brokerage (TAXABLE) = WRONG
    used_ticker = asset_class_ticker or ticker
    return {
        "accounts": {
            source_acct: {
                "label": f"Brokerage ({source_acct})",
                "capital": 20000,
                "current_holdings": [ticker],
            },
            "roth_ira": {
                "label": "Roth IRA",
                "capital": target_capital,
                "current_holdings": [],
            },
        },
        "cost_basis": {
            ticker: {
                "shares": shares,
                "avg_cost": avg_cost,
                "account": source_acct,
                **({"purchase_date": purchase_date} if purchase_date else {}),
            }
        },
    }


# ── Test cases ────────────────────────────────────────────────────────────────

class TestRedirectFutureBuys:
    def test_no_target_capital_gives_redirect(self, tmp_path, monkeypatch):
        """Misaligned position with $0 in target account → REDIRECT_FUTURE_BUYS."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = _base_universe(target_capital=0.0)
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        assert len(actions) == 1
        assert actions[0]["action_type"] == "REDIRECT_FUTURE_BUYS"
        assert actions[0]["ticker"] == "PLTR"
        assert actions[0]["shares"] is None

    def test_ira_source_gives_redirect(self, tmp_path, monkeypatch):
        """Position in wrong IRA type (not taxable) → always REDIRECT_FUTURE_BUYS."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        # PLTR in rollover_ira (TRAD_IRA) — ROTH_OPTIMAL but not taxable source
        universe = {
            "accounts": {
                "rollover_ira": {
                    "label": "Rollover IRA",
                    "capital": 50000,
                    "current_holdings": ["PLTR"],
                },
                "roth_ira": {
                    "label": "Roth IRA",
                    "capital": 7000,
                    "current_holdings": [],
                },
            },
            "cost_basis": {
                "PLTR": {"shares": 5.0, "avg_cost": 50.0, "account": "rollover_ira"}
            },
        }
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})
        assert len(actions) == 1
        assert actions[0]["action_type"] == "REDIRECT_FUTURE_BUYS"


class TestPartialTransfer:
    def test_cash_in_target_with_gain_gives_transfer(self, tmp_path, monkeypatch):
        """Misaligned position with cash in target and a gain → PARTIAL_TRANSFER."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=400)).isoformat()  # LT
        universe = _base_universe(avg_cost=50.0, target_capital=7000.0, purchase_date=purchase)
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        assert len(actions) == 1
        a = actions[0]
        assert a["action_type"] == "PARTIAL_TRANSFER"
        assert a["ticker"] == "PLTR"
        assert a["shares"] is not None and a["shares"] > 0
        assert a["wash_sale_safe"] is True

    def test_suggested_shares_capped_by_budget(self, tmp_path, monkeypatch):
        """Suggested shares should not exceed monthly_budget / price."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        # 100 shares at $100 each; monthly_budget=$2000 → max 20 shares
        universe = _base_universe(shares=100.0, avg_cost=50.0, target_capital=7000.0)
        actions = compute_rebalance_actions(
            universe, current_prices={"PLTR": 100.0}, monthly_budget=2000.0
        )

        a = actions[0]
        assert a["action_type"] == "PARTIAL_TRANSFER"
        assert a["shares"] <= 20.0 + 1e-6  # allow small float rounding

    def test_suggested_shares_all_when_small_position(self, tmp_path, monkeypatch):
        """Small position (< budget) → suggest all shares."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        # 5 shares at $100 = $500 total; budget=$2000 → suggest all 5
        universe = _base_universe(shares=5.0, avg_cost=50.0, target_capital=7000.0)
        actions = compute_rebalance_actions(
            universe, current_prices={"PLTR": 100.0}, monthly_budget=2000.0
        )

        a = actions[0]
        assert a["action_type"] == "PARTIAL_TRANSFER"
        assert a["shares"] == pytest.approx(5.0, abs=0.01)


class TestWashSale:
    def test_recent_buy_in_orders_flags_wash_sale(self, tmp_path, monkeypatch):
        """Position bought recently (in recent_orders) + selling at loss → wash_sale_safe=False."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=5)).isoformat()
        universe = _base_universe(avg_cost=150.0, target_capital=7000.0, purchase_date=purchase)

        recent_orders = [
            {
                "symbol": "PLTR",
                "action": "BUY",
                "timestamp": (date.today() - timedelta(days=5)).isoformat() + "T10:00:00",
            }
        ]
        actions = compute_rebalance_actions(
            universe, current_prices={"PLTR": 100.0}, recent_orders=recent_orders
        )

        assert len(actions) == 1
        a = actions[0]
        assert a["wash_sale_safe"] is False
        # Should downgrade to REDIRECT since wash-sale is risky
        assert a["action_type"] == "REDIRECT_FUTURE_BUYS"

    def test_purchase_date_within_30d_flags_wash_sale_on_loss(self, tmp_path, monkeypatch):
        """Position bought 5 days ago (via purchase_date) + at a loss → wash_sale_safe=False."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=5)).isoformat()
        # Selling at a loss: cost=150, price=100 → unrealized_pl = -500
        universe = _base_universe(avg_cost=150.0, target_capital=7000.0, purchase_date=purchase)
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        assert len(actions) == 1
        a = actions[0]
        assert a["wash_sale_safe"] is False

    def test_recent_buy_gain_position_still_safe(self, tmp_path, monkeypatch):
        """Recently bought position that is a GAIN → no wash-sale concern, still PARTIAL_TRANSFER."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=5)).isoformat()
        # Selling at a GAIN (cost=50, price=100): wash-sale only applies to losses
        universe = _base_universe(avg_cost=50.0, target_capital=7000.0, purchase_date=purchase)
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        assert len(actions) == 1
        a = actions[0]
        assert a["wash_sale_safe"] is True
        assert a["action_type"] == "PARTIAL_TRANSFER"


class TestTaxImpact:
    def test_short_term_gain_uses_st_rate(self, tmp_path, monkeypatch):
        """ST gain (held < 1yr) → estimated_tax_impact_dollars uses 35% rate."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=100)).isoformat()  # SHORT_TERM
        universe = _base_universe(
            shares=10.0, avg_cost=50.0, target_capital=7000.0, purchase_date=purchase
        )
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        a = actions[0]
        assert a["holding_period"] == "SHORT_TERM"
        # unrealized_pl = (100-50) * 10 = 500; ST tax = 500 * 0.35 = 175
        assert a["estimated_tax_impact_dollars"] == pytest.approx(175.0, abs=1.0)
        assert "ST" in a["notes"]

    def test_long_term_gain_uses_lt_rate(self, tmp_path, monkeypatch):
        """LT gain (held > 1yr) → estimated_tax_impact_dollars uses 20% rate."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        purchase = (date.today() - timedelta(days=400)).isoformat()  # LONG_TERM
        universe = _base_universe(
            shares=10.0, avg_cost=50.0, target_capital=7000.0, purchase_date=purchase
        )
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        a = actions[0]
        assert a["holding_period"] == "LONG_TERM"
        # unrealized_pl = 500; LT tax = 500 * 0.20 = 100
        assert a["estimated_tax_impact_dollars"] == pytest.approx(100.0, abs=1.0)
        assert "LT" in a["notes"]

    def test_no_tax_in_ira_source(self, tmp_path, monkeypatch):
        """IRA source position → zero tax impact (no taxable event in IRA)."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = {
            "accounts": {
                "rollover_ira": {
                    "label": "Rollover IRA",
                    "capital": 50000,
                    "current_holdings": ["PLTR"],
                },
                "roth_ira": {
                    "label": "Roth IRA",
                    "capital": 7000,
                    "current_holdings": [],
                },
            },
            "cost_basis": {
                "PLTR": {"shares": 5.0, "avg_cost": 50.0, "account": "rollover_ira"}
            },
        }
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})
        assert len(actions) == 1
        assert actions[0]["estimated_tax_impact_dollars"] == 0.0


class TestProperlyLocatedPositions:
    def test_broad_etf_in_taxable_no_action(self, tmp_path, monkeypatch):
        """BROAD_ETF (OK_TAXABLE) in brokerage → no action returned."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = {
            "accounts": {
                "brokerage": {
                    "label": "Brokerage",
                    "capital": 20000,
                    "current_holdings": ["VTI"],
                },
                "roth_ira": {
                    "label": "Roth IRA",
                    "capital": 7000,
                    "current_holdings": [],
                },
            },
            "cost_basis": {},
        }
        actions = compute_rebalance_actions(universe, current_prices={"VTI": 200.0})
        assert len(actions) == 0

    def test_high_growth_in_roth_no_action(self, tmp_path, monkeypatch):
        """HIGH_GROWTH asset correctly in Roth IRA → no action."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = {
            "accounts": {
                "roth_ira": {
                    "label": "Roth IRA",
                    "capital": 7000,
                    "current_holdings": ["PLTR"],
                },
            },
            "cost_basis": {},
        }
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})
        assert len(actions) == 0

    def test_bond_in_ira_no_action(self, tmp_path, monkeypatch):
        """BOND (IRA_ONLY) in rollover_ira → no action."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = {
            "accounts": {
                "rollover_ira": {
                    "label": "Rollover IRA",
                    "capital": 50000,
                    "current_holdings": ["BND"],
                },
            },
            "cost_basis": {},
        }
        actions = compute_rebalance_actions(universe, current_prices={"BND": 75.0})
        assert len(actions) == 0


class TestSorting:
    def test_sorted_by_alpha_descending(self, tmp_path, monkeypatch):
        """Actions sorted by alpha_estimate_per_year_dollars high → low."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        # PLTR (HIGH_GROWTH, drag=1.2%) with larger position → higher alpha
        # BND (BOND, drag=1.5%) with small position → lower alpha
        universe = {
            "accounts": {
                "brokerage": {
                    "label": "Brokerage",
                    "capital": 30000,
                    "current_holdings": ["PLTR", "BND"],
                },
                "roth_ira": {
                    "label": "Roth IRA",
                    "capital": 7000,
                    "current_holdings": [],
                },
                "rollover_ira": {
                    "label": "Rollover IRA",
                    "capital": 50000,
                    "current_holdings": [],
                },
            },
            "cost_basis": {
                "PLTR": {"shares": 100.0, "avg_cost": 50.0, "account": "brokerage"},
                "BND": {"shares": 2.0, "avg_cost": 70.0, "account": "brokerage"},
            },
        }
        actions = compute_rebalance_actions(
            universe, current_prices={"PLTR": 100.0, "BND": 75.0}
        )

        # All actions returned; alpha should be descending
        alphas = [a["alpha_estimate_per_year_dollars"] for a in actions]
        assert alphas == sorted(alphas, reverse=True)


class TestJsonOutput:
    def test_json_file_written(self, tmp_path, monkeypatch):
        """compute_rebalance_actions writes output/asset_location_actions.json."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = _base_universe(target_capital=7000.0)
        compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        out_path = tmp_path / "output" / "asset_location_actions.json"
        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert "actions" in data
        assert "generated_at" in data
        assert data["action_count"] >= 1

    def test_load_rebalance_actions_reads_cache(self, tmp_path, monkeypatch):
        """load_rebalance_actions reads back what compute_rebalance_actions wrote."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = _base_universe(target_capital=7000.0)
        original = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})
        loaded = load_rebalance_actions()

        assert len(loaded) == len(original)
        assert loaded[0]["ticker"] == original[0]["ticker"]

    def test_load_returns_empty_when_no_file(self, tmp_path, monkeypatch):
        """load_rebalance_actions returns [] when no cache file exists."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()
        result = load_rebalance_actions()
        assert result == []


class TestAlphaEstimate:
    def test_alpha_uses_position_value_when_price_known(self, tmp_path, monkeypatch):
        """alpha_estimate_per_year = position_value * drag_rate for HIGH_GROWTH."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        # 10 shares * $100 = $1000 position; HIGH_GROWTH drag = 1.2% → $12/yr
        universe = _base_universe(shares=10.0, avg_cost=50.0, target_capital=7000.0)
        actions = compute_rebalance_actions(universe, current_prices={"PLTR": 100.0})

        a = actions[0]
        assert a["alpha_estimate_per_year_dollars"] == pytest.approx(12.0, abs=0.5)

    def test_alpha_falls_back_to_budget_when_no_price(self, tmp_path, monkeypatch):
        """When price unavailable, alpha uses monthly_budget * drag_rate."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "output").mkdir()

        universe = _base_universe(shares=10.0, avg_cost=50.0, target_capital=7000.0)
        # No price provided for PLTR
        actions = compute_rebalance_actions(universe, current_prices={}, monthly_budget=2000.0)

        a = actions[0]
        # HIGH_GROWTH drag 1.2% * $2000 budget = $24/yr
        assert a["alpha_estimate_per_year_dollars"] == pytest.approx(24.0, abs=1.0)
