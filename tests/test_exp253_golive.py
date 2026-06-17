"""
exp253 — V4 go-live turnkey verification.

Two halves:
  1. Safety-rail regression locks on schwab_client.place_equity_order — every rail
     the operator relies on before real money moves (DRY-RUN default, MARKET refused,
     $5k/100sh per-order caps, 2%-off-mid limit tolerance, daily caps), PLUS a
     regression guard on the estimated_value use-before-assignment bug that was
     silently skipping the live-BUY strategy cap check (fixed exp253).
  2. order_staging.compute_cash_buffer_orders — the dry-run planner that turns
     today's VIX band into concrete per-account BIL rebalance orders, with the
     cap-breach flags that tell the operator when a move must be split/manual.
"""

import ast
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import order_staging
import schwab_client


# ── 1. Safety rails on place_equity_order ────────────────────────────────────

class TestSafetyRails:

    def test_dry_run_is_the_default(self):
        """place_equity_order must default to dry_run=True — nothing fires by accident."""
        sig = inspect.signature(schwab_client.place_equity_order)
        assert sig.parameters["dry_run"].default is True

    def test_market_order_refused_without_oversize(self):
        with pytest.raises(schwab_client.OrderError, match="MARKET orders blocked"):
            schwab_client.place_equity_order(
                account_hash="x", symbol="AAPL", quantity=1,
                action="BUY", order_type="MARKET", dry_run=True,
            )

    def test_per_order_dollar_cap(self):
        """>$5k single order rejected even on a dry-run (no auth needed)."""
        with pytest.raises(schwab_client.OrderError, match="5_?000|safety cap"):
            schwab_client.place_equity_order(
                account_hash="x", symbol="AAPL", quantity=10,
                action="BUY", order_type="LIMIT", limit_price=600.0, dry_run=True,
            )

    def test_per_order_share_cap(self):
        """>100 shares rejected (price kept low so dollar cap doesn't trip first)."""
        with pytest.raises(schwab_client.OrderError, match="share"):
            schwab_client.place_equity_order(
                account_hash="x", symbol="BIL", quantity=150,
                action="BUY", order_type="LIMIT", limit_price=1.0, dry_run=True,
            )

    def test_oversize_override_lifts_caps(self):
        """allow_oversize=True bypasses the $5k cap (dry-run, so still no submit)."""
        rec = schwab_client.place_equity_order(
            account_hash="x", symbol="AAPL", quantity=10,
            action="BUY", order_type="LIMIT", limit_price=600.0,
            dry_run=True, allow_oversize=True,
        )
        assert rec["status"] == "DRY_RUN"

    def test_limit_price_tolerance_rejects_typo(self, monkeypatch):
        """A limit >2% off mid is rejected on a real submit (SELL skips BUY pre-checks)."""
        monkeypatch.setattr(schwab_client, "_get_valid_access_token", lambda: "tok")
        monkeypatch.setattr(schwab_client, "_get_quote",
                            lambda s: {"bid": 100.0, "ask": 100.0, "last": 100.0})
        with pytest.raises(schwab_client.OrderError, match="off|tolerance"):
            schwab_client.place_equity_order(
                account_hash="x", symbol="AAPL", quantity=1,
                action="SELL", order_type="LIMIT", limit_price=110.0,  # 10% off mid
                dry_run=False,
            )

    def test_limit_tolerance_constant_is_two_percent(self):
        assert schwab_client.LIMIT_PRICE_TOLERANCE_PCT == 2

    def test_daily_dollar_cap_pure_fn(self, tmp_path, monkeypatch):
        """_check_daily_caps blocks once today's submitted volume + new > $20k."""
        log = tmp_path / "order_history.json"
        log.write_text(json.dumps([{
            "timestamp": "2026-05-28T10:00:00", "status": "SUBMITTED",
            "dry_run": False, "estimated_value": 19000,
        }]))
        monkeypatch.setattr(schwab_client, "ORDER_LOG_PATH", log)
        from datetime import datetime
        # Pin "today" to the logged date so the entry counts.
        class _D(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 5, 28, 12, 0, 0)
        monkeypatch.setattr(schwab_client, "datetime", _D)
        ok, msg = schwab_client._check_daily_caps("AAPL", "BUY", 2000)
        assert ok is False and "Daily dollar cap" in msg
        ok2, _ = schwab_client._check_daily_caps("AAPL", "BUY", 500)
        assert ok2 is True

    def test_estimated_value_assigned_before_use_regression(self):
        """Regression: estimated_value must be defined BEFORE the live-BUY strategy
        cap check references it, else the check is silently skipped (exp253 bug)."""
        tree = ast.parse(inspect.getsource(schwab_client.place_equity_order))
        assigns = [n.lineno for n in ast.walk(tree)
                   if isinstance(n, ast.Name) and n.id == "estimated_value"
                   and isinstance(n.ctx, ast.Store)]
        uses = [n.lineno for n in ast.walk(tree)
                if isinstance(n, ast.Name) and n.id == "estimated_value"
                and isinstance(n.ctx, ast.Load)]
        assert min(assigns) < min(uses), "estimated_value used before assignment"

    def test_strategy_cap_check_actually_fires_on_live_buy(self, monkeypatch):
        """End-to-end proof the cap check is no longer swallowed: a BUY that pushes a
        position past the 8% single-stock cap must raise (not warn-and-continue)."""
        monkeypatch.setattr(schwab_client, "get_schwab_holdings", lambda: {
            "acct": {"total_value": 1000,
                     "cost_basis": {"AAPL": {"market_value": 90}}},
        })
        # buy 1 sh @ $50 → AAPL 90+50=140/1000 = 14% > 8% normal cap
        with pytest.raises(schwab_client.OrderError, match="Strategy cap check failed"):
            schwab_client.place_equity_order(
                account_hash="unmapped", symbol="AAPL", quantity=1,
                action="BUY", order_type="LIMIT", limit_price=50.0,
                dry_run=False,
            )


# ── 2. V4 cash-buffer → per-account order planner ────────────────────────────

class TestCashSleeveBands:

    @pytest.mark.parametrize("vix,pct", [
        (10, 0), (13.99, 0), (14, 25), (17.9, 25), (18, 50),
        (21.9, 50), (22, 75), (29.9, 75), (30, 100), (45, 100),
    ])
    def test_band_boundaries(self, vix, pct):
        assert order_staging.cash_sleeve_pct(vix) == pct


class TestComputeCashBufferOrders:

    def test_calm_vix_no_orders(self):
        """VIX<14 → 0% sleeve → everything HOLD."""
        plans = order_staging.compute_cash_buffer_orders(
            {"brokerage": {"AAPL": 10000, "BIL": 0}}, vix=12, bil_price=91.5,
        )
        assert plans[0]["action"] == "HOLD"
        assert plans[0]["qty"] == 0
        assert plans[0]["target_cash_pct"] == 0

    def test_buy_bil_to_reach_sleeve(self):
        """VIX 19 → 50% sleeve. $10k account, $0 BIL → BUY ~$5k of BIL."""
        plans = order_staging.compute_cash_buffer_orders(
            {"brokerage": {"AAPL": 10000, "BIL": 0}}, vix=19, bil_price=100.0,
        )
        p = plans[0]
        assert p["action"] == "BUY"
        assert p["target_cash_dollars"] == 5000.0
        assert p["qty"] == 50  # $5000 / $100

    def test_sell_bil_when_overweight_cash(self):
        """VIX drops to calm but account still holds BIL → SELL it back to 0%."""
        plans = order_staging.compute_cash_buffer_orders(
            {"brokerage": {"AAPL": 8000, "BIL": 2000}}, vix=12, bil_price=100.0,
        )
        p = plans[0]
        assert p["action"] == "SELL"
        assert p["qty"] == 20

    def test_large_ira_rebalance_flags_cap_breach(self):
        """The headline go-live friction: a 50% sleeve on a $52k IRA = ~$26k BIL move,
        which breaches the $5k/order, 100sh/order AND $20k/day rails."""
        plans = order_staging.compute_cash_buffer_orders(
            {"rollover_ira": {"VTI": 52000, "BIL": 0}}, vix=20, bil_price=91.5,
        )
        p = plans[0]
        assert p["action"] == "BUY"
        assert p["exceeds_order_cap"] is True
        assert p["exceeds_share_cap"] is True
        assert "EXCEEDS" in p["note"]

    def test_daily_cap_flag_accumulates_across_accounts(self):
        """Running daily total flips exceeds_daily_cap once cumulative > $20k."""
        plans = order_staging.compute_cash_buffer_orders(
            {
                "a": {"X": 30000, "BIL": 0},
                "b": {"Y": 30000, "BIL": 0},
            },
            vix=30, bil_price=100.0,  # 100% sleeve → $30k each
        )
        # first account alone ($30k) already exceeds daily cap
        assert plans[0]["exceeds_daily_cap"] is True
        assert plans[1]["exceeds_daily_cap"] is True

    def test_bad_bil_price_raises(self):
        with pytest.raises(ValueError, match="bil_price"):
            order_staging.compute_cash_buffer_orders({"a": {"X": 1}}, vix=20, bil_price=0)

    def test_pure_no_side_effects(self, tmp_path, monkeypatch):
        """Planner must not stage/persist anything — operator-in-loop."""
        staged = tmp_path / "staged_orders.json"
        monkeypatch.setattr(order_staging, "STAGED_ORDERS_PATH", staged)
        order_staging.compute_cash_buffer_orders(
            {"brokerage": {"AAPL": 10000, "BIL": 0}}, vix=19, bil_price=100.0,
        )
        assert not staged.exists()
