"""Tests for paper_trading.py"""

import json
import pytest
from unittest.mock import patch, MagicMock
from paper_trading import PaperPortfolio, SLIPPAGE_BPS, STARTING_CASH


# ── Fixtures ──────────────────────────────────────────────────

def _buy_signal(ticker="AAPL", price=100.0, dollar_amount=1000.0, account="roth_ira"):
    return {
        "ticker": ticker,
        "account": account,
        "signal": "BUY",
        "current_price": price,
        "dollar_amount": dollar_amount,
        "confidence_pct": 60.0,
        "inst_score": 0.05,
        "composite_score": 70.0,
    }


def _sell_signal(ticker="AAPL", price=110.0, account="roth_ira"):
    return {
        "ticker": ticker,
        "account": account,
        "signal": "SELL",
        "current_price": price,
        "dollar_amount": 0,
        "confidence_pct": 40.0,
        "inst_score": -0.12,
        "composite_score": 35.0,
    }


# ── test_executes_buy_at_market ────────────────────────────────

def test_executes_buy_at_market():
    p = PaperPortfolio(starting_cash=10_000)
    sig = _buy_signal(ticker="AAPL", price=100.0, dollar_amount=500.0)
    fill = p.execute_signal(sig, "2026-05-01")

    assert fill is not None
    assert fill["action"] == "BUY"
    assert fill["ticker"] == "AAPL"
    assert fill["qty"] >= 1
    # Fill price should be raw_price * (1 + slippage)
    expected_fill = 100.0 * (1 + SLIPPAGE_BPS / 10_000)
    assert abs(fill["fill_price"] - expected_fill) < 0.01
    # Cash should have decreased
    assert p.cash < 10_000
    # Position should exist
    assert "AAPL" in p.positions
    assert p.positions["AAPL"]["qty"] == fill["qty"]


# ── test_partial_capital ──────────────────────────────────────

def test_partial_capital():
    """When requested dollar_amount > available cash, fill with what's available."""
    p = PaperPortfolio(starting_cash=500.0)
    # Request $2000 but only $500 available
    sig = _buy_signal(ticker="TSLA", price=200.0, dollar_amount=2_000.0)
    fill = p.execute_signal(sig, "2026-05-01")

    assert fill is not None
    # Should have bought with available cash (floor division by price)
    expected_shares = int(500.0 / (200.0 * (1 + SLIPPAGE_BPS / 10_000)))
    assert fill["qty"] == expected_shares
    assert p.cash >= 0  # never goes negative


def test_insufficient_cash_all_spent():
    """When cash is exactly $0 no fill occurs."""
    p = PaperPortfolio(starting_cash=0.0)
    sig = _buy_signal(ticker="NVDA", price=800.0, dollar_amount=800.0)
    fill = p.execute_signal(sig, "2026-05-01")
    assert fill is None


# ── test_replay_idempotent ────────────────────────────────────

def test_replay_idempotent(tmp_path, monkeypatch):
    """Replaying the same signal file twice produces the same final state."""
    signals = [_buy_signal("MSFT", 400.0, 800.0)]
    signals_data = {"date": "2026-05-01", "signals": signals}
    sig_file = tmp_path / "signals_2026-05-01.json"
    sig_file.write_text(json.dumps(signals_data), encoding="utf-8")

    # Patch _fetch_prices_for_date to return fixed prices
    monkeypatch.setattr("paper_trading._fetch_prices_for_date", lambda *a, **kw: {"MSFT": 405.0})
    monkeypatch.setattr("paper_trading.OUTPUT_DIR", tmp_path)

    from paper_trading import replay_all_signals
    p1 = replay_all_signals(start_date="2026-05-01")
    cash1 = p1.cash
    qty1 = p1.positions.get("MSFT", {}).get("qty", 0)

    # Replay again with fresh portfolio — should reach identical final state
    p2 = replay_all_signals(start_date="2026-05-01")
    assert p2.cash == cash1
    assert p2.positions.get("MSFT", {}).get("qty", 0) == qty1
    assert len(p2.fills) == len(p1.fills)


# ── test_state_persist_resume ─────────────────────────────────

def test_state_persist_resume():
    """Serialize then deserialize produces identical portfolio state."""
    p = PaperPortfolio(starting_cash=5_000)
    p.execute_signal(_buy_signal("AMZN", 200.0, 1_000.0), "2026-05-05")
    p.nav_history.append({"date": "2026-05-05", "nav": 5050.0, "cash": p.cash,
                           "positions_value": 1000.0, "n_positions": 1})

    state = p.get_state()
    p2 = PaperPortfolio()
    p2.from_state(state)

    assert p2.cash == pytest.approx(p.cash, rel=1e-6)
    assert p2.starting_cash == p.starting_cash
    assert list(p2.positions.keys()) == list(p.positions.keys())
    assert p2.positions["AMZN"]["qty"] == p.positions["AMZN"]["qty"]
    assert len(p2.fills) == len(p.fills)
    assert len(p2.nav_history) == len(p.nav_history)
    assert p2._executed_ids == p._executed_ids


# ── test_signal_already_executed ─────────────────────────────

def test_signal_already_executed():
    """The same signal_id cannot be double-filled."""
    p = PaperPortfolio(starting_cash=10_000)
    sig = _buy_signal("GOOG", 150.0, 750.0)

    fill1 = p.execute_signal(sig, "2026-05-06")
    cash_after_first = p.cash
    qty_after_first = p.positions["GOOG"]["qty"]

    fill2 = p.execute_signal(sig, "2026-05-06")

    assert fill1 is not None
    assert fill2 is None  # second call returns None
    assert p.cash == cash_after_first  # cash unchanged
    assert p.positions["GOOG"]["qty"] == qty_after_first  # qty unchanged
    assert len(p.fills) == 1  # only one fill recorded


# ── Sell closes position ──────────────────────────────────────

def test_sell_closes_position():
    p = PaperPortfolio(starting_cash=10_000)
    p.execute_signal(_buy_signal("META", 500.0, 2_500.0), "2026-05-01")
    assert "META" in p.positions
    cash_before_sell = p.cash

    fill = p.execute_signal(_sell_signal("META", 520.0), "2026-05-08")
    assert fill is not None
    assert fill["action"] == "SELL"
    assert "META" not in p.positions
    # Proceeds should exceed pre-sell cash (sold at higher price)
    assert p.cash > cash_before_sell


def test_sell_nonexistent_position():
    """Selling a ticker not held returns None."""
    p = PaperPortfolio(starting_cash=10_000)
    fill = p.execute_signal(_sell_signal("PLTR", 80.0), "2026-05-01")
    assert fill is None


# ── mark_to_market ────────────────────────────────────────────

def test_mark_to_market():
    p = PaperPortfolio(starting_cash=10_000)
    p.execute_signal(_buy_signal("NVDA", 100.0, 500.0), "2026-05-01")
    qty = p.positions["NVDA"]["qty"]
    snap = p.mark_to_market({"NVDA": 120.0})
    assert snap["n_positions"] == 1
    assert abs(snap["positions_value"] - qty * 120.0) < 0.01
    assert abs(snap["nav"] - (p.cash + qty * 120.0)) < 0.01


# ── Zero / bad price guard ────────────────────────────────────

def test_zero_price_skipped():
    p = PaperPortfolio(starting_cash=10_000)
    sig = _buy_signal("XYZ", price=0.0, dollar_amount=500.0)
    fill = p.execute_signal(sig, "2026-05-01")
    assert fill is None
    assert p.cash == 10_000  # unchanged
