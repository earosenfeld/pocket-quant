"""Tests for order_staging.py"""
import json
import sys
import uuid
from datetime import datetime, date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import order_staging


# ── fixtures / helpers ────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def tmp_paths(tmp_path, monkeypatch):
    """Redirect staged_orders.json and order_history.json to tmp_path."""
    staged_path = tmp_path / "staged_orders.json"
    history_path = tmp_path / "order_history.json"
    monkeypatch.setattr(order_staging, "STAGED_ORDERS_PATH", staged_path)
    monkeypatch.setattr(order_staging, "ORDER_LOG_PATH", history_path)
    return tmp_path


def _make_history_entry(estimated_value: float, today: bool = True) -> dict:
    ts = datetime.now().strftime("%Y-%m-%d") if today else "2020-01-01"
    return {
        "account_hash": "TESTHASH",
        "symbol": "AAPL",
        "action": "BUY",
        "quantity": 1,
        "order_type": "LIMIT",
        "limit_price": estimated_value,
        "duration": "DAY",
        "estimated_value": estimated_value,
        "dry_run": False,
        "status": "SUBMITTED",
        "timestamp": f"{ts}T10:00:00",
    }


def _write_history(tmp_path, entries: list[dict]):
    path = tmp_path / "order_history.json"
    path.write_text(json.dumps(entries), encoding="utf-8")


# ── test: basic stage_order writes valid entry ────────────────────────────────

def test_stage_order_writes_valid_entry(tmp_path):
    order = order_staging.stage_order(
        ticker="AAPL",
        account_name="brokerage",
        action="BUY",
        qty=5,
        limit_price=150.00,
        duration="DAY",
        session="NORMAL",
        source="USER",
        notes="test order",
    )

    assert order["ticker"] == "AAPL"
    assert order["action"] == "BUY"
    assert order["qty"] == 5
    assert order["limit_price"] == 150.00
    assert order["status"] == "PENDING"
    assert order["source"] == "USER"
    assert "id" in order
    assert "staged_at" in order

    # Verify persisted to disk
    staged_path = tmp_path / "staged_orders.json"
    assert staged_path.exists()
    data = json.loads(staged_path.read_text())
    assert len(data) == 1
    assert data[0]["ticker"] == "AAPL"


# ── test: non-tradeable ticker raises ValueError ──────────────────────────────

def test_stage_order_non_tradeable_ticker_raises():
    with pytest.raises(ValueError, match="not a tradeable symbol"):
        order_staging.stage_order(
            ticker="000CVR000",  # CUSIP — not tradeable
            account_name="brokerage",
            action="BUY",
            qty=1,
            limit_price=10.00,
        )


# ── test: daily cap exceeded raises ValueError ───────────────────────────────

def test_stage_order_daily_dollar_cap_exceeded(tmp_path):
    # 4 pending staged orders at $5k each = $20k already pending
    orders = [
        {
            "id": str(uuid.uuid4()),
            "ticker": "MSFT",
            "account_name": "brokerage",
            "action": "BUY",
            "qty": 1,
            "limit_price": 5000.00,
            "duration": "DAY",
            "session": "NORMAL",
            "staged_at": datetime.now().isoformat(timespec="seconds"),
            "source": "USER",
            "notes": "",
            "status": "PENDING",
        }
        for _ in range(4)
    ]
    staged_path = tmp_path / "staged_orders.json"
    staged_path.write_text(json.dumps(orders), encoding="utf-8")

    # Now try to add another $3k order — total would be $23k > $20k
    with pytest.raises(ValueError, match="Daily dollar cap"):
        order_staging.stage_order(
            ticker="GOOG",
            account_name="brokerage",
            action="BUY",
            qty=1,
            limit_price=3000.00,
        )


# ── test: cancel_staged_order sets status=CANCELED ───────────────────────────

def test_cancel_staged_order(tmp_path):
    order = order_staging.stage_order(
        ticker="TSLA",
        account_name="brokerage",
        action="BUY",
        qty=2,
        limit_price=200.00,
    )
    order_id = order["id"]

    canceled = order_staging.cancel_staged_order(order_id)
    assert canceled["status"] == "CANCELED"

    # Verify persisted
    staged_path = tmp_path / "staged_orders.json"
    data = json.loads(staged_path.read_text())
    assert data[0]["status"] == "CANCELED"


def test_cancel_already_canceled_raises(tmp_path):
    order = order_staging.stage_order(
        ticker="AMZN",
        account_name="brokerage",
        action="SELL",
        qty=1,
        limit_price=100.00,
    )
    order_staging.cancel_staged_order(order["id"])
    with pytest.raises(ValueError, match="status is CANCELED"):
        order_staging.cancel_staged_order(order["id"])


# ── test: submit_staged_order DRY RUN does not call Schwab API ───────────────

def test_submit_staged_order_dry_run(tmp_path, monkeypatch):
    # Patch _resolve_account_hash to return a predictable hash
    monkeypatch.setattr(
        order_staging, "_resolve_account_hash", lambda name: "FAKE_HASH_ABC"
    )

    # Mock place_equity_order to verify it's called correctly
    mock_place = MagicMock(return_value={
        "status": "DRY_RUN",
        "order_id": None,
        "message": "Order built but not submitted (dry_run=True)",
    })

    # patch schwab_client.place_equity_order since it is lazily imported inside
    # submit_staged_order via `from schwab_client import place_equity_order`
    with patch("schwab_client.place_equity_order", mock_place):
        order = order_staging.stage_order(
            ticker="NVDA",
            account_name="brokerage",
            action="BUY",
            qty=1,
            limit_price=900.00,
        )
        result = order_staging.submit_staged_order(order["id"], live=False)

    # Verify place_equity_order was called with dry_run=True
    mock_place.assert_called_once()
    call_kwargs = mock_place.call_args[1]
    assert call_kwargs["dry_run"] is True
    assert call_kwargs["symbol"] == "NVDA"

    # Verify status updated in the returned order
    assert result["status"] == "SUBMITTED"
    assert result["submit_result"]["dry_run"] is True


def test_submit_staged_order_live_calls_place_equity_order(tmp_path, monkeypatch):
    """Live submit passes dry_run=False to place_equity_order."""
    monkeypatch.setattr(
        order_staging, "_resolve_account_hash", lambda name: "FAKE_HASH_XYZ"
    )

    mock_place = MagicMock(return_value={
        "status": "SUBMITTED",
        "order_id": "TEST_ORDER_123",
    })

    with patch("schwab_client.place_equity_order", mock_place):
        order = order_staging.stage_order(
            ticker="META",
            account_name="roth_ira",
            action="BUY",
            qty=1,
            limit_price=400.00,
        )
        result = order_staging.submit_staged_order(order["id"], live=True)

    call_kwargs = mock_place.call_args[1]
    assert call_kwargs["dry_run"] is False
    assert result["status"] == "SUBMITTED"
    assert result["submit_result"]["order_id"] == "TEST_ORDER_123"


# ── test: auto-expire marks orders >5 trading days old ───────────────────────

def test_expire_staged_orders_marks_old_orders(tmp_path):
    # Stage an order backdated to 8 trading days ago (2 weeks back to be safe)
    old_date = date.today() - timedelta(days=14)
    orders = [
        {
            "id": str(uuid.uuid4()),
            "ticker": "SPY",
            "account_name": "brokerage",
            "action": "BUY",
            "qty": 1,
            "limit_price": 400.00,
            "duration": "DAY",
            "session": "NORMAL",
            "staged_at": f"{old_date.isoformat()}T09:30:00",
            "source": "USER",
            "notes": "",
            "status": "PENDING",
        }
    ]
    staged_path = tmp_path / "staged_orders.json"
    staged_path.write_text(json.dumps(orders), encoding="utf-8")

    expired = order_staging.expire_staged_orders()
    assert len(expired) == 1
    assert expired[0]["status"] == "EXPIRED"

    # Verify persisted
    data = json.loads(staged_path.read_text())
    assert data[0]["status"] == "EXPIRED"


def test_expire_staged_orders_does_not_expire_recent(tmp_path):
    # Stage an order from today — should NOT be expired
    order = order_staging.stage_order(
        ticker="QQQ",
        account_name="brokerage",
        action="BUY",
        qty=1,
        limit_price=300.00,
    )
    expired = order_staging.expire_staged_orders()
    assert len(expired) == 0

    # Order should still be PENDING
    staged = order_staging.list_staged_orders("PENDING")
    assert len(staged) == 1
    assert staged[0]["status"] == "PENDING"


def test_expire_does_not_touch_non_pending(tmp_path):
    # Canceled orders should not be touched by expire
    old_date = date.today() - timedelta(days=14)
    orders = [
        {
            "id": str(uuid.uuid4()),
            "ticker": "IWM",
            "account_name": "brokerage",
            "action": "BUY",
            "qty": 1,
            "limit_price": 200.00,
            "duration": "DAY",
            "session": "NORMAL",
            "staged_at": f"{old_date.isoformat()}T09:30:00",
            "source": "USER",
            "notes": "",
            "status": "CANCELED",
        }
    ]
    staged_path = tmp_path / "staged_orders.json"
    staged_path.write_text(json.dumps(orders), encoding="utf-8")

    expired = order_staging.expire_staged_orders()
    assert len(expired) == 0

    data = json.loads(staged_path.read_text())
    assert data[0]["status"] == "CANCELED"


# ── test: list_staged_orders filtering ───────────────────────────────────────

def test_list_staged_orders_filter(tmp_path):
    o1 = order_staging.stage_order("AAPL", "brokerage", "BUY", 1, 100.0)
    o2 = order_staging.stage_order("GOOG", "brokerage", "BUY", 1, 100.0)
    order_staging.cancel_staged_order(o2["id"])

    pending = order_staging.list_staged_orders("PENDING")
    assert len(pending) == 1
    assert pending[0]["ticker"] == "AAPL"

    canceled = order_staging.list_staged_orders("CANCELED")
    assert len(canceled) == 1
    assert canceled[0]["ticker"] == "GOOG"

    all_orders = order_staging.list_staged_orders("ALL")
    assert len(all_orders) == 2


# ── test: submit nonexistent order raises KeyError ────────────────────────────

def test_submit_nonexistent_order_raises(tmp_path):
    with pytest.raises(KeyError):
        order_staging.submit_staged_order("nonexistent-id")


# ── test: trading day counter ─────────────────────────────────────────────────

def test_count_trading_days():
    # Mon -> Fri = 5 trading days (Mon is day 0, Fri is day 4, so 5 days total)
    monday = date(2026, 5, 18)   # Monday
    friday = date(2026, 5, 22)   # Friday
    assert order_staging._count_trading_days(monday, friday) == 4  # Mon Tue Wed Thu

    # Same day = 0
    assert order_staging._count_trading_days(monday, monday) == 0

    # Mon -> next Monday = 5 trading days
    next_monday = date(2026, 5, 25)
    assert order_staging._count_trading_days(monday, next_monday) == 5
