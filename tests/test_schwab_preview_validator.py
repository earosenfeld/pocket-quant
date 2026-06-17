"""
Tests for schwab_preview_validator.py

Covers:
  - validate_order_args: valid order, missing fields, bad values, enums, limits
  - build_test_order: output structure and non-fillable limit
  - dry_run_preview: schema-only path (no live Schwab API required)
"""

import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_order(**overrides):
    base = {
        "symbol":      "SPY",
        "quantity":    1,
        "action":      "BUY",
        "order_type":  "LIMIT",
        "limit_price": 400.0,
        "duration":    "DAY",
        "session":     "NORMAL",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# validate_order_args
# ---------------------------------------------------------------------------

class TestValidateOrderArgs:

    def test_valid_limit_order_passes(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order())
        assert result["valid"] is True
        assert result["errors"] == []

    def test_missing_required_field_caught(self):
        from schwab_preview_validator import validate_order_args
        order = _valid_order()
        del order["symbol"]
        result = validate_order_args(order)
        assert result["valid"] is False
        assert any("symbol" in e for e in result["errors"])

    def test_negative_qty_caught(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order(quantity=-1))
        assert result["valid"] is False
        assert any("quantity" in e.lower() for e in result["errors"])

    def test_zero_qty_caught(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order(quantity=0))
        assert result["valid"] is False

    def test_invalid_action_caught(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order(action="HODL"))
        assert result["valid"] is False
        assert any("action" in e.lower() for e in result["errors"])

    def test_invalid_duration_caught(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order(duration="WEEKLY"))
        assert result["valid"] is False
        assert any("duration" in e.lower() for e in result["errors"])

    def test_limit_order_missing_price_caught(self):
        from schwab_preview_validator import validate_order_args
        order = _valid_order()
        del order["limit_price"]
        result = validate_order_args(order)
        assert result["valid"] is False
        assert any("limit_price" in e for e in result["errors"])

    def test_limit_price_far_off_market_flagged_as_warning(self):
        from schwab_preview_validator import validate_order_args
        # 400% deviation from a $500 reference
        order = _valid_order(limit_price=100.0, _market_price_ref=500.0)
        result = validate_order_args(order)
        # Schema is valid (no hard error) but should warn
        assert result["valid"] is True
        assert any("off" in w.lower() or "market" in w.lower()
                   for w in result["warnings"])

    def test_oversized_qty_warns_not_errors(self):
        from schwab_preview_validator import validate_order_args
        # 200 shares > 100-share cap but not an error — just a warning
        result = validate_order_args(_valid_order(quantity=200, limit_price=10.0))
        assert result["valid"] is True
        assert any("cap" in w.lower() for w in result["warnings"])

    def test_all_valid_sessions_accepted(self):
        from schwab_preview_validator import validate_order_args
        for sess in ("NORMAL", "AM", "PM", "SEAMLESS"):
            result = validate_order_args(_valid_order(session=sess))
            assert result["valid"] is True, f"session={sess} should be valid"

    def test_sell_order_passes(self):
        from schwab_preview_validator import validate_order_args
        result = validate_order_args(_valid_order(action="SELL"))
        assert result["valid"] is True


# ---------------------------------------------------------------------------
# build_test_order
# ---------------------------------------------------------------------------

class TestBuildTestOrder:

    def _mock_yf(self, price=500.0):
        mock_tick = MagicMock()
        import pandas as pd
        mock_tick.history.return_value = pd.DataFrame(
            {"Close": [price]}, index=pd.DatetimeIndex(["2026-05-14"])
        )
        return mock_tick

    def test_order_structure(self):
        from schwab_preview_validator import build_test_order
        with patch("yfinance.Ticker", return_value=self._mock_yf(500.0)):
            order = build_test_order("SPY", qty=1, action="BUY", limit_offset_pct=-5.0)
        required = ["symbol", "quantity", "action", "order_type",
                    "limit_price", "duration", "session"]
        for f in required:
            assert f in order, f"Missing field: {f}"

    def test_limit_is_below_market_for_buy(self):
        from schwab_preview_validator import build_test_order
        with patch("yfinance.Ticker", return_value=self._mock_yf(500.0)):
            order = build_test_order("SPY", qty=1, action="BUY", limit_offset_pct=-5.0)
        assert order["limit_price"] < order["_market_price_ref"]

    def test_fallback_when_yfinance_fails(self):
        from schwab_preview_validator import build_test_order
        with patch("yfinance.Ticker", side_effect=Exception("network")):
            order = build_test_order("SPY", qty=1)
        # Should still return a valid order dict
        assert order["limit_price"] > 0
        assert order["symbol"] == "SPY"

    def test_custom_ticker_and_qty(self):
        from schwab_preview_validator import build_test_order
        with patch("yfinance.Ticker", return_value=self._mock_yf(200.0)):
            order = build_test_order("AAPL", qty=3, action="SELL")
        assert order["symbol"] == "AAPL"
        assert order["quantity"] == 3
        assert order["action"] == "SELL"

    def test_order_passes_schema_validation(self):
        from schwab_preview_validator import build_test_order, validate_order_args
        with patch("yfinance.Ticker", return_value=self._mock_yf(450.0)):
            order = build_test_order("QQQ", qty=1)
        result = validate_order_args(order)
        assert result["valid"] is True, result["errors"]


# ---------------------------------------------------------------------------
# dry_run_preview — schema-only path (no live Schwab API)
# ---------------------------------------------------------------------------

class TestDryRunPreview:

    def test_schema_only_mode_on_import_failure(self):
        from schwab_preview_validator import dry_run_preview, build_test_order
        import pandas as pd
        mock_tick = MagicMock()
        mock_tick.history.return_value = pd.DataFrame(
            {"Close": [400.0]}, index=pd.DatetimeIndex(["2026-05-14"])
        )
        with patch("yfinance.Ticker", return_value=mock_tick):
            order = build_test_order("SPY")

        # Simulate schwab_client not importable (e.g. no tokens)
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "schwab_client":
                raise ImportError("no tokens")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            result = dry_run_preview("FAKE_HASH_123", order)

        assert result["validation"]["valid"] is True
        assert result["mode"] == "schema_only"

    def test_invalid_order_returns_fail(self):
        from schwab_preview_validator import dry_run_preview
        bad_order = {"symbol": "SPY", "quantity": -5,
                     "action": "BUY", "order_type": "LIMIT",
                     "limit_price": 400.0, "duration": "DAY", "session": "NORMAL"}
        result = dry_run_preview("FAKE_HASH", bad_order)
        assert result["validation"]["valid"] is False
        assert result["api_response"] is None

    def test_account_hash_included_in_result(self):
        from schwab_preview_validator import dry_run_preview, build_test_order
        import pandas as pd
        mock_tick = MagicMock()
        mock_tick.history.return_value = pd.DataFrame(
            {"Close": [200.0]}, index=pd.DatetimeIndex(["2026-05-14"])
        )
        with patch("yfinance.Ticker", return_value=mock_tick):
            order = build_test_order("MSFT")
        result = dry_run_preview("ABC123XYZ", order)
        assert result["account_hash"] == "ABC123XYZ"
