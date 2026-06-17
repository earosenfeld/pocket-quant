"""
Tests for earnings.py TTL cache invalidation.

Verifies that:
- A cache file younger than CACHE_TTL_HOURS is returned without hitting yfinance.
- A cache file older than CACHE_TTL_HOURS triggers a live fetch.
- Past earnings entries (days_until < -2) are filtered from a loaded cache.
"""

import json
import time

import pytest

import earnings as earnings_mod
from earnings import CACHE_TTL_HOURS, fetch_earnings_calendar


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FUTURE_DATE = "2099-01-01"
_PAST_DATE = "2000-01-01"


def _write_cache(path, data):
    path.write_text(json.dumps(data))


# ---------------------------------------------------------------------------
# TTL freshness tests
# ---------------------------------------------------------------------------


def test_fresh_cache_is_used(tmp_path, monkeypatch):
    """A cache younger than TTL is returned as-is; yfinance is never called."""
    cache_file = tmp_path / "earnings_calendar.json"
    cache_data = {"AAPL": {"next_date": _FUTURE_DATE, "days_until": 999}}
    _write_cache(cache_file, cache_data)

    monkeypatch.setattr(earnings_mod, "OUTPUT_DIR", tmp_path)
    fresh_mtime = time.time() - 3600  # 1 hour ago
    monkeypatch.setattr("os.path.getmtime", lambda _p: fresh_mtime)

    fetched = []

    def _no_fetch(ticker):
        fetched.append(ticker)
        return None

    monkeypatch.setattr(earnings_mod, "_get_next_earnings_date", _no_fetch)

    result = fetch_earnings_calendar(["AAPL"])

    assert "AAPL" in result, "Fresh cache entry should be returned"
    assert fetched == [], "yfinance should not be called when cache is fresh"


def test_stale_cache_triggers_refresh(tmp_path, monkeypatch):
    """A cache older than TTL causes a fresh fetch from yfinance."""
    cache_file = tmp_path / "earnings_calendar.json"
    cache_data = {"AAPL": {"next_date": _PAST_DATE, "days_until": -9999}}
    _write_cache(cache_file, cache_data)

    monkeypatch.setattr(earnings_mod, "OUTPUT_DIR", tmp_path)
    stale_mtime = time.time() - (CACHE_TTL_HOURS + 6) * 3600  # 6h past TTL
    monkeypatch.setattr("os.path.getmtime", lambda _p: stale_mtime)

    fetched = []

    def _mock_fetch(ticker):
        fetched.append(ticker)
        return _FUTURE_DATE

    monkeypatch.setattr(earnings_mod, "_get_next_earnings_date", _mock_fetch)

    result = fetch_earnings_calendar(["AAPL"])

    assert fetched == ["AAPL"], "yfinance should be called when cache is stale"
    assert "AAPL" in result, "Fresh fetch result should be returned"
    assert result["AAPL"]["next_date"] == _FUTURE_DATE


# ---------------------------------------------------------------------------
# Past-earnings filter test
# ---------------------------------------------------------------------------


def test_past_earnings_filtered_from_fresh_cache(tmp_path, monkeypatch):
    """Entries with dates >2 days in the past are stripped even from a fresh cache."""
    cache_file = tmp_path / "earnings_calendar.json"
    # MSFT: far future (should survive)
    # AMD: 11 days in the past (should be dropped)
    from datetime import datetime, timedelta

    old_date = (datetime.today().date() - timedelta(days=11)).isoformat()
    cache_data = {
        "MSFT": {"next_date": _FUTURE_DATE, "days_until": 999},
        "AMD": {"next_date": old_date, "days_until": -11},
    }
    _write_cache(cache_file, cache_data)

    monkeypatch.setattr(earnings_mod, "OUTPUT_DIR", tmp_path)
    fresh_mtime = time.time() - 3600  # 1 hour ago — cache is "fresh"
    monkeypatch.setattr("os.path.getmtime", lambda _p: fresh_mtime)

    # yfinance should NOT be called (cache is fresh)
    monkeypatch.setattr(earnings_mod, "_get_next_earnings_date", lambda t: None)

    result = fetch_earnings_calendar(["MSFT", "AMD"])

    assert "MSFT" in result, "Future earnings entry should be kept"
    assert "AMD" not in result, "Stale past-earnings entry should be filtered out"
