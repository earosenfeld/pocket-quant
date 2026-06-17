"""Tests for macro_calendar.py."""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import macro_calendar as mc


# ── upcoming_macro_events ─────────────────────────────────────────────────────

def test_upcoming_includes_fomc_mar_18():
    """2026-03-15 should show FOMC 2026-03-18 (HIGH) within 14d window."""
    today = date(2026, 3, 15)
    events = mc.upcoming_macro_events(today, days_ahead=14)
    fomc = [e for e in events if e["event_type"] == "FOMC" and e["date"] == "2026-03-18"]
    assert fomc, f"FOMC 2026-03-18 not found. Got: {events}"
    assert fomc[0]["impact_tier"] == "HIGH"
    assert fomc[0]["days_until"] == 3


def test_upcoming_includes_nfp_apr_03():
    """2026-04-01 should include NFP 2026-04-03 (first Friday of April)."""
    today = date(2026, 4, 1)
    events = mc.upcoming_macro_events(today, days_ahead=14)
    nfp = [e for e in events if e["event_type"] == "NFP" and e["date"] == "2026-04-03"]
    assert nfp, f"NFP 2026-04-03 not found. Got: {[e for e in events if e['event_type']=='NFP']}"
    assert nfp[0]["impact_tier"] == "HIGH"


def test_first_friday_2026():
    """Spot-check first Fridays for 2026."""
    assert mc._first_friday(2026, 1) == date(2026, 1, 2)
    assert mc._first_friday(2026, 4) == date(2026, 4, 3)
    assert mc._first_friday(2026, 7) == date(2026, 7, 3)
    assert mc._first_friday(2026, 12) == date(2026, 12, 4)


def test_upcoming_sorted_by_date():
    today = date(2026, 1, 1)
    events = mc.upcoming_macro_events(today, days_ahead=60)
    dates = [e["date"] for e in events]
    assert dates == sorted(dates), "Events should be in chronological order"


def test_upcoming_respects_days_ahead():
    today = date(2026, 1, 1)
    events_7 = mc.upcoming_macro_events(today, days_ahead=7)
    events_30 = mc.upcoming_macro_events(today, days_ahead=30)
    assert len(events_7) <= len(events_30)
    for e in events_7:
        assert e["days_until"] <= 7


def test_upcoming_exclude_medium():
    today = date(2026, 1, 1)
    events = mc.upcoming_macro_events(today, days_ahead=30, include_medium=False)
    for e in events:
        assert e["impact_tier"] == "HIGH"


def test_hours_until_calculation():
    today = date(2026, 3, 15)
    events = mc.upcoming_macro_events(today, days_ahead=14)
    fomc = next(e for e in events if e["event_type"] == "FOMC" and e["date"] == "2026-03-18")
    assert fomc["hours_until"] == 3 * 24  # 3 days * 24h


# ── event_proximity_warning ───────────────────────────────────────────────────

def test_proximity_warning_day_before():
    event_date = date(2026, 3, 18)
    today = event_date - timedelta(days=1)
    result = mc.event_proximity_warning(today, event_date, threshold_days=2)
    assert result is not None
    assert result["days_until"] == 1
    assert "2026-03-18" in result["warning"]


def test_proximity_warning_day_of():
    event_date = date(2026, 3, 18)
    result = mc.event_proximity_warning(event_date, event_date, threshold_days=2)
    assert result is not None
    assert result["days_until"] == 0


def test_proximity_warning_outside_threshold():
    event_date = date(2026, 3, 18)
    today = event_date - timedelta(days=5)
    result = mc.event_proximity_warning(today, event_date, threshold_days=2)
    assert result is None


def test_proximity_warning_after_event():
    event_date = date(2026, 3, 18)
    today = event_date + timedelta(days=1)
    result = mc.event_proximity_warning(today, event_date, threshold_days=2)
    assert result is None


def test_proximity_warning_exact_threshold():
    event_date = date(2026, 3, 18)
    today = event_date - timedelta(days=2)
    result = mc.event_proximity_warning(today, event_date, threshold_days=2)
    assert result is not None
    assert result["days_until"] == 2


# ── signal_event_caveat ───────────────────────────────────────────────────────

def test_signal_caveat_buy_1day_before_fomc():
    """BUY 1 day before FOMC should return a non-OK caveat string."""
    fomc_date = date(2026, 3, 18)
    today = fomc_date - timedelta(days=1)
    signal = {"action": "BUY", "ticker": "AAPL"}
    caveat = mc.signal_event_caveat(signal, today)
    assert caveat != "OK"
    assert "BUY" in caveat
    assert "FOMC" in caveat


def test_signal_caveat_buy_10days_before_fomc():
    """BUY 10 days before FOMC should return OK (outside 2d threshold)."""
    fomc_date = date(2026, 3, 18)
    today = fomc_date - timedelta(days=10)
    signal = {"action": "BUY", "ticker": "AAPL"}
    caveat = mc.signal_event_caveat(signal, today)
    assert caveat == "OK"


def test_signal_caveat_sell_day_of_cpi():
    """SELL on CPI day should warn."""
    cpi_date = date(2026, 5, 13)
    signal = {"action": "SELL", "ticker": "MSFT"}
    caveat = mc.signal_event_caveat(signal, cpi_date)
    assert caveat != "OK"
    assert "SELL" in caveat
    assert "CPI" in caveat


def test_signal_caveat_no_events_nearby():
    """A date with no HIGH events in next 2d should return OK."""
    # 2026-01-10: FOMC was Jan 28, CPI Jan 15, NFP Jan 2 — all outside 2d window
    today = date(2026, 1, 10)
    signal = {"action": "BUY", "ticker": "SPY"}
    caveat = mc.signal_event_caveat(signal, today)
    assert caveat == "OK"


# ── cache plumbing ─────────────────────────────────────────────────────────────

def test_load_macro_calendar_returns_list(tmp_path, monkeypatch):
    """load_macro_calendar should return a list even with no cache."""
    monkeypatch.setattr(mc, "_CACHE_PATH", tmp_path / "macro_calendar.json")
    monkeypatch.setattr(mc, "OUTPUT_DIR", tmp_path)
    result = mc.load_macro_calendar(today=date(2026, 3, 15), days_ahead=14)
    assert isinstance(result, list)
    assert all("event_type" in e for e in result)


def test_refresh_macro_calendar_writes_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "_CACHE_PATH", tmp_path / "macro_calendar.json")
    monkeypatch.setattr(mc, "OUTPUT_DIR", tmp_path)
    events = mc.refresh_macro_calendar(today=date(2026, 3, 1))
    assert (tmp_path / "macro_calendar.json").exists()
    assert isinstance(events, list)
    assert len(events) > 0


def test_cache_is_fresh_after_write(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "_CACHE_PATH", tmp_path / "macro_calendar.json")
    monkeypatch.setattr(mc, "OUTPUT_DIR", tmp_path)
    mc.refresh_macro_calendar(today=date(2026, 3, 1))
    assert mc._cache_is_fresh()
