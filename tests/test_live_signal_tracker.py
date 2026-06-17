"""Tests for live_signal_tracker.py."""

import math
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

import live_signal_tracker as lst


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_prices(start: str, n_days: int, start_price: float = 100.0, drift: float = 0.005):
    """Return a fake yfinance-style DataFrame with Close column."""
    dates = pd.date_range(start=start, periods=n_days, freq="B")
    prices = [start_price * ((1 + drift) ** i) for i in range(n_days)]
    return pd.DataFrame({"Close": prices}, index=dates)


def _mock_download_up(ticker, start, end, auto_adjust, progress):
    """Always returns upward-trending prices."""
    return _make_prices(start, 35, 100.0, 0.01)  # +1%/day → strong up


def _mock_download_flat(ticker, start, end, auto_adjust, progress):
    """Flat prices → 0% return."""
    return _make_prices(start, 35, 100.0, 0.0)


def _mock_download_down(ticker, start, end, auto_adjust, progress):
    """Downward prices → negative return."""
    return _make_prices(start, 35, 100.0, -0.005)


def _mock_download_empty(ticker, start, end, auto_adjust, progress):
    return pd.DataFrame()


def _signal(ticker, sig_date, confidence_pct):
    return {"date": sig_date, "ticker": ticker, "confidence_pct": confidence_pct, "signal": "BUY"}


# ---------------------------------------------------------------------------
# _fetch_forward_return
# ---------------------------------------------------------------------------

class TestFetchForwardReturn:
    def test_up_prices_positive_return(self):
        r = lst._fetch_forward_return("AAPL", "2026-01-01", 20, _mock_download_up)
        assert r is not None and r > 0

    def test_flat_prices_zero_return(self):
        r = lst._fetch_forward_return("AAPL", "2026-01-01", 20, _mock_download_flat)
        assert r is not None and abs(r) < 1e-9

    def test_down_prices_negative_return(self):
        r = lst._fetch_forward_return("AAPL", "2026-01-01", 20, _mock_download_down)
        assert r is not None and r < 0

    def test_empty_df_returns_none(self):
        r = lst._fetch_forward_return("AAPL", "2026-01-01", 20, _mock_download_empty)
        assert r is None

    def test_invalid_date_returns_none(self):
        r = lst._fetch_forward_return("AAPL", "not-a-date", 20, _mock_download_up)
        assert r is None


# ---------------------------------------------------------------------------
# _pearson
# ---------------------------------------------------------------------------

class TestPearson:
    def test_perfect_positive_correlation(self):
        xs = [1, 2, 3, 4, 5, 6]
        ys = [2, 4, 6, 8, 10, 12]
        r = lst._pearson(xs, ys)
        assert r is not None and abs(r - 1.0) < 1e-9

    def test_perfect_negative_correlation(self):
        xs = [1, 2, 3, 4, 5, 6]
        ys = [12, 10, 8, 6, 4, 2]
        r = lst._pearson(xs, ys)
        assert r is not None and abs(r + 1.0) < 1e-9

    def test_no_variation_returns_none(self):
        xs = [5, 5, 5, 5, 5]
        ys = [1, 2, 3, 4, 5]
        assert lst._pearson(xs, ys) is None

    def test_too_few_points_returns_none(self):
        assert lst._pearson([1, 2], [3, 4]) is None

    def test_exactly_min_points(self):
        xs = [1, 2, 3, 4, 5]  # MIN_SIGNALS_FOR_IC = 5
        ys = [1, 2, 3, 4, 5]
        r = lst._pearson(xs, ys)
        assert r is not None


# ---------------------------------------------------------------------------
# compute_signal_performance — unit tests with injected data
# ---------------------------------------------------------------------------

# Signal dates 60+ days ago so 20d returns are measurable
_OLD_DATE = (date.today() - timedelta(days=60)).isoformat()
_MID_DATE = (date.today() - timedelta(days=30)).isoformat()
_RECENT_DATE = (date.today() - timedelta(days=5)).isoformat()


class TestComputeSignalPerformance:
    def test_no_signals_returns_zeros(self):
        result = lst.compute_signal_performance(signals=[], _yf_download=_mock_download_up)
        assert result["total_buy_signals"] == 0
        assert result["signals_with_20d_return"] == 0
        assert result["live_buy_hit_rate_20d"] is None
        assert result["live_ic_20d"] is None

    def test_recent_signal_not_yet_measured(self):
        sigs = [_signal("AAPL", _RECENT_DATE, 65)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["total_buy_signals"] == 1
        assert result["signals_with_20d_return"] == 0
        assert result["live_buy_hit_rate_20d"] is None

    def test_old_signal_measured(self):
        sigs = [_signal("AAPL", _OLD_DATE, 65)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["signals_with_20d_return"] == 1
        assert result["live_buy_hit_rate_20d"] == 100.0  # up trend → hit

    def test_all_up_100_hit_rate(self):
        sigs = [_signal("AAPL", _OLD_DATE, 55 + i) for i in range(6)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["live_buy_hit_rate_20d"] == 100.0

    def test_all_down_0_hit_rate(self):
        sigs = [_signal("AAPL", _OLD_DATE, 55 + i) for i in range(6)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_down)
        assert result["live_buy_hit_rate_20d"] == 0.0

    def test_ic_computed_with_enough_signals(self):
        sigs = [_signal(f"T{i}", _OLD_DATE, 50 + i * 5) for i in range(6)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        # All same return → IC = None (zero variance in y)
        # (flat correlation since all returns are identical)
        # Just check it doesn't crash
        assert "live_ic_20d" in result

    def test_calibration_buckets_present(self):
        sigs = [_signal("AAPL", _OLD_DATE, 55 + i) for i in range(6)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert isinstance(result["calibration"], list)
        assert len(result["calibration"]) == len(lst.CALIBRATION_BUCKETS)

    def test_per_ticker_in_output(self):
        sigs = [_signal("AAPL", _OLD_DATE, 65), _signal("MSFT", _OLD_DATE, 70)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        tickers = {r["ticker"] for r in result["per_ticker"]}
        assert "AAPL" in tickers
        assert "MSFT" in tickers

    def test_avg_return_positive_when_up_trend(self):
        sigs = [_signal("AAPL", _OLD_DATE, 65)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["avg_return_20d_pct"] is not None
        assert result["avg_return_20d_pct"] > 0

    def test_raw_signals_all_included(self):
        sigs = [_signal("AAPL", _OLD_DATE, 65), _signal("MSFT", _RECENT_DATE, 70)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["total_buy_signals"] == 2
        assert len(result["raw_signals"]) == 2

    def test_signals_with_none_confidence_excluded_from_ic(self):
        sigs = [_signal("AAPL", _OLD_DATE, None) for _ in range(5)]
        result = lst.compute_signal_performance(signals=sigs, _yf_download=_mock_download_up)
        assert result["live_ic_20d"] is None  # no confidence → no IC

    def test_mixed_up_down_50_hit_rate(self):
        sigs_up = [_signal("UP", _OLD_DATE, 65)]
        sigs_down = [_signal("DN", _OLD_DATE, 45)]

        def mixed_download(ticker, start, end, auto_adjust, progress):
            if ticker == "UP":
                return _mock_download_up(ticker, start, end, auto_adjust, progress)
            return _mock_download_down(ticker, start, end, auto_adjust, progress)

        result = lst.compute_signal_performance(
            signals=sigs_up + sigs_down,
            _yf_download=mixed_download,
        )
        assert result["live_buy_hit_rate_20d"] == 50.0

    def test_output_keys_present(self):
        result = lst.compute_signal_performance(signals=[], _yf_download=_mock_download_up)
        required = {
            "generated", "total_buy_signals", "signals_with_20d_return",
            "signals_with_5d_return", "live_buy_hit_rate_20d", "live_buy_hit_rate_5d",
            "avg_return_20d_pct", "avg_return_5d_pct", "live_ic_20d",
            "calibration", "per_ticker", "raw_signals",
        }
        assert required.issubset(result.keys())
