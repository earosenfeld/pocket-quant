"""Tests for PEAD (post-earnings announcement drift) functions in earnings.py."""

import sys
from datetime import datetime
from unittest.mock import patch, MagicMock

import pytest

# Ensure the project root is importable
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import earnings


def _make_history(surprise_pct: float | None, date_str: str) -> list[dict]:
    return [{"date": date_str, "actual_eps": 1.0, "estimate_eps": 0.9, "surprise_pct": surprise_pct}]


def _today_minus(days: int) -> datetime:
    from datetime import timedelta
    return datetime.today() - timedelta(days=days)


class TestPostEarningsDriftScore:

    def test_beat_5_days_ago_positive_score(self):
        """surprise +10% 5 days ago → drift_score ≈ 0.83 (5/30 elapsed)."""
        date_str = _today_minus(5).strftime("%Y-%m-%d")
        fake_history = _make_history(10.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"AAPL": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("AAPL")
        expected = round(1.0 * (1 - 5 / 30), 4)
        assert abs(score - expected) < 0.01
        assert score > 0.8

    def test_miss_5_days_ago_negative_score(self):
        """surprise -10% 5 days ago → drift_score ≈ -0.83."""
        date_str = _today_minus(5).strftime("%Y-%m-%d")
        fake_history = _make_history(-10.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"AAPL": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("AAPL")
        expected = round(-1.0 * (1 - 5 / 30), 4)
        assert abs(score - expected) < 0.01
        assert score < -0.8

    def test_beat_35_days_ago_zero_score(self):
        """surprise +10% 35 days ago → drift_score = 0 (past window)."""
        date_str = _today_minus(35).strftime("%Y-%m-%d")
        fake_history = _make_history(10.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"MSFT": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("MSFT")
        assert score == 0.0

    def test_small_beat_below_threshold_zero_score(self):
        """surprise +3% (below 5% threshold) → drift_score = 0."""
        date_str = _today_minus(5).strftime("%Y-%m-%d")
        fake_history = _make_history(3.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"NVDA": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("NVDA")
        assert score == 0.0

    def test_no_history_graceful_zero(self):
        """No earnings history available → drift_score = 0 (graceful)."""
        with patch("earnings._load_surprise_cache", return_value={}):
            with patch("earnings.fetch_earnings_history", return_value=[]):
                score = earnings.post_earnings_drift_score("XYZ")
        assert score == 0.0

    def test_exactly_at_threshold_zero_score(self):
        """surprise exactly ±5% → not above threshold → 0."""
        date_str = _today_minus(5).strftime("%Y-%m-%d")
        for surprise in [5.0, -5.0]:
            fake_history = _make_history(surprise, date_str)
            with patch("earnings._load_surprise_cache", return_value={"T": {"history": fake_history}}):
                score = earnings.post_earnings_drift_score("T")
            assert score == 0.0

    def test_exactly_at_window_boundary_zero(self):
        """earnings exactly 30 days ago → decay = 0 → score = 0."""
        date_str = _today_minus(30).strftime("%Y-%m-%d")
        fake_history = _make_history(20.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"GOOG": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("GOOG")
        assert score == 0.0

    def test_future_earnings_date_zero(self):
        """earnings date in the future → days_since < 0 → 0."""
        date_str = _today_minus(-5).strftime("%Y-%m-%d")  # 5 days from now
        fake_history = _make_history(20.0, date_str)
        with patch("earnings._load_surprise_cache", return_value={"META": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("META")
        assert score == 0.0

    def test_none_surprise_pct_zero(self):
        """surprise_pct is None (estimate was 0) → 0."""
        date_str = _today_minus(5).strftime("%Y-%m-%d")
        fake_history = _make_history(None, date_str)
        with patch("earnings._load_surprise_cache", return_value={"AMZN": {"history": fake_history}}):
            score = earnings.post_earnings_drift_score("AMZN")
        assert score == 0.0

    def test_score_decays_monotonically(self):
        """Score decreases as days_since increases from 0 to 30."""
        base_date_str = datetime.today().strftime("%Y-%m-%d")
        scores = []
        for days in [0, 5, 10, 20, 29]:
            date_str = _today_minus(days).strftime("%Y-%m-%d")
            fake_history = _make_history(15.0, date_str)
            with patch("earnings._load_surprise_cache", return_value={"AAPL": {"history": fake_history}}):
                scores.append(earnings.post_earnings_drift_score("AAPL"))
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], f"score not monotone at index {i}: {scores}"


class TestFetchEarningsHistory:

    def test_returns_list_of_dicts(self):
        """fetch_earnings_history returns a list of dicts with required keys."""
        mock_row = MagicMock()
        mock_row.get = lambda k, d=None: {"Reported EPS": 1.5, "EPS Estimate": 1.2}.get(k, d)
        mock_df = MagicMock()
        mock_df.empty = False
        mock_df.iterrows.return_value = iter([("2026-01-01", mock_row)])

        mock_ticker = MagicMock()
        mock_ticker.earnings_history = mock_df

        with patch("earnings.yf.Ticker", return_value=mock_ticker):
            result = earnings.fetch_earnings_history("AAPL", n_quarters=8)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["surprise_pct"] == pytest.approx(25.0, abs=0.1)

    def test_empty_history_returns_empty_list(self):
        mock_ticker = MagicMock()
        mock_ticker.earnings_history = None
        with patch("earnings.yf.Ticker", return_value=mock_ticker):
            result = earnings.fetch_earnings_history("AAPL")
        assert result == []

    def test_exception_returns_empty_list(self):
        with patch("earnings.yf.Ticker", side_effect=Exception("network error")):
            result = earnings.fetch_earnings_history("AAPL")
        assert result == []

    def test_zero_estimate_surprise_none(self):
        """When estimate == 0, surprise_pct should be None."""
        mock_row = MagicMock()
        mock_row.get = lambda k, d=None: {"Reported EPS": 1.0, "EPS Estimate": 0.0}.get(k, d)
        mock_df = MagicMock()
        mock_df.empty = False
        mock_df.iterrows.return_value = iter([("2026-01-01", mock_row)])

        mock_ticker = MagicMock()
        mock_ticker.earnings_history = mock_df

        with patch("earnings.yf.Ticker", return_value=mock_ticker):
            result = earnings.fetch_earnings_history("AAPL")

        assert result[0]["surprise_pct"] is None


class TestLastEarningsSurprise:

    def test_returns_surprise_from_cache(self):
        date_str = _today_minus(10).strftime("%Y-%m-%d")
        cache = {"AAPL": {"history": _make_history(12.5, date_str)}}
        with patch("earnings._load_surprise_cache", return_value=cache):
            result = earnings.last_earnings_surprise("AAPL")
        assert result == pytest.approx(12.5)

    def test_returns_none_when_no_data(self):
        with patch("earnings._load_surprise_cache", return_value={}):
            with patch("earnings.fetch_earnings_history", return_value=[]):
                result = earnings.last_earnings_surprise("ZZZ")
        assert result is None
