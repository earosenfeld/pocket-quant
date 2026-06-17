# -*- coding: utf-8 -*-
"""Tests for per-member edge tracking and weighted political score."""

import os
import sys
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from political_tracker import (
    compute_per_member_edge,
    get_political_ticker_sentiment,
    weighted_political_score,
    _EDGE_TIER_WEIGHT,
)

# ---------------------------------------------------------------------------
# Helpers to build mock price DataFrames
# ---------------------------------------------------------------------------

def _make_prices(tickers, start_date, n_days, returns):
    """
    Build a fake MultiIndex close DataFrame.
    `returns` is a dict {ticker: list_of_daily_returns} (e.g. [0.01, -0.005, ...]).
    SPY must be included.
    """
    dates = pd.bdate_range(start=start_date, periods=n_days)
    data = {}
    for ticker in tickers:
        base = 100.0
        prices = [base]
        daily_rets = returns.get(ticker, [0.001] * n_days)
        for r in daily_rets[: n_days - 1]:
            prices.append(prices[-1] * (1 + r))
        data[ticker] = prices[:n_days]

    close_df = pd.DataFrame(data, index=dates)
    col_idx = pd.MultiIndex.from_product([["Close"], close_df.columns])
    close_df.columns = pd.MultiIndex.from_tuples(
        [("Close", c) for c in close_df.columns]
    )
    return close_df


def _make_download_fn(tickers, start_date, n_days, returns):
    """Return a callable that mimics yf.download for given tickers."""
    df = _make_prices(tickers, start_date, n_days, returns)

    def _download(ticker_list, start, end, progress, auto_adjust):
        # Slice by date range
        mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
        sliced = df.loc[mask]
        # Filter to requested tickers
        requested = set(ticker_list) if not isinstance(ticker_list, str) else {ticker_list}
        cols = [(lvl0, t) for lvl0, t in sliced.columns if t in requested]
        return sliced[cols]

    return _download


# ---------------------------------------------------------------------------
# Tests for compute_per_member_edge
# ---------------------------------------------------------------------------

def _make_trade(ticker, member, date_str, action="BUY", amount=100_000):
    return {
        "ticker": ticker,
        "member": member,
        "action": action,
        "date": date_str,
        "amount": amount,
        "chamber": "House",
        "asset_description": "",
    }


def _old_date(days_ago):
    return (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")


class TestComputePerMemberEdge:
    def test_strong_member_20_trades(self):
        """Member with 20 BUY trades each outperforming SPY by ~+5pp → STRONG tier."""
        n_trades = 20
        base_date = datetime.now() - timedelta(days=200)  # old enough for 90d hold

        trades = [
            _make_trade("AAPL", "Alice Smith", (base_date + timedelta(days=i)).strftime("%Y-%m-%d"))
            for i in range(n_trades)
        ]

        # AAPL goes up 5% over 90d relative to SPY (SPY flat)
        n_days = 300
        returns = {
            "AAPL": [0.0006] * n_days,  # ~+5.6% over 90 trading days
            "SPY": [0.0001] * n_days,   # ~+0.9% over 90 trading days
        }
        start_date = base_date - timedelta(days=10)
        dl = _make_download_fn(["AAPL", "SPY"], start_date, n_days, returns)

        result = compute_per_member_edge(trades, lookback_days=365, _yf_download=dl)

        assert "Alice Smith" in result
        info = result["Alice Smith"]
        assert info["n_trades"] == n_trades
        assert info["avg_outperf_pct"] > 3.0, f"Expected >3pp, got {info['avg_outperf_pct']}"
        assert info["edge_tier"] == "STRONG"
        assert 0.0 <= info["hit_rate"] <= 1.0

    def test_weak_member_5_trades(self):
        """Member with 5 BUY trades averaging -2pp vs SPY → WEAK tier."""
        n_trades = 5
        base_date = datetime.now() - timedelta(days=200)

        trades = [
            _make_trade("TSLA", "Bob Jones", (base_date + timedelta(days=i * 3)).strftime("%Y-%m-%d"))
            for i in range(n_trades)
        ]

        n_days = 300
        returns = {
            "TSLA": [-0.0002] * n_days,  # ~-1.8% over 90 trading days
            "SPY":  [0.0001] * n_days,   # ~+0.9% → underperform ~-2.7pp
        }
        start_date = base_date - timedelta(days=10)
        dl = _make_download_fn(["TSLA", "SPY"], start_date, n_days, returns)

        result = compute_per_member_edge(trades, lookback_days=365, _yf_download=dl)

        assert "Bob Jones" in result
        info = result["Bob Jones"]
        assert info["n_trades"] == n_trades
        assert info["avg_outperf_pct"] < 0.0, f"Expected negative outperf, got {info['avg_outperf_pct']}"
        assert info["edge_tier"] == "WEAK"

    def test_insufficient_data_3_trades(self):
        """Member with only 3 trades → edge_tier='INSUFFICIENT_DATA'."""
        n_trades = 3
        base_date = datetime.now() - timedelta(days=200)

        trades = [
            _make_trade("MSFT", "Carol Lee", (base_date + timedelta(days=i * 5)).strftime("%Y-%m-%d"))
            for i in range(n_trades)
        ]

        n_days = 300
        returns = {
            "MSFT": [0.001] * n_days,
            "SPY":  [0.0001] * n_days,
        }
        start_date = base_date - timedelta(days=10)
        dl = _make_download_fn(["MSFT", "SPY"], start_date, n_days, returns)

        result = compute_per_member_edge(trades, lookback_days=365, _yf_download=dl)

        assert "Carol Lee" in result
        info = result["Carol Lee"]
        assert info["n_trades"] == n_trades
        # Must flag insufficient data, NOT assign a real tier
        assert info["edge_tier"] == "INSUFFICIENT_DATA"

    def test_empty_when_no_qualifying_trades(self):
        """Trades too recent (< 90 days ago) → excluded → empty result."""
        trades = [
            _make_trade("AAPL", "Dave Miller", (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d"))
        ]
        result = compute_per_member_edge(trades, lookback_days=365)
        assert result == {}

    def test_only_buy_trades_counted(self):
        """SELL trades must be ignored in edge computation."""
        base_date = datetime.now() - timedelta(days=200)
        sells = [
            _make_trade("AAPL", "Eve Brown", (base_date + timedelta(days=i)).strftime("%Y-%m-%d"), action="SELL")
            for i in range(10)
        ]
        n_days = 300
        returns = {"AAPL": [0.001] * n_days, "SPY": [0.0001] * n_days}
        dl = _make_download_fn(["AAPL", "SPY"], base_date - timedelta(days=5), n_days, returns)
        result = compute_per_member_edge(sells, lookback_days=365, _yf_download=dl)
        assert "Eve Brown" not in result


# ---------------------------------------------------------------------------
# Tests for weighted_political_score
# ---------------------------------------------------------------------------

class TestWeightedPoliticalScore:
    def _strong_edges(self):
        return {
            "Alice Smith": {"edge_tier": "STRONG", "n_trades": 20, "avg_outperf_pct": 5.0, "hit_rate": 0.75},
        }

    def _weak_edges(self):
        return {
            "Bob Jones": {"edge_tier": "WEAK", "n_trades": 10, "avg_outperf_pct": -2.0, "hit_rate": 0.4},
        }

    def test_no_trades_returns_zero(self):
        result = weighted_political_score("NVDA", [], self._strong_edges())
        assert result == 0.0

    def test_ticker_not_in_trades_returns_zero(self):
        trades = [_make_trade("AAPL", "Alice Smith", "2025-01-01", action="BUY", amount=500_000)]
        result = weighted_political_score("NVDA", trades, self._strong_edges())
        assert result == 0.0

    def test_single_buy_strong_member_positive_score(self):
        trades = [_make_trade("NVDA", "Alice Smith", "2025-01-01", action="BUY", amount=1_000_000)]
        score = weighted_political_score("NVDA", trades, self._strong_edges())
        assert 0 < score <= 1.0

    def test_single_sell_strong_member_negative_score(self):
        trades = [_make_trade("NVDA", "Alice Smith", "2025-01-01", action="SELL", amount=1_000_000)]
        score = weighted_political_score("NVDA", trades, self._strong_edges())
        assert -1.0 <= score < 0

    def test_score_clamped_positive(self):
        """Extreme buy activity must stay ≤ 1.0."""
        trades = [
            _make_trade("NVDA", "Alice Smith", f"2025-01-{d:02d}", action="BUY", amount=5_000_000)
            for d in range(1, 11)
        ]
        score = weighted_political_score("NVDA", trades, self._strong_edges())
        assert score <= 1.0

    def test_score_clamped_negative(self):
        """Extreme sell activity must stay ≥ -1.0."""
        trades = [
            _make_trade("NVDA", "Bob Jones", f"2025-01-{d:02d}", action="SELL", amount=5_000_000)
            for d in range(1, 11)
        ]
        score = weighted_political_score("NVDA", trades, self._weak_edges())
        assert score >= -1.0

    def test_strong_beats_weak_on_same_ticker(self):
        """BUY from STRONG member should produce higher score than BUY from WEAK member."""
        edges = {**self._strong_edges(), **self._weak_edges()}
        trade_strong = [_make_trade("AAPL", "Alice Smith", "2025-01-01", action="BUY", amount=200_000)]
        trade_weak   = [_make_trade("AAPL", "Bob Jones",  "2025-01-01", action="BUY", amount=200_000)]
        score_strong = weighted_political_score("AAPL", trade_strong, edges)
        score_weak   = weighted_political_score("AAPL", trade_weak, edges)
        assert score_strong > score_weak

    def test_unknown_member_uses_insufficient_data_weight(self):
        """Member not in edges dict → defaults to INSUFFICIENT_DATA weight (0.3)."""
        trades = [_make_trade("MSFT", "Unknown Person", "2025-01-01", action="BUY", amount=200_000)]
        score = weighted_political_score("MSFT", trades, {})
        assert 0 < score <= 1.0  # should still be positive BUY signal

    def test_weighted_score_added_to_ticker_sentiment(self):
        """get_political_ticker_sentiment includes weighted_political_score when edges provided."""
        data = {
            "net_by_ticker": {"MSFT": 500_000},
            "top_buys": [{"ticker": "MSFT", "member": "Alice Smith", "amount": 500_000}],
            "top_sells": [],
        }
        edges = {"Alice Smith": {"edge_tier": "STRONG", "n_trades": 20, "avg_outperf_pct": 5.0, "hit_rate": 0.75}}
        all_trades = [_make_trade("MSFT", "Alice Smith", "2025-01-01", action="BUY", amount=500_000)]

        sentiment = get_political_ticker_sentiment(data, member_edges=edges, all_trades=all_trades)
        assert "MSFT" in sentiment
        assert "weighted_political_score" in sentiment["MSFT"]
        assert sentiment["MSFT"]["weighted_political_score"] > 0

    def test_ticker_sentiment_without_edges_has_no_weighted_score(self):
        """When member_edges not supplied, weighted_political_score absent from output."""
        data = {
            "net_by_ticker": {"MSFT": 500_000},
            "top_buys": [{"ticker": "MSFT", "member": "Alice Smith", "amount": 500_000}],
            "top_sells": [],
        }
        sentiment = get_political_ticker_sentiment(data)
        assert "MSFT" in sentiment
        assert "weighted_political_score" not in sentiment["MSFT"]
