"""Tests for political_enriched.py — cohort flows, cluster buys, party aggregates."""

from datetime import datetime, timedelta

import pytest

from political_enriched import (
    compute_cohort_flows,
    compute_party_aggregates,
    detect_cluster_buys,
)

_TODAY = datetime.now()


def _trade(ticker, member, action, amount, days_ago=5, party="R"):
    return {
        "ticker": ticker,
        "member": member,
        "chamber": "House",
        "party": party,
        "action": action,
        "amount": float(amount),
        "date": (_TODAY - timedelta(days=days_ago)).strftime("%Y-%m-%d"),
        "trade_date": _TODAY - timedelta(days=days_ago),
    }


# ---------------------------------------------------------------------------
# compute_cohort_flows
# ---------------------------------------------------------------------------

class TestComputeCohortFlows:
    def _empty_political_data(self):
        return {"top_buys": [], "top_sells": [], "net_by_ticker": {}}

    def test_pelosi_buy_shows_in_ai_tech_cohort(self):
        trades = [_trade("NVDA", "Nancy Pelosi", "BUY", 100_000, days_ago=10)]
        result = compute_cohort_flows(self._empty_political_data(), _trades=trades)
        ai_30d = result["ai_tech"]["windows"]["30d"]
        assert ai_30d["buy_volume"] == 100_000
        assert ai_30d["sell_volume"] == 0
        assert ai_30d["net_flow"] == 100_000
        assert ai_30d["signal"] == "bullish"

    def test_cohort_sell_shows_bearish_signal(self):
        trades = [_trade("MSFT", "Dan Crenshaw", "SELL", 200_000, days_ago=5)]
        result = compute_cohort_flows(self._empty_political_data(), _trades=trades)
        ai_30d = result["ai_tech"]["windows"]["30d"]
        assert ai_30d["net_flow"] == -200_000
        assert ai_30d["signal"] == "bearish"

    def test_30d_window_excludes_60d_old_trade(self):
        trades = [
            _trade("NVDA", "Nancy Pelosi", "BUY", 100_000, days_ago=45),  # outside 30d
            _trade("NVDA", "Nancy Pelosi", "BUY", 50_000, days_ago=10),   # inside 30d
        ]
        result = compute_cohort_flows(self._empty_political_data(), _trades=trades)
        assert result["ai_tech"]["windows"]["30d"]["buy_volume"] == 50_000
        assert result["ai_tech"]["windows"]["60d"]["buy_volume"] == 150_000

    def test_non_cohort_member_excluded(self):
        trades = [_trade("NVDA", "John Smith", "BUY", 999_999, days_ago=5)]
        result = compute_cohort_flows(self._empty_political_data(), _trades=trades)
        # John Smith is not in any cohort
        for cohort in ("ai_tech", "defense", "crypto"):
            assert result[cohort]["windows"]["30d"]["buy_volume"] == 0

    def test_empty_trades_returns_neutral(self):
        result = compute_cohort_flows(self._empty_political_data(), _trades=[])
        for cohort in ("ai_tech", "defense", "crypto"):
            w = result[cohort]["windows"]["30d"]
            assert w["net_flow"] == 0
            assert w["signal"] == "neutral"


# ---------------------------------------------------------------------------
# detect_cluster_buys
# ---------------------------------------------------------------------------

class TestDetectClusterBuys:
    def _pd(self):
        return {}

    def test_cluster_detected_above_threshold(self):
        members = [f"Rep{i}" for i in range(6)]
        trades = [_trade("NVDA", m, "BUY", 50_000, days_ago=3) for m in members]
        clusters = detect_cluster_buys(self._pd(), threshold_members=5, _trades=trades)
        assert len(clusters) == 1
        assert clusters[0]["ticker"] == "NVDA"
        assert clusters[0]["member_count"] == 6

    def test_cluster_not_detected_below_threshold(self):
        members = [f"Rep{i}" for i in range(4)]
        trades = [_trade("AAPL", m, "BUY", 50_000, days_ago=3) for m in members]
        clusters = detect_cluster_buys(self._pd(), threshold_members=5, _trades=trades)
        assert clusters == []

    def test_14_day_window_respected(self):
        # 3 members buy within 14 days, 3 more buy 20 days later — no 5-member window
        base_date = _TODAY - timedelta(days=30)
        trades = [
            {**_trade("TSLA", f"Rep{i}", "BUY", 50_000, days_ago=30), "trade_date": base_date}
            for i in range(3)
        ] + [
            {
                **_trade("TSLA", f"Rep{i+3}", "BUY", 50_000),
                "trade_date": base_date + timedelta(days=20),
            }
            for i in range(3)
        ]
        clusters = detect_cluster_buys(self._pd(), threshold_members=5, _trades=trades)
        assert clusters == []

    def test_empty_trades_returns_empty(self):
        clusters = detect_cluster_buys(self._pd(), _trades=[])
        assert clusters == []


# ---------------------------------------------------------------------------
# compute_party_aggregates
# ---------------------------------------------------------------------------

class TestComputePartyAggregates:
    def _pd(self):
        return {}

    def test_republican_net_buying(self):
        trades = [
            _trade("NVDA", "Rep A", "BUY", 200_000, party="R"),
            _trade("NVDA", "Rep B", "SELL", 50_000, party="R"),
        ]
        result = compute_party_aggregates(self._pd(), _trades=trades)
        assert "R" in result
        assert result["R"]["net_flow"] == 150_000
        assert result["R"]["posture"] == "net_buying"

    def test_democrat_net_selling(self):
        trades = [
            _trade("MSFT", "Dem A", "SELL", 300_000, party="D"),
            _trade("MSFT", "Dem B", "BUY", 50_000, party="D"),
        ]
        result = compute_party_aggregates(self._pd(), _trades=trades)
        assert result["D"]["net_flow"] == -250_000
        assert result["D"]["posture"] == "net_selling"

    def test_empty_trades_returns_empty(self):
        result = compute_party_aggregates(self._pd(), _trades=[])
        assert result == {}
