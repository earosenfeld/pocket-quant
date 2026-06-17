"""Tests for drift_detector.py."""

import json
import time
from datetime import date
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

import drift_detector as dd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _baseline(sharpe=1.71, cagr=0.218, mdd=-0.137, win_rate=0.658):
    return {"sharpe": sharpe, "cagr": cagr, "max_drawdown": mdd, "win_rate": win_rate}


def _live_ok(sharpe=1.71, cagr=0.218, mdd=-0.137, win_rate=0.658, n_days=100):
    return {
        "status": "OK",
        "sharpe": sharpe,
        "cagr": cagr,
        "max_drawdown": mdd,
        "win_rate": win_rate,
        "n_days": n_days,
    }


def _live_insuff(reason="not enough data"):
    return {"status": "INSUFFICIENT_HISTORY", "reason": reason}


# ---------------------------------------------------------------------------
# check_drift — GREEN / YELLOW / RED thresholds
# ---------------------------------------------------------------------------

class TestCheckDriftThresholds:
    def test_green_when_live_matches_baseline(self):
        result = dd.check_drift(_live_ok(sharpe=1.71), _baseline(sharpe=1.71))
        assert result["status"] == "GREEN"

    def test_green_at_80_percent_boundary(self):
        # 80% of 1.71 = 1.368; test just above
        result = dd.check_drift(_live_ok(sharpe=1.37), _baseline(sharpe=1.71))
        assert result["status"] == "GREEN"

    def test_yellow_at_79_percent(self):
        # 79% of 1.71 = 1.3509
        result = dd.check_drift(_live_ok(sharpe=1.35), _baseline(sharpe=1.71))
        assert result["status"] == "YELLOW"

    def test_yellow_at_51_percent(self):
        # 51% of 1.71 = 0.8721
        result = dd.check_drift(_live_ok(sharpe=0.87), _baseline(sharpe=1.71))
        assert result["status"] == "YELLOW"

    def test_red_below_50_percent(self):
        # 49% of 1.71 = 0.8379
        result = dd.check_drift(_live_ok(sharpe=0.83), _baseline(sharpe=1.71))
        assert result["status"] == "RED"

    def test_red_at_zero_sharpe(self):
        result = dd.check_drift(_live_ok(sharpe=0.0), _baseline(sharpe=1.71))
        assert result["status"] == "RED"

    def test_red_negative_sharpe(self):
        result = dd.check_drift(_live_ok(sharpe=-0.50), _baseline(sharpe=1.71))
        assert result["status"] == "RED"

    def test_mdd_only_trigger_sharpe_ok_mdd_blown(self):
        # Sharpe OK (GREEN territory) but MDD blows baseline by >5pp
        live = _live_ok(sharpe=1.71, mdd=-0.200)  # baseline -0.137; blown by 6.3pp
        result = dd.check_drift(live, _baseline(sharpe=1.71, mdd=-0.137))
        assert result["status"] == "RED"
        assert result["mdd_blown"] is True

    def test_mdd_exactly_5pp_below_not_blown(self):
        # Exactly 5pp below = boundary; should NOT trigger mdd_blown
        live = _live_ok(sharpe=1.71, mdd=-0.187)  # -13.7% - 5.0% = -18.7%
        result = dd.check_drift(live, _baseline(sharpe=1.71, mdd=-0.137))
        assert result["mdd_blown"] is False

    def test_insufficient_history_passthrough(self):
        result = dd.check_drift(_live_insuff("not enough"), _baseline())
        assert result["status"] == "INSUFFICIENT_HISTORY"
        assert result["live_sharpe"] is None
        assert result["degradation_pct"] is None
        assert "reason" in result

    def test_degradation_pct_calculation(self):
        # live=1.00, baseline=2.00 → 50% degraded
        result = dd.check_drift(_live_ok(sharpe=1.00), _baseline(sharpe=2.00))
        assert abs(result["degradation_pct"] - 50.0) < 0.1

    def test_output_fields_complete(self):
        result = dd.check_drift(_live_ok(), _baseline())
        for key in ("status", "live_sharpe", "baseline_sharpe", "degradation_pct", "recommendation",
                    "live_cagr", "baseline_cagr", "live_mdd", "baseline_mdd", "mdd_blown",
                    "live_win_rate", "baseline_win_rate", "n_days"):
            assert key in result, f"Missing key: {key}"

    def test_statistical_reliability_field_present(self):
        result = dd.check_drift(_live_ok(n_days=100), _baseline())
        assert "statistical_reliability" in result
        sr = result["statistical_reliability"]
        assert sr["reliable"] is True
        assert sr["n_days"] == 100
        assert sr["se_sharpe"] > 0
        assert sr["days_to_reliable"] == 0


# ---------------------------------------------------------------------------
# check_drift — WATCH status (short window)
# ---------------------------------------------------------------------------

class TestCheckDriftWatch:
    def test_watch_when_n_days_below_threshold(self):
        # n_days=60 < MIN_DAYS_RELIABLE=90 → WATCH regardless of Sharpe
        result = dd.check_drift(_live_ok(sharpe=0.30, n_days=60), _baseline(sharpe=1.71))
        assert result["status"] == "WATCH"

    def test_watch_suppresses_red(self):
        # Even below 50% threshold, WATCH if n_days < reliable
        result = dd.check_drift(_live_ok(sharpe=0.10, n_days=55), _baseline(sharpe=1.71))
        assert result["status"] == "WATCH"

    def test_watch_suppresses_yellow(self):
        result = dd.check_drift(_live_ok(sharpe=1.00, n_days=70), _baseline(sharpe=1.71))
        assert result["status"] == "WATCH"

    def test_green_when_exactly_at_reliable_threshold(self):
        result = dd.check_drift(_live_ok(sharpe=1.71, n_days=90), _baseline(sharpe=1.71))
        assert result["status"] == "GREEN"

    def test_watch_statistical_reliability_unreliable(self):
        result = dd.check_drift(_live_ok(sharpe=0.50, n_days=55), _baseline(sharpe=1.71))
        sr = result["statistical_reliability"]
        assert sr["reliable"] is False
        assert sr["days_to_reliable"] == 35
        assert sr["se_sharpe"] > 2.0  # at n=55 SE is ~3.35

    def test_watch_custom_min_days(self):
        # Caller can lower the threshold; sharpe=1.00 is 58% of 1.71 → YELLOW
        result = dd.check_drift(
            _live_ok(sharpe=1.00, n_days=60),
            _baseline(sharpe=1.71),
            min_days_reliable=50,
        )
        assert result["status"] == "YELLOW"


# ---------------------------------------------------------------------------
# compute_live_metrics — insufficient history edge cases
# ---------------------------------------------------------------------------

class TestComputeLiveMetricsInsuffHistory:
    def test_no_holdings_returns_insuff(self, tmp_path):
        uni = tmp_path / "universe.yaml"
        uni.write_text("accounts: {}\ncost_basis: {}\n")
        with patch.object(dd, "ROOT", tmp_path):
            result = dd.compute_live_metrics()
        assert result["status"] == "INSUFFICIENT_HISTORY"

    def test_holdings_but_yfinance_fails_returns_insuff(self, tmp_path):
        uni = tmp_path / "universe.yaml"
        uni.write_text(
            "accounts:\n  brokerage:\n    current_holdings:\n      - AAPL\n"
            "cost_basis:\n  AAPL:\n    shares: 10\n    avg_cost: 150.0\n"
        )
        with patch.object(dd, "ROOT", tmp_path), \
             patch("yfinance.download", side_effect=RuntimeError("network error")):
            result = dd.compute_live_metrics()
        assert result["status"] == "INSUFFICIENT_HISTORY"
        assert "Price fetch failed" in result["reason"]

    def test_too_few_trading_days_returns_insuff(self, tmp_path):
        uni = tmp_path / "universe.yaml"
        uni.write_text(
            "accounts:\n  brokerage:\n    current_holdings:\n      - AAPL\n"
            "cost_basis:\n  AAPL:\n    shares: 10\n    avg_cost: 150.0\n"
        )
        # Return only 5 days of price data — far below lookback_days=60 threshold
        idx = pd.date_range("2026-01-02", periods=5, freq="B")
        # yfinance returns a DataFrame with MultiIndex columns: (field, ticker)
        multi_col = pd.MultiIndex.from_tuples([("Close", "AAPL")])
        raw = pd.DataFrame(
            [[150.0], [151.0], [149.0], [152.0], [153.0]],
            index=idx,
            columns=multi_col,
        )
        with patch.object(dd, "ROOT", tmp_path), \
             patch("yfinance.download", return_value=raw):
            result = dd.compute_live_metrics(lookback_days=60)
        assert result["status"] == "INSUFFICIENT_HISTORY"


# ---------------------------------------------------------------------------
# load_baseline — W6 file vs fallback
# ---------------------------------------------------------------------------

class TestLoadBaseline:
    def test_fallback_when_no_w6_file(self, tmp_path):
        with patch.object(dd, "W6_RESULT_FILE", tmp_path / "missing.json"):
            baseline = dd.load_baseline()
        assert baseline["sharpe"] == dd._FALLBACK_BASELINE["sharpe"]
        assert baseline["max_drawdown"] == dd._FALLBACK_BASELINE["max_drawdown"]

    def test_loads_from_w6_file(self, tmp_path):
        w6 = tmp_path / "exp11_W6.json"
        w6.write_text(json.dumps({
            "metrics": {"sharpe": 1.70, "cagr": 0.2141, "max_drawdown": -0.1374, "win_rate": 0.658}
        }))
        with patch.object(dd, "W6_RESULT_FILE", w6):
            baseline = dd.load_baseline()
        assert abs(baseline["sharpe"] - 1.70) < 0.001
        assert abs(baseline["cagr"] - 0.2141) < 0.0001
