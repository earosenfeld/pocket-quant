"""Tests for exp68_live_vs_backtest.py helper functions."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── import helpers without running main ─────────────────────────────────────

from exp68_live_vs_backtest import (
    _agg,
    _apply_winsor,
    _get_Xy,
    _hit_rate,
    _winsorize,
    analyze_live_universe,
    TICKERS,
)


# ── _hit_rate ────────────────────────────────────────────────────────────────

def test_hit_rate_above_threshold():
    probs = np.array([0.6, 0.7, 0.8, 0.4])
    y = np.array([1, 1, 0, 1])
    hr, n = _hit_rate(probs, y, 0.55)
    assert n == 3
    assert abs(hr - 2 / 3) < 1e-9


def test_hit_rate_none_above_threshold():
    probs = np.array([0.4, 0.3])
    y = np.array([1, 1])
    hr, n = _hit_rate(probs, y, 0.55)
    assert n == 0
    assert np.isnan(hr)


def test_hit_rate_all_above_threshold():
    probs = np.array([0.6, 0.7, 0.8])
    y = np.array([1, 1, 1])
    hr, n = _hit_rate(probs, y, 0.55)
    assert n == 3
    assert abs(hr - 1.0) < 1e-9


def test_hit_rate_boundary_inclusive():
    probs = np.array([0.55, 0.54])
    y = np.array([1, 1])
    hr, n = _hit_rate(probs, y, 0.55)
    assert n == 1
    assert abs(hr - 1.0) < 1e-9


# ── _winsorize / _apply_winsor ────────────────────────────────────────────────

def test_winsorize_clamps_extremes():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 3))
    X[0, 0] = 1000.0  # outlier
    X[-1, 1] = -1000.0
    Xw, lo, hi = _winsorize(X)
    assert Xw.max() <= hi.max() + 1e-6
    assert Xw.min() >= lo.min() - 1e-6


def test_apply_winsor_uses_provided_bounds():
    X = np.array([[10.0, -10.0], [5.0, 5.0]])
    lo = np.array([0.0, 0.0])
    hi = np.array([7.0, 7.0])
    Xw = _apply_winsor(X, lo, hi)
    assert Xw[0, 0] == 7.0
    assert Xw[0, 1] == 0.0


# ── _agg ──────────────────────────────────────────────────────────────────────

def test_agg_simple():
    results = [
        {"hr": 0.6, "n": 100},
        {"hr": 0.4, "n": 100},
    ]
    hr, n = _agg(results, "hr", "n")
    assert n == 200
    assert abs(hr - 0.5) < 1e-9


def test_agg_skips_none_hit_rate():
    results = [
        {"hr": 0.6, "n": 100},
        {"hr": None, "n": 50},
    ]
    hr, n = _agg(results, "hr", "n")
    assert n == 100
    assert abs(hr - 0.6) < 1e-9


def test_agg_all_none():
    results = [{"hr": None, "n": 50}]
    hr, n = _agg(results, "hr", "n")
    assert n == 0
    assert np.isnan(hr)


def test_agg_empty():
    hr, n = _agg([], "hr", "n")
    assert n == 0
    assert np.isnan(hr)


# ── analyze_live_universe ─────────────────────────────────────────────────────

def test_analyze_live_universe_no_file(tmp_path, monkeypatch):
    """When live_signal_performance.json is absent, returns error."""
    import exp68_live_vs_backtest as m
    monkeypatch.setattr(m, "OUT", tmp_path)
    result = m.analyze_live_universe()
    assert "error" in result


def test_analyze_live_universe_basic(tmp_path, monkeypatch):
    """Basic hit-rate calculation on synthetic signals."""
    import exp68_live_vs_backtest as m
    monkeypatch.setattr(m, "OUT", tmp_path)

    fake_data = {
        "raw_signals": [
            {"date": "2026-04-30", "ticker": "NVDA", "confidence_pct": 66.0,
             "return_5d": 0.05, "return_20d": None},
            {"date": "2026-04-30", "ticker": "NVDA", "confidence_pct": 67.0,
             "return_5d": -0.02, "return_20d": None},
            {"date": "2026-04-30", "ticker": "BND", "confidence_pct": 60.0,
             "return_5d": -0.01, "return_20d": None},
        ]
    }
    (tmp_path / "live_signal_performance.json").write_text(
        json.dumps(fake_data), encoding="utf-8"
    )

    result = m.analyze_live_universe()
    assert result["total_resolved_signals"] == 3
    assert result["unique_tickers"] == 2
    assert "NVDA" in result["w6_tickers"]
    assert "BND" in result["etf_tickers"]
    # NVDA: 1/2 = 50%, BND: 0/1 = 0%
    assert result["hit_rate_in_w6_universe"] == pytest.approx(0.5)
    assert result["hit_rate_etfs"] == pytest.approx(0.0)


def test_analyze_live_universe_confidence_gate(tmp_path, monkeypatch):
    """Counts signals below 0.55 confidence correctly."""
    import exp68_live_vs_backtest as m
    monkeypatch.setattr(m, "OUT", tmp_path)

    fake_data = {
        "raw_signals": [
            {"date": "2026-04-30", "ticker": "NVDA", "confidence_pct": 40.0,
             "return_5d": 0.05, "return_20d": None},
            {"date": "2026-04-30", "ticker": "AAPL", "confidence_pct": 65.0,
             "return_5d": 0.02, "return_20d": None},
        ]
    }
    (tmp_path / "live_signal_performance.json").write_text(
        json.dumps(fake_data), encoding="utf-8"
    )

    result = m.analyze_live_universe()
    assert result["confidence_below_55"] == 1
    assert result["confidence_above_55_or_eq"] == 1
    assert result["pct_signals_below_ml_threshold"] == pytest.approx(50.0)


def test_analyze_live_universe_unresolved_excluded(tmp_path, monkeypatch):
    """Signals without return_5d are excluded from resolved count."""
    import exp68_live_vs_backtest as m
    monkeypatch.setattr(m, "OUT", tmp_path)

    fake_data = {
        "raw_signals": [
            {"date": "2026-05-18", "ticker": "PLTR", "confidence_pct": 48.0,
             "return_5d": None, "return_20d": None},
            {"date": "2026-04-30", "ticker": "NVDA", "confidence_pct": 66.0,
             "return_5d": 0.05, "return_20d": None},
        ]
    }
    (tmp_path / "live_signal_performance.json").write_text(
        json.dumps(fake_data), encoding="utf-8"
    )

    result = m.analyze_live_universe()
    assert result["total_resolved_signals"] == 1


# ── W6 ticker constant ────────────────────────────────────────────────────────

def test_w6_tickers_set():
    assert len(TICKERS) == 10
    assert "NVDA" in TICKERS
    assert "JPM" in TICKERS
