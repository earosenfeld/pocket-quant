"""
Tests for pead_signal module + PEAD gate integration into strategy_backtest.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from pead_signal import (
    SURPRISE_THRESHOLD_PCT,
    DRIFT_MIN_DAYS,
    DRIFT_MAX_DAYS,
    compute_pead_signal,
    precompute_pead_lookup,
    pead_supports_buy,
    _compute_reaction,
)
from strategy_backtest import BacktestConfig, _replay_buy_decision


def _flat_price_series(start: str, end: str, base: float = 100.0,
                       bumps: dict[str, float] | None = None) -> pd.Series:
    """Synthetic daily-price series; bumps apply multiplicative shocks at ISO dates."""
    idx = pd.date_range(start=start, end=end, freq="B")
    s = pd.Series([base] * len(idx), index=idx, dtype=float)
    if bumps:
        for iso, mult in bumps.items():
            ts = pd.Timestamp(iso)
            if ts in s.index:
                # apply shock from this date onward
                mask = s.index >= ts
                s.loc[mask] = s.loc[mask] * mult
    return s


# ── BacktestConfig knob ──────────────────────────────────────────────────────

def test_pead_gate_default_off():
    cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01", universe=["AAPL"])
    assert cfg.enable_pead_gate is False


def test_pead_gate_can_enable():
    cfg = BacktestConfig(start_date="2022-01-01", end_date="2023-01-01",
                         universe=["AAPL"], enable_pead_gate=True)
    assert cfg.enable_pead_gate is True


# ── compute_pead_signal ──────────────────────────────────────────────────────

def test_pead_no_earnings_returns_inactive():
    sig = compute_pead_signal("XYZ", "2024-01-15", prices=None, earnings_dates_iso=[])
    assert sig["classification"] == "NO_DATA"
    assert sig["drift_active"] is False
    assert sig["last_earnings_date"] is None


def test_pead_pos_surprise_classification():
    # Earnings on 2024-01-10; price jumps +5% between E-1 (01-09) and E+1 (01-11)
    prices = _flat_price_series("2024-01-01", "2024-03-01", base=100.0,
                                 bumps={"2024-01-11": 1.05})
    sig = compute_pead_signal("AAA", "2024-01-20",
                              prices=prices,
                              earnings_dates_iso=["2024-01-10"])
    assert sig["classification"] == "SURPRISE_POS"
    assert sig["reaction_pct"] is not None
    assert sig["reaction_pct"] > SURPRISE_THRESHOLD_PCT
    # 10 days after earnings -> drift_active
    assert sig["drift_active"] is True


def test_pead_neg_surprise_classification():
    prices = _flat_price_series("2024-01-01", "2024-03-01", base=100.0,
                                 bumps={"2024-01-11": 0.94})
    sig = compute_pead_signal("BBB", "2024-01-20",
                              prices=prices,
                              earnings_dates_iso=["2024-01-10"])
    assert sig["classification"] == "SURPRISE_NEG"
    assert sig["reaction_pct"] < -SURPRISE_THRESHOLD_PCT
    assert sig["drift_active"] is True


def test_pead_neutral_classification():
    prices = _flat_price_series("2024-01-01", "2024-03-01", base=100.0,
                                 bumps={"2024-01-11": 1.01})
    sig = compute_pead_signal("CCC", "2024-01-20",
                              prices=prices,
                              earnings_dates_iso=["2024-01-10"])
    assert sig["classification"] == "NEUTRAL"
    assert sig["drift_active"] is True


def test_pead_drift_window_inactive_outside_5_to_60():
    prices = _flat_price_series("2024-01-01", "2024-06-01", base=100.0,
                                 bumps={"2024-01-11": 1.10})
    # 2 days after earnings -> below DRIFT_MIN_DAYS
    sig_too_early = compute_pead_signal("DDD", "2024-01-12",
                                         prices=prices,
                                         earnings_dates_iso=["2024-01-10"])
    assert sig_too_early["drift_active"] is False
    # 70 days after earnings -> above DRIFT_MAX_DAYS
    sig_too_late = compute_pead_signal("DDD", "2024-03-20",
                                        prices=prices,
                                        earnings_dates_iso=["2024-01-10"])
    assert sig_too_late["drift_active"] is False


def test_pead_pit_safe_no_future_earnings():
    """Earnings strictly after asof_date must not appear in signal output."""
    sig = compute_pead_signal("EEE", "2024-01-05", prices=None,
                              earnings_dates_iso=["2024-01-10", "2024-04-15"])
    # both events are future -> NO_DATA
    assert sig["last_earnings_date"] is None
    assert sig["classification"] == "NO_DATA"


def test_pead_picks_most_recent_past_earnings():
    sig = compute_pead_signal("FFF", "2024-05-01", prices=None,
                              earnings_dates_iso=["2024-01-10", "2024-04-10", "2024-08-15"])
    assert sig["last_earnings_date"] == "2024-04-10"
    assert sig["days_since_earnings"] == (date(2024, 5, 1) - date(2024, 4, 10)).days


# ── _compute_reaction PIT safety ─────────────────────────────────────────────

def test_reaction_returns_none_when_post_close_in_future():
    prices = _flat_price_series("2024-01-01", "2024-03-01", base=100.0,
                                 bumps={"2024-01-11": 1.05})
    # Earnings on 2024-01-10; asof = 2024-01-10 (E+1 hasn't happened yet on 01-11)
    r = _compute_reaction(prices, date(2024, 1, 10), date(2024, 1, 10))
    assert r is None


def test_reaction_returns_value_when_full_window_observable():
    prices = _flat_price_series("2024-01-01", "2024-03-01", base=100.0,
                                 bumps={"2024-01-11": 1.05})
    r = _compute_reaction(prices, date(2024, 1, 10), date(2024, 1, 15))
    assert r is not None
    assert r == pytest.approx(5.0, abs=0.01)


# ── precompute_pead_lookup + pead_supports_buy ───────────────────────────────

def test_precompute_lookup_populates_drift_window():
    # Single-ticker panel; one positive-surprise event on 2024-01-10
    idx = pd.date_range("2024-01-01", "2024-04-01", freq="B")
    prices = pd.Series([100.0] * len(idx), index=idx, dtype=float)
    mask = idx >= pd.Timestamp("2024-01-11")
    prices.loc[mask] = 105.0
    panel = pd.DataFrame({"AAA": prices})

    # Patch in-memory cache to avoid yfinance
    import pead_signal as ps
    orig = ps.load_earnings_history
    ps.load_earnings_history = lambda tickers, force_refresh=False: {"AAA": ["2024-01-10"]}
    try:
        lookup = precompute_pead_lookup(["AAA"], panel,
                                        start_date="2024-01-01", end_date="2024-04-01")
    finally:
        ps.load_earnings_history = orig

    # business day ~10 days after earnings -> in [5,60] window
    key_in_window = ("AAA", "2024-01-22")  # Monday
    assert key_in_window in lookup
    assert lookup[key_in_window]["classification"] == "SURPRISE_POS"
    assert lookup[key_in_window]["drift_active"] is True
    assert pead_supports_buy(lookup, "AAA", "2024-01-22") is True

    # ~80 days after earnings -> outside drift window
    assert pead_supports_buy(lookup, "AAA", "2024-04-01") is False

    # day 2 after earnings -> below DRIFT_MIN_DAYS, but also before post_close
    # observability (E+1 = 01-11, so 01-12/01-13 are >=2 days from event but < 5)
    assert pead_supports_buy(lookup, "AAA", "2024-01-12") is False


# ── _replay_buy_decision PEAD gate behavior ──────────────────────────────────

def _base_cfg(**kw):
    return BacktestConfig(start_date="2022-01-01", end_date="2023-01-01",
                          universe=["AAA"], **kw)


def test_replay_pead_gate_off_does_not_block():
    cfg = _base_cfg(enable_pead_gate=False)
    sig, reason = _replay_buy_decision(
        ticker="AAA", price_features={"price": 100.0},
        composite_score=70, inst_score=0.1, crash_score=30,
        days_to_earnings=None, ml_prob=0.5, config=cfg,
        pead_supports_buy_flag=None,
    )
    assert sig == "BUY"


def test_replay_pead_gate_on_blocks_when_unsupported():
    cfg = _base_cfg(enable_pead_gate=True)
    sig, reason = _replay_buy_decision(
        ticker="AAA", price_features={"price": 100.0},
        composite_score=70, inst_score=0.1, crash_score=30,
        days_to_earnings=None, ml_prob=0.5, config=cfg,
        pead_supports_buy_flag=False,
    )
    assert sig == "HOLD"
    assert "pead" in reason.lower()


def test_replay_pead_gate_on_allows_when_supported():
    cfg = _base_cfg(enable_pead_gate=True)
    sig, reason = _replay_buy_decision(
        ticker="AAA", price_features={"price": 100.0},
        composite_score=70, inst_score=0.1, crash_score=30,
        days_to_earnings=None, ml_prob=0.5, config=cfg,
        pead_supports_buy_flag=True,
    )
    assert sig == "BUY"
