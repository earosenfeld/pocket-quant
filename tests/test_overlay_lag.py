"""Regression tests for the overlay look-ahead remediation (STRATEGY_AUDIT_2026-06-11).

Covers Phase-1 engine changes in strategy_backtest._apply_cash_buffer_overlay:
  (a) overlay_signal_lag_days=0 reproduces a frozen NAV bit-for-bit (legacy
      look-ahead behavior preserved for comparison runs) AND is deterministic;
  (b) lag=1 does NOT dodge a same-day -10% TQQQ day that lag=0 (look-ahead) dodges;
  (c) turnover-based slippage (slippage_bps_per_side>0) strictly reduces NAV when
      the leveraged sleeve flips.

No network: the _fetch_* helpers are monkeypatched to synthetic series.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import strategy_backtest as sb  # noqa: E402
from strategy_backtest import BacktestConfig, _apply_cash_buffer_overlay, compute_metrics  # noqa: E402
from strategy_backtest import TRADING_DAYS_PER_YEAR  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Default: fail loudly if any overlay fetch hits the network during a test.

    Individual tests install their own synthetic fetchers via _patch_fetchers.
    """
    def _boom(*a, **k):  # pragma: no cover - guard
        raise AssertionError("overlay fetch helper hit the network in a test")

    for name in (
        "_fetch_bil_with_retry",
        "_fetch_leveraged_etf_with_retry",
        "_fetch_vvix_with_retry",
        "_fetch_skew_with_retry",
        "_fetch_t10y2y_with_retry",
        "_fetch_baa10y_with_retry",
    ):
        monkeypatch.setattr(sb, name, _boom)


def _patch_fetchers(monkeypatch, tqqq_ret: pd.Series, bil_ret: pd.Series):
    monkeypatch.setattr(sb, "_fetch_leveraged_etf_with_retry",
                        lambda ticker, s, e: tqqq_ret)
    monkeypatch.setattr(sb, "_fetch_bil_with_retry", lambda s, e: bil_ret)


# ── shared synthetic builders ────────────────────────────────────────────────
def _inputs_a(n: int = 300):
    """Deterministic noisy series exercising velocity + adaptive + position gates."""
    dates = pd.bdate_range("2015-01-02", periods=n)
    rng = np.random.default_rng(7)
    eq = pd.Series(100_000 * np.cumprod(1 + rng.normal(0.0004, 0.010, n)), index=dates)
    spy = pd.Series(200.0 * np.cumprod(1 + rng.normal(0.0003, 0.009, n)), index=dates)
    vix_vals = np.empty(n)
    v = 13.0
    for i in range(n):
        v = 13.0 + 0.7 * (v - 13.0) + rng.normal(0, 0.6)
        vix_vals[i] = v
    vix = pd.Series(np.clip(vix_vals, 9.0, 17.5), index=dates)
    tqqq = rng.normal(0.0010, 0.020, n)
    tqqq[50] = -0.10
    tqqq[120] = -0.08
    tqqq[200] = -0.06
    tqqq_ret = pd.Series(tqqq, index=dates)
    bil_ret = pd.Series(0.02 / 252.0, index=dates)
    return eq, spy, vix, tqqq_ret, bil_ret


def _cfg_a(lag: int, slip: float = 3.0) -> BacktestConfig:
    return BacktestConfig(
        start_date="2015-01-02", end_date="2016-03-01", universe=["SPY"],
        cash_buffer_enabled=True, cash_buffer_mode="vix_only", vix_threshold=30.0,
        leveraged_etf_enabled=True, leveraged_etf_ticker="TQQQ",
        leveraged_etf_sleeve_pct=0.55, leveraged_etf_vix_max=18.0,
        vix_velocity_gate_enabled=True, vix_velocity_multi_timeframe_enabled=True,
        vvix_gate_enabled=False, skew_gate_enabled=False,
        yield_curve_gate_enabled=False, credit_spread_gate_enabled=False,
        adaptive_sleeve_enabled=True,
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=1, position_recent_loss_threshold=-0.005,
        position_recent_loss_scale=0.0,
        overlay_signal_lag_days=lag, slippage_bps_per_side=slip,
    )


def _inputs_b(n: int = 60):
    """Clean isolated scenario: flat low VIX, a single -10% TQQQ day at idx 30."""
    dates = pd.bdate_range("2015-01-02", periods=n)
    eq = pd.Series(100_000 * (1.0003 ** np.arange(n)), index=dates)
    spy = pd.Series(200.0 * (1.0003 ** np.arange(n)), index=dates)
    vix = pd.Series(12.0, index=dates)
    tq = np.full(n, 0.001)
    tq[30] = -0.10
    tqqq_ret = pd.Series(tq, index=dates)
    bil_ret = pd.Series(0.02 / 252.0, index=dates)
    return eq, spy, vix, tqqq_ret, bil_ret


def _cfg_b(lag: int, slip: float = 0.0) -> BacktestConfig:
    return BacktestConfig(
        start_date="2015-01-02", end_date="2015-04-01", universe=["SPY"],
        cash_buffer_enabled=True, cash_buffer_mode="vix_only", vix_threshold=30.0,
        leveraged_etf_enabled=True, leveraged_etf_ticker="TQQQ",
        leveraged_etf_sleeve_pct=0.5, leveraged_etf_vix_max=18.0,
        vix_velocity_gate_enabled=False, vix_velocity_multi_timeframe_enabled=False,
        vvix_gate_enabled=False, skew_gate_enabled=False,
        yield_curve_gate_enabled=False, credit_spread_gate_enabled=False,
        adaptive_sleeve_enabled=False,
        position_recent_loss_gate_enabled=True,
        position_recent_loss_lookback_days=1, position_recent_loss_threshold=-0.02,
        position_recent_loss_scale=0.0,
        overlay_signal_lag_days=lag, slippage_bps_per_side=slip,
    )


# ── (a) lag=0 reproduces a frozen NAV (legacy behavior) and is deterministic ──
# Golden values captured from the engine at the time of the audit fix. They pin
# the lag=0 (look-ahead) path so future refactors can't silently change it.
GOLDEN_A_FINAL = 312653.34918024344
GOLDEN_A_MID = 165243.1283283802


def test_lag0_reproduces_frozen_nav(monkeypatch):
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_a()
    _patch_fetchers(monkeypatch, tqqq_ret, bil_ret)

    nav = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_a(lag=0))

    assert float(nav.iloc[-1]) == pytest.approx(GOLDEN_A_FINAL, rel=1e-9)
    assert float(nav.iloc[150]) == pytest.approx(GOLDEN_A_MID, rel=1e-9)

    # Determinism: a second run is bit-for-bit identical.
    nav2 = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_a(lag=0))
    np.testing.assert_allclose(nav.values, nav2.values, rtol=0, atol=0)


def test_lag_changes_the_nav(monkeypatch):
    """lag=1 (tradeable) must materially differ from lag=0 (look-ahead)."""
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_a()
    _patch_fetchers(monkeypatch, tqqq_ret, bil_ret)

    nav0 = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_a(lag=0))
    nav1 = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_a(lag=1))

    # Look-ahead inflates terminal value well above the tradeable variant.
    assert float(nav0.iloc[-1]) > float(nav1.iloc[-1]) * 1.5


# ── (b) lag=1 does NOT dodge the same-day crash that lag=0 dodges ─────────────
def test_lag1_does_not_dodge_same_day_crash(monkeypatch):
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_b()
    _patch_fetchers(monkeypatch, tqqq_ret, bil_ret)

    nav0 = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_b(lag=0))
    nav1 = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_b(lag=1))

    r0 = float(nav0.iloc[30] / nav0.iloc[29] - 1)  # day of the -10% TQQQ move
    r1 = float(nav1.iloc[30] / nav1.iloc[29] - 1)

    # lag=0 reads the -10% the same day and zeroes the sleeve → unscathed (positive).
    assert r0 > 0.0
    # lag=1 only knows yesterday's (calm) signal → holds the 50% sleeve into the
    # -10% day and takes ~ -5%. The look-ahead dodge is gone.
    assert r1 < -0.04
    assert r1 < r0


# ── (c) turnover slippage reduces NAV when the sleeve flips ───────────────────
def test_turnover_slippage_reduces_nav(monkeypatch):
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_b()
    _patch_fetchers(monkeypatch, tqqq_ret, bil_ret)

    nav_no_cost = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_b(lag=1, slip=0.0))
    nav_cost = _apply_cash_buffer_overlay(eq, spy, vix, _cfg_b(lag=1, slip=20.0))

    # The position-loss gate flips the 50% TQQQ sleeve on/off around the -10% day,
    # so turnover costs must bite when slippage_bps_per_side > 0.
    assert float(nav_cost.iloc[-1]) < float(nav_no_cost.iloc[-1])


# ── T1.4 strict_data: gate-input fetch failure raises instead of silently skipping
def test_strict_data_raises_on_leveraged_fetch_failure(monkeypatch):
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_b()
    monkeypatch.setattr(sb, "_fetch_bil_with_retry", lambda s, e: bil_ret)
    monkeypatch.setattr(sb, "_fetch_leveraged_etf_with_retry", lambda ticker, s, e: None)

    cfg = _cfg_b(lag=1)
    cfg.strict_data = True
    with pytest.raises(RuntimeError, match="strict_data"):
        _apply_cash_buffer_overlay(eq, spy, vix, cfg)


def test_strict_data_off_skips_gate_gracefully(monkeypatch):
    eq, spy, vix, tqqq_ret, bil_ret = _inputs_b()
    monkeypatch.setattr(sb, "_fetch_bil_with_retry", lambda s, e: bil_ret)
    monkeypatch.setattr(sb, "_fetch_leveraged_etf_with_retry", lambda ticker, s, e: None)

    cfg = _cfg_b(lag=1)  # strict_data defaults False
    nav = _apply_cash_buffer_overlay(eq, spy, vix, cfg)
    # No leverage applied (data missing) → NAV is finite and tracks equity-ish.
    assert np.isfinite(float(nav.iloc[-1]))


# ── T1.3 compute_metrics: Sharpe/Sortino use risk-free excess returns ─────────
def test_compute_metrics_sharpe_uses_excess_returns():
    dates = pd.bdate_range("2015-01-02", periods=252)
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0006, 0.01, 252)
    eq = pd.Series(100_000 * np.cumprod(1 + np.r_[0.0, rets[1:]]), index=dates)

    rf = 0.03 / TRADING_DAYS_PER_YEAR
    m = compute_metrics(eq, trades=[], initial_capital=100_000, rf_daily=rf)

    # Excess Sharpe < raw Sharpe whenever rf > 0 and vol > 0.
    assert m["sharpe"] < m["sharpe_raw"]
    # Zero risk-free reproduces the raw Sharpe.
    m0 = compute_metrics(eq, trades=[], initial_capital=100_000, rf_daily=0.0)
    assert m0["sharpe"] == pytest.approx(m0["sharpe_raw"], abs=1e-9)
    # A Series rf is accepted and aligned.
    rf_series = pd.Series(rf, index=dates)
    ms = compute_metrics(eq, trades=[], initial_capital=100_000, rf_daily=rf_series)
    assert ms["sharpe"] == pytest.approx(m["sharpe"], abs=1e-9)
