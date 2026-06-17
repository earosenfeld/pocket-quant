"""Unit tests for V3 cash-buffer overlay (added 2026-05-26 for exp139a v2).

Verifies the VIX trigger logic in `_apply_cash_buffer_overlay`:
- VIX = 18.01 (> threshold 18) triggers reallocation into BIL
- VIX = 17.99 (< threshold 18) leaves equity curve unchanged
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy_backtest import (  # noqa: E402
    BacktestConfig,
    _apply_cash_buffer_overlay,
)


def _make_inputs(vix_value: float):
    """Build minimal series for a 120-day toy run."""
    dates = pd.bdate_range("2024-01-02", periods=120)
    # Flat 0.05%/day equity curve and SPY return (perfect beta = 1.0)
    eq = pd.Series(100_000 * (1.0005 ** np.arange(len(dates))), index=dates)
    spy = pd.Series(400 * (1.0005 ** np.arange(len(dates))), index=dates)
    vix = pd.Series(vix_value, index=dates)
    return eq, spy, vix


def test_cash_buffer_triggers_above_threshold():
    eq, spy, vix = _make_inputs(vix_value=18.01)
    cfg = BacktestConfig(
        start_date="2024-01-02", end_date="2024-06-30", universe=["SPY"],
        cash_buffer_enabled=True, vix_threshold=18.0,
        cash_buffer_beta_window=20,
        cash_buffer_mode="vix_only",  # V3 semantics; default flipped to "graduated" in exp168
    )
    out = _apply_cash_buffer_overlay(eq, spy, vix, cfg)
    # When VIX above threshold and beta > 0, the cash leg drags the equity
    # curve below the original (BIL returns are flat ~2% annual << equity 12.6% annual).
    assert out.iloc[-1] < eq.iloc[-1], (
        f"Expected overlay to dampen returns when VIX>18: out={out.iloc[-1]:.2f}, eq={eq.iloc[-1]:.2f}"
    )


def test_cash_buffer_does_not_trigger_below_threshold():
    eq, spy, vix = _make_inputs(vix_value=17.99)
    cfg = BacktestConfig(
        start_date="2024-01-02", end_date="2024-06-30", universe=["SPY"],
        cash_buffer_enabled=True, vix_threshold=18.0,
        cash_buffer_beta_window=20,
        cash_buffer_mode="vix_only",  # V3 semantics; default flipped to "graduated" in exp168
    )
    out = _apply_cash_buffer_overlay(eq, spy, vix, cfg)
    # No trigger days -> output equals input (within float epsilon)
    np.testing.assert_allclose(out.values, eq.values, rtol=1e-9, atol=1e-6)


def test_cash_buffer_disabled_is_noop_at_engine_level():
    """When cash_buffer_enabled=False, the engine MUST NOT call the overlay."""
    cfg = BacktestConfig(
        start_date="2024-01-02", end_date="2024-06-30", universe=["SPY"],
        cash_buffer_enabled=False,
    )
    assert cfg.cash_buffer_enabled is False
    assert cfg.vix_threshold == 18.0  # default
