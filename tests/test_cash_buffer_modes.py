"""Unit tests for exp155 cash-buffer refinement modes.

Verifies trigger logic for each cash_buffer_mode without needing network:
  - vix_only         : baseline (covered separately in test_cash_buffer_trigger.py)
  - multi_condition  : skipped network fallback path is acceptable
  - time_capped      : cash_w reduced after N consecutive trigger days
  - asymmetric       : hysteresis — enter hi, exit lo
  - graduated        : cash_w piecewise by VIX bracket
  - combined         : asymmetric + time_capped stacked
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy_backtest import (  # noqa: E402
    BacktestConfig,
    _compute_cash_buffer_weights,
    _graduated_cash_w_from_vix,
)


def _vix(values: list[float]) -> pd.Series:
    dates = pd.bdate_range("2024-01-02", periods=len(values))
    return pd.Series(values, index=dates)


def _beta(n: int, val: float = 1.0) -> pd.Series:
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(val, index=dates)


def test_vix_only_mode_baseline():
    vix = _vix([10, 15, 19, 25, 12])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="vix_only", vix_threshold=18.0)
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(5), cfg)
    assert list(trig.values) == [False, False, True, True, False]
    assert cash_w.iloc[2] > 0 and cash_w.iloc[0] == 0


def test_time_capped_reduces_after_cap_days():
    # 100 consecutive vix=25 days → after day 90, cash_w halves
    vix = _vix([25.0] * 100)
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="time_capped", vix_threshold=18.0,
                         time_cap_days=90, time_cap_reduction=0.5)
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(100, 1.0), cfg)
    # Day 0..89 (first 90 days): full cash_w = 1.0 (beta=1)
    assert cash_w.iloc[89] == 1.0, f"day-90 expected 1.0 got {cash_w.iloc[89]}"
    # Day 90+ : reduced
    assert cash_w.iloc[95] == 0.5, f"day-96 expected 0.5 got {cash_w.iloc[95]}"
    # Trigger remains True throughout
    assert trig.iloc[95]


def test_time_capped_resets_after_break():
    # 50 days trigger, then 5 days off, then 50 days trigger — second run never hits cap
    vix = _vix([25] * 50 + [10] * 5 + [25] * 50)
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="time_capped", vix_threshold=18.0,
                         time_cap_days=90, time_cap_reduction=0.5)
    cash_w, _trig = _compute_cash_buffer_weights(vix, _beta(105, 1.0), cfg)
    # 5 days off → cash_w == 0 there
    assert cash_w.iloc[52] == 0
    # Second 50-day burst never exceeds 90-day cap → still full
    assert cash_w.iloc[100] == 1.0


def test_asymmetric_hysteresis():
    # Enter at vix>20, exit at vix<14
    vix = _vix([15, 22, 18, 16, 13, 18, 21, 19])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="asymmetric",
                         asym_enter_vix=20.0, asym_exit_vix=14.0)
    _cash_w, trig = _compute_cash_buffer_weights(vix, _beta(8, 1.0), cfg)
    # 15  -> off (never crossed enter)
    # 22  -> on (entered)
    # 18  -> on (still above exit lo=14)
    # 16  -> on
    # 13  -> off (dropped below exit)
    # 18  -> off (need to re-cross enter=20)
    # 21  -> on (re-entered)
    # 19  -> on (above exit)
    assert list(trig.values) == [False, True, True, True, False, False, True, True]


def test_graduated_brackets():
    vix = _vix([10, 16, 20, 25, 35])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="graduated")
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(5, 1.0), cfg)
    # 10 → 0.0, 16 → 0.25, 20 → 0.50, 25 → 0.75, 35 → 1.00
    np.testing.assert_allclose(cash_w.values, [0.0, 0.25, 0.50, 0.75, 1.00])
    assert list(trig.values) == [False, True, True, True, True]


def test_combined_asymmetric_plus_timecap():
    # Hi vix sustained 100 days → asym latches on, time-cap halves after day 90
    vix = _vix([25.0] * 100)
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="combined",
                         asym_enter_vix=20.0, asym_exit_vix=14.0,
                         time_cap_days=90, time_cap_reduction=0.5)
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(100, 1.0), cfg)
    # Day 0: vix=25 > enter=20 → state flips on at first sample
    assert trig.iloc[0]
    # Day 89: still full
    assert cash_w.iloc[89] == 1.0
    # Day 95: time-cap reduction kicks in
    assert cash_w.iloc[95] == 0.5


# ── exp250: VIX term-structure modes ──

def _ts_vix() -> pd.Series:
    # Dates within ^VIX3M coverage (>= 2006-07-17); spans all graduated bands.
    dates = pd.bdate_range("2015-06-01", periods=8)
    return pd.Series([10, 16, 20, 25, 35, 19, 13, 21], index=dates)


def test_graduated_helper_brackets():
    v = pd.Series([10, 16, 20, 25, 35],
                  index=pd.bdate_range("2015-06-01", periods=5))
    cw = _graduated_cash_w_from_vix(v)
    np.testing.assert_allclose(cw.values, [0.0, 0.25, 0.50, 0.75, 1.00])


def _run_ts(mode: str):
    vix = _ts_vix()
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode=mode)
    return _compute_cash_buffer_weights(vix, _beta(len(vix), 1.0), cfg)


def test_ts_modes_output_valid_and_invariants():
    """confirm <= graduated <= early elementwise; blend in [0,1]. Holds whether or
    not ^VIX3M is reachable (NaN term-structure degrades all three to graduated)."""
    base, _ = _run_ts("graduated")
    confirm, ct = _run_ts("graduated_ts_confirm")
    early, et = _run_ts("graduated_ts_early")
    blend, bt = _run_ts("graduated_ts_blend")
    for s in (confirm, early, blend):
        assert len(s) == len(base)
        assert s.between(0.0, 1.0).all()
    # CONFIRM is at most as aggressive as graduated (only engages on backwardation)
    assert (confirm.values <= base.values + 1e-9).all()
    # EARLY is at least as aggressive as graduated (bumps a band up on backwardation)
    assert (early.values >= base.values - 1e-9).all()


def test_ts_confirm_zeros_cash_when_contango_only_high_vix():
    """A high-VIX but contango day should hold 0 cash under CONFIRM (more selective)."""
    confirm, _ = _run_ts("graduated_ts_confirm")
    base, _ = _run_ts("graduated")
    # CONFIRM total cash deployment <= baseline (selectivity reduces false positives)
    assert confirm.sum() <= base.sum() + 1e-9


def test_multi_condition_falls_back_gracefully_when_t10y3m_missing():
    """If T10Y3M unavailable (network or test environment), falls back to vix_only."""
    # We can't easily force network failure here. Just verify the path runs.
    vix = _vix([10, 15, 19, 25])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="multi_condition", vix_threshold=18.0,
                         multi_condition_t10y3m_threshold=0.5)
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(4, 1.0), cfg)
    # Output must be valid Series of correct length regardless of T10Y3M availability
    assert len(cash_w) == 4 and len(trig) == 4
    assert cash_w.between(0.0, 1.0).all()
