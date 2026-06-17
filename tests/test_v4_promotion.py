"""exp168 V4 promotion — guards the default flip + backward compat.

After exp158 OOS validation, `BacktestConfig.cash_buffer_mode` default changed
from "vix_only" to "graduated". This test pins:
  1. New default is "graduated".
  2. Explicit cash_buffer_mode="vix_only" still produces the legacy binary trigger
     (so historical experiments reproduce).
  3. graduated trigger matches the 5-band spec end-to-end.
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
)


def _vix(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-02", periods=len(values)))


def _beta(n, val=1.0):
    return pd.Series(val, index=pd.bdate_range("2024-01-02", periods=n))


def test_default_cash_buffer_mode_is_graduated():
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[])
    assert cfg.cash_buffer_mode == "graduated", (
        f"V4 promotion (exp168) expected default 'graduated', got {cfg.cash_buffer_mode!r}"
    )


def test_vix_only_backward_compat_preserved():
    """Old experiments pinning vix_only must still see the binary trigger."""
    vix = _vix([10, 17, 19, 25, 12])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[],
                         cash_buffer_mode="vix_only", vix_threshold=18.0)
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(5), cfg)
    assert list(trig.values) == [False, False, True, True, False]
    assert cash_w.iloc[2] == 1.0 and cash_w.iloc[0] == 0.0


def test_graduated_default_produces_5band_sleeve():
    """Default config + graduated mode → piecewise cash sleeve per VIX band."""
    vix = _vix([10, 16, 20, 25, 35])
    cfg = BacktestConfig(start_date="x", end_date="x", universe=[])
    cash_w, trig = _compute_cash_buffer_weights(vix, _beta(5, 1.0), cfg)
    np.testing.assert_allclose(cash_w.values, [0.0, 0.25, 0.50, 0.75, 1.00])
    assert list(trig.values) == [False, True, True, True, True]
