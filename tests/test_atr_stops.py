# -*- coding: utf-8 -*-
"""Tests for ATR-based trailing stop width (trailing_stops.py)."""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trailing_stops import (
    compute_atr,
    atr_stop_width_pct,
    ATR_MIN_WIDTH_PCT,
    ATR_MAX_WIDTH_PCT,
    ATR_DEFAULT_PERIOD,
)


def _make_ohlcv(n: int, close: float = 100.0, half_range: float = 1.0) -> pd.DataFrame:
    """Synthetic OHLCV with constant close and fixed H-L range."""
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + half_range,
            "Low": close - half_range,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=dates,
    )


class TestComputeAtr:
    def test_atr_constant_range(self):
        """With constant H-L=2 and prices not moving, ATR=2."""
        # H=101, L=99, C=100 every day → TR=max(2,1,1)=2, ATR=2
        df = _make_ohlcv(n=20, close=100.0, half_range=1.0)
        result = compute_atr(df, period=14)
        assert result is not None
        assert abs(result - 2.0) < 1e-9

    def test_atr_insufficient_history_returns_none(self):
        """Less than period+1 rows → None."""
        df = _make_ohlcv(n=13, close=100.0, half_range=1.0)
        result = compute_atr(df, period=14)
        assert result is None

    def test_atr_exactly_period_plus_one_rows(self):
        """Exactly period+1 rows is the minimum needed — should return a value."""
        df = _make_ohlcv(n=15, close=100.0, half_range=1.0)
        result = compute_atr(df, period=14)
        assert result is not None
        assert abs(result - 2.0) < 1e-9

    def test_atr_none_on_empty_df(self):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        result = compute_atr(df, period=14)
        assert result is None


class TestAtrStopWidthPct:
    def test_basic_formula(self):
        """$100 stock, ATR=$2 (half_range=1 → H-L=2), multiplier=2.5 → 5%."""
        # H=101, L=99, C=100; TR=max(2,1,1)=2; ATR=2
        # width = 2.5*2/100*100 = 5.0%; VIX=20 (NORMAL, mult=1.0) → 5.0%
        # At the 5% floor — result should still be 5%
        df = _make_ohlcv(n=20, close=100.0, half_range=1.0)
        result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=20.0)
        assert result is not None
        assert abs(result - 5.0) < 1e-6

    def test_clamp_floor(self):
        """Extremely low ATR → clamped to 5% floor."""
        # half_range=0.001 → H-L=0.002; TR=max(0.002,0.001,0.001)=0.002
        # ATR≈0.002; width = 2.5*0.002/100*100 = 0.005% → clamped to 5%
        df = _make_ohlcv(n=20, close=100.0, half_range=0.001)
        result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=20.0)
        assert result is not None
        assert result == ATR_MIN_WIDTH_PCT

    def test_clamp_ceiling(self):
        """Extremely high ATR → clamped to 25% ceiling."""
        # half_range=10 → H-L=20; TR=max(20,10,10)=20
        # ATR=20; width=2.5*20/100*100=50% → clamped to 25%
        df = _make_ohlcv(n=20, close=100.0, half_range=10.0)
        result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=20.0)
        assert result is not None
        assert result == ATR_MAX_WIDTH_PCT

    def test_high_vol_vix_widens(self):
        """HIGH_VOL regime (VIX > 22) widens the stop width by 1.25x."""
        # half_range=2 → H-L=4; ATR=4; width_pre_vix=2.5*4/100*100=10%
        # VIX=25 (HIGH_VOL, 1.25x) → 12.5%
        df = _make_ohlcv(n=20, close=100.0, half_range=2.0)
        normal_result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=18.0)
        high_vol_result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=25.0)
        assert normal_result is not None
        assert high_vol_result is not None
        assert abs(high_vol_result - normal_result * 1.25) < 1e-6

    def test_insufficient_history_returns_none(self):
        """Less than ATR_DEFAULT_PERIOD+1 rows → None."""
        df = _make_ohlcv(n=13, close=100.0, half_range=1.0)
        result = atr_stop_width_pct(df, atr_multiplier=2.5, vix_value=20.0)
        assert result is None
