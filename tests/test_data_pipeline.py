"""Tests for data_pipeline module."""

import numpy as np
import pandas as pd
import pytest

from data_pipeline import compute_features, get_feature_columns, _compute_rsi, _compute_atr


class TestComputeFeatures:
    def test_output_shape(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        assert len(result) > 0
        assert len(result) < len(sample_ohlcv)  # NaN rows dropped

    def test_no_nans(self, sample_features):
        assert not sample_features.isna().any().any()

    def test_has_target(self, sample_features):
        assert "Target" in sample_features.columns
        assert set(sample_features["Target"].unique()).issubset({0, 1})

    def test_has_return(self, sample_features):
        assert "Return" in sample_features.columns

    def test_horizon_default_backward_compatible(self, sample_ohlcv):
        # horizon=None must match FORWARD_HORIZON_DAYS (20 since exp43 promotion).
        from data_pipeline import FORWARD_HORIZON_DAYS
        default = compute_features(sample_ohlcv)
        explicit = compute_features(sample_ohlcv, horizon=FORWARD_HORIZON_DAYS)
        assert default["Target"].equals(explicit["Target"])

    def test_horizon_alters_target(self, sample_ohlcv):
        # A longer horizon (exp41: 20d) yields a different target labeling.
        h5 = compute_features(sample_ohlcv, horizon=5)
        h20 = compute_features(sample_ohlcv, horizon=20)
        assert "Target" in h20.columns
        assert set(h20["Target"].unique()).issubset({0, 1})
        common = h5.index.intersection(h20.index)
        assert not h5.loc[common, "Target"].equals(h20.loc[common, "Target"])

    def test_feature_columns_exclude_ohlcv(self, sample_features):
        feature_cols = get_feature_columns(sample_features)
        for col in ["Open", "High", "Low", "Close", "Volume", "Target", "Return"]:
            assert col not in feature_cols

    def test_sma_values(self, sample_features):
        assert "SMA_20" in sample_features.columns
        assert "SMA_50" in sample_features.columns
        assert "SMA_200" in sample_features.columns

    def test_rsi_range(self, sample_features):
        rsi = sample_features["RSI_14"]
        assert rsi.min() >= 0
        assert rsi.max() <= 100

    def test_bollinger_bands_order(self, sample_features):
        assert (sample_features["BB_Upper"] >= sample_features["BB_Lower"]).all()

    def test_stochastic_range(self, sample_features):
        assert sample_features["Stoch_K"].min() >= -1  # Allow small float error
        assert sample_features["Stoch_K"].max() <= 101

    def test_lookback_features_exist(self, sample_features):
        for w in [5, 10, 20]:
            assert f"Momentum_{w}d" in sample_features.columns
            assert f"Volatility_{w}d" in sample_features.columns

    def test_lag_features_exist(self, sample_features):
        for lag in [1, 2, 3, 5]:
            assert f"Return_Lag{lag}" in sample_features.columns

    def test_candlestick_features(self, sample_features):
        assert "Body_Size" in sample_features.columns
        assert "Upper_Shadow" in sample_features.columns
        assert "Lower_Shadow" in sample_features.columns

    def test_minimum_feature_count(self, sample_features):
        feature_cols = get_feature_columns(sample_features)
        assert len(feature_cols) >= 25  # Should have 25+ features


class TestRSI:
    def test_rsi_basic(self):
        # Monotonically increasing should give RSI close to 100
        close = np.arange(1, 101, dtype=float)
        index = pd.RangeIndex(100)
        rsi = _compute_rsi(close, 14, index)
        assert rsi.iloc[-1] > 90

    def test_rsi_flat(self):
        close = np.ones(100) * 50.0
        index = pd.RangeIndex(100)
        rsi = _compute_rsi(close, 14, index)
        # Flat price → RSI near 50 (actually near 100 due to no losses, but gains are also 0)
        # With the eps guard, it should be defined
        assert not np.isnan(rsi.iloc[-1])


class TestATR:
    def test_atr_positive(self, sample_ohlcv):
        high = sample_ohlcv["High"].values
        low = sample_ohlcv["Low"].values
        close = sample_ohlcv["Close"].values
        atr = _compute_atr(high, low, close, 14, sample_ohlcv.index)
        valid = atr.dropna()
        assert (valid >= 0).all()
