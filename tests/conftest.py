"""Shared test fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv():
    """Generate 500 days of synthetic OHLCV data."""
    np.random.seed(42)
    n = 500
    dates = pd.bdate_range(start="2020-01-01", periods=n)

    # Random walk price
    returns = np.random.normal(0.0005, 0.02, n)
    close = 100.0 * np.cumprod(1 + returns)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.random.randint(1_000_000, 50_000_000, n).astype(float)

    df = pd.DataFrame({
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    }, index=dates)

    return df


@pytest.fixture
def sample_features(sample_ohlcv):
    """Generate feature matrix from synthetic data."""
    from data_pipeline import compute_features
    return compute_features(sample_ohlcv)
