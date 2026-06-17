"""Tests for pooled_model.py (Exp39 — pooled cross-sectional ML model)."""

import numpy as np
import pandas as pd
import pytest

import pooled_model as pm


def _synthetic_feature_frame(ticker: str, start: str, end: str, n: int = 900) -> pd.DataFrame:
    """Stand-in for data_pipeline.build_feature_matrix — no network.

    Returns a frame shaped like compute_features output: DatetimeIndex,
    every SCALE_FREE feature column, plus a `Target` column. Deterministic
    per-ticker so tests are reproducible.
    """
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    idx = pd.date_range("2014-01-01", periods=n, freq="B")
    data = {col: rng.normal(size=n) for col in pm.SCALE_FREE_FEATURES}
    # A faintly learnable target so the model has something to fit.
    signal = data["RSI_14"] + 0.5 * data["Momentum_20d"]
    data["Target"] = (signal > np.median(signal)).astype(int)
    # Absolute-scale columns that must be filtered out by scale_free_columns.
    data["SMA_20"] = rng.normal(loc=100, scale=5, size=n)
    data["OBV"] = rng.normal(loc=1e6, scale=1e5, size=n)
    return pd.DataFrame(data, index=idx)


def test_pooling_produces_expected_shape():
    """pool_tickers stacks every ticker's rows into one sorted frame."""
    tickers = ["AAA", "BBB", "CCC"]
    pooled = pm.pool_tickers(tickers, "2014-01-01", "2017-01-01", feature_fn=_synthetic_feature_frame)

    # One block of 900 rows per ticker.
    assert len(pooled) == 900 * len(tickers)
    assert set(pooled["Ticker"].unique()) == set(tickers)
    # Date/Ticker/Target present; absolute-scale columns filtered out.
    assert {"Date", "Ticker", "Target"}.issubset(pooled.columns)
    assert "SMA_20" not in pooled.columns and "OBV" not in pooled.columns
    # Sorted chronologically so positional time-series splits stay valid.
    assert pooled["Date"].is_monotonic_increasing
    # Only the scale-free allowlist survives as feature columns.
    assert set(pm.scale_free_columns(pooled)) == set(pm.SCALE_FREE_FEATURES)


def test_ticker_embedding_present():
    """add_ticker_embedding attaches a contiguous integer ticker_id column."""
    pooled = pm.pool_tickers(
        ["AAA", "BBB", "CCC"], "2014-01-01", "2017-01-01", feature_fn=_synthetic_feature_frame
    )
    embedded, mapping = pm.add_ticker_embedding(pooled)

    assert pm.TICKER_ID_COL in embedded.columns
    # One id per ticker, contiguous 0..n-1.
    assert sorted(mapping.values()) == [0, 1, 2]
    assert set(embedded[pm.TICKER_ID_COL].unique()) == {0, 1, 2}
    # Mapping is consistent with the Ticker column.
    for tk, tid in mapping.items():
        assert (embedded.loc[embedded["Ticker"] == tk, pm.TICKER_ID_COL] == tid).all()


def test_model_trains_without_error():
    """train_pooled_model fits end-to-end and returns sane W6 metrics."""
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    pooled = pm.pool_tickers(
        tickers, "2014-01-01", "2018-01-01", feature_fn=_synthetic_feature_frame
    )
    res = pm.train_pooled_model(pooled, test_start="2016-06-01", test_end="2017-06-01")

    assert res["n_train_rows"] > 0 and res["n_test_rows"] > 0
    assert res["n_tickers"] == len(tickers)
    # ticker_id is included in the feature matrix.
    assert pm.TICKER_ID_COL in res["feature_cols"]
    # AUC is a valid probability-of-ordering score.
    assert 0.0 <= res["w6_test_auc"] <= 1.0
    # Synthetic target is learnable, so the model should clear chance.
    assert res["w6_test_auc"] > 0.55
    assert res["model"] is not None and res["scaler"] is not None


def test_buy_hit_rate_precision_semantics():
    """buy_hit_rate is the precision of positive predictions above threshold."""
    y = np.array([1, 1, 0, 0, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    # Threshold 0.5 fires on the first three rows → 2 of 3 are Target==1.
    assert pm.buy_hit_rate(y, probs, threshold=0.5) == pytest.approx(2 / 3)
    # Threshold above every prob → no fires → NaN.
    assert np.isnan(pm.buy_hit_rate(y, probs, threshold=0.99))


def test_scale_free_columns_filters_absolute_features():
    """scale_free_columns drops absolute price-level features."""
    df = pd.DataFrame(
        {"RSI_14": [1.0], "Momentum_5d": [0.1], "SMA_20": [100.0], "OBV": [1e6]}
    )
    cols = pm.scale_free_columns(df)
    assert "RSI_14" in cols and "Momentum_5d" in cols
    assert "SMA_20" not in cols and "OBV" not in cols
