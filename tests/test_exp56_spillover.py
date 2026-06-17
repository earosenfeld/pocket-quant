"""Tests for exp56_momentum_spillover.py — sector peer return features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import exp56_momentum_spillover as e56
from exp56_momentum_spillover import (
    SPILLOVER_COLS,
    TICKER_SECTOR_MAP,
    _get_sector,
    add_spillover_features,
    build_peer_return_features,
    train_pooled_model_exp56,
)
import pooled_model as pm


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------

def _make_close_df(tickers: list[str], n: int = 200) -> dict[str, pd.Series]:
    """Build synthetic close price series (random walk) keyed by ticker."""
    close_frames: dict[str, pd.Series] = {}
    for i, ticker in enumerate(tickers):
        rng = np.random.default_rng(i * 42 + 7)
        returns = rng.normal(0.001, 0.02, n)
        prices = 100.0 * np.cumprod(1 + returns)
        idx = pd.date_range("2018-01-01", periods=n, freq="B")
        close_frames[ticker] = pd.Series(prices, index=idx, name="Close")
    return close_frames


def _mock_fetch_ohlcv(close_map: dict[str, pd.Series]):
    """Return a mock fetch_ohlcv that returns synthetic OHLCV from close_map."""
    def _fetch(ticker: str, start: str, end: str, **kwargs) -> pd.DataFrame:
        if ticker not in close_map:
            raise ValueError(f"no mock data for {ticker}")
        s = close_map[ticker]
        df = pd.DataFrame({
            "Open": s.values,
            "High": s.values * 1.01,
            "Low": s.values * 0.99,
            "Close": s.values,
            "Volume": np.ones(len(s)) * 1_000_000,
        }, index=s.index)
        return df
    return _fetch


def _synthetic_feature_frame(ticker: str, start: str, end: str, n: int = 1000) -> pd.DataFrame:
    """Minimal stand-in for build_feature_matrix — no network."""
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    idx = pd.date_range("2013-01-01", periods=n, freq="B")
    data = {col: rng.normal(size=n) for col in pm.SCALE_FREE_FEATURES}
    signal = data["RSI_14"] + 0.5 * data["Momentum_20d"]
    data["Target"] = (signal > np.median(signal)).astype(int)
    return pd.DataFrame(data, index=idx)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_sector_map_covers_exp47_tickers():
    """All 40 exp47 tickers should have a sector assignment."""
    exp47_tickers = [
        "AMD", "AMZN", "ARKK", "BA", "BABA", "BAC", "BND", "CVS", "DG", "DIS",
        "EDIT", "EEM", "GOOGL", "ILMN", "INO", "INTC", "JD", "JNJ", "META", "MSFT",
        "NIO", "NVDA", "PATH", "PINS", "PLTR", "PTON", "PYPL", "QQQ", "SCHD", "SCHG",
        "SHOP", "T", "TDOC", "TSLA", "USB", "VGT", "VOO", "VTI", "WBD", "ZM",
    ]
    missing = [t for t in exp47_tickers if t not in TICKER_SECTOR_MAP]
    assert missing == [], f"Missing sector mapping for: {missing}"


def test_get_sector_unknown_fallback():
    """Unknown tickers return 'Unknown' rather than raising."""
    assert _get_sector("XYZXYZ") == "Unknown"
    assert _get_sector("NVDA") == "IT"


def test_build_peer_return_features_shape(monkeypatch):
    """build_peer_return_features returns a row per (ticker, date)."""
    tickers = ["AMD", "INTC", "NVDA"]  # all IT sector
    close_map = _make_close_df(tickers, n=60)
    monkeypatch.setattr(e56, "fetch_ohlcv", _mock_fetch_ohlcv(close_map))

    peer_df = build_peer_return_features(tickers, "2018-01-01", "2019-01-01")

    assert set(peer_df.columns) >= {"Ticker", "Date", "peer_return_1d", "peer_return_5d"}
    # One row per (ticker, date)
    assert peer_df.groupby(["Ticker", "Date"]).size().max() == 1
    # Should have rows for each ticker
    assert set(peer_df["Ticker"].unique()) == set(tickers)


def test_peer_return_1d_is_pit_safe(monkeypatch):
    """peer_return_1d on date t must equal avg peer daily return from t-2 to t-1."""
    # Use 3 IT-sector tickers so AMD has 2 peers (INTC, NVDA)
    tickers = ["AMD", "INTC", "NVDA"]
    close_map = _make_close_df(tickers, n=30)
    monkeypatch.setattr(e56, "fetch_ohlcv", _mock_fetch_ohlcv(close_map))

    peer_df = build_peer_return_features(tickers, "2018-01-01", "2019-01-01")

    # For AMD on date t, peer_return_1d should be mean of INTC and NVDA shifted 1-day returns
    amd_rows = peer_df[peer_df["Ticker"] == "AMD"].set_index("Date").sort_index()

    # Manually compute: daily_ret.shift(1) for INTC and NVDA, then average
    intc_prices = close_map["INTC"].sort_index()
    nvda_prices = close_map["NVDA"].sort_index()
    intc_ret = intc_prices.pct_change().shift(1)
    nvda_ret = nvda_prices.pct_change().shift(1)
    expected_1d = ((intc_ret + nvda_ret) / 2).rename("peer_return_1d")

    # Check on dates where both are not NaN
    common = amd_rows.index.intersection(expected_1d.dropna().index)
    assert len(common) > 5
    pd.testing.assert_series_equal(
        amd_rows.loc[common, "peer_return_1d"],
        expected_1d.loc[common],
        check_names=False,
        check_freq=False,
        atol=1e-10,
    )


def test_singleton_sector_gets_nan_fill(monkeypatch):
    """Singleton sector tickers (BND) get NaN peer return, filled to 0.0 after merge."""
    tickers = ["BND"]
    close_map = _make_close_df(tickers, n=30)
    monkeypatch.setattr(e56, "fetch_ohlcv", _mock_fetch_ohlcv(close_map))

    peer_df = build_peer_return_features(tickers, "2018-01-01", "2019-01-01")
    bnd_rows = peer_df[peer_df["Ticker"] == "BND"]

    # All peer returns should be NaN (no peers)
    assert bnd_rows["peer_return_1d"].isna().all()
    assert bnd_rows["peer_return_5d"].isna().all()


def test_add_spillover_features_merge_and_fillna():
    """add_spillover_features merges peer returns and fills NaN with 0.0."""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    pooled = pd.DataFrame({
        "Date": dates,
        "Ticker": ["AMD"] * 5,
        "RSI_14": np.random.default_rng(0).normal(size=5),
        "Target": [1, 0, 1, 0, 1],
    })

    peer = pd.DataFrame({
        "Date": dates,
        "Ticker": ["AMD"] * 5,
        "peer_return_1d": [0.01, np.nan, 0.02, -0.01, 0.005],
        "peer_return_5d": [0.03, 0.01, np.nan, -0.02, 0.01],
    })

    result = add_spillover_features(pooled, peer)

    assert "peer_return_1d" in result.columns
    assert "peer_return_5d" in result.columns
    # NaN values should be filled with 0.0
    assert result["peer_return_1d"].isna().sum() == 0
    assert result["peer_return_5d"].isna().sum() == 0
    # Non-NaN values preserved
    assert result["peer_return_1d"].iloc[0] == pytest.approx(0.01)
    assert result["peer_return_1d"].iloc[1] == pytest.approx(0.0)  # was NaN


def test_train_pooled_model_exp56_with_spillover():
    """train_pooled_model_exp56 runs end-to-end with spillover features."""
    tickers = ["A1", "A2", "A3", "A4"]
    pooled = pm.pool_tickers(
        tickers, "2014-01-01", "2018-01-01", feature_fn=_synthetic_feature_frame
    )
    # Add synthetic spillover features (random, just to test the pipeline)
    rng = np.random.default_rng(99)
    pooled["peer_return_1d"] = rng.normal(0, 0.01, len(pooled))
    pooled["peer_return_5d"] = rng.normal(0, 0.03, len(pooled))

    res = train_pooled_model_exp56(
        pooled, use_spillover=True,
        test_start="2016-06-01", test_end="2017-06-01",
    )

    assert res["n_train_rows"] > 0
    assert 0.0 <= res["w6_test_auc"] <= 1.0
    assert "peer_return_1d" in res["feature_cols"]
    assert "peer_return_5d" in res["feature_cols"]
    assert res["n_features"] == len(pm.SCALE_FREE_FEATURES) + 1 + 2  # +ticker_id +2 spillover


def test_train_pooled_model_exp56_without_spillover():
    """train_pooled_model_exp56 without spillover excludes spillover columns."""
    tickers = ["A1", "A2", "A3", "A4"]
    pooled = pm.pool_tickers(
        tickers, "2014-01-01", "2018-01-01", feature_fn=_synthetic_feature_frame
    )
    pooled["peer_return_1d"] = 0.0
    pooled["peer_return_5d"] = 0.0

    res = train_pooled_model_exp56(
        pooled, use_spillover=False,
        test_start="2016-06-01", test_end="2017-06-01",
    )

    assert "peer_return_1d" not in res["feature_cols"]
    assert "peer_return_5d" not in res["feature_cols"]
    assert res["n_features"] == len(pm.SCALE_FREE_FEATURES) + 1  # +ticker_id only


def test_verdict_ship_condition():
    """_verdict returns SHIP when W6 BUY@0.55 >= 58%."""
    w6_with = {"buy_hit_rate_055": 0.59}
    w6_without = {"buy_hit_rate_055": 0.57}
    verdict, _ = e56._verdict(w6_with, w6_without)
    assert verdict == "SHIP"


def test_verdict_no_ship_condition():
    """_verdict returns NO-SHIP when spillover doesn't beat exp47 baseline."""
    w6_with = {"buy_hit_rate_055": 0.55}
    w6_without = {"buy_hit_rate_055": 0.57}
    verdict, _ = e56._verdict(w6_with, w6_without)
    assert verdict == "NO-SHIP"
