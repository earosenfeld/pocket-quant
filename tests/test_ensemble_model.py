"""Tests for ensemble_model.py (Exp48 — RF+XGB+GBM calibrated ensemble)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ensemble_model as em


def _synthetic_feat(ticker: str, n: int = 300) -> pd.DataFrame:
    """Minimal feature frame with Target column, no network needed."""
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    signal = rng.normal(size=n)
    cols = {
        "RSI_14": 50 + 10 * signal,
        "Momentum_20d": 0.01 * signal,
        "Volatility_20d": 0.02 + 0.005 * np.abs(signal),
        "BB_width": 0.04 + 0.01 * np.abs(signal),
        "MACD": 0.005 * signal,
        "Target": (signal > 0.2).astype(int),
    }
    return pd.DataFrame(cols, index=idx)


# ── _build_classifiers ────────────────────────────────────────────────────────

def test_build_classifiers_returns_three():
    clfs = em._build_classifiers()
    assert len(clfs) == 3, "must have exactly 3 (name, clf) pairs"
    names = [n for n, _ in clfs]
    assert "RF" in names
    assert "GBM" in names


def test_build_classifiers_names_unique():
    names = [n for n, _ in em._build_classifiers()]
    assert len(set(names)) == len(names), "classifier names must be unique"


# ── _fit_calibrated_ensemble ──────────────────────────────────────────────────

def _make_Xty(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


def test_fit_calibrated_ensemble_returns_three():
    X, y = _make_Xty()
    fitted = em._fit_calibrated_ensemble(X, y)
    assert len(fitted) == 3


def test_fit_calibrated_ensemble_predict_proba_shape():
    X, y = _make_Xty()
    fitted = em._fit_calibrated_ensemble(X, y)
    Xte = X[:10]
    for _, clf in fitted:
        proba = clf.predict_proba(Xte)
        assert proba.shape == (10, 2), "predict_proba must return (n,2)"


# ── _ensemble_proba ───────────────────────────────────────────────────────────

def test_ensemble_proba_shape_and_bounds():
    X, y = _make_Xty()
    fitted = em._fit_calibrated_ensemble(X, y)
    preds = em._ensemble_proba(fitted, X[:20])
    assert preds.shape == (20,)
    assert preds.min() >= 0.0
    assert preds.max() <= 1.0


def test_ensemble_proba_is_average():
    """Manual check: average of 3 constant predictors."""
    X, y = _make_Xty(n=150)
    fitted = em._fit_calibrated_ensemble(X, y)
    Xte = X[:5]
    manual = np.mean(
        [clf.predict_proba(Xte)[:, 1] for _, clf in fitted], axis=0
    )
    result = em._ensemble_proba(fitted, Xte)
    np.testing.assert_allclose(result, manual, rtol=1e-6)


# ── compute_verdict ───────────────────────────────────────────────────────────

def test_verdict_ship():
    results = [{"window": "W6", "buy_hit_55": 0.61, "buy_n_55": 100}]
    v, info = em.compute_verdict(results)
    assert v == "SHIP"
    assert info["delta_pp"] > 0


def test_verdict_park():
    results = [{"window": "W6", "buy_hit_55": 0.590, "buy_n_55": 100}]
    v, info = em.compute_verdict(results)
    assert v == "PARK"


def test_verdict_no_ship():
    results = [{"window": "W6", "buy_hit_55": 0.55, "buy_n_55": 100}]
    v, info = em.compute_verdict(results)
    assert v == "NO-SHIP"


def test_verdict_missing_w6():
    results = [{"window": "W5", "buy_hit_55": 0.65, "buy_n_55": 50}]
    v, _ = em.compute_verdict(results)
    assert v == "NO-SHIP"


# ── evaluate_ticker with injectable fetch ─────────────────────────────────────

def _mock_fetch_and_compute(monkeypatch, ticker_data: dict):
    """Monkeypatch fetch_ohlcv + compute_features to avoid network."""
    def fake_fetch(ticker, start, end, **kwargs):
        df = ticker_data.get(ticker)
        if df is None:
            raise ValueError(f"no data for {ticker}")
        return df

    def fake_compute(df, horizon=20):
        n = len(df)
        rng = np.random.default_rng(abs(hash(str(df.index[0]))) % (2**32))
        idx = df.index[-n:]
        signal = rng.normal(size=n)
        return pd.DataFrame({
            "RSI_14": 50 + 10 * signal,
            "Momentum_20d": 0.01 * signal,
            "Volatility_20d": 0.02 + 0.005 * np.abs(signal),
            "BB_width": 0.04 + 0.01 * np.abs(signal),
            "MACD": 0.005 * signal,
            "Target": (signal > 0.1).astype(int),
        }, index=idx)

    import data_pipeline
    monkeypatch.setattr(em, "fetch_ohlcv", fake_fetch)
    monkeypatch.setattr(em, "compute_features", fake_compute)
    # get_feature_columns must return the synthetic cols minus Target
    monkeypatch.setattr(
        em, "get_feature_columns",
        lambda df: ["RSI_14", "Momentum_20d", "Volatility_20d", "BB_width", "MACD", "Target"],
    )


def _make_ohlcv_df(n: int = 2000) -> pd.DataFrame:
    # Start early enough that filtered rows (>= window_start) still exist.
    # 2000 bdays from 2014-01-01 covers through ~2021-09, so 2019-01-01
    # window_start leaves ~700 rows after filtering — enough for training.
    idx = pd.date_range("2014-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "Open": 100 + rng.normal(size=n).cumsum(),
        "High": 101 + rng.normal(size=n).cumsum(),
        "Low": 99 + rng.normal(size=n).cumsum(),
        "Close": 100 + rng.normal(size=n).cumsum(),
        "Volume": np.abs(rng.normal(loc=1e6, size=n)),
    }, index=idx)


def test_evaluate_ticker_returns_expected_keys(monkeypatch):
    ohlcv = _make_ohlcv_df()
    _mock_fetch_and_compute(monkeypatch, {"AAPL": ohlcv})
    r = em.evaluate_ticker("AAPL", "2019-01-01", "2021-01-01")
    assert r is not None
    for key in ("ticker", "n_train", "n_test", "base_rate", "holdout_auc", "preds", "yte"):
        assert key in r, f"missing key: {key}"


def test_evaluate_ticker_preds_bounds(monkeypatch):
    ohlcv = _make_ohlcv_df()
    _mock_fetch_and_compute(monkeypatch, {"AAPL": ohlcv})
    r = em.evaluate_ticker("AAPL", "2019-01-01", "2021-01-01")
    assert r is not None
    assert r["preds"].min() >= 0.0
    assert r["preds"].max() <= 1.0


def test_evaluate_ticker_returns_none_on_error(monkeypatch):
    _mock_fetch_and_compute(monkeypatch, {})
    r = em.evaluate_ticker("ZZZZ", "2020-01-01", "2022-01-01")
    assert r is None
