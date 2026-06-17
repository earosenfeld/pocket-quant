"""Tests for correlation.py diversification scoring and candidate ranking."""

import sys

import numpy as np
import pandas as pd
import pytest

# Import data_pipeline early so it's in sys.modules and can be monkeypatched
import data_pipeline  # noqa: F401 (side-effect: registers in sys.modules)

import correlation as corr_mod
from correlation import compute_diversification_score, rank_buy_candidates_by_diversification


def _make_returns(n: int = 90, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.01, n), dtype=float)


def _make_holdings_df(*series_list, names=None) -> pd.DataFrame:
    names = names or [f"HOLD{i}" for i in range(len(series_list))]
    return pd.DataFrame({name: s for name, s in zip(names, series_list)})


def _make_price_df(returns_series: pd.Series) -> pd.DataFrame:
    prices = (1 + returns_series).cumprod() * 100
    return pd.DataFrame({"Close": prices.values}, dtype=float)


def _patch_test_env(monkeypatch, ticker_returns_map: dict):
    """Patch fetch_ohlcv + disable file cache for clean test isolation."""
    dp = sys.modules.get("data_pipeline")
    if dp:
        def mock_fetch(ticker, start, end, **kw):
            if ticker not in ticker_returns_map:
                raise ValueError(f"Unexpected ticker in mock: {ticker}")
            return _make_price_df(ticker_returns_map[ticker])
        monkeypatch.setattr(dp, "fetch_ohlcv", mock_fetch)

    # Bypass file cache: always return empty, never write
    monkeypatch.setattr(corr_mod, "_load_diversification_cache", lambda: {})
    monkeypatch.setattr(corr_mod, "_save_diversification_cache", lambda cache: None)


# ── compute_diversification_score ────────────────────────────────────────────

def test_perfectly_correlated_scores_near_zero(monkeypatch):
    """Candidate returns identical to a holding → diversification_score ≈ 0, tier=HIGH."""
    base = _make_returns(90, seed=1)
    holdings_df = _make_holdings_df(base, names=["AAPL"])

    # Candidate is nearly identical: add tiny noise so std > 0
    cand_ret = base + _make_returns(90, seed=999) * 0.00001
    _patch_test_env(monkeypatch, {"MSFT": cand_ret})

    result = compute_diversification_score("MSFT", holdings_df)
    assert result is not None
    assert result["diversification_score"] < 0.15, (
        f"Perfectly correlated candidate should score near 0, got {result['diversification_score']}"
    )
    assert result["diversification_tier"] == "HIGH"


def test_zero_correlation_scores_near_one(monkeypatch):
    """Candidate orthogonal to holdings → score near 1 and tier = LOW."""
    rng = np.random.default_rng(99)
    hold_ret = pd.Series(rng.normal(0, 0.01, 90))
    # Independent candidate returns: different seed, shuffled
    cand_ret = pd.Series(rng.permutation(rng.normal(0, 0.01, 90)))

    holdings_df = _make_holdings_df(hold_ret, names=["AAPL"])
    _patch_test_env(monkeypatch, {"GOOG": cand_ret})

    result = compute_diversification_score("GOOG", holdings_df)
    assert result is not None
    assert result["diversification_score"] > 0.5, (
        f"Orthogonal candidate should score well above 0.5, got {result['diversification_score']}"
    )
    assert result["diversification_tier"] in ("LOW", "MEDIUM")


def test_empty_holdings_returns_score_one():
    """Cold start: no holdings → diversification_score=1.0, tier=LOW."""
    result = compute_diversification_score("MSFT", None)
    assert result is not None
    assert result["diversification_score"] == 1.0
    assert result["diversification_tier"] == "LOW"

    result2 = compute_diversification_score("MSFT", pd.DataFrame())
    assert result2 is not None
    assert result2["diversification_score"] == 1.0


def test_non_tradeable_ticker_returns_none():
    """CVR/CUSIP symbols → returns None gracefully without raising."""
    assert compute_diversification_score("000CVR000", pd.DataFrame()) is None
    assert compute_diversification_score("111CVR111", pd.DataFrame()) is None
    assert compute_diversification_score("", pd.DataFrame()) is None
    assert compute_diversification_score(None, pd.DataFrame()) is None


# ── rank_buy_candidates_by_diversification ───────────────────────────────────

def test_rank_reorders_high_corr_below_low_corr(monkeypatch):
    """High-corr candidate drops below low-corr candidate of the same original inst_score."""
    rng = np.random.default_rng(7)
    base_hold = pd.Series(rng.normal(0, 0.01, 90))
    holdings_df = _make_holdings_df(base_hold, names=["AAPL"])

    # AHIC (AI High-corr) uses nearly identical returns to AAPL holding
    ahic_ret = base_hold + pd.Series(rng.normal(0, 0.0001, 90))
    # ALOW (A Low-corr) uses independent noise
    alow_ret = pd.Series(rng.normal(0, 0.01, 90))

    _patch_test_env(monkeypatch, {"AHIC": ahic_ret, "ALOW": alow_ret})

    candidates = [
        {"ticker": "AHIC", "inst_score": 0.10},
        {"ticker": "ALOW", "inst_score": 0.10},
    ]

    ranked = rank_buy_candidates_by_diversification(candidates, holdings_df)
    assert len(ranked) == 2

    tickers = [c["ticker"] for c in ranked]
    assert tickers[0] == "ALOW", (
        f"Expected low-corr candidate (ALOW) first; got {tickers}"
    )

    alow = next(c for c in ranked if c["ticker"] == "ALOW")
    ahic = next(c for c in ranked if c["ticker"] == "AHIC")
    assert alow["diversification_score"] > ahic["diversification_score"]
    assert ahic["diversification_tier"] in ("MEDIUM", "HIGH")

    # Confirm fields are present on all entries
    for c in ranked:
        assert "diversification_score" in c
        assert "diversification_tier" in c
        assert "max_corr_with" in c
        assert "max_corr_value" in c


def test_rank_empty_candidates_returns_empty():
    assert rank_buy_candidates_by_diversification([], pd.DataFrame()) == []


def test_rank_cold_start_preserves_inst_score_order(monkeypatch):
    """Cold start (None holdings): all scores=1.0, original inst_score order preserved."""
    monkeypatch.setattr(corr_mod, "_load_diversification_cache", lambda: {})
    monkeypatch.setattr(corr_mod, "_save_diversification_cache", lambda c: None)

    candidates = [
        {"ticker": "AAPL", "inst_score": 0.20},
        {"ticker": "MSFT", "inst_score": 0.15},
        {"ticker": "NVDA", "inst_score": 0.10},
    ]
    ranked = rank_buy_candidates_by_diversification(candidates, None)
    assert len(ranked) == 3
    for c in ranked:
        assert c["diversification_score"] == 1.0
    assert [c["ticker"] for c in ranked] == ["AAPL", "MSFT", "NVDA"]
