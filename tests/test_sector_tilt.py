"""Tests for sector_momentum.py sector-rotation BUY tilt functions."""

import pytest
import pandas as pd
import sector_momentum as sm_mod
from sector_momentum import (
    sector_rs_quartile,
    ticker_sector_tilt,
    apply_sector_tilt_to_ranking,
    _TILT_MAP,
    _YFINANCE_SECTOR_TO_ETF,
    _load_ticker_sector_cache,
    _save_ticker_sector_cache,
    get_ticker_sector,
)

# ── Mock data ────────────────────────────────────────────────────────────────

# 8-sector mock: Q1=ranks 1-2, Q2=3-4, Q3=5-6, Q4=7-8
MOCK_SM_8 = {
    "sectors": [
        {"ticker": "XLK", "name": "Tech",          "rank": 1, "score": 15.0, "regime": "STRONG"},
        {"ticker": "XLF", "name": "Financials",    "rank": 2, "score": 10.0, "regime": "STRONG"},
        {"ticker": "XLV", "name": "Healthcare",    "rank": 3, "score":  5.0, "regime": "NEUTRAL"},
        {"ticker": "XLE", "name": "Energy",        "rank": 4, "score":  2.0, "regime": "NEUTRAL"},
        {"ticker": "XLI", "name": "Industrials",   "rank": 5, "score": -1.0, "regime": "NEUTRAL"},
        {"ticker": "XLY", "name": "Cons. Disc",    "rank": 6, "score": -3.0, "regime": "WEAK"},
        {"ticker": "XLU", "name": "Utilities",     "rank": 7, "score": -6.0, "regime": "WEAK"},
        {"ticker": "XLB", "name": "Materials",     "rank": 8, "score": -8.0, "regime": "WEAK"},
    ]
}

# 4-sector mock: Q1=rank1, Q2=rank2, Q3=rank3, Q4=rank4
MOCK_SM_4 = {
    "sectors": [
        {"ticker": "XLK", "name": "Tech",       "rank": 1, "score": 10.0, "regime": "STRONG"},
        {"ticker": "XLF", "name": "Financials", "rank": 2, "score":  2.0, "regime": "NEUTRAL"},
        {"ticker": "XLU", "name": "Utilities",  "rank": 3, "score": -1.0, "regime": "NEUTRAL"},
        {"ticker": "XLB", "name": "Materials",  "rank": 4, "score": -8.0, "regime": "WEAK"},
    ]
}


# ── sector_rs_quartile ───────────────────────────────────────────────────────

class TestSectorRsQuartile:
    def test_q1_etf_ticker(self):
        assert sector_rs_quartile("XLK", MOCK_SM_8) == "Q1"

    def test_q1_yfinance_name(self):
        # "Technology" → "XLK" via _YFINANCE_SECTOR_TO_ETF
        assert sector_rs_quartile("Technology", MOCK_SM_8) == "Q1"

    def test_q2(self):
        assert sector_rs_quartile("XLV", MOCK_SM_8) == "Q2"

    def test_q3(self):
        assert sector_rs_quartile("XLI", MOCK_SM_8) == "Q3"

    def test_q4(self):
        assert sector_rs_quartile("XLB", MOCK_SM_8) == "Q4"

    def test_unknown_sector_returns_none(self):
        assert sector_rs_quartile("UNKNOWN_ETF", MOCK_SM_8) is None

    def test_empty_data_returns_none(self):
        assert sector_rs_quartile("XLK", {}) is None

    def test_four_sector_boundaries(self):
        # With 4 sectors each is its own quartile
        assert sector_rs_quartile("XLK", MOCK_SM_4) == "Q1"
        assert sector_rs_quartile("XLF", MOCK_SM_4) == "Q2"
        assert sector_rs_quartile("XLU", MOCK_SM_4) == "Q3"
        assert sector_rs_quartile("XLB", MOCK_SM_4) == "Q4"


# ── ticker_sector_tilt ───────────────────────────────────────────────────────

class TestTickerSectorTilt:
    def test_q1_sector_gives_1_10(self):
        # "Technology" maps to XLK (rank=1, Q1) → 1.10
        lookup = {"AAPL": "Technology"}
        assert ticker_sector_tilt("AAPL", lookup, MOCK_SM_8) == pytest.approx(1.10)

    def test_q4_sector_gives_0_95(self):
        # "Basic Materials" maps to XLB (rank=8, Q4) → 0.95
        lookup = {"NEM": "Basic Materials"}
        assert ticker_sector_tilt("NEM", lookup, MOCK_SM_8) == pytest.approx(0.95)

    def test_unknown_sector_returns_neutral(self):
        lookup = {"ABC": None}
        assert ticker_sector_tilt("ABC", lookup, MOCK_SM_8) == pytest.approx(1.00)

    def test_missing_from_lookup_returns_neutral(self):
        lookup = {}
        assert ticker_sector_tilt("MSFT", lookup, MOCK_SM_8) == pytest.approx(1.00)

    def test_nontradeable_ticker_returns_none(self):
        # CVR identifiers are non-tradeable
        assert ticker_sector_tilt("000CVR000", {}, MOCK_SM_8) is None

    def test_q2_sector_gives_1_05(self):
        # "Healthcare" maps to XLV (rank=3, Q2 in 8-sector set) → 1.05
        lookup = {"JNJ": "Healthcare"}
        assert ticker_sector_tilt("JNJ", lookup, MOCK_SM_8) == pytest.approx(1.05)

    def test_q3_sector_gives_1_00(self):
        # "Industrials" maps to XLI (rank=5, Q3) → 1.00
        lookup = {"GE": "Industrials"}
        assert ticker_sector_tilt("GE", lookup, MOCK_SM_8) == pytest.approx(1.00)


# ── apply_sector_tilt_to_ranking ─────────────────────────────────────────────

class TestApplySectorTiltToRanking:
    def _setup(self, monkeypatch, tmp_path, tickers_sectors: dict, base_scores: dict):
        """Write SM JSON, patch OUTPUT_DIR + sector lookup to avoid yfinance."""
        import json as _json
        # Write mock sector momentum data
        (tmp_path / "sector_momentum.json").write_text(
            _json.dumps(MOCK_SM_8), encoding="utf-8"
        )
        monkeypatch.setattr(sm_mod, "OUTPUT_DIR", tmp_path)

        def mock_get_sector(ticker, cache=None):
            sector = tickers_sectors.get(ticker.upper())
            if cache is not None:
                cache[ticker.upper()] = {"sector": sector, "ts": 9_999_999_999}
            return sector

        monkeypatch.setattr(sm_mod, "get_ticker_sector", mock_get_sector)
        monkeypatch.setattr(sm_mod, "_load_ticker_sector_cache", lambda: {})
        monkeypatch.setattr(sm_mod, "_save_ticker_sector_cache", lambda c: None)

        rows = [{"ticker": t, "inst_score": base_scores[t]} for t in tickers_sectors]
        return pd.DataFrame(rows)

    def test_q1_ticker_reranked_above_q4_equal_base(self, monkeypatch, tmp_path):
        # AAPL (Tech=Q1) and NEM (Basic Materials=Q4) have same base score
        # After tilt, AAPL should rank first
        df = self._setup(
            monkeypatch, tmp_path,
            {"AAPL": "Technology", "NEM": "Basic Materials"},
            {"AAPL": 0.5, "NEM": 0.5},
        )
        result = apply_sector_tilt_to_ranking(df)
        assert result.iloc[0]["ticker"] == "AAPL"
        assert result.iloc[1]["ticker"] == "NEM"

    def test_columns_added(self, monkeypatch, tmp_path):
        df = self._setup(
            monkeypatch, tmp_path,
            {"AAPL": "Technology"},
            {"AAPL": 0.5},
        )
        result = apply_sector_tilt_to_ranking(df)
        for col in ("sector", "sector_rs_quartile", "sector_tilt", "tilted_score"):
            assert col in result.columns, f"Column '{col}' missing from result"

    def test_sector_tilt_values_correct(self, monkeypatch, tmp_path):
        df = self._setup(
            monkeypatch, tmp_path,
            {"AAPL": "Technology", "GE": "Industrials", "NEM": "Basic Materials"},
            {"AAPL": 0.5, "GE": 0.5, "NEM": 0.5},
        )
        result = apply_sector_tilt_to_ranking(df)
        tilt_by_ticker = dict(zip(result["ticker"], result["sector_tilt"]))
        assert tilt_by_ticker["AAPL"] == pytest.approx(1.10)
        assert tilt_by_ticker["GE"]   == pytest.approx(1.00)
        assert tilt_by_ticker["NEM"]  == pytest.approx(0.95)

    def test_empty_df_returns_unchanged(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sm_mod, "OUTPUT_DIR", tmp_path)
        df = pd.DataFrame(columns=["ticker", "inst_score"])
        result = apply_sector_tilt_to_ranking(df)
        assert result.empty

    def test_unknown_sector_gets_neutral_tilt(self, monkeypatch, tmp_path):
        df = self._setup(
            monkeypatch, tmp_path,
            {"XYZ": None},  # no sector
            {"XYZ": 0.3},
        )
        result = apply_sector_tilt_to_ranking(df)
        assert result.iloc[0]["sector_tilt"] == pytest.approx(1.00)
        assert result.iloc[0]["sector_rs_quartile"] is None


# ── get_ticker_sector ────────────────────────────────────────────────────────

class TestGetTickerSector:
    def test_nontradeable_returns_none(self):
        assert get_ticker_sector("000CVR000") is None

    def test_empty_string_returns_none(self):
        assert get_ticker_sector("") is None

    def test_cache_hit_returns_without_yfinance(self, monkeypatch):
        import time
        cache = {"AAPL": {"sector": "Technology", "ts": time.time()}}
        result = get_ticker_sector("AAPL", cache=cache)
        assert result == "Technology"

    def test_cache_miss_calls_yfinance(self, monkeypatch):
        def mock_ticker(t):
            class FakeInfo:
                info = {"sector": "Technology"}
            return FakeInfo()

        import yfinance as yf
        monkeypatch.setattr(yf, "Ticker", mock_ticker)
        cache: dict = {}
        result = get_ticker_sector("AAPL", cache=cache)
        assert result == "Technology"
        assert "AAPL" in cache

    def test_yfinance_error_stores_none(self, monkeypatch):
        def bad_ticker(t):
            raise RuntimeError("network error")

        import yfinance as yf
        monkeypatch.setattr(yf, "Ticker", bad_ticker)
        cache: dict = {}
        result = get_ticker_sector("AAPL", cache=cache)
        assert result is None
        assert cache["AAPL"]["sector"] is None


# ── Ensure _YFINANCE_SECTOR_TO_ETF covers common sectors ────────────────────

def test_sector_to_etf_mapping_complete():
    expected = {
        "Technology", "Healthcare", "Financial Services",
        "Consumer Cyclical", "Consumer Defensive", "Industrials",
        "Energy", "Utilities", "Real Estate", "Basic Materials",
        "Communication Services",
    }
    assert expected == set(_YFINANCE_SECTOR_TO_ETF.keys())


def test_tilt_map_values():
    assert _TILT_MAP["Q1"] == pytest.approx(1.10)
    assert _TILT_MAP["Q2"] == pytest.approx(1.05)
    assert _TILT_MAP["Q3"] == pytest.approx(1.00)
    assert _TILT_MAP["Q4"] == pytest.approx(0.95)
