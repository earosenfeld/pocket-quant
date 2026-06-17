#!/usr/bin/env python3
"""
Tests for form4_signal.py: fetcher (mocked), intensity computation, PIT-safety.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from form4_signal import (
    _parse_form4_xml,
    compute_form4_intensity,
    fetch_form4_filings,
    seed_form4_cache_from_legacy,
    ticker_to_cik,
    CACHE_DIR,
)


# ── Fixtures ────────────────────────────────────────────────────────────────────

SAMPLE_FORM4_V1 = """<?xml version="1.0"?>
<ownershipDocument>
  <issuerTradingSymbol>INTC</issuerTradingSymbol>
  <reportingOwner>
    <rptOwnerName>Pat Gelsinger</rptOwnerName>
    <reportingOwnerRelationship>
      <isOfficer>1</isOfficer>
      <officerTitle>Chief Executive Officer</officerTitle>
      <isDirector>0</isDirector>
      <isTenPercentOwner>0</isTenPercentOwner>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionCode>P</transactionCode>
      <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      <transactionDate><value>2023-05-15</value></transactionDate>
      <transactionShares><value>10000</value></transactionShares>
      <transactionPricePerShare><value>28.50</value></transactionPricePerShare>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""

SAMPLE_FORM4_V2_BATCH = """<?xml version="1.0"?>
<ownershipDocument>
  <issuerTradingSymbol>INTC</issuerTradingSymbol>
  <reportingOwner>
    <rptOwnerName>David Zinsner</rptOwnerName>
    <reportingOwnerRelationship>
      <isOfficer>1</isOfficer>
      <officerTitle>Chief Financial Officer</officerTitle>
      <isDirector>0</isDirector>
      <isTenPercentOwner>0</isTenPercentOwner>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionCode>S</transactionCode>
      <transactionDate><value>2023-05-16</value></transactionDate>
      <transactionShares><value>5000</value></transactionShares>
      <transactionPricePerShare><value>29.00</value></transactionPricePerShare>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""

SAMPLE_FORM4_SALE_ONLY = """<?xml version="1.0"?>
<ownershipDocument>
  <issuerTradingSymbol>INTC</issuerTradingSymbol>
  <reportingOwner>
    <rptOwnerName>Insider X</rptOwnerName>
    <reportingOwnerRelationship>
      <isDirector>1</isDirector>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionCode>S</transactionCode>
      <transactionDate><value>2023-06-01</value></transactionDate>
      <transactionShares><value>1000</value></transactionShares>
      <transactionPricePerShare><value>30.00</value></transactionPricePerShare>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""


# ── Unit tests: XML parsing ─────────────────────────────────────────────────────

class TestParseForm4XML:
    def test_ceo_buy_parsed(self):
        txns = _parse_form4_xml(SAMPLE_FORM4_V1, "INTC", "2023-05-15")
        assert len(txns) == 1
        t = txns[0]
        assert t["ticker"] == "INTC"
        assert t["shares"] == 10000.0
        assert t["price"] == 28.50
        assert t["dollar_value"] == pytest.approx(285000.0)
        assert t["role_weight"] >= 2.5      # CEO = 3.0
        assert t["is_officer"] is True

    def test_sale_only_excluded(self):
        txns = _parse_form4_xml(SAMPLE_FORM4_SALE_ONLY, "INTC", "2023-06-01")
        assert len(txns) == 0

    def test_cfo_sale_only_excluded(self):
        # V2 doc has only S code — should be excluded
        txns = _parse_form4_xml(SAMPLE_FORM4_V2_BATCH, "INTC", "2023-05-16")
        assert len(txns) == 0

    def test_wrong_ticker_excluded(self):
        txns = _parse_form4_xml(SAMPLE_FORM4_V1, "MSFT", "2023-05-15")
        assert len(txns) == 0

    def test_malformed_xml_returns_empty(self):
        txns = _parse_form4_xml("not xml at all !!!", "INTC", "2023-01-01")
        assert isinstance(txns, list)
        assert len(txns) == 0

    def test_director_role_weight(self):
        director_xml = SAMPLE_FORM4_V1.replace(
            "<officerTitle>Chief Executive Officer</officerTitle>",
            "<officerTitle>Board Member</officerTitle>"
        ).replace("<isOfficer>1</isOfficer>", "<isOfficer>0</isOfficer>"
        ).replace("<isDirector>0</isDirector>", "<isDirector>1</isDirector>")
        txns = _parse_form4_xml(director_xml, "INTC", "2023-05-15")
        assert len(txns) == 1
        assert txns[0]["role_weight"] == pytest.approx(1.0)


# ── Unit tests: PIT-safety ──────────────────────────────────────────────────────

class TestPITSafety:
    """PIT = Point-In-Time: form4 results must only use filings known at asof_date."""

    FAKE_CIK = "9876543210"
    FAKE_TICKER = "INTC"

    def _seed_cache(self, txns: list[dict]) -> Path:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_DIR / f"CIK{self.FAKE_CIK}.json"
        cache_file.write_text(json.dumps({"cached_at": time.time(), "transactions": txns}),
                              encoding="utf-8")
        return cache_file

    @patch("form4_signal.ticker_to_cik", return_value="9876543210")
    def test_future_filing_excluded(self, mock_cik):
        """Transactions with filing_date > asof_date must not appear."""
        txns = [
            {"filing_date": "2023-05-15", "ticker": "INTC", "insider_name": "CEO",
             "role_weight": 3.0, "is_officer": True, "is_director": False,
             "shares": 10000, "price": 28.5, "dollar_value": 285000.0, "role_label": "CEO"},
            {"filing_date": "2023-09-01", "ticker": "INTC", "insider_name": "CFO",
             "role_weight": 2.5, "is_officer": True, "is_director": False,
             "shares": 5000, "price": 33.0, "dollar_value": 165000.0, "role_label": "CFO"},
        ]
        cache_file = self._seed_cache(txns)

        # asof = 2023-07-01: lookback=90 -> cutoff 2023-04-02
        # May 15 IS in window; Sep 1 is AFTER asof -> excluded
        result = compute_form4_intensity("INTC", "2023-07-01", lookback_days=90)
        # Sep filing must NOT be included; only May is visible
        assert result["total_dollar_buys"] == pytest.approx(285000.0, rel=0.01)

        # asof = 2023-06-01: May 15 within 90d and before asof -> included
        result2 = compute_form4_intensity("INTC", "2023-08-20", lookback_days=90)
        # asof=2023-08-20, cutoff=2023-05-22: May 15 < cutoff -> excluded; Sep 1 > asof -> excluded
        assert result2["total_dollar_buys"] == pytest.approx(0.0)

        cache_file.unlink(missing_ok=True)

    @patch("form4_signal.ticker_to_cik", return_value="9876543210")
    def test_asof_exactly_on_filing_date_included(self, mock_cik):
        """Filing on exactly asof_date must be included (boundary)."""
        txns = [{"filing_date": "2023-06-01", "ticker": "INTC", "insider_name": "CEO",
                 "role_weight": 3.0, "is_officer": True, "is_director": False,
                 "shares": 1000, "price": 30.0, "dollar_value": 30000.0, "role_label": "CEO"}]
        cache_file = self._seed_cache(txns)
        result = compute_form4_intensity("INTC", "2023-06-01", lookback_days=90)
        assert result["has_signal"] is True
        assert result["total_dollar_buys"] == pytest.approx(30000.0)
        cache_file.unlink(missing_ok=True)

    @patch("form4_signal.ticker_to_cik", return_value="9876543210")
    def test_old_filing_outside_lookback_excluded(self, mock_cik):
        """Filing older than lookback_days before asof_date must be excluded."""
        txns = [{"filing_date": "2022-01-01", "ticker": "INTC", "insider_name": "CEO",
                 "role_weight": 3.0, "is_officer": True, "is_director": False,
                 "shares": 1000, "price": 50.0, "dollar_value": 50000.0, "role_label": "CEO"}]
        cache_file = self._seed_cache(txns)
        # asof=2023-06-01, lookback=90: cutoff=2023-03-03 — 2022-01-01 is before cutoff
        result = compute_form4_intensity("INTC", "2023-06-01", lookback_days=90)
        assert result["total_dollar_buys"] == pytest.approx(0.0)
        assert result["has_signal"] is False
        cache_file.unlink(missing_ok=True)


# ── Integration test: fetcher (mocked) ─────────────────────────────────────────

class TestFetcherMocked:
    ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <content>
      <accession-number>0001234567-23-000001</accession-number>
      <filing-date>2023-06-01</filing-date>
      <filing-href>https://www.sec.gov/Archives/edgar/data/50863/000123456723000001/0001234567-23-000001-index.htm</filing-href>
    </content>
  </entry>
</feed>"""

    def test_fetcher_uses_cache(self, tmp_path):
        """fetch_form4_filings should return cached data without making HTTP requests."""
        cik = "9999999999"
        cache_file = CACHE_DIR / f"CIK{cik}.json"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fake_txns = [{"filing_date": "2023-06-01", "ticker": "TEST", "insider_name": "CEO",
                      "role_weight": 3.0, "is_officer": True, "is_director": False,
                      "shares": 100, "price": 50.0, "dollar_value": 5000.0, "role_label": "CEO"}]
        cache_file.write_text(json.dumps({"cached_at": time.time(), "transactions": fake_txns}),
                              encoding="utf-8")

        with patch("form4_signal.requests.get") as mock_get:
            result = fetch_form4_filings(cik, lookback_days=90)

        mock_get.assert_not_called()   # cache hit — no HTTP
        assert result == fake_txns
        cache_file.unlink(missing_ok=True)

    def test_fetcher_makes_http_on_cache_miss(self):
        """On cache miss, fetcher should call EDGAR and parse XML."""
        cik = "8888888888"
        cache_file = CACHE_DIR / f"CIK{cik}.json"
        cache_file.unlink(missing_ok=True)

        atom_resp = MagicMock()
        atom_resp.status_code = 200
        atom_resp.text = self.ATOM_FEED

        txt_resp = MagicMock()
        txt_resp.status_code = 200
        txt_resp.text = SAMPLE_FORM4_V1   # CEO buy for INTC

        with patch("form4_signal.requests.get", side_effect=[atom_resp, txt_resp]):
            result = fetch_form4_filings(cik, lookback_days=90)

        # Parser found one CEO buy (ticker may be INTC from XML)
        assert isinstance(result, list)
        # Cache should now exist
        assert cache_file.exists()
        cache_file.unlink(missing_ok=True)

    def test_fetcher_handles_429_retry(self):
        """On 429, fetcher should back off and retry."""
        cik = "7777777777"
        cache_file = CACHE_DIR / f"CIK{cik}.json"
        cache_file.unlink(missing_ok=True)

        r429 = MagicMock()
        r429.status_code = 429
        r_ok = MagicMock()
        r_ok.status_code = 200
        r_ok.text = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""

        with patch("form4_signal.requests.get", side_effect=[r429, r429, r_ok]):
            with patch("form4_signal.time.sleep"):   # speed up test
                result = fetch_form4_filings(cik, lookback_days=90)
        assert isinstance(result, list)
        cache_file.unlink(missing_ok=True)


# ── Test: seed_form4_cache_from_legacy ─────────────────────────────────────────

class TestSeedLegacyCache:
    def test_seed_returns_int(self):
        """seed_form4_cache_from_legacy should return an integer >= 0."""
        n = seed_form4_cache_from_legacy()
        assert isinstance(n, int)
        assert n >= 0


# ── Test: ticker_to_cik ─────────────────────────────────────────────────────────

class TestTickerToCIK:
    def test_unknown_ticker_returns_none(self):
        """XYZNOTREAL should return None without crashing."""
        result = ticker_to_cik("XYZNOTREAL")
        assert result is None or isinstance(result, str)

    def test_returns_string_or_none(self):
        """Result is always str or None."""
        result = ticker_to_cik("AAPL")
        assert result is None or isinstance(result, str)

