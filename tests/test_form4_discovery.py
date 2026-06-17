"""
Tests for form4_discovery.py

Covers:
  - Watchlist tickers are skipped (isolation constraint)
  - form4_score threshold filtering
  - Ranking is deterministic and correct
  - Output JSON is written with correct schema
  - Cache hit: fresh file skips re-scan
  - Isolation markers: auto_promotion=False, manual_review_required=True
"""

import json
from unittest.mock import MagicMock, patch

import pytest

import form4_discovery as fd


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_form4_result(ticker: str, score: float, dollar: float = 50_000.0) -> dict:
    return {
        "ticker": ticker,
        "asof_date": "2026-05-14",
        "intensity_pct": score / 500,
        "cluster_count": 2,
        "total_dollar_buys": dollar,
        "num_insiders": 2,
        "num_csuite": 1,
        "form4_score": score,
        "has_signal": score >= 5.0,
        "status": "ok",
    }


# ── Test 1: watchlist tickers are excluded ────────────────────────────────────

def test_skips_watchlist_tickers(tmp_path, monkeypatch):
    """Tickers in universe.yaml watchlist must be excluded from scanning."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", tmp_path / "discovery_form4_candidates.json")

    known = {"AAPL", "MSFT"}
    universe = ["AAPL", "MSFT", "VRT"]
    compute_calls = []

    def fake_compute(ticker, asof_date, **kwargs):
        compute_calls.append(ticker)
        return _make_form4_result(ticker, score=50.0)

    with (
        patch.object(fd, "_existing_universe_tickers", return_value=known),
        patch.object(fd, "_is_cache_fresh", return_value=False),
        patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
    ):
        out = fd.scan_form4_discovery_candidates(
            universe=universe, asof_date="2026-05-14", top_n=20, force_refresh=True
        )

    assert "AAPL" not in compute_calls
    assert "MSFT" not in compute_calls
    assert "VRT" in compute_calls
    assert out["after_excluded_known"] == 1


# ── Test 2: threshold filtering ───────────────────────────────────────────────

def test_threshold_filtering(tmp_path, monkeypatch):
    """Tickers with form4_score < FORM4_SCORE_THRESHOLD must not appear in candidates."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", tmp_path / "discovery_form4_candidates.json")

    universe = ["LOW_SCORE", "ABOVE_THRESH"]

    def fake_compute(ticker, asof_date, **kwargs):
        score = 2.0 if ticker == "LOW_SCORE" else 25.0
        return _make_form4_result(ticker, score=score)

    with (
        patch.object(fd, "_existing_universe_tickers", return_value=set()),
        patch.object(fd, "_is_cache_fresh", return_value=False),
        patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
    ):
        out = fd.scan_form4_discovery_candidates(
            universe=universe, asof_date="2026-05-14", top_n=20, force_refresh=True
        )

    tickers = [c["ticker"] for c in out["candidates"]]
    assert "LOW_SCORE" not in tickers
    assert "ABOVE_THRESH" in tickers
    assert out["coverage"]["skipped_below_threshold"] == 1


# ── Test 3: ranking is deterministic ─────────────────────────────────────────

def test_ranking_deterministic(tmp_path, monkeypatch):
    """Candidates are sorted by composite_score descending; same input yields same order."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", tmp_path / "discovery_form4_candidates.json")

    universe = ["AAA", "BBB", "CCC"]
    scores = {"AAA": 10.0, "BBB": 50.0, "CCC": 30.0}

    def fake_compute(ticker, asof_date, **kwargs):
        return _make_form4_result(ticker, score=scores[ticker])

    # Stub yfinance out so composite_score == form4_score (no momentum bonus)
    fake_yf = MagicMock()
    fake_yf.Ticker.return_value.info = {}
    fake_yf.Ticker.return_value.history.return_value = MagicMock(
        empty=True, __bool__=lambda s: False
    )

    common_patches = dict(
        _existing_universe_tickers=patch.object(fd, "_existing_universe_tickers", return_value=set()),
        _is_cache_fresh=patch.object(fd, "_is_cache_fresh", return_value=False),
        seed=patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        compute=patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
    )

    with (
        patch.object(fd, "_existing_universe_tickers", return_value=set()),
        patch.object(fd, "_is_cache_fresh", return_value=False),
        patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
        patch.dict("sys.modules", {"yfinance": None}),
    ):
        out1 = fd.scan_form4_discovery_candidates(
            universe=universe, asof_date="2026-05-14", top_n=20, force_refresh=True
        )
        out2 = fd.scan_form4_discovery_candidates(
            universe=universe, asof_date="2026-05-14", top_n=20, force_refresh=True
        )

    t1 = [c["ticker"] for c in out1["candidates"]]
    t2 = [c["ticker"] for c in out2["candidates"]]

    assert t1 == t2, "ranking must be deterministic"
    assert t1[0] == "BBB", "highest score first"
    assert t1[1] == "CCC"
    assert t1[2] == "AAA"


# ── Test 4: output file is written ────────────────────────────────────────────

def test_output_file_written(tmp_path, monkeypatch):
    """scan_form4_discovery_candidates must write output/discovery_form4_candidates.json."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    out_file = tmp_path / "discovery_form4_candidates.json"
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", out_file)

    def fake_compute(ticker, asof_date, **kwargs):
        return _make_form4_result(ticker, score=20.0)

    with (
        patch.object(fd, "_existing_universe_tickers", return_value=set()),
        patch.object(fd, "_is_cache_fresh", return_value=False),
        patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
        patch.dict("sys.modules", {"yfinance": None}),
    ):
        fd.scan_form4_discovery_candidates(
            universe=["TICK1"], asof_date="2026-05-14", top_n=20, force_refresh=True
        )

    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert data["schema_version"] == 1
    assert data["isolation_marker"] == "READ_ONLY_RESEARCH"
    assert len(data["candidates"]) == 1


# ── Test 5: cache hit skips re-scan ──────────────────────────────────────────

def test_cache_hit_skips_rescan(tmp_path, monkeypatch):
    """If cache is fresh, scan_form4_discovery_candidates returns cached data without calling EDGAR."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    cached_file = tmp_path / "discovery_form4_candidates.json"
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", cached_file)

    cached_data = {
        "schema_version": 1,
        "generated_at": "2026-05-14T10:00:00",
        "candidates_count": 99,
        "candidates": [],
        "isolation_marker": "READ_ONLY_RESEARCH",
    }
    cached_file.write_text(json.dumps(cached_data), encoding="utf-8")

    compute_calls: list = []
    with (
        patch.object(fd, "_is_cache_fresh", return_value=True),
        patch.object(fd, "compute_form4_intensity",
                     side_effect=lambda *a, **kw: compute_calls.append(a)),
    ):
        out = fd.scan_form4_discovery_candidates(universe=["AAPL"], asof_date="2026-05-14")

    assert compute_calls == [], "compute_form4_intensity must NOT be called on cache hit"
    assert out["candidates_count"] == 99


# ── Test 6: isolation markers ────────────────────────────────────────────────

def test_isolation_markers(tmp_path, monkeypatch):
    """Every candidate must carry auto_promotion=False and manual_review_required=True."""
    monkeypatch.setattr(fd, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(fd, "FORM4_CANDIDATES_PATH", tmp_path / "discovery_form4_candidates.json")

    def fake_compute(ticker, asof_date, **kwargs):
        return _make_form4_result(ticker, score=40.0)

    with (
        patch.object(fd, "_existing_universe_tickers", return_value=set()),
        patch.object(fd, "_is_cache_fresh", return_value=False),
        patch.object(fd, "seed_form4_cache_from_legacy", return_value=0),
        patch.object(fd, "compute_form4_intensity", side_effect=fake_compute),
        patch.dict("sys.modules", {"yfinance": None}),
    ):
        out = fd.scan_form4_discovery_candidates(
            universe=["CAND1", "CAND2"], asof_date="2026-05-14",
            top_n=20, force_refresh=True
        )

    for c in out["candidates"]:
        assert c["auto_promotion"] is False, f"{c['ticker']}: auto_promotion must be False"
        assert c["manual_review_required"] is True, f"{c['ticker']}: manual_review_required must be True"
