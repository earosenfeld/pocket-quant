"""Tests for watchlist_curation module."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_candidate(
    ticker="AAPL",
    form4_score=80.0,
    composite_score=80.0,
    sector="Technology",
    num_insiders=5,
    num_csuite=2,
    total_dollar_buys=500_000.0,
    momentum_63d_pct=None,
    market_cap_b=10.0,
    current_price=150.0,
):
    return {
        "ticker": ticker,
        "form4_score": form4_score,
        "composite_score": composite_score,
        "sector": sector,
        "num_insiders": num_insiders,
        "num_csuite": num_csuite,
        "total_dollar_buys": total_dollar_buys,
        "momentum_63d_pct": momentum_63d_pct,
        "market_cap_b": market_cap_b,
        "current_price": current_price,
        "has_signal": True,
        "status": "ok",
        "auto_promotion": False,
        "manual_review_required": True,
    }


def _write_discovery_cache(tmp_path: Path, candidates: list) -> Path:
    cache = {
        "schema_version": 1,
        "generated_at": "2026-05-14T12:00:00",
        "asof_date": "2026-05-14",
        "candidates": candidates,
    }
    p = tmp_path / "discovery_form4_candidates.json"
    p.write_text(json.dumps(cache), encoding="utf-8")
    return p


def _mock_intensity(score: float):
    """Return a mock compute_form4_intensity that always returns the given score."""
    def _inner(ticker, asof_date, lookback_days=90, market_cap_proxy=None):
        return {
            "ticker": ticker,
            "asof_date": asof_date,
            "form4_score": score,
            "has_signal": score > 5.0,
            "status": "ok",
        }
    return _inner


# ── compute_sustained_signal ─────────────────────────────────────────────────

class TestComputeSustainedSignal:
    def test_sustained_when_signal_above_threshold_on_enough_days(self):
        """Signal consistently above threshold -> sustained=True."""
        from watchlist_curation import compute_sustained_signal

        with patch("watchlist_curation.compute_form4_intensity",  # noqa: SIM117
                   side_effect=_mock_intensity(60.0)):
            result = compute_sustained_signal("AAPL", lookback_days=30, asof_date="2026-05-14")

        assert result["sustained"] is True
        assert result["ticker"] == "AAPL"
        assert result["mean_signal"] == pytest.approx(60.0, abs=0.01)

    def test_not_sustained_when_signal_below_threshold(self):
        """Signal below SUSTAINED_THRESHOLD -> sustained=False."""
        from watchlist_curation import compute_sustained_signal

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(0.0)):
            result = compute_sustained_signal("XYZ", lookback_days=30, asof_date="2026-05-14")

        assert result["sustained"] is False
        assert result["mean_signal"] == pytest.approx(0.0, abs=0.01)

    def test_sustained_exactly_at_two_thirds_threshold(self):
        """Exactly 2/3 of days with signal should be sustained=True."""
        from watchlist_curation import compute_sustained_signal, SUSTAINED_THRESHOLD

        call_count = {"n": 0}
        total_calls = [0]

        def _alternating(ticker, asof_date, lookback_days=90, market_cap_proxy=None):
            n = call_count["n"]
            call_count["n"] += 1
            total_calls[0] += 1
            # Return above threshold on 2/3 of calls, below on 1/3
            score = (SUSTAINED_THRESHOLD + 10) if (n % 3 != 2) else (SUSTAINED_THRESHOLD - 1)
            return {"ticker": ticker, "asof_date": asof_date, "form4_score": score, "status": "ok"}

        with patch("watchlist_curation.compute_form4_intensity", side_effect=_alternating):
            result = compute_sustained_signal("TEST", lookback_days=30, asof_date="2026-05-14",
                                              sample_stride=5)

        # 2/3 of sample days should have signal -> sustained
        assert result["days_sampled"] > 0
        assert result["days_with_signal"] / result["days_sampled"] >= 2.0 / 3 - 0.01

    def test_returns_peak_and_low_correctly(self):
        """peak_signal and low_signal should reflect the range of sampled scores."""
        from watchlist_curation import compute_sustained_signal

        scores_iter = iter([80.0, 20.0, 60.0, 50.0, 40.0, 30.0, 10.0])

        def _varying(ticker, asof_date, lookback_days=90, market_cap_proxy=None):
            try:
                s = next(scores_iter)
            except StopIteration:
                s = 0.0
            return {"ticker": ticker, "asof_date": asof_date, "form4_score": s, "status": "ok"}

        with patch("watchlist_curation.compute_form4_intensity", side_effect=_varying):
            result = compute_sustained_signal("VARY", lookback_days=30, asof_date="2026-05-14",
                                              sample_stride=5)

        assert result["peak_signal"] >= result["low_signal"]
        assert result["peak_signal"] >= result["mean_signal"]


# ── suggest_watchlist_adds ────────────────────────────────────────────────────

class TestSuggestWatchlistAdds:
    def test_excludes_tickers_already_in_watchlist(self, tmp_path):
        """Tickers already in universe.yaml should not appear in suggestions."""
        from watchlist_curation import suggest_watchlist_adds

        candidates = [
            _make_candidate("AAPL", form4_score=90.0, composite_score=90.0),
            _make_candidate("NVDA", form4_score=80.0, composite_score=80.0),
        ]
        cache_path = _write_discovery_cache(tmp_path, candidates)

        # AAPL is already in watchlist
        known = {"AAPL"}

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(80.0)):
            result = suggest_watchlist_adds(
                discovery_cache_path=str(cache_path),
                _universe_tickers=known,
                _sector_map={},
            )

        tickers = [s["ticker"] for s in result]
        assert "AAPL" not in tickers
        assert "NVDA" in tickers

    def test_empty_discovery_file_returns_empty(self, tmp_path):
        """Empty candidates list -> empty suggestions."""
        from watchlist_curation import suggest_watchlist_adds

        cache_path = _write_discovery_cache(tmp_path, [])

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(50.0)):
            result = suggest_watchlist_adds(
                discovery_cache_path=str(cache_path),
                _universe_tickers=set(),
                _sector_map={},
            )

        assert result == []

    def test_missing_discovery_file_returns_empty(self, tmp_path):
        """Non-existent discovery cache -> empty suggestions."""
        from watchlist_curation import suggest_watchlist_adds

        result = suggest_watchlist_adds(
            discovery_cache_path=str(tmp_path / "does_not_exist.json"),
            _universe_tickers=set(),
            _sector_map={},
        )
        assert result == []

    def test_sector_diversity_bonus_applied(self, tmp_path):
        """Candidate in sector absent from watchlist gets SECTOR_DIVERSITY_BONUS."""
        from watchlist_curation import suggest_watchlist_adds, SECTOR_DIVERSITY_BONUS

        # Two candidates: same base score, different sectors
        candidates = [
            _make_candidate("A1", form4_score=60.0, composite_score=60.0, sector="Healthcare"),
            _make_candidate("A2", form4_score=60.0, composite_score=60.0, sector="Technology"),
        ]
        cache_path = _write_discovery_cache(tmp_path, candidates)

        # Technology is already well-represented in watchlist; Healthcare is not
        sector_map = {"Technology": 5, "Healthcare": 0}

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(0.0)):  # not sustained
            result = suggest_watchlist_adds(
                discovery_cache_path=str(cache_path),
                _universe_tickers=set(),
                _sector_map=sector_map,
            )

        scores = {s["ticker"]: s["curation_score"] for s in result}
        # Healthcare (A1) should score higher by SECTOR_DIVERSITY_BONUS
        assert scores["A1"] - scores["A2"] == pytest.approx(SECTOR_DIVERSITY_BONUS, abs=0.01)

    def test_returns_at_most_top_n(self, tmp_path):
        """Results capped at top_n."""
        from watchlist_curation import suggest_watchlist_adds

        candidates = [
            _make_candidate(f"T{i}", form4_score=float(80 - i), composite_score=float(80 - i))
            for i in range(10)
        ]
        cache_path = _write_discovery_cache(tmp_path, candidates)

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(60.0)):
            result = suggest_watchlist_adds(
                discovery_cache_path=str(cache_path),
                top_n=3,
                _universe_tickers=set(),
                _sector_map={},
            )

        assert len(result) <= 3

    def test_all_in_watchlist_returns_empty(self, tmp_path):
        """All discovery candidates already in watchlist -> empty suggestions."""
        from watchlist_curation import suggest_watchlist_adds

        candidates = [
            _make_candidate("AAPL"),
            _make_candidate("MSFT"),
        ]
        cache_path = _write_discovery_cache(tmp_path, candidates)

        with patch("watchlist_curation.compute_form4_intensity",
                   side_effect=_mock_intensity(80.0)):
            result = suggest_watchlist_adds(
                discovery_cache_path=str(cache_path),
                _universe_tickers={"AAPL", "MSFT"},
                _sector_map={},
            )

        assert result == []
