"""Tests for sector_rotation_playbook.py."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

import sector_rotation_playbook as srp


# ---------------------------------------------------------------------------
# Helpers — build minimal sector lists
# ---------------------------------------------------------------------------

def _make_sectors(specs: list[tuple]) -> list[dict]:
    """
    Build a tagged sector list from (ticker, rel_60d) tuples.
    specs must be pre-sorted descending by rel_60d.
    """
    total = len(specs)
    result = []
    for i, (ticker, rel_60d) in enumerate(specs, start=1):
        result.append({
            "ticker": ticker,
            "name": srp.SECTOR_ETFS.get(ticker, ticker),
            "rel_60d": rel_60d,
            "rank": i,
            "is_leader": i <= srp.TOP_N,
            "is_laggard": i > max(0, total - srp.BOT_N),
        })
    return result


# ---------------------------------------------------------------------------
# _tag_leaders_laggards
# ---------------------------------------------------------------------------

class TestTagLeadersLaggards:
    def test_top3_are_leaders(self):
        sectors = [{"rank": i, "rel_60d": 10 - i} for i in range(1, 12)]
        srp._tag_leaders_laggards(sectors)
        leaders = [s for s in sectors if s["is_leader"]]
        assert len(leaders) == 3
        assert all(s["rank"] <= 3 for s in leaders)

    def test_bottom3_are_laggards(self):
        sectors = [{"rank": i, "rel_60d": 10 - i} for i in range(1, 12)]
        srp._tag_leaders_laggards(sectors)
        laggards = [s for s in sectors if s["is_laggard"]]
        assert len(laggards) == 3
        assert all(s["rank"] >= 9 for s in laggards)

    def test_middle_is_neutral(self):
        sectors = [{"rank": i, "rel_60d": 10 - i} for i in range(1, 12)]
        srp._tag_leaders_laggards(sectors)
        neutral = [s for s in sectors if not s["is_leader"] and not s["is_laggard"]]
        assert len(neutral) == 5


# ---------------------------------------------------------------------------
# compute_sector_leadership — cache path
# ---------------------------------------------------------------------------

class TestComputeSectorLeadership:
    def test_reads_from_cache_and_filters_to_spdr_only(self, tmp_path):
        cache_data = {
            "generated": "2026-05-14T10:00:00",
            "sectors": [
                {"ticker": "XLK",  "name": "Tech",             "rel_21d": 5.0, "rel_63d": 8.0,  "rel_252d": 12.0, "score": 7.0, "regime": "STRONG", "rank": 1},
                {"ticker": "XLF",  "name": "Financials",       "rel_21d": 2.0, "rel_63d": 4.0,  "rel_252d":  5.0, "score": 3.0, "regime": "NEUTRAL", "rank": 2},
                {"ticker": "SMH",  "name": "Semiconductors",   "rel_21d": 9.0, "rel_63d": 20.0, "rel_252d": 30.0, "score": 18.0,"regime": "STRONG", "rank": 3},
                {"ticker": "XLE",  "name": "Energy",           "rel_21d":-1.0, "rel_63d":-2.0,  "rel_252d": -3.0, "score":-1.7, "regime": "WEAK",   "rank": 4},
            ],
        }
        cache_file = tmp_path / "sector_momentum.json"
        cache_file.write_text(json.dumps(cache_data))

        with patch.object(srp, "OUTPUT_DIR", tmp_path):
            result = srp.compute_sector_leadership(asof_date=None)

        tickers = [s["ticker"] for s in result]
        assert "SMH" not in tickers, "Non-SPDR SMH should be filtered out"
        assert "XLK" in tickers
        assert "XLF" in tickers
        assert "XLE" in tickers

    def test_cache_ranks_correctly(self, tmp_path):
        cache_data = {
            "generated": "2026-05-14T10:00:00",
            "sectors": [
                {"ticker": "XLK", "name": "Tech",   "rel_21d": 5.0, "rel_63d": 8.0, "rel_252d": 12.0, "score": 7.0, "regime": "STRONG", "rank": 1},
                {"ticker": "XLE", "name": "Energy", "rel_21d": 1.0, "rel_63d": 2.0, "rel_252d":  3.0, "score": 1.7, "regime": "NEUTRAL","rank": 2},
            ],
        }
        cache_file = tmp_path / "sector_momentum.json"
        cache_file.write_text(json.dumps(cache_data))

        with patch.object(srp, "OUTPUT_DIR", tmp_path):
            result = srp.compute_sector_leadership(asof_date=None)

        assert result[0]["ticker"] == "XLK"
        assert result[0]["rank"] == 1
        assert result[1]["ticker"] == "XLE"
        assert result[1]["rank"] == 2


# ---------------------------------------------------------------------------
# detect_rotation_flips
# ---------------------------------------------------------------------------

class TestDetectRotationFlips:
    def _full_11_sectors(self, specs: list[tuple]) -> list[dict]:
        """Build a full 11-sector list so laggard tagging works correctly."""
        return _make_sectors(specs)

    def test_rotate_in_detected(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),   # leaders
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -5),               # laggards
        ])
        current = _make_sectors([
            ("XLE", 9),  ("XLF", 8), ("XLV", 6),   # XLE now leader (was laggard)
            ("XLK", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLK", -4),
        ])
        # Build minimal current/prior without duplicate handling
        prior2 = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -5),
        ])
        current2 = _make_sectors([
            ("XLE", 5),  ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLK", -4),
        ])
        flips = srp.detect_rotation_flips(current2, prior2)
        rotate_in = [f for f in flips if f["signal"] == "ROTATE_IN"]
        assert any(f["ticker"] == "XLE" for f in rotate_in)

    def test_rotate_out_detected(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -5),
        ])
        # XLK drops from leader to laggard, change > 3pp
        current = _make_sectors([
            ("XLF", 8),  ("XLV", 6), ("XLI", 4),
            ("XLC", 3),  ("XLY", 2), ("XLB", 1),
            ("XLU", 0),  ("XLRE", -1), ("XLP", -3),
            ("XLE", -4), ("XLK", -8),
        ])
        flips = srp.detect_rotation_flips(current, prior)
        rotate_out = [f for f in flips if f["signal"] == "ROTATE_OUT"]
        assert any(f["ticker"] == "XLK" for f in rotate_out)

    def test_below_threshold_ignored(self):
        # XLE was laggard (rel=-5), now leader but only +2pp change: -5 -> -3
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -2), ("XLE", -5),
        ])
        current_specs = list(prior)  # copy
        # Reconstruct with XLE unchanged (still laggard, small delta)
        current2 = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -2), ("XLE", -4),  # delta = +1pp only
        ])
        flips = srp.detect_rotation_flips(current2, prior)
        assert not any(f["ticker"] == "XLE" for f in flips)

    def test_sorted_by_abs_delta_descending(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -5),
        ])
        current = _make_sectors([
            ("XLE", 6),  ("XLF", 5), ("XLV", 4),
            ("XLI", 3),  ("XLC", 2), ("XLY", 1),
            ("XLB", 0),  ("XLU", -1), ("XLRE", -2),
            ("XLP", -3), ("XLK", -8),
        ])
        flips = srp.detect_rotation_flips(current, prior)
        if len(flips) >= 2:
            for i in range(len(flips) - 1):
                assert abs(flips[i]["delta_pp"]) >= abs(flips[i + 1]["delta_pp"])


# ---------------------------------------------------------------------------
# generate_rotation_recommendations
# ---------------------------------------------------------------------------

class TestGenerateRotationRecommendations:
    def _patch_leadership(self, current, prior):
        """Patch compute_sector_leadership to return canned data."""
        call_count = [0]

        def fake_leadership(asof_date=None):
            call_count[0] += 1
            return current if call_count[0] == 1 else prior

        return patch.object(srp, "compute_sector_leadership", side_effect=fake_leadership)

    def test_rotate_in_generates_buy(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -8),
        ])
        current = _make_sectors([
            ("XLE", 6),  ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLK", -5),
        ])
        with self._patch_leadership(current, prior):
            result = srp.generate_rotation_recommendations(crash_score=40.0)

        buys = [r for r in result["recommendations"] if r["action"] == "BUY"]
        assert any(r["ticker"] == "XLE" for r in buys)

    def test_defensive_bias_downgrades_non_defensive_rotate_in(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -8),
        ])
        current = _make_sectors([
            ("XLE", 6),  ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLK", -5),
        ])
        with self._patch_leadership(current, prior):
            result = srp.generate_rotation_recommendations(crash_score=70.0)

        # XLE is not defensive — should be WATCH not BUY under high crash risk
        for r in result["recommendations"]:
            if r["ticker"] == "XLE":
                assert r["action"] == "WATCH", f"Expected WATCH, got {r['action']}"

    def test_defensive_mode_flag_set_correctly(self):
        with patch.object(srp, "compute_sector_leadership", return_value=[]):
            result_low  = srp.generate_rotation_recommendations(crash_score=50.0)
            result_high = srp.generate_rotation_recommendations(crash_score=70.0)

        assert not result_low["defensive_mode"]
        assert result_high["defensive_mode"]

    def test_rotate_out_generates_sell(self):
        prior = _make_sectors([
            ("XLK", 10), ("XLF", 8), ("XLV", 6),
            ("XLI", 4),  ("XLC", 3), ("XLY", 2),
            ("XLB", 1),  ("XLU", 0), ("XLRE", -1),
            ("XLP", -3), ("XLE", -5),
        ])
        current = _make_sectors([
            ("XLF", 8),  ("XLV", 6), ("XLI", 4),
            ("XLC", 3),  ("XLY", 2), ("XLB", 1),
            ("XLU", 0),  ("XLRE", -1), ("XLP", -3),
            ("XLE", -4), ("XLK", -10),
        ])
        with self._patch_leadership(current, prior):
            result = srp.generate_rotation_recommendations(crash_score=40.0)

        sells = [r for r in result["recommendations"] if r["action"] == "SELL"]
        assert any(r["ticker"] == "XLK" for r in sells)

    def test_result_contains_required_keys(self):
        with patch.object(srp, "compute_sector_leadership", return_value=[]):
            result = srp.generate_rotation_recommendations()

        for key in ("generated", "crash_score", "defensive_mode", "leaders", "laggards", "flips", "recommendations"):
            assert key in result, f"Missing key: {key}"
