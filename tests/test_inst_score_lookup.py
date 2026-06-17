"""Tests for inst_score_lookup module and the enable_real_inst_score knob."""

import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import inst_score_lookup as isl


# ── Unit tests for direction-score helper ──────────────────────────────────

class TestClassifyDirection:
    def test_new_position(self):
        direction, score = isl._classify_direction(curr_val=5000, prev_val=0)
        assert direction == "NEW"
        assert score == 1.0

    def test_exited_position(self):
        direction, score = isl._classify_direction(curr_val=0, prev_val=5000)
        assert direction == "EXITED"
        assert score == -1.0

    def test_held_both_zero(self):
        direction, score = isl._classify_direction(curr_val=0, prev_val=0)
        assert direction == "HELD"
        assert score == 0.1

    def test_increased_above_threshold(self):
        direction, score = isl._classify_direction(curr_val=1200, prev_val=1000)
        assert direction == "INCREASED"
        assert score == 0.5

    def test_decreased_above_threshold(self):
        direction, score = isl._classify_direction(curr_val=800, prev_val=1000)
        assert direction == "DECREASED"
        assert score == -0.5

    def test_held_within_threshold(self):
        # 5% change is within ±10%
        direction, score = isl._classify_direction(curr_val=1050, prev_val=1000)
        assert direction == "HELD"
        assert score == 0.1

    def test_exactly_at_threshold_increased(self):
        # Exactly 10% = not strictly above threshold — stays HELD
        direction, score = isl._classify_direction(curr_val=1100, prev_val=1000)
        assert direction == "HELD"
        assert score == 0.1


class TestPeriodToVisibility:
    def test_normal_date(self):
        vis = isl._period_to_visibility("2023-03-31")
        assert vis is not None
        assert vis == date(2023, 3, 31) + timedelta(days=45)

    def test_invalid_date(self):
        vis = isl._period_to_visibility("not-a-date")
        assert vis is None


# ── Tests for compute_inst_score_history with mocked EDGAR ────────────────

def _make_filing(period: str, accession: str) -> dict:
    return {"period": period, "accession": accession, "accession_dashed": accession}


class TestComputeInstScoreHistory:
    """Test the core lookup builder with mocked EDGAR responses."""

    def _run_lookup(self, tmp_path: Path, filings: list[dict], holdings_map: dict[str, list[dict]]) -> dict:
        """Helper: run compute_inst_score_history with mocked SEC calls."""
        institutions = [{"name": "Renaissance Technologies", "cik": "0001037389"}]

        with patch("inst_score_lookup._build_events_for_institution") as mock_build:
            # Build events manually to test the aggregation logic
            # We stub out the EDGAR layer and inject events directly
            events = []
            vis = date(2023, 3, 15)   # within test window
            sig_end = date(2023, 6, 12)
            events.append({
                "ticker": "AAPL",
                "visible_date": vis.isoformat(),
                "signal_end": sig_end.isoformat(),
                "direction": "NEW",
                "score_contrib": 0.24,  # renaissance weight × 1.0
                "institution": "Renaissance Technologies",
            })
            mock_build.return_value = events

            cache_file = tmp_path / "test_cache.json"
            return isl.compute_inst_score_history(
                tickers=["AAPL", "MSFT"],
                start_date="2023-01-01",
                end_date="2023-09-30",
                institutions=institutions,
                cache_path=cache_file,
            )

    def test_nonzero_score_within_window(self, tmp_path):
        lookup = self._run_lookup(tmp_path, [], {})
        # 2023-03-15 is the visibility date → AAPL should have a score on that date
        assert ("AAPL", "2023-03-15") in lookup
        assert lookup[("AAPL", "2023-03-15")] == pytest.approx(0.24, abs=0.01)

    def test_zero_before_visibility_date(self, tmp_path):
        lookup = self._run_lookup(tmp_path, [], {})
        # Before visibility date → no score
        assert ("AAPL", "2023-01-01") not in lookup

    def test_zero_after_signal_end(self, tmp_path):
        lookup = self._run_lookup(tmp_path, [], {})
        # After signal_end (2023-06-12) → no score
        assert ("AAPL", "2023-07-01") not in lookup

    def test_uncovered_ticker_absent(self, tmp_path):
        lookup = self._run_lookup(tmp_path, [], {})
        # MSFT was never in any event → not in lookup (caller uses .get default 0.0)
        assert ("MSFT", "2023-03-15") not in lookup

    def test_clamped_to_minus_one(self, tmp_path):
        """Score should be clamped to [-1, 1]."""
        institutions = [{"name": "Renaissance Technologies", "cik": "0001037389"}]
        with patch("inst_score_lookup._build_events_for_institution") as mock_build:
            # Two events that would sum to >1 for the same (ticker, date)
            vis = date(2023, 3, 15)
            sig_end = date(2023, 6, 12)
            mock_build.return_value = [
                {"ticker": "AAPL", "visible_date": vis.isoformat(), "signal_end": sig_end.isoformat(),
                 "direction": "NEW", "score_contrib": 0.8, "institution": "inst1"},
                {"ticker": "AAPL", "visible_date": vis.isoformat(), "signal_end": sig_end.isoformat(),
                 "direction": "NEW", "score_contrib": 0.8, "institution": "inst2"},
            ]
            cache_file = tmp_path / "test_cache2.json"
            lookup = isl.compute_inst_score_history(
                tickers=["AAPL"],
                start_date="2023-03-01",
                end_date="2023-04-01",
                institutions=institutions,
                cache_path=cache_file,
            )
        assert ("AAPL", "2023-03-15") in lookup
        assert lookup[("AAPL", "2023-03-15")] <= 1.0


# ── Tests for enable_real_inst_score knob in strategy_backtest ─────────────

class TestEnableRealInstScoreKnob:
    """Verify enable_real_inst_score production default. Default changed to True in exp8/exp11 promotion (2026-05-13)."""

    def test_default_is_true(self):
        # Production default changed from False → True (exp8/exp11 winner: real 13F data beats synthetic)
        from strategy_backtest import BacktestConfig
        cfg = BacktestConfig(
            start_date="2023-01-01",
            end_date="2023-03-31",
            universe=["AAPL"],
        )
        assert cfg.enable_real_inst_score is True

    def test_false_does_not_call_lookup(self):
        """With enable_real_inst_score=False the lookup module should not be called."""
        from strategy_backtest import BacktestConfig, run_strategy_backtest

        cfg = BacktestConfig(
            start_date="2023-01-01",
            end_date="2023-06-30",
            universe=["AAPL", "MSFT"],
            enable_real_inst_score=False,
            label="knob_test_false",
        )
        with patch("inst_score_lookup.compute_inst_score_history") as mock_lookup:
            # If the function is called at all, something is wrong
            import yfinance as yf
            result = run_strategy_backtest(cfg)
            mock_lookup.assert_not_called()

        assert result.caveats["uses_real_13f_data"] is False

    def test_true_calls_lookup(self):
        """With enable_real_inst_score=True the lookup is loaded (may return empty)."""
        from strategy_backtest import BacktestConfig, run_strategy_backtest

        cfg = BacktestConfig(
            start_date="2023-01-01",
            end_date="2023-06-30",
            universe=["AAPL", "MSFT"],
            enable_real_inst_score=True,
            label="knob_test_true",
        )
        # The import happens inside run_strategy_backtest, so patch the module-level function
        with patch("inst_score_lookup.compute_inst_score_history", return_value={}) as mock_lookup:
            result = run_strategy_backtest(cfg)
            mock_lookup.assert_called_once()

        assert result.caveats["uses_real_13f_data"] is True


# ── Coverage stats helper ──────────────────────────────────────────────────

class TestCoverageStats:
    def test_basic(self):
        lookup = {("AAPL", "2023-01-01"): 0.24, ("AAPL", "2023-01-02"): 0.24}
        stats = isl.coverage_stats(lookup, ["AAPL", "MSFT"], "2023-01-01", "2023-01-10")
        assert stats["tickers"] == 2
        assert stats["days"] == 10
        assert stats["total_cells"] == 20
        assert stats["nonzero_cells"] == 2
        assert 0 < stats["coverage_pct"] < 100
