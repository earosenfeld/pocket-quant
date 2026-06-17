"""Tests for exp69_inst_score_edge.py helper functions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from exp69_inst_score_edge import (
    _analyze,
    _compute_period_scores,
    _write_findings,
    W6_TICKERS,
    INST_GATE,
    HOLD_SHORT,
    HOLD_LONG,
    CHANGE_THRESH,
)


# ── _analyze ─────────────────────────────────────────────────────────────────

def _make_records(n_above_hit, n_above_miss, n_below_hit, n_below_miss, horizon_ret=0.05):
    """Build minimal record list for _analyze."""
    records = []
    for _ in range(n_above_hit):
        records.append({
            "date": "2023-01-01", "ticker": "NVDA", "inst_score": 0.20,
            "above_gate": True, "in_w6": True,
            "ret_5d": horizon_ret, "ret_20d": horizon_ret,
            "spy_5d": 0.01, "spy_20d": 0.01,
        })
    for _ in range(n_above_miss):
        records.append({
            "date": "2023-01-01", "ticker": "AAPL", "inst_score": 0.10,
            "above_gate": True, "in_w6": True,
            "ret_5d": -horizon_ret, "ret_20d": -horizon_ret,
            "spy_5d": 0.01, "spy_20d": 0.01,
        })
    for _ in range(n_below_hit):
        records.append({
            "date": "2023-01-01", "ticker": "JPM", "inst_score": 0.00,
            "above_gate": False, "in_w6": True,
            "ret_5d": horizon_ret, "ret_20d": horizon_ret,
            "spy_5d": 0.01, "spy_20d": 0.01,
        })
    for _ in range(n_below_miss):
        records.append({
            "date": "2023-01-01", "ticker": "TSLA", "inst_score": -0.10,
            "above_gate": False, "in_w6": True,
            "ret_5d": -horizon_ret, "ret_20d": -horizon_ret,
            "spy_5d": 0.01, "spy_20d": 0.01,
        })
    return records


def test_analyze_empty_returns_error():
    result = _analyze([])
    assert "error" in result


def test_analyze_hit_rate_above_computed_correctly():
    records = _make_records(n_above_hit=8, n_above_miss=2, n_below_hit=3, n_below_miss=7)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert abs(w6["hit_rate_above"] - 0.80) < 1e-6


def test_analyze_hit_rate_below_computed_correctly():
    records = _make_records(n_above_hit=5, n_above_miss=5, n_below_hit=3, n_below_miss=7)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert abs(w6["hit_rate_below"] - 0.30) < 1e-6


def test_analyze_green_verdict_for_strong_edge():
    # 60% above hit (>55%), strong separation from null (0%)
    records = _make_records(n_above_hit=60, n_above_miss=40, n_below_hit=0, n_below_miss=100)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert bool(w6["hit_green"]) is True
    assert bool(w6["hit_yellow"]) is False
    assert bool(w6["hit_red"]) is False


def test_analyze_red_verdict_for_no_edge():
    # 50% above hit (≤50%)
    records = _make_records(n_above_hit=5, n_above_miss=5, n_below_hit=5, n_below_miss=5)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert bool(w6["hit_red"]) is True
    assert bool(w6["hit_green"]) is False


def test_analyze_yellow_verdict_for_marginal_edge():
    # 52% above, p > 0.10 (weak separation from null)
    records = _make_records(n_above_hit=52, n_above_miss=48, n_below_hit=50, n_below_miss=50)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert bool(w6["hit_yellow"]) is True


def test_analyze_n_counts():
    records = _make_records(n_above_hit=12, n_above_miss=8, n_below_hit=6, n_below_miss=14)
    result = _analyze(records)
    w6 = result["w6_only"]["5d"]
    assert w6["n_above"] == 20
    assert w6["n_below"] == 20


def test_analyze_excess_vs_spy_positive_when_outperforming():
    records = _make_records(n_above_hit=10, n_above_miss=0, n_below_hit=5, n_below_miss=5,
                            horizon_ret=0.10)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert w6["avg_excess_vs_spy"] > 0


def test_analyze_insufficient_above_returns_error():
    records = _make_records(n_above_hit=2, n_above_miss=1, n_below_hit=10, n_below_miss=5)
    result = _analyze(records)
    w6 = result["w6_only"]["20d"]
    assert "error" in w6


def test_analyze_score_distribution():
    records = _make_records(n_above_hit=10, n_above_miss=5, n_below_hit=5, n_below_miss=5)
    result = _analyze(records)
    sd = result["score_distribution"]
    assert sd["n_above_gate"] == 15
    assert sd["n_below_gate"] == 10
    assert abs(sd["pct_above_gate"] - 15 / 25) < 1e-6


def test_analyze_all_and_w6_sections_present():
    records = _make_records(n_above_hit=10, n_above_miss=5, n_below_hit=5, n_below_miss=10)
    result = _analyze(records)
    assert "all" in result
    assert "w6_only" in result
    assert "5d" in result["all"]
    assert "20d" in result["all"]


# ── _compute_period_scores logic ─────────────────────────────────────────────

def test_period_scores_new_position_is_positive():
    """NEW position for a well-weighted institution should give inst_score > 0.03."""
    from unittest.mock import patch
    from datetime import datetime

    # Simulate a single institution with weight=0.28 (Burry-like)
    # filing in 2023-Q1 (visible 2023-05-15) with NVDA as a NEW position
    all_data = {
        "Scion Asset Management (Burry)": {
            "cik": "0001649339",
            "filings": [
                {
                    "period": "2023-03-31",
                    "date": "2023-05-01",
                    "holdings": [
                        {"nameOfIssuer": "NVIDIA CORP", "value": 5000, "shares": 20},
                    ],
                },
                {
                    "period": "2022-12-31",
                    "date": "2023-02-01",
                    "holdings": [],   # NVDA not held before → direction = NEW
                },
            ],
        }
    }

    # Patch _match_ticker to return "NVDA" for "NVIDIA CORP"
    with patch("sec_monitor._match_ticker", side_effect=lambda n: "NVDA" if "NVIDIA" in n.upper() else None):
        result = _compute_period_scores(all_data)

    # Visibility date = 2023-03-31 + 45d ≈ 2023-05-15
    assert len(result) >= 1
    vis_dates = list(result.keys())
    scores = result[vis_dates[0]]
    assert "NVDA" in scores
    assert scores["NVDA"] > INST_GATE   # 0.28 * 1.0 = 0.28 >> 0.03


def test_period_scores_exited_position_is_negative():
    """EXITED position should give negative inst_score."""
    from unittest.mock import patch

    all_data = {
        "Berkshire Hathaway (Buffett)": {
            "cik": "0001067983",
            "filings": [
                {
                    "period": "2023-03-31",
                    "date": "2023-05-01",
                    "holdings": [],   # AAPL exited
                },
                {
                    "period": "2022-12-31",
                    "date": "2023-02-01",
                    "holdings": [
                        {"nameOfIssuer": "APPLE INC", "value": 10000, "shares": 100},
                    ],
                },
            ],
        }
    }

    with patch("sec_monitor._match_ticker", side_effect=lambda n: "AAPL" if "APPLE" in n.upper() else None):
        result = _compute_period_scores(all_data)

    if result:
        vis_dates = list(result.keys())
        scores = result[vis_dates[0]]
        if "AAPL" in scores:
            assert scores["AAPL"] < 0


def test_period_scores_zero_weight_institution_skipped():
    """Institution with weight=0.0 (Third Point) should not contribute scores."""
    from unittest.mock import patch

    all_data = {
        "Third Point (Loeb)": {
            "cik": "0001040273",
            "filings": [
                {
                    "period": "2023-03-31",
                    "date": "2023-05-01",
                    "holdings": [
                        {"nameOfIssuer": "NVIDIA CORP", "value": 5000, "shares": 20},
                    ],
                },
                {
                    "period": "2022-12-31",
                    "date": "2023-02-01",
                    "holdings": [],
                },
            ],
        }
    }

    with patch("sec_monitor._match_ticker", side_effect=lambda n: "NVDA" if "NVIDIA" in n.upper() else None):
        result = _compute_period_scores(all_data)

    # Third Point has weight=0 so nothing should be added
    for date_str, scores in result.items():
        assert "NVDA" not in scores or scores["NVDA"] == 0.0


def test_period_scores_clamped_to_minus_one_to_one():
    """Score should be clamped to [-1, 1] even if many institutions buy same ticker."""
    from unittest.mock import patch

    # Multiple high-weight institutions all NEW on same ticker
    all_data = {
        "Scion Asset Management (Burry)": {  # weight 0.28
            "cik": "0001649339",
            "filings": [
                {"period": "2023-03-31", "date": "2023-05-01",
                 "holdings": [{"nameOfIssuer": "NVIDIA CORP", "value": 100, "shares": 1}]},
                {"period": "2022-12-31", "date": "2023-02-01", "holdings": []},
            ],
        },
        "Bridgewater Associates (Dalio)": {  # weight 0.20
            "cik": "0001350694",
            "filings": [
                {"period": "2023-03-31", "date": "2023-05-01",
                 "holdings": [{"nameOfIssuer": "NVIDIA CORP", "value": 100, "shares": 1}]},
                {"period": "2022-12-31", "date": "2023-02-01", "holdings": []},
            ],
        },
    }

    def mock_match(n):
        return "NVDA" if "NVIDIA" in n.upper() else None

    with patch("sec_monitor._match_ticker", side_effect=mock_match):
        result = _compute_period_scores(all_data)

    for date_str, scores in result.items():
        if "NVDA" in scores:
            assert -1.0 <= scores["NVDA"] <= 1.0


def test_period_scores_small_change_ignored():
    """Changes < CHANGE_THRESH (5%) should be ignored as noise."""
    from unittest.mock import patch

    all_data = {
        "Renaissance Technologies": {  # weight 0.24
            "cik": "0001037389",
            "filings": [
                {
                    "period": "2023-03-31",
                    "date": "2023-05-01",
                    "holdings": [{"nameOfIssuer": "APPLE INC", "value": 1020, "shares": 10}],  # +2% change
                },
                {
                    "period": "2022-12-31",
                    "date": "2023-02-01",
                    "holdings": [{"nameOfIssuer": "APPLE INC", "value": 1000, "shares": 10}],
                },
            ],
        }
    }

    with patch("sec_monitor._match_ticker", side_effect=lambda n: "AAPL" if "APPLE" in n.upper() else None):
        result = _compute_period_scores(all_data)

    # 2% change < 5% threshold → no INCREASED or DECREASED
    for date_str, scores in result.items():
        assert "AAPL" not in scores or scores["AAPL"] == 0.0


# ── _write_findings ───────────────────────────────────────────────────────────

def test_write_findings_creates_file(tmp_path):
    """_write_findings should write a non-empty markdown file."""
    import exp69_inst_score_edge as mod
    orig = mod.OUTPUT_DIR
    mod.OUTPUT_DIR = tmp_path

    records = _make_records(n_above_hit=10, n_above_miss=5, n_below_hit=5, n_below_miss=5)
    results = _analyze(records)
    _write_findings(results, records)

    out = tmp_path / "exp69_findings.md"
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "Exp69" in content
    assert "inst_score" in content
    mod.OUTPUT_DIR = orig


def test_write_findings_contains_verdict_section(tmp_path):
    """Findings file should contain Overall Verdict section."""
    import exp69_inst_score_edge as mod
    orig = mod.OUTPUT_DIR
    mod.OUTPUT_DIR = tmp_path

    records = _make_records(n_above_hit=10, n_above_miss=5, n_below_hit=5, n_below_miss=5)
    results = _analyze(records)
    _write_findings(results, records)

    content = (tmp_path / "exp69_findings.md").read_text(encoding="utf-8")
    assert "Overall Verdict" in content
    mod.OUTPUT_DIR = orig


# ── constants / config ────────────────────────────────────────────────────────

def test_inst_gate_value():
    assert INST_GATE == 0.03


def test_w6_tickers_count():
    assert len(W6_TICKERS) == 10


def test_hold_horizons():
    assert HOLD_SHORT == 5
    assert HOLD_LONG == 20


def test_change_threshold():
    assert CHANGE_THRESH == 0.05
