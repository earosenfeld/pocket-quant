"""Tests for profit_forecast.py."""
import json
import os
import pytest
from profit_forecast import (
    LEVER_IDS,
    estimate_lever_impact,
    estimate_all_levers,
    write_forecast_json,
    write_ranked_markdown,
    get_ranked_table_rows,
    _kelly_fraction,
    _ev_per_signal,
    DEFAULT_PORTFOLIO_SIZE,
)

REQUIRED_KEYS = {
    "lever_id",
    "name",
    "expected_annual_dollars",
    "low_estimate",
    "high_estimate",
    "confidence",
    "effort",
    "risk",
    "recommendation",
    "methodology",
    "key_assumptions",
}


class TestEstimateLeverImpact:
    def test_returns_dict_with_required_keys(self):
        result = estimate_lever_impact("lever1_optuna_msft_amzn")
        assert isinstance(result, dict)
        assert REQUIRED_KEYS.issubset(result.keys()), f"Missing keys: {REQUIRED_KEYS - result.keys()}"

    def test_all_five_levers_covered(self):
        for lid in LEVER_IDS:
            result = estimate_lever_impact(lid)
            assert result["lever_id"] == lid
            assert result["expected_annual_dollars"] >= 0

    def test_unknown_lever_returns_low_confidence(self):
        result = estimate_lever_impact("lever99_fake")
        assert result["confidence"] == "LOW"
        assert result["expected_annual_dollars"] == 0.0

    def test_high_ge_mid_ge_low(self):
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert r["high_estimate"] >= r["expected_annual_dollars"] >= r["low_estimate"], (
                f"{lid}: high={r['high_estimate']} mid={r['expected_annual_dollars']} low={r['low_estimate']}"
            )

    def test_confidence_valid_values(self):
        valid = {"LOW", "MEDIUM", "HIGH"}
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert r["confidence"] in valid, f"{lid} confidence={r['confidence']} not in {valid}"

    def test_effort_valid_values(self):
        valid = {"TRIVIAL", "SMALL", "MEDIUM", "LARGE", "UNKNOWN"}
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert r["effort"] in valid

    def test_recommendation_valid_values(self):
        valid = {"DO NOW", "DO SOON", "WAIT FOR MORE DATA"}
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert r["recommendation"] in valid

    def test_key_assumptions_nonempty_list(self):
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert isinstance(r["key_assumptions"], list)
            assert len(r["key_assumptions"]) > 0

    def test_methodology_nonempty_string(self):
        for lid in LEVER_IDS:
            r = estimate_lever_impact(lid)
            assert isinstance(r["methodology"], str) and len(r["methodology"]) > 20

    def test_scales_with_portfolio_size(self):
        small = estimate_lever_impact("lever3_tier_s_sizing", portfolio_size=50_000)
        large = estimate_lever_impact("lever3_tier_s_sizing", portfolio_size=200_000)
        # Larger portfolio should generally yield higher or equal estimates
        assert large["expected_annual_dollars"] >= small["expected_annual_dollars"]

    def test_lever4_is_low_confidence_pending_exp73(self):
        r = estimate_lever_impact("lever4_tier_aware_sell")
        assert r["confidence"] == "LOW"
        assert "in-flight" in r["methodology"].lower() or "exp73" in " ".join(r["key_assumptions"]).lower()

    def test_lever2_retire_ml_sell_near_neutral(self):
        r = estimate_lever_impact("lever2_retire_ml_sell")
        # Should be small positive or zero — not a huge windfall
        assert r["expected_annual_dollars"] < 5_000


class TestEstimateAllLevers:
    def test_returns_all_five(self):
        results = estimate_all_levers()
        assert len(results) == 5

    def test_sorted_descending_by_mid(self):
        results = estimate_all_levers()
        mids = [r["expected_annual_dollars"] for r in results]
        assert mids == sorted(mids, reverse=True), "Results not sorted descending"

    def test_handles_missing_data_gracefully(self):
        # estimate_all_levers should not raise even at $0 portfolio
        results = estimate_all_levers(portfolio_size=0)
        assert len(results) == 5
        for r in results:
            assert r["expected_annual_dollars"] >= 0


class TestOutputWriters:
    def test_write_forecast_json(self, tmp_path):
        results = estimate_all_levers()
        out = str(tmp_path / "forecast.json")
        write_forecast_json(results, output_path=out)
        assert os.path.exists(out)
        with open(out) as f:
            data = json.load(f)
        assert "levers" in data
        assert len(data["levers"]) == 5
        assert "total_mid_estimate" in data

    def test_write_ranked_markdown(self, tmp_path):
        results = estimate_all_levers()
        out = str(tmp_path / "ranked.md")
        write_ranked_markdown(results, output_path=out)
        assert os.path.exists(out)
        content = open(out, encoding="utf-8").read()
        assert "DO TODAY" in content
        assert "Lever" in content

    def test_get_ranked_table_rows(self):
        rows = get_ranked_table_rows()
        assert len(rows) == 5
        required = {"Lever", "Annual $ (mid)", "Low", "High", "Confidence", "Effort", "Risk", "Action"}
        for row in rows:
            assert required.issubset(row.keys())


class TestHelpers:
    def test_kelly_fraction_positive_edge(self):
        # p=0.547, win=2.32, loss=0.99 → positive Kelly
        f = _kelly_fraction(0.547, 2.32, 0.99)
        assert f > 0

    def test_kelly_fraction_negative_edge(self):
        # No edge case: p=0.4, b<1
        f = _kelly_fraction(0.40, 1.0, 2.0)
        assert f < 0

    def test_ev_per_signal_positive(self):
        ev = _ev_per_signal(0.80, 7.5, -3.0)
        assert ev > 0

    def test_ev_per_signal_zero_edge(self):
        # 50% hit, symmetric payoff
        ev = _ev_per_signal(0.50, 2.0, -2.0)
        assert abs(ev) < 1e-6
