"""Tests for high_edge_universe.py tier classification and analysis functions."""

import pytest
from high_edge_universe import (
    classify_tier,
    classify_tier_with_return,
    compute_per_ticker_edge,
    MIN_GATE_FIRES,
)


# ---------------------------------------------------------------------------
# classify_tier
# ---------------------------------------------------------------------------

class TestClassifyTier:
    def test_tier_s_high_edge(self):
        assert classify_tier(n_gate_fires=10, hit_rate=0.80, vs_spy=0.05) == "TIER_S"

    def test_tier_s_boundary(self):
        # Exactly at boundary: 61% hit, +1.1pp vs spy
        assert classify_tier(n_gate_fires=5, hit_rate=0.61, vs_spy=0.011) == "TIER_S"

    def test_tier_a_good_edge(self):
        assert classify_tier(n_gate_fires=6, hit_rate=0.57, vs_spy=0.02) == "TIER_A"

    def test_tier_b_marginal_hit_rate(self):
        assert classify_tier(n_gate_fires=8, hit_rate=0.52, vs_spy=0.01) == "TIER_B"

    def test_tier_b_insufficient_sample(self):
        assert classify_tier(n_gate_fires=3, hit_rate=0.80, vs_spy=0.10) == "TIER_B"

    def test_tier_c_no_edge(self):
        assert classify_tier(n_gate_fires=7, hit_rate=0.43, vs_spy=-0.02) == "TIER_C"

    def test_tier_d_loser(self):
        # ≤40% hit treated as TIER_D in classify_tier (raw)
        assert classify_tier(n_gate_fires=8, hit_rate=0.35, vs_spy=-0.05) == "TIER_D"

    def test_insufficient_sample_overrides_high_hit(self):
        # n < MIN_GATE_FIRES must be TIER_B regardless of hit rate
        assert classify_tier(n_gate_fires=MIN_GATE_FIRES - 1, hit_rate=0.90, vs_spy=0.15) == "TIER_B"

    def test_tier_s_requires_positive_spy(self):
        # hit > 60% but vs_spy <= 0 → not TIER_S
        result = classify_tier(n_gate_fires=8, hit_rate=0.65, vs_spy=-0.005)
        assert result != "TIER_S"


# ---------------------------------------------------------------------------
# classify_tier_with_return
# ---------------------------------------------------------------------------

class TestClassifyTierWithReturn:
    def test_tier_d_requires_negative_return(self):
        # hit 38%, avg_return -3% → TIER_D
        assert classify_tier_with_return(
            n_gate_fires=10, hit_rate=0.38, vs_spy=-0.03, avg_return=-0.03
        ) == "TIER_D"

    def test_low_hit_but_positive_return_not_tier_d(self):
        # hit 38%, avg_return +1% → TIER_C (not TIER_D)
        result = classify_tier_with_return(
            n_gate_fires=10, hit_rate=0.38, vs_spy=-0.01, avg_return=0.01
        )
        assert result == "TIER_C"

    def test_tier_s_full(self):
        assert classify_tier_with_return(
            n_gate_fires=10, hit_rate=0.80, vs_spy=0.12, avg_return=0.08
        ) == "TIER_S"

    def test_tier_b_insufficient(self):
        assert classify_tier_with_return(
            n_gate_fires=3, hit_rate=0.80, vs_spy=0.12, avg_return=0.05
        ) == "TIER_B"


# ---------------------------------------------------------------------------
# compute_per_ticker_edge
# ---------------------------------------------------------------------------

class TestComputePerTickerEdge:
    def _make_records(self, ticker, hit_rate, ret_abs, n_above, n_below=4,
                      spy_ret=0.02):
        """
        Build synthetic records for a single ticker.
        hit_rate fraction of above-gate records get +ret_abs; the rest get -ret_abs.
        """
        records = []
        hits = int(n_above * hit_rate)
        for i in range(n_above):
            ret = abs(ret_abs) if i < hits else -abs(ret_abs)
            records.append({
                "date": f"2023-0{(i % 9) + 1}-01",
                "ticker": ticker,
                "inst_score": 0.08,   # above gate
                "above_gate": True,
                "ret_20d": ret,
                "spy_20d": spy_ret,
            })
        for i in range(n_below):
            records.append({
                "date": f"2023-0{(i % 9) + 1}-15",
                "ticker": ticker,
                "inst_score": 0.01,   # below gate
                "above_gate": False,
                "ret_20d": 0.01,
                "spy_20d": spy_ret,
            })
        return records

    def test_tier_s_ticker(self):
        # 80% hit, spy_ret=0.0 → vs_spy=+3pp → TIER_S
        records = self._make_records("HIGH", hit_rate=0.80, ret_abs=0.05, n_above=10,
                                     spy_ret=0.0)
        results = compute_per_ticker_edge(records)
        assert len(results) == 1
        r = results[0]
        assert r["ticker"] == "HIGH"
        assert r["tier"] == "TIER_S"
        assert r["n_gate_fires"] == 10

    def test_tier_d_ticker(self):
        # hit_rate=0.35 → int(10*0.35)=3 hits at +0.03, 7 misses at -0.03
        # actual hit_rate=30%, avg_return < 0 → TIER_D
        records = self._make_records("LOSER", hit_rate=0.35, ret_abs=0.03, n_above=10)
        results = compute_per_ticker_edge(records)
        assert len(results) == 1
        r = results[0]
        assert r["tier"] == "TIER_D"
        assert r["avg_return"] < 0

    def test_tier_b_insufficient_sample(self):
        records = self._make_records("THIN", hit_rate=0.80, ret_abs=0.05, n_above=3)
        results = compute_per_ticker_edge(records)
        assert len(results) == 1
        assert results[0]["tier"] == "TIER_B"

    def test_no_gate_fires(self):
        records = [
            {
                "date": "2023-01-01",
                "ticker": "NOGATES",
                "inst_score": 0.00,
                "above_gate": False,
                "ret_20d": 0.03,
                "spy_20d": 0.02,
            }
        ] * 10
        results = compute_per_ticker_edge(records)
        assert len(results) == 1
        r = results[0]
        assert r["n_gate_fires"] == 0
        assert r["tier"] == "TIER_B"

    def test_multiple_tickers_sorted_by_tier(self):
        records = (
            self._make_records("GOODTICK", hit_rate=0.80, ret_abs=0.05, n_above=10,
                               spy_ret=0.0)
            + self._make_records("BADTICK", hit_rate=0.30, ret_abs=0.04, n_above=10)
        )
        results = compute_per_ticker_edge(records)
        tiers = [r["tier"] for r in results]
        # higher-edge tiers should come before lower-edge tiers
        tier_order = {"TIER_S": 0, "TIER_A": 1, "TIER_B": 2, "TIER_C": 3, "TIER_D": 4}
        ordered_values = [tier_order[t] for t in tiers]
        assert ordered_values == sorted(ordered_values)

    def test_empty_records_returns_empty(self):
        assert compute_per_ticker_edge([]) == []

    def test_hit_rate_calculation(self):
        records = []
        for i in range(10):
            records.append({
                "date": "2023-01-01",
                "ticker": "ALPHA",
                "inst_score": 0.05,
                "above_gate": True,
                "ret_20d": 0.03 if i < 7 else -0.02,   # 7/10 positive
                "spy_20d": 0.02,
            })
        results = compute_per_ticker_edge(records)
        assert len(results) == 1
        assert abs(results[0]["hit_rate"] - 0.70) < 0.01

    def test_vs_spy_excess_return(self):
        records = []
        for i in range(10):
            records.append({
                "date": "2023-01-01",
                "ticker": "EXCESS",
                "inst_score": 0.05,
                "above_gate": True,
                "ret_20d": 0.04,    # 4% return
                "spy_20d": 0.02,    # 2% SPY → +2% excess
            })
        results = compute_per_ticker_edge(records)
        r = results[0]
        assert abs(r["vs_spy"] - 2.0) < 0.1   # ~+2pp

    def test_p_value_populated(self):
        records = self._make_records("PVAL", hit_rate=0.90, ret_abs=0.05, n_above=10)
        results = compute_per_ticker_edge(records)
        assert results[0]["p_value"] is not None
        assert 0.0 <= results[0]["p_value"] <= 1.0
