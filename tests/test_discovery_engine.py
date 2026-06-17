"""
Tests for discovery_engine.py — the read-only Research Queue generator.

Per user constraints:
  1. Quality filters before scoring
  2. v2 schema with auto_promotion=False
  3. No BUY signals
  4. No auto-modify universe.yaml
  5. Manual promotion as review workflow only
"""

import json
from pathlib import Path
import pytest


# ── Quality filters ─────────────────────────────────────────────────────────

class TestQualityFilters:
    """Hard filters must reject penny stocks, micro-caps, illiquid, leveraged, etc."""

    def test_market_cap_below_2b_rejected(self):
        from discovery_engine import apply_quality_filters
        info = {"regularMarketPrice": 50, "marketCap": 1_000_000_000,
                "totalRevenue": 100_000_000}
        passed, reason = apply_quality_filters("XYZ", info, {})
        assert not passed
        assert "market_cap" in reason.lower()

    def test_price_below_5_rejected(self):
        from discovery_engine import apply_quality_filters
        info = {"regularMarketPrice": 3.50, "marketCap": 5_000_000_000,
                "totalRevenue": 100_000_000}
        passed, reason = apply_quality_filters("PENNY", info, {})
        assert not passed
        assert "price" in reason.lower()

    def test_zero_revenue_rejected(self):
        from discovery_engine import apply_quality_filters
        info = {"regularMarketPrice": 50, "marketCap": 5_000_000_000,
                "totalRevenue": 0}
        passed, reason = apply_quality_filters("PRE_REV", info, {})
        assert not passed
        assert "revenue" in reason.lower()

    def test_high_leverage_rejected(self):
        from discovery_engine import apply_quality_filters
        info = {"regularMarketPrice": 50, "marketCap": 5_000_000_000,
                "totalRevenue": 100_000_000, "debtToEquity": 700.0}    # 7x
        passed, reason = apply_quality_filters("HVY_DEBT", info, {})
        assert not passed
        assert "leverage" in reason.lower() or "debt" in reason.lower()

    def test_low_liquidity_rejected(self):
        from discovery_engine import apply_quality_filters
        info = {"regularMarketPrice": 50, "marketCap": 5_000_000_000,
                "totalRevenue": 100_000_000}
        price_data = {"avg_dollar_volume_60d": 5_000_000}    # $5M/day < $20M
        passed, reason = apply_quality_filters("ILLIQ", info, price_data)
        assert not passed
        assert "liquidity" in reason.lower() or "volume" in reason.lower()

    def test_quality_name_passes(self):
        from discovery_engine import apply_quality_filters
        info = {
            "regularMarketPrice": 150,
            "marketCap": 50_000_000_000,
            "totalRevenue": 10_000_000_000,
            "debtToEquity": 80,            # 0.8x
            "freeCashflow": 2_000_000_000,
            "totalCash": 5_000_000_000,
            "exchange": "NMS",
        }
        price_data = {"avg_dollar_volume_60d": 100_000_000}
        passed, reason = apply_quality_filters("GOOD", info, price_data)
        assert passed
        assert reason == "passed"


# ── Candidate schema (v2) ────────────────────────────────────────────────────

class TestCandidateSchema:

    def test_record_has_auto_promotion_false(self):
        from discovery_engine import build_candidate_record
        info = {"regularMarketPrice": 100, "marketCap": 50e9,
                "trailingPE": 25, "debtToEquity": 80}
        composite = {"composite": 70, "quality": 80, "value": 60,
                     "momentum": 65, "smart_money": 60, "earnings": 55}
        record = build_candidate_record(
            ticker="TEST", composite=composite, info=info,
            price_data={"current_price": 100, "w52_high": 120, "rsi": 45, "ma200": 95},
            tags=["AI_INFRASTRUCTURE"],
        )
        assert record["auto_promotion"] is False
        assert record["manual_review_required"] is True

    def test_record_has_required_fields(self):
        from discovery_engine import build_candidate_record
        info = {"regularMarketPrice": 100, "marketCap": 50e9,
                "trailingPE": 25, "debtToEquity": 80}
        composite = {"composite": 70, "quality": 80}
        record = build_candidate_record(
            ticker="TEST", composite=composite, info=info,
            price_data={"current_price": 100, "w52_high": 120},
            tags=["AI_INFRASTRUCTURE"],
        )
        for field in ("ticker", "composite_score", "tags", "why_appeared",
                      "what_invalidates", "valuation_risk", "balance_sheet_risk",
                      "actionable_at", "auto_promotion", "manual_review_required"):
            assert field in record, f"Missing required field: {field}"

    def test_what_invalidates_is_list_of_strings(self):
        from discovery_engine import build_candidate_record
        record = build_candidate_record(
            ticker="TEST",
            composite={"composite": 70, "quality": 75},
            info={"regularMarketPrice": 100, "marketCap": 50e9},
            price_data={"current_price": 100, "w52_high": 120},
            tags=["QUALITY_COMPOUNDER_PULLBACK"],
        )
        invalidates = record["what_invalidates"]
        assert isinstance(invalidates, list)
        assert len(invalidates) >= 1
        assert all(isinstance(s, str) for s in invalidates)


# ── Schema-level isolation (v2 schema must declare itself) ──────────────────

class TestV2Schema:

    def test_schema_version_is_2(self):
        from discovery_engine import SCHEMA_VERSION
        assert SCHEMA_VERSION == 2

    def test_isolation_marker_in_output(self):
        """If screen_universe has been run, output must declare isolation."""
        path = Path(__file__).parent.parent / "output" / "discovery_candidates.json"
        if not path.exists():
            pytest.skip("Discovery has not yet been run")
        try:
            data = json.loads(path.read_text())
        except Exception:
            pytest.skip("Output unreadable")
        if data.get("schema_version") != 2:
            pytest.skip("Legacy format")
        assert data.get("isolation_marker") == "READ_ONLY_RESEARCH"


# ── Manual promotion workflow (review-only) ─────────────────────────────────

class TestPromotionQueue:
    """Promotion is a STAGING workflow. Does not modify universe.yaml."""

    def test_queue_for_promotion_does_not_modify_universe_yaml(self, tmp_path):
        from discovery_engine import queue_for_promotion, get_promotion_queue
        import yaml
        from pathlib import Path as _P

        # Snapshot universe.yaml mtime
        uni_path = _P(__file__).parent.parent / "universe.yaml"
        if not uni_path.exists():
            pytest.skip("universe.yaml not present")
        before_mtime = uni_path.stat().st_mtime

        # Queue a fake promotion (use full strengthened-gate signature)
        entry = queue_for_promotion(
            "FAKE_TEST_TICKER", "rollover_ira",
            thesis="Unit test thesis - this fake ticker exists only for isolation testing",
            invalidation="Test invalidation criteria for unit test only",
            max_position_pct=0.05,
            skip_validation=True,    # bypass account-role for fake ticker
        )

        # Verify universe.yaml NOT modified
        after_mtime = uni_path.stat().st_mtime
        assert before_mtime == after_mtime, (
            "Promotion should NOT have modified universe.yaml. "
            "Promotion is a staging workflow, not an auto-applier."
        )

        # Verify entry has PENDING_REVIEW status and not applied
        assert entry["status"] == "PENDING_REVIEW"
        assert entry["applied"] is False
        assert entry["applied_at"] is None

        # Cleanup: remove the test entry from queue
        queue_path = _P(__file__).parent.parent / "output" / "promotion_queue.json"
        if queue_path.exists():
            queue = json.loads(queue_path.read_text())
            queue = [e for e in queue if e.get("ticker") != "FAKE_TEST_TICKER"]
            queue_path.write_text(json.dumps(queue, indent=2))

    def test_promotion_queue_status_is_pending(self):
        from discovery_engine import queue_for_promotion
        entry = queue_for_promotion(
            "FAKE_PENDING_TEST", "roth_ira",
            thesis="Test thesis - this is a test ticker for schema validation only",
            invalidation="Test invalidation criteria",
            max_position_pct=0.05,
            skip_validation=True,    # bypass account-role for fake ticker
        )
        assert entry["status"] == "PENDING_REVIEW"
        assert entry["applied"] is False
        # Cleanup
        from pathlib import Path as _P
        queue_path = _P(__file__).parent.parent / "output" / "promotion_queue.json"
        if queue_path.exists():
            queue = json.loads(queue_path.read_text())
            queue = [e for e in queue if e.get("ticker") != "FAKE_PENDING_TEST"]
            queue_path.write_text(json.dumps(queue, indent=2))


# ── Strengthened promotion gate (Task 4) ────────────────────────────────────

class TestStrengthenedPromotionGate:
    """A candidate cannot enter the queue without thesis + invalidation +
    target account + max position size + account role check."""

    def test_promotion_requires_thesis(self):
        from discovery_engine import queue_for_promotion, PromotionRejected
        with pytest.raises(PromotionRejected, match="[Tt]hesis"):
            queue_for_promotion(
                "FAKE_NO_THESIS", "rollover_ira",
                thesis="",
                invalidation="Drops below $50 sustained for 30 days",
                max_position_pct=0.05,
            )

    def test_promotion_requires_invalidation(self):
        from discovery_engine import queue_for_promotion, PromotionRejected
        with pytest.raises(PromotionRejected, match="[Ii]nvalidation"):
            queue_for_promotion(
                "FAKE_NO_INVAL", "rollover_ira",
                thesis="A long well-formed thesis with at least thirty characters of detail",
                invalidation="",
                max_position_pct=0.05,
            )

    def test_promotion_requires_max_position_pct(self):
        from discovery_engine import queue_for_promotion, PromotionRejected
        with pytest.raises(PromotionRejected, match="max_position_pct"):
            queue_for_promotion(
                "FAKE_NO_SIZE", "rollover_ira",
                thesis="Long thesis with thirty-plus characters describing the rationale",
                invalidation="Long invalidation criteria with twenty-plus chars",
                max_position_pct=None,
            )

    def test_promotion_rejects_oversize_position(self):
        from discovery_engine import queue_for_promotion, PromotionRejected
        with pytest.raises(PromotionRejected, match="out of range"):
            queue_for_promotion(
                "FAKE_OVERSIZE", "rollover_ira",
                thesis="Long thesis with thirty-plus characters describing the rationale",
                invalidation="Long invalidation criteria with twenty-plus chars",
                max_position_pct=0.50,    # 50% — way over limit
            )

    def test_promotion_passes_with_all_required_fields(self):
        from discovery_engine import queue_for_promotion
        entry = queue_for_promotion(
            "FAKE_FULL_GATE", "rollover_ira",
            thesis="Long well-formed thesis with at least thirty characters of detail",
            invalidation="Drops below 50dMA sustained for 30 days",
            max_position_pct=0.04,
            skip_validation=True,    # account-role bypass for unknown test ticker
        )
        assert entry["status"] == "PENDING_REVIEW"
        assert entry["thesis"]
        assert entry["invalidation"]
        assert entry["max_position_pct"] == 0.04
        assert entry["cooling_passed"] is False    # Task 5
        # Cleanup
        from pathlib import Path as _P
        queue_path = _P(__file__).parent.parent / "output" / "promotion_queue.json"
        if queue_path.exists():
            queue = json.loads(queue_path.read_text())
            queue = [e for e in queue if e.get("ticker") != "FAKE_FULL_GATE"]
            queue_path.write_text(json.dumps(queue, indent=2))


# ── Cooling period (Task 5) ─────────────────────────────────────────────────

class TestCoolingPeriod:
    """Newly promoted tickers must pass 1 full signal cycle before becoming
    eligible for trade recommendations."""

    def test_is_in_cooling_period_returns_true_when_applied_but_not_cooled(self, tmp_path, monkeypatch):
        import discovery_engine
        from pathlib import Path as _P

        # Set up a temporary queue with an applied-but-not-cooled entry
        queue_path = _P(__file__).parent.parent / "output" / "promotion_queue.json"
        original = queue_path.read_text() if queue_path.exists() else "[]"
        try:
            queue = [{
                "ticker": "FAKE_COOLING",
                "target_account": "rollover_ira",
                "applied": True,
                "cooling_passed": False,
                "status": "APPLIED",
            }]
            queue_path.write_text(json.dumps(queue))
            assert discovery_engine.is_in_cooling_period("FAKE_COOLING") is True
        finally:
            queue_path.write_text(original)

    def test_is_in_cooling_period_false_when_cooling_passed(self):
        import discovery_engine
        from pathlib import Path as _P
        queue_path = _P(__file__).parent.parent / "output" / "promotion_queue.json"
        original = queue_path.read_text() if queue_path.exists() else "[]"
        try:
            queue = [{
                "ticker": "FAKE_COOLED",
                "target_account": "rollover_ira",
                "applied": True,
                "cooling_passed": True,
                "status": "APPLIED",
            }]
            queue_path.write_text(json.dumps(queue))
            assert discovery_engine.is_in_cooling_period("FAKE_COOLED") is False
        finally:
            queue_path.write_text(original)

    def test_is_in_cooling_period_false_for_unknown_ticker(self):
        import discovery_engine
        assert discovery_engine.is_in_cooling_period("ZZZ_NEVER_PROMOTED") is False


# ── Coverage reporting (Task 2) ─────────────────────────────────────────────

class TestCoverageReporting:
    """Discovery output must include scan-coverage metrics."""

    def test_coverage_keys_present_in_output(self):
        path = Path(__file__).parent.parent / "output" / "discovery_candidates.json"
        if not path.exists():
            pytest.skip("discovery has not been run")
        try:
            data = json.loads(path.read_text())
        except Exception:
            pytest.skip("output unreadable")
        if data.get("schema_version") != 2:
            pytest.skip("legacy format")
        cov = data.get("coverage", {})
        for key in ("tickers_requested", "tickers_attempted", "tickers_scanned_ok",
                    "tickers_failed_data", "tickers_failed_filters",
                    "tickers_below_threshold", "tickers_promoted", "stale_data_count"):
            assert key in cov, f"Missing coverage field: {key}"


# ── Audit card completeness (Task 3) ────────────────────────────────────────

class TestAuditCardCompleteness:

    def test_audit_card_has_all_required_sections(self):
        from discovery_engine import build_candidate_record
        record = build_candidate_record(
            ticker="TEST",
            composite={"composite": 70, "quality": 75, "value": 60,
                       "momentum": 65, "smart_money": 60, "earnings": 55},
            info={"regularMarketPrice": 100, "marketCap": 50e9,
                  "trailingPE": 25, "debtToEquity": 80, "totalRevenue": 1e9},
            price_data={"current_price": 100, "w52_high": 120, "rsi": 45,
                        "ma200": 95, "avg_dollar_volume_60d": 50e6,
                        "data_age_days": 0},
            tags=["AI_INFRASTRUCTURE", "QUALITY_COMPOUNDER_PULLBACK"],
        )
        for section in ("score_breakdown", "quality_filters_passed", "data_freshness",
                        "why_appeared", "why_now", "what_invalidates",
                        "valuation_risk", "balance_sheet_risk", "actionable_at"):
            assert section in record, f"Audit card missing {section}"

    def test_score_breakdown_has_all_dimensions(self):
        from discovery_engine import build_candidate_record
        record = build_candidate_record(
            ticker="TEST",
            composite={"composite": 70, "quality": 75, "value": 60,
                       "momentum": 65, "smart_money": 60, "earnings": 55},
            info={"regularMarketPrice": 100, "marketCap": 50e9},
            price_data={"current_price": 100, "w52_high": 120},
            tags=["AI_INFRASTRUCTURE"],
        )
        sb = record["score_breakdown"]
        for dim in ("composite", "quality", "value", "momentum",
                    "smart_money", "earnings_quality"):
            assert dim in sb, f"Score breakdown missing {dim}"


# ── Constants and threshold sanity ───────────────────────────────────────────

class TestThresholds:

    def test_promotion_threshold_is_tier3_floor(self):
        """PROMOTION_THRESHOLD is TIER_3 floor (45). Quality gating is via tier system."""
        from discovery_engine import PROMOTION_THRESHOLD, TIER_3_MIN_COMPOSITE
        assert PROMOTION_THRESHOLD == TIER_3_MIN_COMPOSITE
        assert PROMOTION_THRESHOLD == 45.0

    def test_max_candidates_is_capped(self):
        """Don't drown the user in noise."""
        from discovery_engine import MAX_CANDIDATES_PER_RUN
        assert MAX_CANDIDATES_PER_RUN <= 50


# ── Cross-isolation: discovery_engine has no buy/order code ──────────────────

class TestNoBuyLogic:

    def test_discovery_engine_does_not_import_schwab_client(self):
        import discovery_engine, inspect
        src = inspect.getsource(discovery_engine)
        # Check actual import statements, not docstring mentions
        assert "from schwab_client" not in src, (
            "discovery_engine.py must not import from schwab_client — research only"
        )
        assert "import schwab_client" not in src

    def test_discovery_engine_does_not_import_runner(self):
        import discovery_engine, inspect
        src = inspect.getsource(discovery_engine)
        assert "from runner" not in src
        assert "import runner" not in src

    def test_discovery_engine_has_no_buy_keyword(self):
        """Source must not contain BUY signal generation code."""
        import discovery_engine, inspect
        src = inspect.getsource(discovery_engine)
        # Allow comments mentioning BUY (they explain the constraint)
        # but no actual signal = "BUY" assignments.
        assert 'signal = "BUY"' not in src
        assert "place_equity_order" not in src
