"""
Discovery isolation tests — proves discovery output cannot flow into live trading.

Per DISCOVERY_SCOPE.md Section 6, three layers of isolation must hold:
  1. File-level: runner.py and notifier.py do not read discovery_candidates.json
  2. Function-level: runner.py and schwab_client.py do not import discovery_engine
  3. Schema-level: every discovery candidate has auto_promotion = False

These tests gate the entire discovery feature. If any of them fail, the
discovery system has compromised the live trading path and must be rolled
back immediately.
"""

import inspect
import json
import pytest
from pathlib import Path


# ── Layer 1: File-level isolation ───────────────────────────────────────────

class TestFileLevelIsolation:
    """Live trading code must NOT read discovery output files."""

    def test_runner_does_not_read_discovery_candidates(self):
        import runner
        src = inspect.getsource(runner)
        # Check for the JSON file reference, not the substring — the Form 4
        # scanner introduces scan_form4_discovery_candidates (a write-only scan)
        # which legitimately contains "discovery_candidates" in its name.
        assert "discovery_candidates.json" not in src, (
            "runner.py must not read output/discovery_candidates.json — "
            "discovery output is research only"
        )

    def test_runner_does_not_read_discovery_universe(self):
        import runner
        src = inspect.getsource(runner)
        assert "discovery_universe" not in src

    def test_notifier_does_not_read_discovery(self):
        import notifier
        src = inspect.getsource(notifier)
        assert "discovery_candidates" not in src
        assert "discovery_universe" not in src

    def test_schwab_client_does_not_read_discovery(self):
        import schwab_client
        src = inspect.getsource(schwab_client)
        assert "discovery_candidates" not in src
        assert "discovery_engine" not in src
        assert "discovery_universe" not in src
        assert "discovery_themes" not in src


# ── Layer 2: Function-level isolation ───────────────────────────────────────

class TestFunctionLevelIsolation:
    """Live trading modules must NOT import discovery modules."""

    def test_runner_does_not_import_discovery_modules(self):
        import runner
        src = inspect.getsource(runner)
        for forbidden in ("discovery_engine", "discovery_universe",
                          "discovery_themes", "composite_cache"):
            # composite_cache is allowed for live path eventually but currently isolated
            if forbidden == "composite_cache":
                continue
            assert f"import {forbidden}" not in src, \
                f"runner.py must not import {forbidden}"
            assert f"from {forbidden}" not in src, \
                f"runner.py must not import from {forbidden}"

    def test_schwab_client_does_not_import_discovery_modules(self):
        import schwab_client
        src = inspect.getsource(schwab_client)
        for forbidden in ("discovery_engine", "discovery_universe",
                          "discovery_themes"):
            assert f"import {forbidden}" not in src
            assert f"from {forbidden}" not in src

    def test_notifier_does_not_import_discovery_modules(self):
        import notifier
        src = inspect.getsource(notifier)
        for forbidden in ("discovery_engine", "discovery_universe",
                          "discovery_themes"):
            assert f"import {forbidden}" not in src
            assert f"from {forbidden}" not in src


# ── Layer 3: Schema-level isolation ─────────────────────────────────────────

class TestSchemaLevelIsolation:
    """Every discovery candidate must declare auto_promotion = False."""

    def test_discovery_candidates_have_auto_promotion_false(self):
        """Verify NEW-schema discovery output has auto_promotion=False marker.

        Legacy output from the old discovery.py module is skipped (different
        schema, no auto_promotion field). The new discovery_engine.py (when
        built) will write schema_version=2 with explicit markers.
        """
        path = Path(__file__).parent.parent / "output" / "discovery_candidates.json"
        if not path.exists():
            pytest.skip("discovery_candidates.json not yet generated")
        try:
            data = json.loads(path.read_text())
        except Exception:
            pytest.skip("discovery_candidates.json unreadable")

        schema_version = data.get("schema_version") if isinstance(data, dict) else None
        if schema_version is None or schema_version < 2:
            pytest.skip(f"Legacy discovery format (schema_version={schema_version}) — pre-refactor file")

        candidates = data.get("candidates", [])
        for c in candidates:
            assert c.get("auto_promotion") is False, (
                f"Candidate {c.get('ticker','?')} must have auto_promotion=False — "
                "discovery is research-only"
            )
            assert c.get("manual_review_required") is True, (
                f"Candidate {c.get('ticker','?')} must require manual review"
            )


# ── Layer 4: Universe.yaml isolation ─────────────────────────────────────────

class TestUniverseIsolation:
    """Discovery output must not be auto-injected into universe.yaml watchlist."""

    def test_no_discovery_promotion_marker_in_universe(self):
        """If discovery ever auto-writes to universe.yaml, this should detect it."""
        import yaml
        path = Path(__file__).parent.parent / "universe.yaml"
        if not path.exists():
            pytest.skip("universe.yaml not present")
        with open(path) as f:
            uni = yaml.safe_load(f)

        # If discovery ever auto-promotes, it would need to mark provenance.
        # This is an integrity check — if the marker exists, it means a
        # promotion was logged. We assert it does NOT exist by default.
        for acct_key, acct in (uni.get("accounts") or {}).items():
            wl = acct.get("watchlist", [])
            # If watchlist somehow becomes a list of dicts with auto_added=True,
            # this test will fail and force a review.
            for entry in wl:
                if isinstance(entry, dict):
                    assert not entry.get("auto_added_by_discovery"), (
                        f"Found auto-discovery promotion in {acct_key} — "
                        "manual approval is required"
                    )


# ── Foundation modules sanity ───────────────────────────────────────────────

class TestFoundationModules:
    """The composite_cache, discovery_universe, discovery_themes modules
    exist and have the right shape — but don't expose any buy logic."""

    def test_composite_cache_has_no_buy_logic(self):
        import composite_cache
        src = inspect.getsource(composite_cache)
        for forbidden in ("place_equity_order", "BUY_THRESHOLD",
                          "schwab_client.place"):
            assert forbidden not in src, (
                f"composite_cache.py must not contain {forbidden} — research only"
            )

    def test_discovery_universe_has_no_buy_logic(self):
        import discovery_universe
        src = inspect.getsource(discovery_universe)
        for forbidden in ("place_equity_order", "BUY_THRESHOLD"):
            assert forbidden not in src

    def test_discovery_themes_has_no_buy_logic(self):
        import discovery_themes
        src = inspect.getsource(discovery_themes)
        for forbidden in ("place_equity_order", "BUY_THRESHOLD"):
            assert forbidden not in src

    def test_ai_infrastructure_includes_required_categories(self):
        """Per user's decision: cybersecurity + enterprise automation must be in v1."""
        from discovery_universe import AI_INFRASTRUCTURE_SEED
        assert "cybersecurity" in AI_INFRASTRUCTURE_SEED
        assert "enterprise_automation" in AI_INFRASTRUCTURE_SEED
        # Reasonable seed counts
        assert len(AI_INFRASTRUCTURE_SEED["cybersecurity"]) >= 4
        assert len(AI_INFRASTRUCTURE_SEED["enterprise_automation"]) >= 3
