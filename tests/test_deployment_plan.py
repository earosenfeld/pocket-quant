"""Tests for TIER_S sizing cap (60%) vs default cap (40%) and Kelly sizing in deployment_plan."""

import json
import pytest


# ── Kelly per-ticker sizing tests ─────────────────────────────────────────────

def _write_kelly_params(tmp_path, tickers):
    (tmp_path / "ticker_kelly_params.json").write_text(json.dumps({"tickers": tickers}))


def test_kelly_size_basic(tmp_path, monkeypatch):
    """Universe-avg params (p=0.547, win=2.32%, loss=0.99%) → quarter-Kelly ≈ 0.088."""
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_KELLY_PARAMS", None)

    # No file → falls back to universe defaults
    frac = deployment_plan._get_kelly_size("UNKNOWN_TICKER")
    assert 0.085 <= frac <= 0.092, f"universe-avg quarter-Kelly should be ~0.088, got {frac}"


def test_kelly_size_tier_s_nio(tmp_path, monkeypatch):
    """NIO with 100% measured hit_rate → full Kelly = 1.0, quarter = 0.25 (under 0.60 cap)."""
    _write_kelly_params(tmp_path, [
        {"ticker": "NIO", "win_rate": 1.0, "avg_win": 0.0232, "avg_loss": 0.0099},
    ])
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_KELLY_PARAMS", None)

    frac_q = deployment_plan._get_kelly_size("NIO", kelly_multiplier=0.25)
    assert frac_q == pytest.approx(0.25, abs=0.001), f"NIO quarter-Kelly should be 0.25, got {frac_q}"

    # Half-Kelly: 1.0 * 0.50 = 0.50, still under 0.60 cap
    frac_h = deployment_plan._get_kelly_size("NIO", kelly_multiplier=0.50)
    assert frac_h == pytest.approx(0.50, abs=0.001)

    # Massive multiplier exceeds cap → clamps at 0.60
    frac_clamp = deployment_plan._get_kelly_size("NIO", kelly_multiplier=1.0)
    assert frac_clamp == pytest.approx(0.60, abs=0.001), "should clamp at 0.60 hard cap"


def test_kelly_size_missing_params(tmp_path, monkeypatch):
    """When params file missing and ticker has bad/no entry, error path returns base_pct."""
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    # Force exception by injecting a malformed cache
    monkeypatch.setattr(deployment_plan, "_KELLY_PARAMS", {"BAD": {"win_rate": "nope"}})
    frac = deployment_plan._get_kelly_size("BAD", base_pct=0.08)
    assert frac == 0.08


def test_kelly_size_zero_loss_falls_back(tmp_path, monkeypatch):
    """If avg_loss is 0 (degenerate), returns base_pct."""
    _write_kelly_params(tmp_path, [
        {"ticker": "WEIRD", "win_rate": 0.6, "avg_win": 0.02, "avg_loss": 0.0},
    ])
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_KELLY_PARAMS", None)
    frac = deployment_plan._get_kelly_size("WEIRD", base_pct=0.08)
    assert frac == 0.08


def test_kelly_size_negative_edge(tmp_path, monkeypatch):
    """Sub-50% win rate with bad payoff → Kelly < 0, clamps to 0."""
    _write_kelly_params(tmp_path, [
        {"ticker": "DOG", "win_rate": 0.30, "avg_win": 0.01, "avg_loss": 0.03},
    ])
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_KELLY_PARAMS", None)
    frac = deployment_plan._get_kelly_size("DOG")
    assert frac == 0.0


def test_tier_s_gets_60pct_cap(tmp_path, monkeypatch):
    """NIO is TIER_S — cap should be 60% of budget ($3000 on $5000), not 40% ($2000)."""
    tier_data = {
        "tickers": [
            {"ticker": "NIO", "tier": "TIER_S"},
            {"ticker": "NVDA", "tier": "TIER_S"},
        ]
    }
    (tmp_path / "ticker_edge_tiers.json").write_text(json.dumps(tier_data))

    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_TIER_S_TICKERS", None)

    cap = deployment_plan._get_tier_cap("NIO")
    budget = 5000.0
    assert cap == 0.60
    assert cap * budget == 3000.0, f"NIO TIER_S cap should be $3000 (60%), got ${cap * budget}"


def test_tier_b_unchanged_at_40pct(tmp_path, monkeypatch):
    """AAPL is not TIER_S — cap should stay at 40% ($2000 on $5000)."""
    tier_data = {
        "tickers": [
            {"ticker": "NIO", "tier": "TIER_S"},
        ]
    }
    (tmp_path / "ticker_edge_tiers.json").write_text(json.dumps(tier_data))

    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_TIER_S_TICKERS", None)

    cap = deployment_plan._get_tier_cap("AAPL")
    budget = 5000.0
    assert cap == 0.40
    assert cap * budget == 2000.0, f"AAPL non-TIER_S cap should be $2000 (40%), got ${cap * budget}"


def test_missing_tier_file_defaults_40pct(tmp_path, monkeypatch):
    """When ticker_edge_tiers.json is absent, every ticker defaults to 40% cap."""
    import deployment_plan
    monkeypatch.setattr(deployment_plan, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(deployment_plan, "_TIER_S_TICKERS", None)

    for ticker in ["NIO", "NVDA", "AAPL", "META", "ZM"]:
        # Reset cache so each call re-reads (still missing file)
        monkeypatch.setattr(deployment_plan, "_TIER_S_TICKERS", None)
        cap = deployment_plan._get_tier_cap(ticker)
        assert cap == 0.40, f"Without tier file, {ticker} should default to 40% cap, got {cap}"
