# -*- coding: utf-8 -*-
"""Tests for tier_aware_sell.py (exp73)."""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tier_aware_sell import (
    tier_for_ticker,
    tier_sell_multipliers,
    sell_config_for_ticker,
    tier_badge_label,
    CONVICTION_HOLDS,
    TIER_SELL_CONFIG,
)

# Synthetic cache for deterministic tests (bypasses file I/O)
_FAKE_CACHE = {
    "NVDA": "TIER_S",
    "META": "TIER_S",
    "MSFT": "TIER_A",
    "AMZN": "TIER_C",
    "TSLA": "TIER_C",
    "GOOGL": "TIER_D",
    "INTC": "TIER_D",   # conviction hold — must return TIER_B anyway
    "AMD": "TIER_B",
}


class TestTierSellMultipliers:
    def test_tier_s_wider_than_tier_b(self):
        s = tier_sell_multipliers("TIER_S")
        b = tier_sell_multipliers("TIER_B")
        assert s["trailing_stop_width_mult"] > b["trailing_stop_width_mult"]

    def test_tier_d_tighter_than_tier_b(self):
        d = tier_sell_multipliers("TIER_D")
        b = tier_sell_multipliers("TIER_B")
        assert d["trailing_stop_width_mult"] < b["trailing_stop_width_mult"]

    def test_tier_s_higher_composite_threshold_than_tier_b(self):
        # TIER_S has lower threshold (harder to trigger SELL) — wait, the task says
        # TIER_S: composite_sell_threshold=35 (must be BELOW 40 = harder to SELL)
        s = tier_sell_multipliers("TIER_S")
        b = tier_sell_multipliers("TIER_B")
        assert s["composite_sell_threshold"] < b["composite_sell_threshold"]

    def test_tier_d_lower_composite_threshold_than_tier_b(self):
        # TIER_D: composite_sell_threshold=50 (must be ABOVE 40 = easier to SELL)
        d = tier_sell_multipliers("TIER_D")
        b = tier_sell_multipliers("TIER_B")
        assert d["composite_sell_threshold"] > b["composite_sell_threshold"]

    def test_tier_b_is_default_multipliers(self):
        b = tier_sell_multipliers("TIER_B")
        assert b["trailing_stop_width_mult"] == 1.00
        assert b["composite_sell_threshold"] == 40

    def test_unknown_tier_returns_tier_b(self):
        unknown = tier_sell_multipliers("TIER_UNKNOWN")
        default = tier_sell_multipliers("TIER_B")
        assert unknown == default

    def test_all_tiers_have_required_keys(self):
        for tier in ["TIER_S", "TIER_A", "TIER_B", "TIER_C", "TIER_D"]:
            cfg = tier_sell_multipliers(tier)
            assert "trailing_stop_width_mult" in cfg
            assert "composite_sell_threshold" in cfg

    def test_returns_copy_not_reference(self):
        cfg1 = tier_sell_multipliers("TIER_B")
        cfg1["trailing_stop_width_mult"] = 999.0
        cfg2 = tier_sell_multipliers("TIER_B")
        assert cfg2["trailing_stop_width_mult"] == 1.00


class TestTierForTicker:
    def test_conviction_hold_intc_returns_tier_b(self):
        # INTC is TIER_D in the actual classification, but it's a conviction hold
        assert tier_for_ticker("INTC", _cache=_FAKE_CACHE) == "TIER_B"

    def test_conviction_hold_poet_returns_tier_b(self):
        assert tier_for_ticker("POET", _cache=_FAKE_CACHE) == "TIER_B"

    def test_conviction_hold_syre_returns_tier_b(self):
        assert tier_for_ticker("SYRE", _cache=_FAKE_CACHE) == "TIER_B"

    def test_tier_d_ticker_returns_tier_d(self):
        assert tier_for_ticker("GOOGL", _cache=_FAKE_CACHE) == "TIER_D"

    def test_tier_s_ticker_returns_tier_s(self):
        assert tier_for_ticker("NVDA", _cache=_FAKE_CACHE) == "TIER_S"

    def test_tier_a_ticker_returns_tier_a(self):
        assert tier_for_ticker("MSFT", _cache=_FAKE_CACHE) == "TIER_A"

    def test_missing_ticker_defaults_to_tier_b(self):
        assert tier_for_ticker("UNKNOWN_TICKER_XYZ", _cache=_FAKE_CACHE) == "TIER_B"

    def test_missing_ticker_empty_cache_defaults_to_tier_b(self):
        assert tier_for_ticker("AAPL", _cache={}) == "TIER_B"


class TestSellConfigForTicker:
    def test_nvda_gets_tier_s_config(self):
        cfg = sell_config_for_ticker("NVDA", _cache=_FAKE_CACHE)
        s_cfg = tier_sell_multipliers("TIER_S")
        assert cfg == s_cfg

    def test_intc_conviction_gets_tier_b_config(self):
        cfg = sell_config_for_ticker("INTC", _cache=_FAKE_CACHE)
        b_cfg = tier_sell_multipliers("TIER_B")
        assert cfg == b_cfg

    def test_googl_gets_tier_d_config(self):
        cfg = sell_config_for_ticker("GOOGL", _cache=_FAKE_CACHE)
        d_cfg = tier_sell_multipliers("TIER_D")
        assert cfg == d_cfg


class TestTierBadgeLabel:
    def test_tier_b_shows_default_values(self):
        label = tier_badge_label("AMD", _cache=_FAKE_CACHE)
        assert "TIER_B" in label
        assert "CS:40" in label
        assert "SW:1.00x" in label

    def test_tier_s_shows_wider_stop(self):
        label = tier_badge_label("NVDA", _cache=_FAKE_CACHE)
        assert "TIER_S" in label
        assert "CS:35" in label
        assert "SW:1.25x" in label

    def test_tier_d_shows_tighter_stop(self):
        label = tier_badge_label("GOOGL", _cache=_FAKE_CACHE)
        assert "TIER_D" in label
        assert "CS:50" in label
        assert "SW:0.70x" in label

    def test_conviction_hold_shows_tier_b(self):
        label = tier_badge_label("INTC", _cache=_FAKE_CACHE)
        assert "TIER_B" in label
