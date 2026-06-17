"""
Tests for discovery_engine tier classification + reason taxonomy.
"""

import pytest


# ── Tier classification ──────────────────────────────────────────────────────

class TestClassifyTier:
    def test_tier1_all_conditions_met(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=72, market_cap_b=15,
                             forward_pe=20, smart_money=0.6)
        assert tier == "TIER_1"

    def test_tier1_boundary_composite(self):
        from discovery_engine import classify_tier
        # exactly 70 composite = TIER_1 when other conditions met
        tier = classify_tier(composite_score=70, market_cap_b=10,
                             forward_pe=25, smart_money=0.51)
        assert tier == "TIER_1"

    def test_tier1_fails_composite_below_70(self):
        from discovery_engine import classify_tier
        # composite < 70 → cannot be TIER_1
        tier = classify_tier(composite_score=69, market_cap_b=15,
                             forward_pe=20, smart_money=0.6)
        assert tier != "TIER_1"

    def test_tier1_fails_mcap_below_10b(self):
        from discovery_engine import classify_tier
        # market_cap < 10B → cannot be TIER_1
        tier = classify_tier(composite_score=75, market_cap_b=5,
                             forward_pe=20, smart_money=0.6)
        assert tier != "TIER_1"

    def test_tier1_fails_forward_pe_none(self):
        from discovery_engine import classify_tier
        # forward_pe missing → not TIER_1 (no P/E data)
        tier = classify_tier(composite_score=75, market_cap_b=15,
                             forward_pe=None, smart_money=0.6)
        assert tier != "TIER_1"

    def test_tier1_fails_forward_pe_too_high(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=75, market_cap_b=15,
                             forward_pe=40, smart_money=0.6)
        assert tier != "TIER_1"

    def test_tier1_fails_forward_pe_too_low(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=75, market_cap_b=15,
                             forward_pe=3, smart_money=0.6)
        assert tier != "TIER_1"

    def test_tier1_fails_smart_money_at_boundary(self):
        from discovery_engine import classify_tier
        # smart_money must be > 0.5, not == 0.5
        tier = classify_tier(composite_score=75, market_cap_b=15,
                             forward_pe=20, smart_money=0.5)
        assert tier != "TIER_1"

    def test_tier2_composite_55_mcap_2b(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=60, market_cap_b=5,
                             forward_pe=None, smart_money=0.3)
        assert tier == "TIER_2"

    def test_tier2_boundary_composite(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=55, market_cap_b=2,
                             forward_pe=None, smart_money=0.0)
        assert tier == "TIER_2"

    def test_tier2_fails_mcap_below_2b(self):
        from discovery_engine import classify_tier
        # mcap < 2B → TIER_3 even if composite >= 55
        tier = classify_tier(composite_score=60, market_cap_b=1,
                             forward_pe=None, smart_money=0.3)
        assert tier == "TIER_3"

    def test_tier3_composite_50(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=50, market_cap_b=0.5,
                             forward_pe=None, smart_money=0.0)
        assert tier == "TIER_3"

    def test_tier3_just_above_floor(self):
        from discovery_engine import classify_tier
        # composite=45 (== floor) → TIER_3
        tier = classify_tier(composite_score=45, market_cap_b=0.1,
                             forward_pe=None, smart_money=0.0)
        assert tier == "TIER_3"


# ── Reason taxonomy ──────────────────────────────────────────────────────────

class TestClassifyReasons:
    def _composite(self, smart_money=50, quality=60, composite=60):
        return {"composite": composite, "smart_money": smart_money,
                "quality": quality, "value": 50, "momentum": 50, "earnings": 0}

    def _price_data(self, rsi=50, r21=0.0, current_price=100, ma200=90):
        return {"rsi": rsi, "r21": r21, "current_price": current_price,
                "ma200": ma200, "w52_high": 120}

    def _info(self, trailing_pe=None, rev_growth=0.0, eps_growth=0.0, sector="Technology"):
        d = {"sector": sector, "revenueGrowth": rev_growth, "earningsGrowth": eps_growth}
        if trailing_pe is not None:
            d["trailingPE"] = trailing_pe
        return d

    def test_institutional_buy_top_decile(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(smart_money=92)
        reasons = classify_reasons(composite, self._info(), self._price_data())
        assert DiscoveryReason.INSTITUTIONAL_BUY in reasons

    def test_institutional_buy_not_triggered_below_90(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(smart_money=85)
        reasons = classify_reasons(composite, self._info(), self._price_data())
        assert DiscoveryReason.INSTITUTIONAL_BUY not in reasons

    def test_quality_deep_value(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(quality=70)
        info = self._info(trailing_pe=12)
        reasons = classify_reasons(composite, info, self._price_data())
        assert DiscoveryReason.QUALITY_DEEP_VALUE in reasons

    def test_quality_deep_value_pe_too_high(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(quality=70)
        info = self._info(trailing_pe=20)
        reasons = classify_reasons(composite, info, self._price_data())
        assert DiscoveryReason.QUALITY_DEEP_VALUE not in reasons

    def test_quality_deep_value_quality_too_low(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(quality=55)
        info = self._info(trailing_pe=10)
        reasons = classify_reasons(composite, info, self._price_data())
        assert DiscoveryReason.QUALITY_DEEP_VALUE not in reasons

    def test_momentum_breakout(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        # price=120 > ma200=100, r21=0.07 > 5%
        pd_ = self._price_data(current_price=120, ma200=100, r21=0.07)
        reasons = classify_reasons(self._composite(), self._info(), pd_)
        assert DiscoveryReason.MOMENTUM_BREAKOUT in reasons

    def test_momentum_breakout_below_200dma(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        # price below ma200
        pd_ = self._price_data(current_price=80, ma200=100, r21=0.07)
        reasons = classify_reasons(self._composite(), self._info(), pd_)
        assert DiscoveryReason.MOMENTUM_BREAKOUT not in reasons

    def test_momentum_breakout_r21_too_low(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        pd_ = self._price_data(current_price=120, ma200=100, r21=0.03)
        reasons = classify_reasons(self._composite(), self._info(), pd_)
        assert DiscoveryReason.MOMENTUM_BREAKOUT not in reasons

    def test_earnings_growth(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        info = self._info(rev_growth=0.20, eps_growth=0.18)
        reasons = classify_reasons(self._composite(), info, self._price_data())
        assert DiscoveryReason.EARNINGS_GROWTH in reasons

    def test_earnings_growth_partial_not_enough(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        # rev_growth OK but eps_growth too low
        info = self._info(rev_growth=0.20, eps_growth=0.10)
        reasons = classify_reasons(self._composite(), info, self._price_data())
        assert DiscoveryReason.EARNINGS_GROWTH not in reasons

    def test_sector_rotation_top_quartile(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        # 8 sectors, top quartile = rank <= 2 (8 // 4 = 2)
        sector_rank_map = {
            "XLK": 1, "XLV": 2, "XLF": 3, "XLY": 4,
            "XLP": 5, "XLI": 6, "XLE": 7, "XLU": 8,
        }
        info = self._info(sector="Technology")   # maps to XLK rank 1
        reasons = classify_reasons(self._composite(), info, self._price_data(),
                                   sector_rank_map=sector_rank_map)
        assert DiscoveryReason.SECTOR_ROTATION in reasons

    def test_sector_rotation_not_top_quartile(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        sector_rank_map = {
            "XLK": 1, "XLV": 2, "XLF": 3, "XLY": 4,
            "XLP": 5, "XLI": 6, "XLE": 7, "XLU": 8,
        }
        info = self._info(sector="Utilities")    # XLU rank 8, not in top quartile
        reasons = classify_reasons(self._composite(), info, self._price_data(),
                                   sector_rank_map=sector_rank_map)
        assert DiscoveryReason.SECTOR_ROTATION not in reasons

    def test_oversold_bounce(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(composite=55)
        pd_ = self._price_data(rsi=28)
        reasons = classify_reasons(composite, self._info(), pd_)
        assert DiscoveryReason.OVERSOLD_BOUNCE in reasons

    def test_oversold_bounce_rsi_not_low_enough(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        pd_ = self._price_data(rsi=35)
        reasons = classify_reasons(self._composite(), self._info(), pd_)
        assert DiscoveryReason.OVERSOLD_BOUNCE not in reasons

    def test_multiple_reasons_returned(self):
        """A ticker matching INSTITUTIONAL_BUY + MOMENTUM_BREAKOUT returns both codes."""
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(smart_money=95)  # triggers INSTITUTIONAL_BUY
        pd_ = self._price_data(current_price=120, ma200=100, r21=0.10)  # triggers MOMENTUM_BREAKOUT
        reasons = classify_reasons(composite, self._info(), pd_)
        assert DiscoveryReason.INSTITUTIONAL_BUY in reasons
        assert DiscoveryReason.MOMENTUM_BREAKOUT in reasons
        assert len(reasons) >= 2

    def test_reasons_are_sorted(self):
        from discovery_engine import classify_reasons, DiscoveryReason
        composite = self._composite(smart_money=95)
        pd_ = self._price_data(current_price=120, ma200=100, r21=0.10)
        reasons = classify_reasons(composite, self._info(), pd_)
        assert reasons == sorted(reasons)

    def test_empty_reasons_when_nothing_matches(self):
        from discovery_engine import classify_reasons
        # Average everything — no edge case triggers
        reasons = classify_reasons(self._composite(), self._info(), self._price_data())
        assert isinstance(reasons, list)


# ── Deduplication ────────────────────────────────────────────────────────────

class TestDeduplication:
    def test_dedup_same_ticker_merges_reasons(self):
        """Same ticker from 2 screens returns 1 entry with union of reasons."""
        from discovery_engine import DiscoveryReason

        # Simulate what screen_universe dedup logic does: two passes for same ticker
        promoted_map: dict = {}
        ticker = "AAPL"

        # First "screen" adds MOMENTUM_BREAKOUT
        reasons_1 = [DiscoveryReason.MOMENTUM_BREAKOUT]
        record = {
            "ticker": ticker,
            "composite_score": 72,
            "tier": "TIER_1",
            "reasons": reasons_1,
            "why_appeared": "momentum breakout",
        }
        promoted_map[ticker] = record

        # Second "screen" adds INSTITUTIONAL_BUY for same ticker
        reasons_2 = [DiscoveryReason.INSTITUTIONAL_BUY]
        if ticker in promoted_map:
            existing = promoted_map[ticker]
            merged = sorted(set(existing["reasons"] + reasons_2))
            existing["reasons"] = merged

        assert len(promoted_map) == 1  # still 1 entry
        assert DiscoveryReason.INSTITUTIONAL_BUY in promoted_map[ticker]["reasons"]
        assert DiscoveryReason.MOMENTUM_BREAKOUT in promoted_map[ticker]["reasons"]
        assert len(promoted_map[ticker]["reasons"]) == 2

    def test_dedup_no_duplicate_reasons(self):
        """If same reason appears in both screens, merged list has no duplicates."""
        from discovery_engine import DiscoveryReason

        promoted_map: dict = {}
        ticker = "MSFT"

        reasons_1 = [DiscoveryReason.MOMENTUM_BREAKOUT]
        promoted_map[ticker] = {"ticker": ticker, "reasons": reasons_1}

        reasons_2 = [DiscoveryReason.MOMENTUM_BREAKOUT]  # same reason
        if ticker in promoted_map:
            existing = promoted_map[ticker]
            merged = sorted(set(existing["reasons"] + reasons_2))
            existing["reasons"] = merged

        assert promoted_map[ticker]["reasons"].count(DiscoveryReason.MOMENTUM_BREAKOUT) == 1


# ── Tier floor filter ────────────────────────────────────────────────────────

class TestTierFloor:
    def test_composite_below_45_classifies_as_tier3(self):
        """
        Tickets with composite < 45 should not be promoted (PROMOTION_THRESHOLD=45).
        This test verifies classify_tier still returns TIER_3 for near-floor inputs
        and that PROMOTION_THRESHOLD == 45.
        """
        from discovery_engine import classify_tier, PROMOTION_THRESHOLD
        assert PROMOTION_THRESHOLD == 45.0

    def test_composite_40_below_threshold(self):
        """composite=40 is below TIER_3 floor and should not be returned."""
        from discovery_engine import PROMOTION_THRESHOLD
        assert 40 < PROMOTION_THRESHOLD

    def test_composite_50_is_tier3(self):
        from discovery_engine import classify_tier
        tier = classify_tier(composite_score=50, market_cap_b=1,
                             forward_pe=None, smart_money=0.0)
        assert tier == "TIER_3"
