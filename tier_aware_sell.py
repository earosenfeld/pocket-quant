"""
Tier-aware SELL urgency module (exp73).

TIER_S/A/B/C/D classifications from exp69 (output/ticker_edge_tiers.json)
drive per-ticker trailing stop widths and composite SELL thresholds.

Key insight: TIER_S tickers show +2.32% avg return vs SPY +1.97% when the
inst_score gate fires — hold winners longer (wider stops, harder SELL trigger).
TIER_D tickers averaged -3% — sell faster (tighter stops, lower SELL threshold).

Conviction holds (INTC, POET, SYRE) always use TIER_B defaults
regardless of their classification.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
TIER_CACHE_PATH = OUTPUT_DIR / "ticker_edge_tiers.json"

# Per-tier SELL config multipliers (exp73 calibration)
TIER_SELL_CONFIG = {
    "TIER_S": {"trailing_stop_width_mult": 1.25, "composite_sell_threshold": 35},
    "TIER_A": {"trailing_stop_width_mult": 1.10, "composite_sell_threshold": 38},
    "TIER_B": {"trailing_stop_width_mult": 1.00, "composite_sell_threshold": 40},
    "TIER_C": {"trailing_stop_width_mult": 0.85, "composite_sell_threshold": 45},
    "TIER_D": {"trailing_stop_width_mult": 0.70, "composite_sell_threshold": 50},
}

# Example conviction-hold tickers — never apply tier penalties
CONVICTION_HOLDS = {"INTC", "POET", "SYRE"}

_tier_cache: Optional[dict] = None


def _load_tier_cache() -> dict:
    """Load ticker→tier mapping from output/ticker_edge_tiers.json. Cached in-process."""
    global _tier_cache
    if _tier_cache is not None:
        return _tier_cache
    try:
        if TIER_CACHE_PATH.exists():
            with open(TIER_CACHE_PATH, encoding="utf-8") as f:
                data = json.load(f)
            mapping = {entry["ticker"]: entry["tier"] for entry in data.get("tickers", []) if "tier" in entry}
            _tier_cache = mapping
            return _tier_cache
    except Exception as e:
        logger.debug("tier_edge_tiers load failed: %s", e)
    _tier_cache = {}
    return _tier_cache


def tier_for_ticker(ticker: str, _cache: Optional[dict] = None) -> str:
    """Return the edge tier for a ticker.

    Conviction holds (INTC, POET, SYRE) always return TIER_B.
    Unknown tickers default to TIER_B (safe middle ground).

    Args:
        ticker: ticker symbol
        _cache: optional dict override for testing (bypasses file I/O)
    """
    if ticker in CONVICTION_HOLDS:
        return "TIER_B"
    cache = _cache if _cache is not None else _load_tier_cache()
    return cache.get(ticker, "TIER_B")


def tier_sell_multipliers(tier: str) -> dict:
    """Return the SELL config dict for a given tier.

    Keys:
        trailing_stop_width_mult: multiply base stop width by this factor
        composite_sell_threshold: exit when composite score drops below this

    TIER_S/A: hold longer (wider stops, harder to trigger SELL)
    TIER_B: default production behavior
    TIER_C/D: exit faster (tighter stops, easier SELL trigger)
    """
    return TIER_SELL_CONFIG.get(tier, TIER_SELL_CONFIG["TIER_B"]).copy()


def sell_config_for_ticker(ticker: str, _cache: Optional[dict] = None) -> dict:
    """Convenience: return sell config dict for a ticker directly."""
    return tier_sell_multipliers(tier_for_ticker(ticker, _cache=_cache))


def tier_badge_label(ticker: str, _cache: Optional[dict] = None) -> str:
    """Short display label for dashboard badge, e.g. 'TIER_S | CS:35 SW:1.25x'."""
    tier = tier_for_ticker(ticker, _cache=_cache)
    cfg = tier_sell_multipliers(tier)
    cs = cfg["composite_sell_threshold"]
    sw = cfg["trailing_stop_width_mult"]
    return f"{tier} | CS:{cs} SW:{sw:.2f}x"
