"""
Theme/opportunity-type tagger for discovery candidates.

Per DISCOVERY_SCOPE.md Section 3b, each candidate gets one or more tags:
  AI_INFRASTRUCTURE, AI_SOFTWARE_REBOUND, QUALITY_COMPOUNDER_PULLBACK,
  SMART_MONEY_NEW_BUY, VALUATION_RESET, TECHNICAL_WASHOUT, TURNAROUND

This module provides PURE FUNCTIONS that classify a candidate based on
indicators. NOT used for buy/sell decisions. Read-only research enrichment.
"""

from __future__ import annotations
from typing import Optional


# ── Tag definitions ─────────────────────────────────────────────────────────

ALL_TAGS = (
    "AI_INFRASTRUCTURE",
    "AI_SOFTWARE_REBOUND",
    "QUALITY_COMPOUNDER_PULLBACK",
    "SMART_MONEY_NEW_BUY",
    "VALUATION_RESET",
    "TECHNICAL_WASHOUT",
    "TURNAROUND",
)


def tag_ai_infrastructure(ticker: str) -> bool:
    """Member of the AI infrastructure theme list."""
    from discovery_universe import get_ai_infrastructure_tickers
    return ticker.upper() in set(get_ai_infrastructure_tickers())


def tag_ai_software_rebound(ticker: str, info: dict, price_data: dict) -> bool:
    """Software ticker -30%+ from 52w high with positive earnings revisions."""
    sector = (info or {}).get("sector", "").lower()
    industry = (info or {}).get("industry", "").lower()
    if "software" not in industry and "software" not in sector:
        return False
    p = price_data.get("current_price", 0)
    high = price_data.get("w52_high", 0)
    if not (p and high):
        return False
    drawdown = (p - high) / high
    rev_growth = price_data.get("earnings_revision_pct", 0)
    return drawdown <= -0.30 and rev_growth > 0


def tag_quality_compounder_pullback(quality_score: float, price_data: dict) -> bool:
    """Quality ≥ 75 with 15%+ pullback from 52w high — no thesis change."""
    if quality_score < 75:
        return False
    p = price_data.get("current_price", 0)
    high = price_data.get("w52_high", 0)
    if not (p and high):
        return False
    return (p - high) / high <= -0.15


def tag_smart_money_new_buy(inst_data: dict) -> bool:
    """Newly added by ≥1 tracked institution this quarter."""
    if not inst_data:
        return False
    new_buyers = inst_data.get("new_buyers_this_quarter", [])
    return len(new_buyers) >= 1


def tag_valuation_reset(value_score: float, info: dict) -> bool:
    """P/E or EV/EBITDA in bottom decile of 5yr history.

    Approximation: use multi_factor's value score >= 80 (lower P/E = higher score).
    """
    return value_score >= 80


def tag_technical_washout(price_data: dict) -> bool:
    """RSI ≤ 30 AND attempting 200dMA reclaim."""
    rsi = price_data.get("rsi", 50)
    p = price_data.get("current_price", 0)
    ma200 = price_data.get("ma200", 0)
    if not (p and ma200):
        return False
    near_ma200 = abs(p - ma200) / ma200 < 0.05    # within 5% of 200dMA
    return rsi <= 30 and near_ma200


def tag_turnaround(info: dict) -> bool:
    """2-quarter sequential earnings improvement after losses.

    yfinance gives quarterly EPS history via earnings dates.
    """
    history = (info or {}).get("quarterly_eps_history", [])
    if len(history) < 4:
        return False
    # Look for losses in q-3 / q-4 then improvement q-1 / q-2
    q4, q3, q2, q1 = history[-4:]   # oldest first
    had_losses = (q4 or 0) < 0 or (q3 or 0) < 0
    improving = (q1 or 0) > (q2 or 0) > (q3 or 0)
    return had_losses and improving


# ── Public entry: classify a candidate ──────────────────────────────────────

def classify(ticker: str,
             composite: dict,
             info: dict,
             price_data: dict,
             inst_data: Optional[dict] = None) -> list[str]:
    """
    Return list of tags applicable to this candidate.

    Args:
        ticker: e.g. "VRT"
        composite: from composite_cache.get_composite() — has component scores
        info: yfinance info dict (sector, industry, etc.)
        price_data: dict with current_price, w52_high, rsi, ma200, etc.
        inst_data: from sec_monitor (optional)

    Returns:
        Sorted list of tag strings. Empty list if no tags apply.
    """
    tags = []
    quality = (composite or {}).get("quality", 0)
    value = (composite or {}).get("value", 0)

    if tag_ai_infrastructure(ticker):
        tags.append("AI_INFRASTRUCTURE")
    if tag_ai_software_rebound(ticker, info, price_data):
        tags.append("AI_SOFTWARE_REBOUND")
    if tag_quality_compounder_pullback(quality, price_data):
        tags.append("QUALITY_COMPOUNDER_PULLBACK")
    if tag_smart_money_new_buy(inst_data or {}):
        tags.append("SMART_MONEY_NEW_BUY")
    if tag_valuation_reset(value, info):
        tags.append("VALUATION_RESET")
    if tag_technical_washout(price_data):
        tags.append("TECHNICAL_WASHOUT")
    if tag_turnaround(info):
        tags.append("TURNAROUND")

    return sorted(tags)
