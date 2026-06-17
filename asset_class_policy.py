"""
Asset-class policy engine — separates ETF allocation logic from stock signal logic.

Per architectural review (LOGIC_SPEC v2):
  - ETFs (VTI, BND, GLDM, VTIP, XLE, BIL, etc.) should NOT be judged by ML
    probability, 13F signals, or earnings filters. They're allocation buckets.
  - Single stocks (GOOGL, NVDA, INTC) get the full signal stack.

Also implements:
  - Crash-score sizing multipliers (replaces binary crash<65 threshold)
  - Near-high chase penalty (don't lump-sum at all-time-highs)
  - Recession vs stagflation hedge separation
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# 1. Asset class classification
# ─────────────────────────────────────────────────────────────────────────────

# Tickers that are ETFs (allocation buckets, not stock picks)
_ETF_SET = {
    # Broad market
    "VTI", "VOO", "SPY", "IVV", "ITOT", "RSP", "QQQ", "DIA",
    # International
    "VXUS", "VEA", "IEMG", "EEM", "ACWX",
    # Growth/Tech
    "SCHG", "VGT", "MGK", "SMH", "BOTZ", "ARKK", "ARKQ", "ARKW",
    # Bonds
    "BND", "AGG", "TLT", "VGLT", "BIL", "VTEB", "IEF", "GOVT", "VTIP", "SCHP", "SHY",
    # Sectors
    "XLE", "XLU", "XLP", "XLV", "XLF", "XLK", "XLI", "XLY", "XLB", "XLRE", "XLC",
    "VPU", "VHT", "VFH",
    # Gold/Commodities
    "GLDM", "GLD", "IAU", "SGOL", "PHYS", "PSLV", "DBC", "PDBC",
    # Hedges
    "USMV", "SPLV", "EDV",
    # Dividend
    "SCHD", "DGRO", "VYM", "VIG",
    # Real Estate
    "VNQ", "SCHH",
    # Currency
    "UUP", "UDN", "FXE", "FXY", "FXF",
    # Crypto-adjacent
    "IBIT", "BITB", "BITO",
}


def is_etf(ticker: str) -> bool:
    """True if this ticker is an ETF (allocation bucket)."""
    return ticker.upper() in _ETF_SET


# ─────────────────────────────────────────────────────────────────────────────
# 2. Crash-score sizing multipliers (replaces binary thresholds)
# ─────────────────────────────────────────────────────────────────────────────
# Was: if crash_score < 65: allow buy
# Now: scale buy size by crash regime so buys taper smoothly into elevated risk

def equity_deployment_multiplier(crash_score: float) -> float:
    """
    Returns 0.0 to 1.25 multiplier for equity buys based on crash regime.

    < 30  → 1.25 (favorable, deploy aggressively)
    < 50  → 1.00 (normal)
    < 65  → 0.40 (elevated — starter positions only)
    < 75  → 0.15 (high — minimal new buys)
    ≥ 75  → 0.00 (critical — no new equity)
    """
    if crash_score < 30:  return 1.25
    if crash_score < 50:  return 1.00
    if crash_score < 65:  return 0.40
    if crash_score < 75:  return 0.15
    return 0.0


def hedge_deployment_multiplier(crash_score: float) -> float:
    """
    Hedges (gold, TIPS, bonds, energy) get OPPOSITE treatment — buy MORE
    of these when crash risk is elevated.
    """
    if crash_score < 30:  return 0.5
    if crash_score < 50:  return 1.0
    if crash_score < 65:  return 1.5
    if crash_score < 75:  return 2.0
    return 2.5


# ─────────────────────────────────────────────────────────────────────────────
# 3. Near-high chase penalty
# ─────────────────────────────────────────────────────────────────────────────
# Don't lump-sum at all-time highs in elevated crash regimes.

def near_high_penalty(price: float, w52_high: float, rsi: float | None,
                      crash_score: float) -> tuple[float, str]:
    """
    Returns (size_multiplier, reason).
    Caps new buys when ticker is near 52-week high in elevated crash regime.

    Triggers:
      - within 5% of 52w high
      - RSI > 60
      - crash_score > 50
    All three → cap at 25-50% of normal size.
    """
    if not (price and w52_high and w52_high > 0):
        return 1.0, ""

    pct_from_high = (price - w52_high) / w52_high * 100

    # Within 5% of 52w high
    if pct_from_high < -5:
        return 1.0, ""

    # Crash regime check
    if crash_score < 50:
        return 1.0, ""

    # RSI check (only penalize if overbought)
    if rsi is not None and rsi <= 60:
        return 1.0, ""

    # Strong "don't chase" signal
    if pct_from_high >= -2 and (rsi or 0) > 65:
        return 0.25, f"Near ATH ({pct_from_high:+.1f}% from high) + RSI {rsi:.0f} + crash {crash_score:.0f} — starter only"

    # Mild caution
    return 0.5, f"Within 5% of 52w high + crash regime elevated — half-size"


# ─────────────────────────────────────────────────────────────────────────────
# 4. ETF buy logic (different from stock logic)
# ─────────────────────────────────────────────────────────────────────────────

def etf_should_buy(ticker: str, current_pct: float, target_pct: float,
                   crash_score: float) -> tuple[bool, str, float]:
    """
    Decision for ETF buys — based on portfolio targets, NOT ML signals.

    Returns (should_buy, reason, size_multiplier).
    """
    if not is_etf(ticker):
        return False, "Not an ETF — use stock signal logic", 0.0

    gap_pct = target_pct - current_pct

    # Already at or above target
    if gap_pct <= 0:
        return False, f"Already at target ({current_pct:.1f}% vs {target_pct:.1f}%)", 0.0

    # Determine if this is a hedge or equity ETF
    hedge_etfs = {"BND", "AGG", "TLT", "VGLT", "BIL", "VTEB", "IEF", "GOVT",
                  "VTIP", "SCHP", "SHY", "GLDM", "GLD", "IAU", "EDV", "XLU",
                  "XLP", "VPU"}
    energy_etfs = {"XLE"}   # treated as stagflation hedge currently

    is_hedge = ticker.upper() in hedge_etfs or ticker.upper() in energy_etfs

    if is_hedge:
        mult = hedge_deployment_multiplier(crash_score)
        return True, f"Hedge ETF, gap {gap_pct:.1f}pp, crash regime mult {mult:.1f}x", mult
    else:
        mult = equity_deployment_multiplier(crash_score)
        if mult == 0:
            return False, f"Equity ETF, crash {crash_score:.0f} = no new equity", 0.0
        return True, f"Equity ETF, gap {gap_pct:.1f}pp, crash regime mult {mult:.1f}x", mult


# ─────────────────────────────────────────────────────────────────────────────
# 5. Stock buy logic (full signal stack)
# ─────────────────────────────────────────────────────────────────────────────

def stock_should_buy(
    ticker: str,
    multi_factor_composite: float,
    institutional_score: float,
    ml_probability: float,
    rsi: float | None,
    days_to_earnings: int | None,
    factor_concentration: float,
    crash_score: float,
    price: float | None = None,
    w52_high: float | None = None,
    pe_percentile: float | None = None,
) -> tuple[bool, str, float]:
    """
    Decision for SINGLE STOCK buys — full signal stack.
    Returns (should_buy, reason, size_multiplier).

    Updated rules per architectural review:
      - ML is veto/confirmation, NOT gate (was: required > 0.55)
      - Crash threshold is sizing multiplier, NOT binary
      - Near-high penalty applies for chasing tops
      - 13F still required (institutional buying confirms)
    """
    if is_etf(ticker):
        return False, "Use etf_should_buy() for ETFs", 0.0

    reasons = []

    # ML veto: only veto if strongly negative (was a hard gate at 0.55)
    if ml_probability < 0.45:
        return False, f"ML veto (prob {ml_probability:.2f} < 0.45)", 0.0

    # Multi-factor floor: avoid junk
    if multi_factor_composite < 50:
        return False, f"Multi-factor too low ({multi_factor_composite:.0f}/100)", 0.0

    # Institutional confirmation required
    if institutional_score < 0.05:
        return False, f"No 13F support (score {institutional_score:+.2f})", 0.0

    # Earnings event risk
    if days_to_earnings is not None and days_to_earnings <= 7:
        return False, f"Earnings in {days_to_earnings}d — wait", 0.0

    # Factor concentration limit
    if factor_concentration > 0.30:
        return False, f"Factor over-concentrated ({factor_concentration*100:.0f}%)", 0.0

    # Compute base size multiplier from crash regime
    base_mult = equity_deployment_multiplier(crash_score)
    if base_mult == 0:
        return False, f"Crash score {crash_score:.0f} → no new equity", 0.0

    # ML confirmation boost
    if ml_probability > 0.65:
        base_mult *= 1.2
        reasons.append(f"ML strong ({ml_probability:.2f})")
    elif ml_probability > 0.60:
        reasons.append(f"ML positive ({ml_probability:.2f})")

    # Multi-factor HIGH conviction boost
    if multi_factor_composite >= 65:
        base_mult *= 1.15
        reasons.append(f"MF HIGH ({multi_factor_composite:.0f})")

    # Near-high penalty (don't chase tops)
    if price and w52_high:
        nh_mult, nh_reason = near_high_penalty(price, w52_high, rsi, crash_score)
        if nh_mult < 1.0:
            base_mult *= nh_mult
            reasons.append(nh_reason)

    # PE percentile penalty
    if pe_percentile and pe_percentile > 80 and crash_score > 50:
        base_mult *= 0.5
        reasons.append(f"PE in top 20% (pctile {pe_percentile:.0f})")

    msg = f"BUY ok · 13F {institutional_score:+.2f}, MF {multi_factor_composite:.0f}, mult {base_mult:.2f} · " + ", ".join(reasons)
    return True, msg, base_mult


# ─────────────────────────────────────────────────────────────────────────────
# 6. Recession vs Stagflation crash score split
# ─────────────────────────────────────────────────────────────────────────────

def split_crash_scores(crash_breakdown: dict) -> dict:
    """
    Split blended crash score into recession-style and stagflation-style.
    Different hedges win in each scenario.

    Recession score uses indicators that worsen in demand collapse:
      - HY credit spreads, jobless claims, Sahm Rule, CC delinq, yield curve
    Stagflation score uses indicators that signal cost-push inflation:
      - EPU (geopolitical), real yield (restrictive), Fed liquidity, oil-related
    """
    if not crash_breakdown:
        return {"recession": 0, "stagflation": 0}

    def get_score(key: str) -> float:
        c = crash_breakdown.get(key, {})
        return c.get("score", 0) if isinstance(c, dict) else 0

    # Recession-flavored components
    recession_components = {
        "hy_credit_spread":    0.20,
        "jobless_claims":      0.20,
        "sahm_rule":           0.15,
        "cc_delinquency":      0.15,
        "auto_delinquency":    0.10,
        "yield_curve":         0.10,
        "margin_debt":         0.10,
    }

    # Stagflation-flavored components
    stagflation_components = {
        "geopolitical_risk":   0.30,   # EPU
        "real_yield_10y":      0.25,
        "buffett_indicator":   0.15,   # extreme valuations
        "fed_net_liquidity":   0.15,
        "move_index":          0.15,
    }

    recession = sum(get_score(k) * w for k, w in recession_components.items())
    stagflation = sum(get_score(k) * w for k, w in stagflation_components.items())

    return {
        "recession":   round(recession, 1),
        "stagflation": round(stagflation, 1),
    }


def hedge_recommendation(recession_score: float, stagflation_score: float) -> str:
    """
    Which hedge basket fits the current regime?
    """
    rec_high = recession_score > 50
    stag_high = stagflation_score > 50

    if rec_high and stag_high:
        return "BOTH — cash + BIL + VTIP + GLDM (capital preservation, very small equity)"
    elif rec_high:
        return "RECESSION — TLT, EDV, BND, cash (Fed will cut, bonds rally)"
    elif stag_high:
        return "STAGFLATION — GLDM, VTIP, XLE, BIL, cash (Fed paralyzed, gold wins)"
    else:
        return "NORMAL — small hedge basket sufficient"


# ─────────────────────────────────────────────────────────────────────────────
# 7. Conviction hold cap enforcement
# ─────────────────────────────────────────────────────────────────────────────

def conviction_hold_cap_check(
    ticker: str,
    position_value: float,
    portfolio_value: float,
    is_speculative: bool = False,
) -> tuple[bool, str]:
    """
    Conviction hold caps:
      - General conviction holds: max 10% of total portfolio
      - Speculative conviction holds (POET-style): max 5%

    Returns (within_cap, message).
    If not within cap: recommend trim, not full sell.
    """
    if portfolio_value <= 0:
        return True, ""

    pct = position_value / portfolio_value * 100
    cap = 5.0 if is_speculative else 10.0

    if pct > cap:
        excess_pct = pct - cap
        excess_dollars = position_value * (excess_pct / pct)
        return False, (
            f"{ticker} at {pct:.1f}% of portfolio exceeds {cap:.0f}% cap. "
            f"Trim ~${excess_dollars:,.0f} to comply (don't full exit — still conviction)."
        )

    return True, f"{ticker} {pct:.1f}% < {cap:.0f}% cap — OK to hold full conviction"


# ─────────────────────────────────────────────────────────────────────────────
# 8. Recency decay for 13F signals
# ─────────────────────────────────────────────────────────────────────────────

def filing_age_multiplier(filing_age_days: int) -> float:
    """
    13F data has 45-day delay. Apply decay so stale filings count less.
    """
    if filing_age_days <= 45:
        return 1.00
    if filing_age_days <= 75:
        return 0.70
    if filing_age_days <= 105:
        return 0.40
    return 0.15
