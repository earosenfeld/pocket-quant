"""
Crash & Recession Scenario Playbooks.

Defines specific actions to take under different crash scenarios. The user
asked: 'what should I do if I think there will be a market crash or recession
from AI and war?'

Each scenario specifies:
  - Trigger conditions (what tells you we're in this scenario)
  - Hedges (what to BUY for protection)
  - Reductions (what to SELL or trim)
  - Asset allocation target
  - Rationale + historical analog

Sources: Bridgewater All-Weather framework, 2008 GFC playbook,
2020 COVID crash response, dot-com 2000 unwind data.
"""

from dataclasses import dataclass


@dataclass
class CrashScenario:
    name: str
    severity: str           # MILD / MODERATE / SEVERE
    trigger_signals: list[str]
    actions_buy: list[dict]      # [{ticker, why}]
    actions_sell: list[dict]
    target_allocation: dict       # equity/bonds/cash/hedge percentages
    historical_analog: str
    timeframe: str
    summary: str


# === SCENARIO 1: AI Bubble Pop ===
AI_BUBBLE_POP = CrashScenario(
    name="🤖 AI Bubble Pop / Tech Rotation",
    severity="MODERATE",
    trigger_signals=[
        "NVDA breaks below 200-day MA + sustained <50 RSI",
        "Multi-factor scores for top semis (MU, TSM, AVGO) drop below 50",
        "Hyperscaler capex guidance cut (MSFT/GOOGL/META/AMZN earnings calls)",
        "AI capex / revenue ratio worsens — already 6-10x out of balance",
        "MAG7/RSP ratio rolls over from peak",
        "Buffett indicator drops from 226% toward 180% (mean reversion)",
    ],
    actions_buy=[
        {"ticker": "VOO",  "why": "Rotate INTO broad market — equal weight S&P avoids tech concentration", "category": "broad", "size_pct": 15},
        {"ticker": "RSP",  "why": "S&P 500 equal-weight — explicit anti-AI-concentration play", "category": "broad", "size_pct": 10},
        {"ticker": "SCHD", "why": "Dividend value — defensive equity if growth gets crushed", "category": "dividend", "size_pct": 10},
        {"ticker": "BND",  "why": "Bonds rally as Fed cuts in response to AI-driven recession fears", "category": "bond", "size_pct": 15},
        {"ticker": "GLD",  "why": "Gold — flight to quality if AI capex unwind triggers panic", "category": "hedge", "size_pct": 5},
        {"ticker": "XLP",  "why": "Consumer staples — defensive equity, recession-resistant", "category": "defensive", "size_pct": 5},
    ],
    actions_sell=[
        {"ticker": "PLTR", "why": "AI-narrative stock at extreme valuation"},
        {"ticker": "NVDA", "why": "Trim — even if you keep core, reduce concentration"},
        {"ticker": "AVGO", "why": "AI infrastructure beta — likely to drop in unwind"},
        {"ticker": "SHOP", "why": "AI/growth narrative + already triggered trailing stop"},
        {"ticker": "ARKK", "why": "Speculative growth basket — first to fall"},
        {"ticker": "Speculative growth tickers (POET, PATH, INO, EDIT)", "why": "These are TRIGGERED already + thesis broken"},
    ],
    target_allocation={"equity": 40, "bonds": 30, "cash": 20, "hedge": 10},
    historical_analog="2000 dot-com pop: NASDAQ -78% over 2.5 years. Defensive sectors (utilities, staples) +20%; long bonds +30% as Fed cut.",
    timeframe="6-18 months from initial trigger to bottom",
    summary=(
        "AI cohort gives back 30-50% of gains. Semis lead down. Defensive equities + bonds + gold "
        "rally as Fed pivots to cuts. NOT a depression-style event — equity recovery typically begins "
        "once Fed stops being restrictive."
    ),
)

# === SCENARIO 2: Recession (broader, not AI-specific) ===
RECESSION = CrashScenario(
    name="📉 US Recession / Credit Cycle Turn",
    severity="SEVERE",
    trigger_signals=[
        "Sahm Rule fires (>0.5pp unemployment increase)",
        "Yield curve un-inverts after sustained inversion (recession imminent)",
        "HY credit spreads widen above 6%",
        "MOVE index sustained >130 (bond stress)",
        "Initial jobless claims sustained >350k",
        "CC delinquency above 3.5% (consumer broken)",
    ],
    actions_buy=[
        {"ticker": "TLT",  "why": "Long treasuries — Fed cuts aggressively in recession, long bonds rally hardest", "category": "bond", "size_pct": 20},
        {"ticker": "BND",  "why": "Broad bonds — capital preservation + income", "category": "bond", "size_pct": 15},
        {"ticker": "BIL",  "why": "T-bills — keep dry powder, 5%+ yield while waiting for bottom", "category": "bond", "size_pct": 15},
        {"ticker": "GLD",  "why": "Gold — historical 2008 +5% while equities fell 50%", "category": "hedge", "size_pct": 10},
        {"ticker": "XLP",  "why": "Consumer staples — people still buy P&G, Coca-Cola in recession", "category": "defensive", "size_pct": 5},
        {"ticker": "VPU",  "why": "Utilities — regulated income, recession-resistant", "category": "defensive", "size_pct": 5},
        {"ticker": "SCHD", "why": "Dividend quality — reduces equity downside via yield support", "category": "dividend", "size_pct": 5},
    ],
    actions_sell=[
        {"ticker": "All speculative growth", "why": "Speculative growth gets crushed first"},
        {"ticker": "BABA, JD, NIO (China)", "why": "Chinese consumer falls more in global recession"},
        {"ticker": "Bank stocks (BAC, USB)", "why": "Credit cycle turns; loan losses + NIM compression"},
        {"ticker": "Cyclicals (CAT, BA, DE)", "why": "Industrial cap-ex collapses in recession"},
        {"ticker": "REITs unless yield > 6%", "why": "Commercial real estate weak in downturn"},
    ],
    target_allocation={"equity": 25, "bonds": 35, "cash": 30, "hedge": 10},
    historical_analog=(
        "2008 GFC: S&P -57%, but TLT +33%, GLD +6%. "
        "Recovery: equities returned to flat over 4 years; bonds compounded steady through. "
        "60/40 portfolio drawdown: -22%. All-Weather drawdown: -8%."
    ),
    timeframe="12-24 months peak to trough",
    summary=(
        "Treasuries are the #1 hedge — buy TLT/BND aggressively when yield curve un-inverts. "
        "Cash position should grow to 25-30%. Gold provides crisis hedge. Avoid catching falling knives "
        "in cyclicals and small caps until Sahm Rule + jobless claims peak."
    ),
)

# === SCENARIO 3: Geopolitical War / Major Conflict ===
GEOPOLITICAL_WAR = CrashScenario(
    name="🌍 Major Geopolitical Conflict / War",
    severity="MODERATE",
    trigger_signals=[
        "EPU spikes >500 (currently 309)",
        "VIX >35 sustained for 5+ days",
        "MOVE Index >150 (bond stress from rate uncertainty)",
        "Oil >$110 sustained (energy supply disruption)",
        "Gold breaks above all-time high with momentum",
        "USD-DXY spikes >110 (flight to dollar)",
    ],
    actions_buy=[
        {"ticker": "GLD",  "why": "Gold is THE war hedge — 2022 Russia: gold +15% in 3 months", "category": "hedge", "size_pct": 15},
        {"ticker": "GLDM", "why": "Same as GLD but cheaper for long-term hold", "category": "hedge", "size_pct": 10},
        {"ticker": "XLE",  "why": "Energy — oil prices spike during conflicts disrupting supply", "category": "energy", "size_pct": 10},
        {"ticker": "XOM",  "why": "Major oil producer — direct beneficiary", "category": "energy", "size_pct": 5},
        {"ticker": "LMT",  "why": "Defense — Lockheed +20-40% historically during conflict escalations", "category": "defense", "size_pct": 5},
        {"ticker": "RTX",  "why": "Defense + missiles + radar", "category": "defense", "size_pct": 5},
        {"ticker": "BIL",  "why": "T-bills + cash — wait out volatility, deploy on dips", "category": "cash", "size_pct": 20},
        {"ticker": "TLT",  "why": "Long bonds — flight to quality (US treasuries), but watch for inflation risk if oil keeps rising", "category": "bond", "size_pct": 10},
    ],
    actions_sell=[
        {"ticker": "International equity (VXUS, EEM)", "why": "EM falls hardest in geopolitical stress"},
        {"ticker": "BABA, JD, NIO", "why": "China-exposed names — sanctions risk if conflict involves China"},
        {"ticker": "Travel/leisure (BKNG, MAR, RCL, CCL)", "why": "Discretionary — first cuts in fear regimes"},
        {"ticker": "AI cohort if narrative breaks", "why": "Tech sells off in panic regardless of fundamentals"},
    ],
    target_allocation={"equity": 35, "bonds": 25, "cash": 25, "hedge": 15},
    historical_analog=(
        "2022 Russia/Ukraine invasion: S&P -10% in 2 weeks. Gold +15% in 3 months. "
        "XLE +75% over 2022. LMT +40%. TLT -30% (rate hikes overrode flight-to-safety). "
        "1990 Gulf War: S&P -15% then recovered fully in 6 months once outcome was clear."
    ),
    timeframe="2-12 months — depends on conflict resolution",
    summary=(
        "Different from recession: gold + energy + defense lead, NOT bonds. Bonds can underperform "
        "if war is inflationary (oil supply shock). Keep cash for re-entry on dips — geopolitical "
        "drawdowns tend to recover fast once outcome becomes clear."
    ),
)

# === SCENARIO 4: AI capex bubble + recession + war combined ===
COMPOUND_CRISIS = CrashScenario(
    name="⚠️ Compound Crisis (AI bubble + recession + geopolitical)",
    severity="SEVERE",
    trigger_signals=[
        "Multiple scenarios from above firing simultaneously",
        "Crash risk model >75",
        "VIX >40 + MOVE >150 + HY spreads >7%",
        "Sahm Rule triggered + EPU >400",
    ],
    actions_buy=[
        {"ticker": "BIL",  "why": "T-bills — maximum cash preservation, 5%+ yield", "category": "cash", "size_pct": 30},
        {"ticker": "TLT",  "why": "Long bonds — Fed will cut hard", "category": "bond", "size_pct": 20},
        {"ticker": "GLDM", "why": "Gold — cheapest hold for long-duration hedge", "category": "hedge", "size_pct": 15},
        {"ticker": "XLP",  "why": "Consumer staples — last to break", "category": "defensive", "size_pct": 5},
    ],
    actions_sell=[
        {"ticker": "ALL speculative growth", "why": "Wipe these clean — preserve capital"},
        {"ticker": "ALL leveraged ETFs (TQQQ, SOXL, etc.)", "why": "Decay is brutal in volatile sideways markets"},
        {"ticker": "Small caps (IWM, RUT)", "why": "Smallest companies fall hardest"},
        {"ticker": "China exposure (BABA, JD, NIO)", "why": "Sanctions + slowdown both possible"},
        {"ticker": "Cyclicals (CAT, BA)", "why": "Cap-ex collapses"},
        {"ticker": "Banks (BAC, USB) unless quality (JPM)", "why": "Credit cycle"},
    ],
    target_allocation={"equity": 20, "bonds": 35, "cash": 30, "hedge": 15},
    historical_analog=(
        "1973-74 stagflation crisis (oil shock + recession + Watergate): S&P -48%, "
        "60/40 portfolio -22%. Gold +130%. Cash and short-term treasuries preserved capital."
    ),
    timeframe="18-36 months — compound crises take longer to resolve",
    summary=(
        "Maximum defensive posture. Goal is capital preservation, not returns. Hold cash + bonds + "
        "gold; deploy gradually on extreme oversold readings. Don't try to time exact bottom — DCA "
        "back in over 12-18 months once stability returns."
    ),
)


# Master list of all scenarios
ALL_SCENARIOS = [
    AI_BUBBLE_POP,
    RECESSION,
    GEOPOLITICAL_WAR,
    COMPOUND_CRISIS,
]


def get_current_scenario_likelihood(payload: dict) -> dict:
    """
    Score the likelihood of each scenario being CURRENT based on signals.
    Returns dict {scenario_name: likelihood_pct (0-100)}.
    """
    mh = payload.get("market_health", {})

    # AI Bubble Pop
    buffett = mh.get("buffett_indicator", 0)
    epu = mh.get("geopolitical_risk", 0)
    real_y = mh.get("real_yield_10y", 0)
    ai_bubble_score = 0
    if buffett >= 200: ai_bubble_score += 35   # extreme valuation
    if real_y >= 1.5: ai_bubble_score += 20    # restrictive monetary
    if mh.get("buffett_signal") == "EXTREME": ai_bubble_score += 20
    crash_score = mh.get("crash_risk_score", 0)
    if crash_score >= 60: ai_bubble_score += 15

    # Recession
    sahm = mh.get("sahm_rule", 0)
    yield_curve = mh.get("yield_curve_t10y3m", 1)
    cc_delinq = mh.get("cc_delinquency", 2)
    hy_spread = mh.get("hy_credit_spread", 3)
    recession_score = 0
    if sahm >= 0.5: recession_score += 50
    elif sahm >= 0.3: recession_score += 25
    if yield_curve <= 0: recession_score += 25
    if cc_delinq >= 3.0: recession_score += 15
    if hy_spread >= 5: recession_score += 10

    # Geopolitical War
    geopolitical_score = 0
    if epu >= 400: geopolitical_score += 50
    elif epu >= 250: geopolitical_score += 25
    vix = mh.get("vix", 15)
    if vix >= 30: geopolitical_score += 20
    move = mh.get("move_index", 80)
    if move >= 130: geopolitical_score += 20
    # Oil price would be ideal but we don't track it

    # Compound — high if multiple scenarios are >50
    compound_score = 0
    if ai_bubble_score >= 50 and recession_score >= 50:
        compound_score = 70
    elif ai_bubble_score >= 50 and geopolitical_score >= 50:
        compound_score = 65
    elif sum(s >= 40 for s in [ai_bubble_score, recession_score, geopolitical_score]) >= 2:
        compound_score = 50

    return {
        AI_BUBBLE_POP.name:      min(ai_bubble_score, 100),
        RECESSION.name:          min(recession_score, 100),
        GEOPOLITICAL_WAR.name:   min(geopolitical_score, 100),
        COMPOUND_CRISIS.name:    min(compound_score, 100),
    }
