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

from notifier import _cash_buffer_band as _sleeve_band_at_vix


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


# ===========================================================================
# Pre-committed execution ladder — turns the operator-in-loop VIX cash-sleeve
# band + SPY-drawdown dry-powder tiers into a concrete, dated instruction set
# so Eric doesn't have to improvise dollar amounts under stress. Every number
# here traces to an existing config value or existing production constant —
# no new thresholds are introduced. See CLAUDE.md "V4 cash-buffer band-change
# alert" and universe.yaml crash_thresholds/dry_powder/hysa_tiering.
# ===========================================================================

# Representative VIX probes — one strictly inside each of the 5 graduated
# bands defined by notifier._cash_buffer_band (mirrors production
# strategy_backtest._compute_cash_buffer_weights(mode="graduated"), the V4
# promotion). Only used to enumerate all 5 bands for the ladder table; the
# band boundaries themselves live in notifier.py and are not duplicated here.
_SLEEVE_BAND_PROBES = [10.0, 16.0, 20.0, 26.0, 35.0]

# hysa_tier_monitor.py's Tier-1 rollover-IRA-cash figure (STRATEGY.md Section
# 11). It's a fixed operational amount, not a universe.yaml key — mirrored
# here (not invented) so the ladder table can show it alongside Tier 2/3.
TIER1_ROLLOVER_CASH_AMOUNT = 20_000


def cash_sleeve_ladder(vix: float | None) -> dict:
    """
    Enumerate the full graduated VIX cash-sleeve ladder and flag the current
    band. Pure function, no I/O. Mirrors notifier._cash_buffer_band exactly
    (same source of truth) — does not redefine the VIX thresholds.
    """
    rows = []
    seen = set()
    for probe in _SLEEVE_BAND_PROBES:
        label, pct = _sleeve_band_at_vix(probe)
        if label in seen:
            continue
        seen.add(label)
        rows.append({"band": label, "sleeve_pct": pct})

    current_label, current_pct = (None, None)
    if vix is not None:
        current_label, current_pct = _sleeve_band_at_vix(vix)

    for r in rows:
        r["is_current"] = (vix is not None and r["band"] == current_label)

    return {
        "rows": rows,
        "current_band": current_label,
        "current_sleeve_pct": current_pct,
    }


def dry_powder_ladder(config: dict | None) -> dict:
    """
    Enumerate the SPY-drawdown-triggered dry-powder deployment tranches
    (Tier 0-3, STRATEGY.md Section 8/11). Pure function over an already-loaded
    universe.yaml dict. Every dollar figure traces to a config key; a missing
    key renders 'not pre-committed' instead of inventing a number.
    """
    config = config or {}
    ct = config.get("crash_thresholds", {}) or {}
    dp = config.get("dry_powder", {}) or {}
    ht = config.get("hysa_tiering", {}) or {}

    tier1_dd = ct.get("spy_drawdown_tier1")
    tier2_dd = ct.get("spy_drawdown_tier2")
    tier3_dd = ct.get("spy_drawdown_tier3")

    has_hysa_cfg = (
        "ufb_savings" in dp and "sofi_savings" in dp
        and "emergency_reserve" in ht and "home_reserve" in ht
    )
    crash_dry_powder = None
    if has_hysa_cfg:
        total_hysa = dp.get("ufb_savings", 0) + dp.get("sofi_savings", 0)
        crash_dry_powder = max(
            0, total_hysa - ht.get("emergency_reserve", 0) - ht.get("home_reserve", 0)
        )

    NOT_PRECOMMITTED = "not pre-committed — set in universe.yaml"

    def _trigger(dd: float | None) -> str:
        return f"SPY <= {dd:.0%} from 60d peak" if dd is not None else NOT_PRECOMMITTED

    rows = [
        {"tier": 0, "trigger": "SPY inside all thresholds", "amount": "DO NOTHING — hold dry powder"},
        {
            "tier": 1,
            "trigger": _trigger(tier1_dd),
            "amount": (
                f"${TIER1_ROLLOVER_CASH_AMOUNT:,.0f} (Rollover IRA cash, fixed — STRATEGY.md §11)"
                if tier1_dd is not None else NOT_PRECOMMITTED
            ),
        },
        {
            "tier": 2,
            "trigger": _trigger(tier2_dd),
            "amount": (
                f"${crash_dry_powder:,.0f} (HYSA crash dry powder)"
                if tier2_dd is not None and crash_dry_powder is not None else NOT_PRECOMMITTED
            ),
        },
        {
            "tier": 3,
            "trigger": (
                _trigger(tier3_dd) + " + macro gates (jobless/HY-spread/personal-cash, see hysa_tier_monitor.py)"
                if tier3_dd is not None else NOT_PRECOMMITTED
            ),
            "amount": (
                f"${crash_dry_powder:,.0f} (HYSA crash dry powder, aggressive deploy)"
                if tier3_dd is not None and crash_dry_powder is not None else NOT_PRECOMMITTED
            ),
        },
    ]

    return {
        "rows": rows,
        "crash_dry_powder_total": crash_dry_powder,
        "tier1_amount": TIER1_ROLLOVER_CASH_AMOUNT if tier1_dd is not None else None,
    }


def build_execution_ladder(
    payload: dict | None, config: dict | None, portfolio_value: float | None = None,
) -> dict:
    """
    Pre-committed crash-playbook execution instructions: the graduated VIX
    cash-sleeve ladder + the SPY-drawdown dry-powder ladder, plus one RIGHT
    NOW instruction for each. Pure function — payload/config are dicts the
    caller already loaded; no file or network I/O happens here. Every
    dollar/percent number traces to an existing universe.yaml key or existing
    production constant (notifier._cash_buffer_band, hysa_tier_monitor's
    Tier-1 figure) — nothing here introduces a new threshold.

    portfolio_value (optional): total dollars across accounts, used only to
    convert cash-sleeve % targets into dollar amounts. When omitted, dollar
    targets render as 'n/a' rather than a computed guess.
    """
    payload = payload or {}
    mh = payload.get("market_health", {}) or {}
    vix = mh.get("vix")
    crash_score = mh.get("crash_risk_score")

    hysa_status = payload.get("hysa_status") or {}
    spy_dd = hysa_status.get("spy_drawdown_pct")
    dp_tier = hysa_status.get("tier")

    sleeve = cash_sleeve_ladder(vix)
    powder = dry_powder_ladder(config)

    for r in sleeve["rows"]:
        r["dollar_target"] = (
            f"${portfolio_value * r['sleeve_pct'] / 100:,.0f}"
            if portfolio_value is not None else "n/a — connect live account balance"
        )

    if vix is None:
        sleeve_action = "n/a — VIX unavailable in latest payload"
    else:
        sleeve_action = (
            f"NO ACTION — VIX {vix:.1f} inside band {sleeve['current_band']}. "
            f"Confirm cash sleeve is {sleeve['current_sleeve_pct']}% of the equity+cash "
            f"sleeve; only move money if it has drifted from that target."
        )

    if "recommend" in hysa_status:
        powder_action = hysa_status.get("reason", "n/a")
        if hysa_status.get("recommend") == "HOLD_DRY":
            powder_action = f"NO ACTION — {powder_action}"
    else:
        powder_action = "n/a — hysa_status missing from payload (pipeline did not run hysa_tier_monitor)"

    return {
        "current": {
            "vix": vix,
            "crash_score": crash_score,
            "spy_drawdown_pct": spy_dd,
            "cash_band": sleeve["current_band"],
            "cash_sleeve_target_pct": sleeve["current_sleeve_pct"],
            "dry_powder_tier": dp_tier,
        },
        "right_now": {
            "cash_sleeve_action": sleeve_action,
            "dry_powder_action": powder_action,
        },
        "cash_sleeve_ladder": sleeve["rows"],
        "dry_powder_ladder": powder["rows"],
        "provenance": (
            "Cash-sleeve bands: notifier._cash_buffer_band (mirrors strategy_backtest "
            "graduated mode, CLAUDE.md V4 promotion) — VIX thresholds not duplicated here. "
            "Dry-powder tiers: universe.yaml crash_thresholds.spy_drawdown_tier{1,2,3} + "
            "dry_powder.{ufb_savings,sofi_savings} + hysa_tiering.{emergency_reserve,home_reserve}. "
            "Tier-1 $20k figure mirrors hysa_tier_monitor.py's fixed rollover-IRA-cash amount "
            "(STRATEGY.md Section 11, not a universe.yaml key)."
        ),
    }
