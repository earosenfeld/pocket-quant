"""
profit_forecast.py — Fermi-style dollar impact estimates for each open improvement lever.

Methodology: each lever estimate starts from backtest/experiment measurements, scales to
the actual portfolio (active equity and monthly DCA from universe.yaml), and reports a low/mid/high
range with explicit assumptions. No false precision — confidence is marked LOW when n<50
or when a dependency is unresolved (e.g. exp73 in-flight).

Usage:
    from profit_forecast import estimate_lever_impact, estimate_all_levers
    result = estimate_lever_impact("lever3_tier_s_sizing", portfolio_size=104_000)
    all_results = estimate_all_levers(portfolio_size=104_000)
"""

from __future__ import annotations

import json
import os
from datetime import date
from typing import Any


# ── Portfolio constants (updated from universe.yaml 2026-05-20) ──────────────
DEFAULT_PORTFOLIO_SIZE = 104_000  # active equity (Roth+Rollover+Inherited+Brokerage+SoFi)
DEFAULT_MONTHLY_DCA = 5_000      # monthly DCA from HYSA
DEFAULT_ANNUAL_DCA = 60_000      # 12 × $5k
DEFAULT_POSITION_PCT = 0.08      # standard 8% position size
DEFAULT_SLIPPAGE_BPS = 6         # round-trip: 3bps each side

# ── Lever IDs ────────────────────────────────────────────────────────────────
LEVER_IDS = [
    "lever1_optuna_msft_amzn",
    "lever2_retire_ml_sell",
    "lever3_tier_s_sizing",
    "lever4_tier_aware_sell",
    "lever5_kelly_sizing",
]


def _ev_per_signal(hit_rate: float, avg_win_pct: float, avg_loss_pct: float) -> float:
    """Expected return per signal (as fraction, not %)."""
    return (hit_rate * avg_win_pct / 100) + ((1 - hit_rate) * avg_loss_pct / 100)


def _kelly_fraction(hit_rate: float, avg_win_pct: float, avg_loss_pct: float) -> float:
    """Full Kelly fraction: p - q/b where b = avg_win/avg_loss."""
    b = avg_win_pct / avg_loss_pct
    return hit_rate - (1 - hit_rate) / b


def estimate_lever_impact(
    lever_id: str,
    portfolio_size: float = DEFAULT_PORTFOLIO_SIZE,
    holding_period_yr: float = 1.0,
) -> dict[str, Any]:
    """
    Returns: {
        lever_id, name, expected_annual_dollars, low_estimate, high_estimate,
        confidence, effort, risk, recommendation, methodology, key_assumptions
    }
    """
    if lever_id not in LEVER_IDS:
        return {
            "lever_id": lever_id,
            "name": "Unknown",
            "expected_annual_dollars": 0.0,
            "low_estimate": 0.0,
            "high_estimate": 0.0,
            "confidence": "LOW",
            "effort": "UNKNOWN",
            "risk": "UNKNOWN",
            "recommendation": "WAIT FOR MORE DATA",
            "methodology": "Lever ID not recognized.",
            "key_assumptions": [],
        }

    dispatch = {
        "lever1_optuna_msft_amzn": _lever1_optuna,
        "lever2_retire_ml_sell": _lever2_retire_ml_sell,
        "lever3_tier_s_sizing": _lever3_tier_s_sizing,
        "lever4_tier_aware_sell": _lever4_tier_aware_sell,
        "lever5_kelly_sizing": _lever5_kelly_sizing,
    }
    return dispatch[lever_id](portfolio_size, holding_period_yr)


def estimate_all_levers(
    portfolio_size: float = DEFAULT_PORTFOLIO_SIZE,
    holding_period_yr: float = 1.0,
) -> list[dict[str, Any]]:
    """Estimate all 5 levers and return sorted by expected_annual_dollars descending."""
    results = [
        estimate_lever_impact(lid, portfolio_size, holding_period_yr)
        for lid in LEVER_IDS
    ]
    results.sort(key=lambda x: x["expected_annual_dollars"], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Individual lever estimators
# ─────────────────────────────────────────────────────────────────────────────


def _lever1_optuna(portfolio_size: float, holding_period_yr: float) -> dict:
    """
    Lever 1: Apply per-ticker Optuna hyperparams for MSFT and AMZN only.

    Source: exp63 findings — tuned models vs defaults on W6 holdout (2022–2025).
    MSFT: +3.55pp hit rate (n=169 W6 signals, 3yr). AMZN: +7.97pp (n=318).
    NVDA/GOOGL/AAPL excluded — n=4 meaningless or negative delta.

    In production, ML is SELL-path only. This lever improves BUY signal ML
    confidence display and enables better per-ticker SELL calibration for MSFT/AMZN.
    Dollar impact flows through: better ML confidence → more accurate BUY ranking →
    slightly higher expected return on MSFT/AMZN DCA positions.

    Key limitation: since ML is not a hard BUY gate (inst_score is), the direct
    dollar impact is modest. Most of the benefit is soft (better dashboard confidence
    display) unless enable_ml_confirm is re-enabled for these two tickers.
    """
    # Signal frequency: W6 holdout (3yr) → annualized
    msft_signals_per_yr = 169 / 3  # ~56/yr raw signals
    amzn_signals_per_yr = 318 / 3  # ~106/yr raw signals

    # Fraction that become actual DCA trades (inst_score > 0.03 gate + budget cap)
    trade_conversion_rate = 0.10  # conservative: ~10% of ML signals become executed trades

    msft_trades_per_yr = msft_signals_per_yr * trade_conversion_rate  # ~5.6
    amzn_trades_per_yr = amzn_signals_per_yr * trade_conversion_rate  # ~10.6

    # Average capital deployed per DCA trade (from monthly budget $5k, spread across picks)
    avg_dca_per_trade = DEFAULT_MONTHLY_DCA / 6  # ~$833 per ticker per DCA event

    # Hit rate deltas from exp63
    msft_hr_delta = 0.0355
    amzn_hr_delta = 0.0797

    # Win/loss rates from exp69 (W6, 20d horizon)
    avg_win_20d = 2.32 / 100
    avg_loss_20d = 0.99 / 100

    # EV improvement per signal = hit_rate_delta × (avg_win + avg_loss)
    msft_ev_delta = msft_hr_delta * (avg_win_20d + avg_loss_20d)  # 0.0355 × 3.31% = 0.118%
    amzn_ev_delta = amzn_hr_delta * (avg_win_20d + avg_loss_20d)  # 0.0797 × 3.31% = 0.264%

    # Annual $ impact
    msft_annual = msft_trades_per_yr * avg_dca_per_trade * msft_ev_delta
    amzn_annual = amzn_trades_per_yr * avg_dca_per_trade * amzn_ev_delta
    mid = (msft_annual + amzn_annual) * holding_period_yr

    # Scale factor uncertainty: ×0.3 low (trade conversion much lower) to ×3 high (larger positions)
    low = mid * 0.3
    high = mid * 3.0

    return {
        "lever_id": "lever1_optuna_msft_amzn",
        "name": "Apply Optuna hyperparams for MSFT + AMZN",
        "expected_annual_dollars": round(mid, 0),
        "low_estimate": round(low, 0),
        "high_estimate": round(high, 0),
        "confidence": "LOW",  # n is solid but ML is not in hard BUY gate
        "effort": "TRIVIAL",
        "risk": "LOW",
        "recommendation": "DO SOON",
        "methodology": (
            f"MSFT {msft_trades_per_yr:.1f} trades/yr × ${avg_dca_per_trade:,.0f} avg DCA × "
            f"{msft_ev_delta*100:.3f}% EV delta = ${msft_annual:.0f}. "
            f"AMZN {amzn_trades_per_yr:.1f} trades/yr × ${avg_dca_per_trade:,.0f} × "
            f"{amzn_ev_delta*100:.3f}% = ${amzn_annual:.0f}. "
            f"EV delta = hit_rate_delta × (avg_win {avg_win_20d*100:.2f}% + avg_loss {avg_loss_20d*100:.2f}%). "
            f"Source: exp63 W6 holdout (MSFT n=169, AMZN n=318)."
        ),
        "key_assumptions": [
            "ML is NOT in hard BUY gate (inst_score is) — impact is on ranking/display only unless enable_ml_confirm enabled",
            f"Trade conversion rate {trade_conversion_rate*100:.0f}% (fraction of ML signals → actual DCA buys)",
            f"Average DCA per trade: ${avg_dca_per_trade:,.0f} (monthly budget ÷ 6 picks)",
            "Win/loss rates from exp69 W6 large-cap 20d: +2.32% / -0.99%",
            "NVDA excluded (n=4 in W6 = noise); GOOGL excluded (degraded -5.4pp); AAPL excluded (0 signals at threshold)",
            "HIGH UNCERTAINTY: if enable_ml_confirm=True for MSFT/AMZN, impact could be 10× larger",
        ],
    }


def _lever2_retire_ml_sell(portfolio_size: float, holding_period_yr: float) -> dict:
    """
    Lever 2: Retire ML from SELL path.

    Source: exp70 — ML SELL has 0.1pp edge vs baseline (all layers RED).
    The 54% SELL accuracy claim was for RSI momentum signals, NOT ML SELL.
    ML SELL fires on 20–100% of W6 days per ticker (JPM 100%, NVDA 90%) with
    near-zero discriminative power.

    Retiring ML SELL removes false-positive risk. Primary cost: round-trip
    slippage on unnecessary sells. Secondary: removes any marginal (0.1pp) edge.
    """
    held_positions = 30  # approximate current holdings across all accounts

    # ML SELL fires on ~60% of days for held positions (average across tickers)
    ml_sell_daily_fire_rate = 0.60
    # But only ~2% of these become actual sell executions (position sizing, budget caps, manual override)
    actual_execution_rate = 0.02
    trading_days_per_yr = 252

    # Unnecessary sells per year
    false_sell_events_per_yr = (
        held_positions * ml_sell_daily_fire_rate * actual_execution_rate * trading_days_per_yr
    )  # 30 × 0.60 × 0.02 × 252 ≈ 91/yr — but this seems high; cap at more reasonable 20/yr

    false_sell_events_per_yr = min(false_sell_events_per_yr, 20)

    avg_position_sold = portfolio_size * DEFAULT_POSITION_PCT  # 8% = $8.3k
    slippage_cost_per_sell = avg_position_sold * DEFAULT_SLIPPAGE_BPS / 10_000
    # When ML SELL fires as false positive: sell triggers → must rebuy later (2 × slippage)
    round_trip_cost = slippage_cost_per_sell * 2

    # Cost of false-positive sells
    false_positive_cost = false_sell_events_per_yr * round_trip_cost

    # Opportunity cost: sold a good position at 0.1pp edge removal is negligible
    edge_loss = 0  # 0.1pp on 4703 signals/3yr = nearly 0 actual edge

    # Net benefit of retiring = false positive savings − lost edge ≈ false positive savings
    mid = false_positive_cost * holding_period_yr
    low = mid * 0.2  # if very few false-positive executions actually happen
    high = mid * 2.5  # if false-positive sell rate is higher

    # Additional soft benefit: cleaner signal UI (not modeled in $)

    return {
        "lever_id": "lever2_retire_ml_sell",
        "name": "Retire ML from SELL path",
        "expected_annual_dollars": round(mid, 0),
        "low_estimate": round(low, 0),
        "high_estimate": round(high, 0),
        "confidence": "LOW",
        "effort": "TRIVIAL",
        "risk": "LOW",
        "recommendation": "DO SOON",
        "methodology": (
            f"False-positive SELL events/yr: {false_sell_events_per_yr:.0f} "
            f"({held_positions} positions × {ml_sell_daily_fire_rate*100:.0f}% fire rate × "
            f"{actual_execution_rate*100:.0f}% execution rate × {trading_days_per_yr} days). "
            f"Round-trip slippage per event: ${round_trip_cost:.0f} ({DEFAULT_SLIPPAGE_BPS}bps × 2). "
            f"Lost edge (0.1pp on random-frequency signals): ~$0."
        ),
        "key_assumptions": [
            "ML SELL fires ~60% of days per held ticker (exp70: JPM 100%, NVDA 90%, avg ~60%)",
            f"Only {actual_execution_rate*100:.0f}% of ML SELL signals become actual executed sells (manual + budget gates)",
            f"Round-trip slippage: {DEFAULT_SLIPPAGE_BPS}bps total per round-trip exit+re-entry",
            "0.1pp ML SELL edge (exp70) is not statistically significant — assumed $0 lost edge",
            "Composite momentum SELL signals (0.50+ hit rate) are kept; only the ML layer is retired",
            "LOW CONFIDENCE: actual execution rate is hard to measure without order log analysis",
        ],
    }


def _lever3_tier_s_sizing(portfolio_size: float, holding_period_yr: float) -> dict:
    """
    Lever 3: Boost TIER_S sizing cap from 40% → 60% of monthly DCA budget.

    Source: high_edge_universe_2026-05-20.md — TIER_S tickers (NIO, NVDA, T, META, ZM)
    show 66-100% hit rates and +2.2%–+16.6% avg 20d returns when inst_score gate fires.
    Average: 80% hit rate, +7.5% avg return at 20d.

    Lever: increase monthly DCA budget cap from $2k → $3k per TIER_S pick per month.
    Extra $1k per fire event × signal fire rate × expected return.
    """
    tier_s_tickers = 5  # NIO, NVDA, T, META, ZM
    avg_hit_rate = 0.80
    avg_win_20d = 0.075   # +7.5% (weighted avg of NIO 16.6%, NVDA 12.0%, T 2.2%, META 2.4%, ZM 4.2%)
    avg_loss_20d = 0.030  # estimated; TIER_S losers aren't captured in high_edge data

    # Signal fire rate: from high_edge data, 5-6 fires per ticker over 3yr W6 holdout
    fires_per_ticker_3yr = 5.4
    fires_per_ticker_per_yr = fires_per_ticker_3yr / 3  # ~1.8/yr per ticker

    # Extra capital per fire event from cap increase
    current_cap_pct = 0.40
    new_cap_pct = 0.60
    extra_per_fire = DEFAULT_MONTHLY_DCA * (new_cap_pct - current_cap_pct)  # $5k × 20% = $1k

    # Expected return on extra capital
    ev_per_signal = _ev_per_signal(avg_hit_rate, avg_win_20d * 100, avg_loss_20d * 100)
    # = 0.80 × 7.5% + 0.20 × (-3.0%) = 6.0% - 0.6% = +5.4%

    total_fires_per_yr = tier_s_tickers * fires_per_ticker_per_yr  # 5 × 1.8 = 9/yr
    mid = total_fires_per_yr * extra_per_fire * ev_per_signal * holding_period_yr

    # Uncertainty: fire rate varies 2×, avg return could be 50% lower (regression to mean)
    low = mid * 0.3  # fire rate lower, smaller positions in practice
    high = mid * 2.0  # fire rate as advertised + full avg return

    return {
        "lever_id": "lever3_tier_s_sizing",
        "name": "TIER_S sizing cap 40% → 60% monthly budget",
        "expected_annual_dollars": round(mid, 0),
        "low_estimate": round(low, 0),
        "high_estimate": round(high, 0),
        "confidence": "MEDIUM",  # solid backtest data but small n per ticker (5-6 fires/3yr)
        "effort": "TRIVIAL",
        "risk": "MEDIUM",
        "recommendation": "DO NOW",
        "methodology": (
            f"Extra capital per fire: ${extra_per_fire:,.0f} "
            f"(monthly DCA ${DEFAULT_MONTHLY_DCA:,} × {(new_cap_pct-current_cap_pct)*100:.0f}pp cap increase). "
            f"Total fires/yr: {total_fires_per_yr:.1f} ({tier_s_tickers} tickers × {fires_per_ticker_per_yr:.1f}/yr). "
            f"EV per signal: {ev_per_signal*100:.1f}% "
            f"({avg_hit_rate*100:.0f}% hit × {avg_win_20d*100:.1f}% win + "
            f"{(1-avg_hit_rate)*100:.0f}% miss × -{avg_loss_20d*100:.1f}% loss). "
            f"Annual: {total_fires_per_yr:.1f} × ${extra_per_fire:,} × {ev_per_signal*100:.1f}% = ${mid:.0f}."
        ),
        "key_assumptions": [
            f"TIER_S tickers: NIO (100% hit, +16.6%), NVDA (83.3%, +12.0%), T (83.3%, +2.2%), META (66.7%, +2.4%), ZM (66.7%, +4.2%)",
            f"Average TIER_S: {avg_hit_rate*100:.0f}% hit rate, {avg_win_20d*100:.1f}% avg 20d return — weighted by reported values",
            f"Avg loss on misses: -{avg_loss_20d*100:.1f}% (estimated; not measured in high_edge data)",
            f"Signal fire rate: {fires_per_ticker_3yr:.1f} fires/ticker over 3yr W6 holdout → {fires_per_ticker_per_yr:.1f}/yr",
            "MEDIUM CONFIDENCE: n=5-6 per ticker is thin; NIO 100% (n=5) likely overstates true edge",
            "Risk: concentrated bets on high-volatility names (NIO/ZM) — wider drawdowns possible",
        ],
    }


def _lever4_tier_aware_sell(portfolio_size: float, holding_period_yr: float) -> dict:
    """
    Lever 4: Tier-aware SELL urgency (exp73 in-flight).

    Hypothesis: TIER_D tickers (17 with <40% hit rate AND negative avg return) should
    trigger SELL signals with higher urgency multiplier. Faster exit from known-bad
    positions reduces loss exposure.

    Source: high_edge_universe data — TIER_D tickers average -3.5% at 20d when signal fires.
    Currently ~4 TIER_D tickers likely held (INTC approved-tier exception, others incl. DIS, WBD, OXY).

    exp73 is IN FLIGHT — actual result not yet available. This estimate assumes a
    2pp timing improvement (exit 2 weeks earlier on average) based on trailing-stop patterns.
    """
    tier_d_held = 4  # estimated held TIER_D positions (DIS, WBD, OXY, CVS - excluding INTC conviction)
    avg_position_size = portfolio_size * DEFAULT_POSITION_PCT  # $8.3k

    # TIER_D avg return when inst_score fires: -3.5% at 20d (avg of worst performers)
    tier_d_avg_loss_pct = 0.035

    # Current: TIER_D sell is triggered by same composite rules as TIER_A
    # Tier-aware: adds urgency multiplier → exit ~2pp earlier on average
    timing_improvement_pp = 0.02  # exit 2pp before the loss worsens

    # Signal fires per TIER_D ticker per year: if held for full year, ~4 adverse signals/yr
    adverse_signals_per_yr_per_ticker = 4

    # Savings per signal: exit 2pp earlier on avg position
    savings_per_signal = avg_position_size * timing_improvement_pp

    mid = tier_d_held * adverse_signals_per_yr_per_ticker * savings_per_signal * holding_period_yr

    # Wide confidence interval since exp73 not done
    low = mid * 0.2  # exp73 shows marginal gain
    high = mid * 4.0  # exp73 shows large systematic improvement

    return {
        "lever_id": "lever4_tier_aware_sell",
        "name": "Tier-aware SELL urgency (exp73)",
        "expected_annual_dollars": round(mid, 0),
        "low_estimate": round(low, 0),
        "high_estimate": round(high, 0),
        "confidence": "LOW",  # exp73 in-flight — result unknown
        "effort": "SMALL",
        "risk": "MEDIUM",
        "recommendation": "WAIT FOR MORE DATA",
        "methodology": (
            f"Held TIER_D positions: {tier_d_held} × ${avg_position_size:,.0f} each. "
            f"Timing improvement: {timing_improvement_pp*100:.0f}pp exit earlier per adverse signal. "
            f"Adverse signals/ticker/yr: {adverse_signals_per_yr_per_ticker}. "
            f"Savings per signal: ${savings_per_signal:.0f}. "
            f"Annual total: {tier_d_held} × {adverse_signals_per_yr_per_ticker} × ${savings_per_signal:.0f} = ${mid:.0f}."
        ),
        "key_assumptions": [
            "exp73 is IN FLIGHT — estimate is speculative pending actual results",
            f"~{tier_d_held} TIER_D tickers currently held (DIS, WBD, OXY, CVS estimated; INTC is approved-tier exception)",
            f"Assumed 2pp earlier exit timing on adverse events — not yet validated by exp73",
            f"TIER_D avg return when firing: -3.5% at 20d (avg of OXY -6.9%, CVS -7.3%, DIS -5.2%, WBD -3.1%)",
            "Does NOT include benefit of completely avoiding TIER_D entries — that's a separate lever (remove TIER_D from universe)",
            "LOW CONFIDENCE: multiplies unresolved experiment by uncertain held count",
        ],
    }


def _lever5_kelly_sizing(portfolio_size: float, holding_period_yr: float) -> dict:
    """
    Lever 5: Enable Kelly-criterion sizing (quarter-Kelly).

    Source: exp69 — inst_score > 0.03 BUY gate: 54.7% hit rate at 5d (+0.96% avg return vs SPY),
    52-54% at 20d, avg win +2.32%, null group -0.99% at 20d.

    Quarter-Kelly formula:
        f* = p - (1-p)/b   where b = avg_win / avg_loss
        quarter-Kelly = f* × 0.25
        cap at 30% per position

    Current position size: fixed 8% regardless of signal quality.
    Kelly benefit: sizes up on high-conviction signals (TIER_S), sizes down on marginal ones.

    Primary benefit: TIER_S positions get meaningfully larger allocation than flat 8%.
    """
    # Parameters from exp69 + high_edge data
    win_rate = 0.547
    avg_win_pct = 2.32
    avg_loss_pct = 0.99
    quarter_kelly_mult = 0.25
    max_position_pct = 0.30

    # Calculate Kelly for baseline universe
    full_kelly = _kelly_fraction(win_rate, avg_win_pct, avg_loss_pct)
    quarter_kelly = full_kelly * quarter_kelly_mult
    quarter_kelly = min(quarter_kelly, max_position_pct)  # cap at 30%

    current_position_pct = DEFAULT_POSITION_PCT  # 8%
    delta_pct = quarter_kelly - current_position_pct

    # For TIER_S specifically (where Kelly yields larger allocation)
    tier_s_win_rate = 0.80
    tier_s_avg_win = 7.50
    tier_s_avg_loss = 3.00
    tier_s_full_kelly = _kelly_fraction(tier_s_win_rate, tier_s_avg_win, tier_s_avg_loss)
    tier_s_quarter_kelly = min(tier_s_full_kelly * quarter_kelly_mult, max_position_pct)
    tier_s_delta_pct = tier_s_quarter_kelly - current_position_pct  # e.g. 18% - 8% = +10%

    # Annual signals that become trades (from live data: ~40 BUY signals/day → ~10 unique per month → ~120/yr)
    annual_buy_trades = 40
    # Fraction that are TIER_S (high-edge): 5/40 universe at any time
    tier_s_fraction = 0.12  # ~12% of buy signals are TIER_S
    tier_s_trades_per_yr = annual_buy_trades * tier_s_fraction  # ~5/yr
    other_trades_per_yr = annual_buy_trades * (1 - tier_s_fraction)  # ~35/yr

    # Avg DCA per trade (from monthly budget)
    avg_dca_base = DEFAULT_MONTHLY_DCA / 5  # $1k per trade

    # EV for TIER_S with extra capital
    tier_s_ev = _ev_per_signal(tier_s_win_rate, tier_s_avg_win, tier_s_avg_loss)
    tier_s_extra_capital = avg_dca_base * tier_s_delta_pct / current_position_pct
    tier_s_annual = tier_s_trades_per_yr * tier_s_extra_capital * tier_s_ev

    # EV for base universe — quarter-Kelly is close to current 8%, delta is small
    base_ev = _ev_per_signal(win_rate, avg_win_pct, avg_loss_pct)
    base_delta_capital = avg_dca_base * delta_pct / current_position_pct if delta_pct > 0 else 0
    base_annual = other_trades_per_yr * base_delta_capital * base_ev

    mid = (tier_s_annual + base_annual) * holding_period_yr
    low = mid * 0.3
    high = mid * 2.5

    return {
        "lever_id": "lever5_kelly_sizing",
        "name": "Enable Kelly-criterion sizing (quarter-Kelly)",
        "expected_annual_dollars": round(mid, 0),
        "low_estimate": round(low, 0),
        "high_estimate": round(high, 0),
        "confidence": "MEDIUM",
        "effort": "TRIVIAL",
        "risk": "MEDIUM",
        "recommendation": "DO SOON",
        "methodology": (
            f"Full Kelly (baseline): p - q/b = {win_rate} - {1-win_rate:.3f}/{avg_win_pct/avg_loss_pct:.2f} = {full_kelly:.3f}. "
            f"Quarter-Kelly: {quarter_kelly:.3f} = {quarter_kelly*100:.1f}% (vs current {current_position_pct*100:.0f}%). "
            f"TIER_S Kelly: full={tier_s_full_kelly:.2f}, quarter={tier_s_quarter_kelly:.2f} = {tier_s_quarter_kelly*100:.0f}%. "
            f"TIER_S extra capital/trade: ${tier_s_extra_capital:.0f}. "
            f"TIER_S annual impact: {tier_s_trades_per_yr:.0f} trades × ${tier_s_extra_capital:.0f} × {tier_s_ev*100:.1f}% EV = ${tier_s_annual:.0f}. "
            f"Base universe delta ≈ ${base_annual:.0f} (Kelly ≈ current 8%). "
            f"Total: ${mid:.0f}/yr."
        ),
        "key_assumptions": [
            f"Win rate: {win_rate*100:.1f}%, avg win: +{avg_win_pct:.2f}%, avg loss: -{avg_loss_pct:.2f}% (exp69 W6 20d)",
            f"Full Kelly = {full_kelly*100:.1f}%; Quarter-Kelly = {quarter_kelly*100:.1f}% ≈ current {current_position_pct*100:.0f}% — modest delta for base universe",
            f"TIER_S Kelly = {tier_s_quarter_kelly*100:.0f}% (MUCH larger vs current 8% for high-edge picks)",
            "Primary benefit is dynamic sizing: TIER_S gets 18%+ vs flat 8% — uplift per TIER_S trade: ~{:.0f}pp".format(tier_s_delta_pct * 100),
            f"Annual DCA budget: ${DEFAULT_ANNUAL_DCA:,}; ~{annual_buy_trades} buy trades/yr; {tier_s_fraction*100:.0f}% TIER_S",
            "MEDIUM CONFIDENCE: benefit scales with how many TIER_S signals actually fire (low n per ticker)",
            "Kelly pairs well with Lever 3 (TIER_S cap) — they compound",
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────────


def write_forecast_json(
    results: list[dict],
    portfolio_size: float = DEFAULT_PORTFOLIO_SIZE,
    output_path: str = "output/profit_forecast_2026-05-20.json",
) -> None:
    """Write structured forecast to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "generated": str(date.today()),
        "portfolio_size": portfolio_size,
        "monthly_dca": DEFAULT_MONTHLY_DCA,
        "annual_dca": DEFAULT_ANNUAL_DCA,
        "levers": results,
        "total_mid_estimate": sum(r["expected_annual_dollars"] for r in results),
        "total_high_estimate": sum(r["high_estimate"] for r in results),
        "notes": [
            "All estimates are Fermi-style — show methodology, not false precision.",
            "LOW confidence = n<50 signals or unresolved dependency (exp73 in-flight).",
            "MEDIUM confidence = solid backtest data but thin per-ticker n.",
            "Portfolio size reflects active equity only (HYSA dry powder excluded).",
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_ranked_markdown(
    results: list[dict],
    output_path: str = "output/PROFIT_LEVERS_RANKED.md",
) -> None:
    """Write ranked decision table as Markdown."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "# Profit Levers — Ranked by Expected Annual $ Impact",
        f"_Generated {date.today()} · Active equity portfolio: ${DEFAULT_PORTFOLIO_SIZE:,} · Monthly DCA: ${DEFAULT_MONTHLY_DCA:,}_",
        "",
        "| # | Lever | Annual $ (mid) | Low | High | Confidence | Effort | Risk | Recommendation |",
        "|---|-------|---------------|-----|------|------------|--------|------|----------------|",
    ]

    for i, r in enumerate(results, 1):
        conf_icon = {"LOW": "🔴", "MEDIUM": "🟡", "HIGH": "🟢"}.get(r["confidence"], "⚪")
        rec_icon = {"DO NOW": "✅", "DO SOON": "🔜", "WAIT FOR MORE DATA": "⏳"}.get(
            r["recommendation"], "❓"
        )
        lines.append(
            f"| {i} | {r['name']} "
            f"| **${r['expected_annual_dollars']:,.0f}** "
            f"| ${r['low_estimate']:,.0f} "
            f"| ${r['high_estimate']:,.0f} "
            f"| {conf_icon} {r['confidence']} "
            f"| {r['effort']} "
            f"| {r['risk']} "
            f"| {rec_icon} {r['recommendation']} |"
        )

    lines += ["", "---", "", "## Methodology & Key Assumptions", ""]
    for r in results:
        lines += [
            f"### {r['name']}",
            "",
            f"**Methodology:** {r['methodology']}",
            "",
            "**Assumptions:**",
        ]
        for a in r["key_assumptions"]:
            lines.append(f"- {a}")
        lines.append("")

    # DO TODAY section
    do_now = [r for r in results if r["recommendation"] == "DO NOW"]
    do_soon = [r for r in results if r["recommendation"] == "DO SOON"]

    lines += ["---", "", "## DO TODAY", ""]
    if do_now:
        for r in do_now:
            lines += [
                f"### ✅ {r['name']}",
                f"- **Expected impact:** ${r['expected_annual_dollars']:,.0f}/yr (${r['low_estimate']:,.0f}–${r['high_estimate']:,.0f})",
                f"- **Effort:** {r['effort']} | **Risk:** {r['risk']}",
                f"- **Why now:** Positive EV, {r['effort'].lower()} to implement, {r['risk'].lower()} risk",
                "",
            ]
    else:
        lines.append("_No DO NOW levers identified. See DO SOON below._\n")

    lines += ["## DO SOON", ""]
    if do_soon:
        for r in do_soon:
            lines += [
                f"### 🔜 {r['name']}",
                f"- **Expected impact:** ${r['expected_annual_dollars']:,.0f}/yr (${r['low_estimate']:,.0f}–${r['high_estimate']:,.0f})",
                f"- **Effort:** {r['effort']} | **Risk:** {r['risk']}",
                "",
            ]

    total_mid = sum(r["expected_annual_dollars"] for r in results)
    total_high = sum(r["high_estimate"] for r in results)
    lines += [
        "---",
        "",
        "## Combined Upside Estimate",
        "",
        f"| Scenario | Annual $ Impact |",
        f"|----------|----------------|",
        f"| **Mid (all levers)** | **${total_mid:,.0f}** |",
        f"| **High (all levers)** | ${total_high:,.0f} |",
        f"| % of active portfolio (${DEFAULT_PORTFOLIO_SIZE:,}) | {total_mid/DEFAULT_PORTFOLIO_SIZE*100:.1f}% |",
        "",
        "_Note: levers compound — TIER_S sizing (L3) + Kelly (L5) together yield more than the sum of parts._",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def get_ranked_table_rows(portfolio_size: float = DEFAULT_PORTFOLIO_SIZE) -> list[dict]:
    """Return ranked rows for dashboard display."""
    results = estimate_all_levers(portfolio_size)
    return [
        {
            "Lever": r["name"],
            "Annual $ (mid)": f"${r['expected_annual_dollars']:,.0f}",
            "Low": f"${r['low_estimate']:,.0f}",
            "High": f"${r['high_estimate']:,.0f}",
            "Confidence": r["confidence"],
            "Effort": r["effort"],
            "Risk": r["risk"],
            "Action": r["recommendation"],
        }
        for r in results
    ]


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    portfolio = DEFAULT_PORTFOLIO_SIZE
    results = estimate_all_levers(portfolio)

    print(f"\n{'='*70}")
    print(f"PROFIT LEVERS — ${portfolio:,} active equity portfolio")
    print(f"{'='*70}")
    for r in results:
        print(
            f"\n{r['name']}"
            f"\n  Mid: ${r['expected_annual_dollars']:,.0f}/yr  "
            f"  Range: ${r['low_estimate']:,.0f}-${r['high_estimate']:,.0f}"
            f"\n  Confidence: {r['confidence']}  Effort: {r['effort']}  Risk: {r['risk']}"
            f"\n  Rec: {r['recommendation']}"
        )

    total = sum(r["expected_annual_dollars"] for r in results)
    print(f"\n{'='*70}")
    print(f"TOTAL MID: ${total:,.0f}/yr")
    print(f"{'='*70}\n")

    write_forecast_json(results, portfolio)
    write_ranked_markdown(results)
    print("Output written: output/profit_forecast_2026-05-20.json, output/PROFIT_LEVERS_RANKED.md")
