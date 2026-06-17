"""
End-to-end strategy backtest — replays the FULL decision engine over historical
data and compares to passive benchmarks.

Per audit Q11-Q13, what was missing was a backtest of the actual decision flow
(not individual indicators). This module walks forward day-by-day, replays the
gates that runner.py::_get_signal applies post-refactor, tracks a position
book, and computes standard quant metrics against:
  - SPY buy-and-hold
  - VTI buy-and-hold
  - 80% VTI / 20% BND rebalanced quarterly
  - Target-date glide (60% equity → 40% over the window)

Includes ablation knobs: every gate can be disabled to measure marginal value.

⚠️ HONEST LIMITATIONS (documented in result.caveats; per audit Q12, Q18, Q19):
  - has_survivorship_bias: True — universe uses today's tickers
  - has_lookahead_in_fundamentals: True — yfinance gives current snapshot
  - has_macro_revision_lookahead: True — FRED gives revised data
  - has_lookahead_in_13f_inst_cache: depends on cache (test mode uses zero)
  - has_lookahead_in_earnings_calendar: True — uses current next-earnings date

These caveats are NOT bugs in the framework — they're data-source limits. The
framework is designed so a paid point-in-time data feed can plug in later
without rewriting the harness.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
TRADING_DAYS_PER_YEAR = 252


# ── Cost regime model (exp141) ─────────────────────────────────────────────
# Historical transaction-cost regimes for US equities. Sourced from:
#   - Chordia/Roll/Subrahmanyam 2008 "Liquidity and Market Efficiency" (spread history)
#   - Angel/Harris/Spatt 2011 "Equity Trading in the 21st Century" (decimalization 2001-04-09)
#   - Hendershott/Jones/Menkveld 2011 "Does Algorithmic Trading Improve Liquidity?"
#   - SEC concept release on equity market structure (2010, Release No. 34-61358)
#   - Public timelines for Schwab/Fidelity commission-free transition (2019-10-01).
# Returned bp values are PER SIDE, matching how slippage_bps_per_side and
# transaction_cost_bps are applied in the engine (one-leg multiplier on fill).

_COST_REGIMES = [
    # (start_inclusive, slippage_bps, spread_bps, commission_per_trade)
    (datetime(1900, 1, 1),  8.0, 30.0, 10.0),  # pre-decimalization, fractional 1/8 & 1/16
    (datetime(2001, 4, 9),  5.0, 12.0,  7.0),  # post-decimalization adjustment
    (datetime(2006, 1, 1),  3.0,  7.0,  5.0),  # algo trading mature
    (datetime(2011, 1, 1),  3.0,  4.0,  4.0),  # HFT mature, broker-fee decline
    (datetime(2019, 10, 1), 1.0,  3.0,  0.0),  # commission-free era (Schwab/Fidelity)
]


def get_cost_regime(trade_date) -> dict:
    """Return per-side transaction cost params for a historical date.

    Accepts datetime, date, pd.Timestamp, or ISO string. Returns:
        {"slippage_bps": float, "spread_bps": float, "commission_per_trade": float}
    """
    if isinstance(trade_date, str):
        dt = datetime.fromisoformat(trade_date[:10])
    elif isinstance(trade_date, pd.Timestamp):
        dt = trade_date.to_pydatetime().replace(tzinfo=None)
    elif isinstance(trade_date, datetime):
        dt = trade_date.replace(tzinfo=None) if trade_date.tzinfo else trade_date
    else:
        dt = datetime(trade_date.year, trade_date.month, trade_date.day)
    chosen = _COST_REGIMES[0]
    for regime in _COST_REGIMES:
        if dt >= regime[0]:
            chosen = regime
        else:
            break
    return {
        "slippage_bps": chosen[1],
        "spread_bps": chosen[2],
        "commission_per_trade": chosen[3],
    }


def _effective_costs(config: "BacktestConfig", trade_date) -> tuple[float, float, float]:
    """Resolve (slippage_bps, spread_bps, commission) for a trade.

    In "fixed" mode (default), returns config fields verbatim — backward compatible.
    In "regime_conditioned" mode, looks up costs from the historical regime table.
    """
    if config.cost_regime_mode == "regime_conditioned":
        r = get_cost_regime(trade_date)
        return r["slippage_bps"], r["spread_bps"], r["commission_per_trade"]
    return (
        config.slippage_bps_per_side,
        config.transaction_cost_bps,
        config.commission_per_trade,
    )


# ── Configuration ──────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    """All knobs for a single backtest run."""
    start_date: str            # "2022-01-01"
    end_date: str              # "2026-04-30"
    universe: list[str]        # tickers to consider for stock signals
    initial_capital: float = 100_000.0
    rebalance_frequency: str = "weekly"   # "daily" / "weekly" / "monthly"
    max_positions: int = 16               # exp8/exp11 winner: was 12
    position_size_pct: float = 0.08       # exp8/exp11 winner: was 0.06
    transaction_cost_bps: float = 5.0     # 5 bps round-trip (spread/market-impact)
    # ── Realistic fill modeling (added 2026-05-19) ────────────────────────
    # slippage_bps_per_side: adverse fill vs close price on each leg.
    #   BUY fill  = close * (1 + slippage_bps / 10_000)
    #   SELL fill = close * (1 - slippage_bps / 10_000)
    # 3 bps is conservative for liquid US equities; set 0 for backward-compat
    # baseline (identical to pre-2026-05-19 behavior).
    slippage_bps_per_side: float = 3.0
    # commission_per_trade: flat $ per execution (BUY or SELL separately).
    # $0 for Schwab equities; override for options/ADR-fee research.
    commission_per_trade: float = 0.0
    # cost_regime_mode: "fixed" uses the three fields above for all dates (default,
    # preserves pre-2026-05-23 behavior). "regime_conditioned" calls
    # get_cost_regime(trade_date) per execution so historical backtests reflect
    # decimalization (2001), HFT-era spread compression (2006-2010), and the
    # Schwab/Fidelity 2019-10 commission-free transition. See get_cost_regime
    # for the table and exp141_findings.md for sources.
    cost_regime_mode: str = "fixed"
    # borrow_cost_bps_annual: annualized borrow cost for short positions.
    # No-op in the current strategy (long-only); included for completeness.
    borrow_cost_bps_annual: float = 40.0
    # ── Decision gates (ablation knobs) ──────────────────────────────────
    enable_composite_gate: bool = False   # exp8/exp11 winner: was True (inst_score alone is the primary gate)
    enable_ml_confirm: bool = False       # exp8/exp11 winner: was True (ML BUY retired — 47.7% hit rate noise; stays in SELL path)
    enable_13f: bool = True               # 13F can support BUY
    enable_crash_filter: bool = True      # crash score gates new buys
    enable_earnings_filter: bool = True   # block buys ≤ 7d to earnings
    enable_caps: bool = True              # position caps enforced
    enable_etf_routing: bool = True       # ETFs use allocation, not signal
    composite_threshold: float = 60.0
    crash_filter_threshold: float = 65.0
    inst_supports_buy_threshold: float = 0.03  # exp8/exp11 winner: was 0.10 (lower bar captures more inst signal)
    # 13F historical inst_score integration (Experiment 4)
    enable_real_inst_score: bool = True   # exp8/exp11 winner: was False (real 13F data beats synthetic)
    # Recovery-mode knobs (exp26 winner promoted 2026-05-13, +0.640 W2+W3 alpha delta)
    # exp26 commit: bae4070 — pos12_inst02 best cell, W6 robustness delta +0.010 (stable)
    enable_recovery_mode: bool = True             # was False; enabled by default per exp26
    recovery_trigger_spy_dd: float = -0.05        # SPY must be >= 5% below recent peak
    recovery_trigger_vix_delta_5d: float = -999.0 # was 3.0; VIX condition disabled — AND-logic too strict (exp26)
    recovery_duration_days: int = 30              # was 20; exp26 winner
    recovery_inst_threshold: float = 0.020        # was 0.01; exp26 winner (pos12_inst02)
    recovery_position_size_pct: float = 0.12      # was 0.10; exp26 winner (pos12_inst02)
    # exp25/exp26: bypass crash filter during recovery — CRITICAL, without this recovery never fires
    recovery_bypass_crash_filter: bool = True     # was False; exp26 confirms this is required
    # exp195: when True, force cash-buffer sleeve to 0% during recovery-mode days
    # (recovery wins the tension vs V4 graduated cash-buffer). Default off = V4 behavior.
    recovery_override_cash_buffer: bool = False
    # Drawdown-aware cooling (exp29) — default OFF (research-only)
    # If a position experiences drawdown <= dd_cooling_threshold during its hold,
    # the next re-entry buy on that ticker is sized down by dd_cooling_size_factor
    # (0.0 = skip entirely) for dd_cooling_duration_days after exit.
    enable_dd_cooling: bool = False
    dd_cooling_threshold: float = -0.15
    dd_cooling_size_factor: float = 0.5
    dd_cooling_duration_days: int = 30
    # Profit-taking / winner-trimming (exp30, research, default OFF).
    # When enable_profit_taking=True, positions that gain >= profit_taking_trigger_pct
    # from entry are partially sold (profit_taking_trim_pct of shares), up to
    # profit_taking_max_trims times per position. After a trim, the entry price is
    # reset to the trim-day price so the next trigger requires a fresh gain cycle.
    enable_profit_taking: bool = False
    profit_taking_trigger_pct: float = 0.30   # e.g. 0.30 = trim when up 30%
    profit_taking_trim_pct: float = 0.50      # sell this fraction of position on trigger
    profit_taking_max_trims: int = 1          # max trims per position (prevents repeated trimming)
    # Drawdown-velocity exit (exp183, research, default OFF).
    # Exits a held position when its 3-day price velocity z-score is accelerating
    # downward (z <= velocity_exit_z_threshold AND 3d cum return <= velocity_exit_3d_threshold),
    # using the same compute_velocity_score logic as drawdown_alerts.py.
    #   "add"  : velocity exit fires IN ADDITION to the baseline signal/time exits.
    #   "only" : velocity exit REPLACES the signal-based (signal!=BUY) exit; the 90d
    #            time-exit safety remains. Tests whether velocity dominates level-based.
    # Re-entry (velocity_exit_reentry): after a velocity exit, if the ticker's velocity
    # normalizes (z >= velocity_reentry_z) within velocity_reentry_window_days, force a
    # re-buy at that rebalance (regardless of signal).
    enable_velocity_exit: bool = False
    velocity_exit_mode: str = "add"          # "add" | "only"
    velocity_exit_z_threshold: float = -2.0
    velocity_exit_3d_threshold: float = -0.03
    velocity_exit_reentry: bool = False
    velocity_reentry_window_days: int = 10
    velocity_reentry_z: float = 0.0
    # PEAD (Post-Earnings Announcement Drift) gate — research, default OFF.
    # When True, BUY requires drift_active AND SURPRISE_POS from pead_signal.
    enable_pead_gate: bool = False
    # Form 4 insider-buy ranking helper (research, default OFF).
    # When True, form4_score (0-100) is added as a fractional boost to composite
    # when sorting BUY candidates. Does NOT change hard gates; only affects which
    # candidate fills a slot when max_positions is binding.
    # exp10/exp16: 12w IC=0.0424 (t=2.4, mid-cap). form4_sort_weight=0.10 means
    # a form4_score=100 is worth +10 composite points — can reorder close rankings.
    enable_form4_ranking: bool = False
    form4_sort_weight: float = 0.10   # form4_score weight in sort key (composite scale)
    # Conviction-weighted position sizing (research, default flat).
    # "flat"   : every BUY gets position_size_pct.
    # "linear" : pos = clip(inst_score * k_linear, min, max).
    # "rank"   : rank candidates by inst_score; top -> max, bottom -> min, linear in between.
    # "sqrt"   : pos = clip(sqrt(max(0,inst_score)) * k_sqrt, min, max).
    # All non-flat modes renormalize if sum-of-weights would exceed 0.95
    # (leaves at least 5% cash buffer; matches existing 0.95 cash check).
    # Recovery mode still uses recovery_position_size_pct (flat) regardless of this knob.
    position_sizing_mode: str = "flat"
    position_sizing_min: float = 0.04
    position_sizing_max: float = 0.16
    position_sizing_k_linear: float = 2.5
    position_sizing_k_sqrt: float = 0.45
    # ── exp177: V4 position-sizing variants (research, opt-in; defaults preserve flat) ──
    # position_sizing_mode gains "inv_vol" and "kelly":
    #   "inv_vol" : size_i = clip(base * (inv_vol_target_daily / vol_20d_i), min, max).
    #               Lower-vol names get larger weight. Renormalizes to leverage_cap.
    #   "kelly"   : fractional Kelly. f = mult * (p*b - (1-p)) / b, b = avg_win/avg_loss.
    #               Per-candidate p tilts up with inst_score. quarter=0.25, half=0.5.
    sizing_inv_vol_target_daily: float = 0.012   # target per-position daily vol (inv_vol)
    sizing_kelly_multiplier: float = 0.25        # 0.25 quarter-Kelly, 0.50 half-Kelly
    sizing_kelly_win_rate: float = 0.547         # universe default (deployment_plan defaults)
    sizing_kelly_avg_win: float = 0.0232
    sizing_kelly_avg_loss: float = 0.0099
    sizing_kelly_inst_tilt: float = 0.5          # p += inst_score * tilt (clipped)
    # Portfolio vol-target gross scaling (opt-in). Scales effective_position_size each
    # rebalance by clip(target_daily / trailing_realized_daily, scale_min, scale_max),
    # where trailing_realized_daily is the stdev of the last vol_target_lookback daily
    # portfolio returns. Stacks on top of any position_sizing_mode.
    enable_vol_target: bool = False
    vol_target_annual: float = 0.12
    vol_target_lookback: int = 20
    vol_target_scale_min: float = 0.3
    vol_target_scale_max: float = 2.0
    # Position correlation gate (research, default OFF).
    # When True, a BUY candidate is dropped if its lookback-window pairwise
    # correlation with the average of current positions is >= threshold.
    # See correlation_gate.py for the runtime (non-backtest) implementation.
    enable_correlation_gate: bool = False
    correlation_gate_threshold: float = 0.7
    correlation_gate_lookback: int = 120
    # Deflated Sharpe Ratio: number of strategy variants evaluated before selecting this one.
    # Default 16 reflects the 16 algorithm experiments run in this project.
    # Set to 1 to skip multiple-testing penalty (standard SR significance test).
    dsr_n_trials: int = 16
    # ── V3 Cash-buffer overlay (exp136/exp138 shipped, added 2026-05-26 for exp139a v2) ──
    # When enabled, an overlay applied AFTER the per-day simulation reallocates a
    # fraction of equity into BIL (1-3mo T-bill ETF) on days when VIX > threshold.
    # cash_w = beta_clipped(>=0); equity_w = 1 - cash_w.
    # Long-side slippage charged on each VIX-trigger transition. See exp136_findings.md.
    cash_buffer_enabled: bool = False
    vix_threshold: float = 18.0
    cash_buffer_beta_window: int = 60
    # ── exp155: cash-buffer refinement modes ──
    # "vix_only"        : baseline V3 — cash_w = beta * (vix > vix_threshold)
    # "multi_condition" : trigger only when vix>vix_threshold AND t10y3m<t10y3m_threshold
    # "time_capped"     : vix_only trigger but cash_w halved after time_cap_days consecutive trigger days
    # "asymmetric"      : sticky hysteresis — enter at vix>asym_enter_vix, exit at vix<asym_exit_vix
    # "graduated"       : cash_w piecewise from VIX brackets (overrides beta-weighting)
    # "combined"        : asymmetric + time_capped stacked
    cash_buffer_mode: str = "graduated"  # exp168 promotion 2026-05-27: V4 default (was "vix_only"; 30yr Sharpe 1.40 vs 1.00 — exp155 + exp158 OOS)
    multi_condition_t10y3m_threshold: float = 0.5
    time_cap_days: int = 90
    time_cap_reduction: float = 0.5
    asym_enter_vix: float = 20.0
    asym_exit_vix: float = 14.0
    # ── exp250: VIX term-structure modes (^VIX3M; backwardation = VIX/VIX3M > 1) ──
    # "graduated_ts_confirm" : graduated bands, but engage cash ONLY when backwardated
    #                          (ts > ts_backwardation_threshold) — more selective.
    # "graduated_ts_early"   : graduated bands, but bump ONE band higher when backwardation
    #                          appears (ts > ts_early_threshold) — catch stress sooner.
    # "graduated_ts_blend"   : cash_w = graduated(vix) * ts_mult, where ts_mult scales
    #                          0.5..1.5 across contango→backwardation.
    # When VIX3M is unavailable (pre-2006-07 or fetch fail) the term-structure factor
    # is treated as neutral so these modes degrade gracefully to plain "graduated".
    ts_backwardation_threshold: float = 1.0
    ts_early_threshold: float = 0.95
    ts_blend_center: float = 0.90
    ts_blend_scale: float = 0.20
    # ── exp_search: configurable graduated cash-buffer band fractions ──────
    # Defaults reproduce V4 behavior exactly. Search script varies these.
    # Negative low-band = leveraged equity when VIX < 14.
    cash_buffer_band_low: float = 0.00   # VIX < 14: default 0% cash
    cash_buffer_band_mid: float = 0.25   # VIX 14-18: default 25% cash
    cash_buffer_band_high: float = 0.50  # VIX 18-22: default 50% cash
    # ── exp_v5: trend-override threshold (lever #2) ───────────────────────
    # When SPY is > trend_override_spy_ma_pct above its 252d MA AND VIX <
    # trend_override_vix_max, lower inst_supports_buy_threshold to
    # trend_override_relaxed_inst to capture bull-market momentum names.
    # Affects BUY gate only; SELL gate unchanged.
    # V5 defaults (2026-06-08). Set to False explicitly to reproduce V4.
    trend_override_enabled: bool = True
    trend_override_spy_ma_pct: float = 0.05    # SPY > 5% above 252d MA
    trend_override_vix_max: float = 16.0       # VIX must be below this level
    trend_override_relaxed_inst: float = 0.005  # relaxed inst threshold when active
    # ── exp_v7: cash-band suppression during strong-trend periods ────────────
    # When trend_override is active (SPY > MA% AND VIX < vix_max), multiply
    # mid and high cash bands by (1 - suppress). 0.0 = no suppression (v5/v6
    # behavior). 1.0 = full suppression (0% cash in mid/high bands while
    # trend active). The >=22 (crash) band is NEVER suppressed.
    trend_override_cash_band_suppress: float = 0.0
    # ── exp_v6: leverage ramp speed in VIX<14 band ───────────────────────────
    # Days over which equity exposure ramps from 100% to 150% (and back) when
    # crossing the VIX<14 boundary. 1 = instant snap (backward-compat default).
    # Only active when cash_buffer_band_low < 0 (leveraged band enabled).
    leverage_entry_speed_days: int = 1
    # ── exp_v8: asymmetric hysteresis cash re-entry ───────────────────────────
    # When VIX DECREASES through a band boundary (e.g. 23→21, entering the 18-22
    # band from the >=22 band), interpolate from the prior band's cash weight back
    # to the new band's cash weight over N days instead of snapping instantly.
    # When VIX INCREASES (entering a higher-cash band), behavior is unchanged —
    # instant defensive exit. N=1 reproduces current instant behavior.
    cash_reentry_speed_days: int = 1
    # ── exp_v9: per-ticker momentum override (lever #5) ──────────────────────
    # When each ticker's own price is > per_ticker_momentum_pct above its
    # per_ticker_momentum_ma_window-day SMA, lower inst_supports_buy_threshold
    # to per_ticker_momentum_relaxed_inst for that ticker only.
    # Fires much more often than global SPY trend_override in sector-rotation
    # bull markets (2017/2021/2023 were loss years due to low global-SPY trigger).
    # V5 defaults (2026-06-08). Set to False explicitly to reproduce V4.
    per_ticker_momentum_override_enabled: bool = True
    per_ticker_momentum_ma_window: int = 100         # rolling MA window in days
    per_ticker_momentum_pct: float = 0.08            # ticker > 8% above own MA
    per_ticker_momentum_relaxed_inst: float = 0.005  # relaxed inst threshold when active
    # ── exp_v10/v11: leveraged ETF sleeve (lever Option-A) ──────────────────────
    # V7 defaults (2026-06-10). Set ticker='SSO' + vix_max=16 + sleeve=0.5 → V6. See CLAUDE.md V7 section for 3 tiers.
    # When leveraged_etf_enabled=True and VIX < leveraged_etf_vix_max, replace
    # leveraged_etf_sleeve_pct of the equity return with actual TQQQ/SSO/QLD daily
    # returns minus leveraged_etf_decay_bps_per_day drag. Stacks on top of the
    # existing cash-buffer overlay (including the -50% low-band trick).
    # For dates before ETF inception, sleeve_pct falls back to 0 (unleveraged).
    # Back-compat: leveraged_etf_sleeve_pct=0.0 reproduces V5 exactly.
    leveraged_etf_enabled: bool = True
    leveraged_etf_vix_max: float = 18.0       # only fire when VIX < this level
    leveraged_etf_sleeve_pct: float = 0.55    # fraction of equity routed to leveraged ETF
    leveraged_etf_ticker: str = "TQQQ"        # "TQQQ" (3x QQQ), "SSO" (2x SPY), "UPRO" (3x SPY), "QLD" (2x QQQ)
    leveraged_etf_decay_bps_per_day: float = 3.0  # daily-rebalance decay drag per day (conservative-realistic)
    # ── exp_v12: multi-ETF VIX-banded basket (back-compat: leveraged_etf_banded_enabled=False → V7 single-ticker) ──
    # Route to different ETF+sleeve per VIX band:
    #   VIX < band1_vix_max → band1 (deepest calm)
    #   band1_vix_max <= VIX < band2_vix_max → band2 (mild calm)
    #   band2_vix_max <= VIX < band3_vix_max → band3 (transitional)
    #   VIX >= band3_vix_max → pure cash buffer (existing behavior)
    leveraged_etf_banded_enabled: bool = False
    leveraged_etf_band1_ticker: str = "TQQQ"   # VIX < band1_vix_max
    leveraged_etf_band1_vix_max: float = 12.0
    leveraged_etf_band1_sleeve: float = 0.55
    leveraged_etf_band2_ticker: str = "UPRO"   # band1_vix_max <= VIX < band2_vix_max
    leveraged_etf_band2_vix_max: float = 15.0
    leveraged_etf_band2_sleeve: float = 0.55
    leveraged_etf_band3_ticker: str = "SSO"    # band2_vix_max <= VIX < band3_vix_max
    leveraged_etf_band3_vix_max: float = 18.0
    leveraged_etf_band3_sleeve: float = 0.50
    # ── exp_v13: VIX velocity gate (back-compat: vix_velocity_gate_enabled=False → V7 exactly) ──
    # Require VIX to be STABLE or FALLING before allowing leverage, not just below vix_max.
    # mode="lookback": all of past vix_velocity_lookback_days bars must also be < vix_max (stable/falling).
    # mode="max_rise": average VIX rise/day over lookback < vix_velocity_max_rise_per_day (rate-of-change gate).
    vix_velocity_gate_enabled: bool = True        # V8: ON by default; False → V7 exactly
    vix_velocity_mode: str = "max_rise"          # V8 default: rate-of-change gate
    vix_velocity_lookback_days: int = 3          # 3-day rolling window for avg rise calc
    vix_velocity_max_rise_per_day: float = 0.3  # V10 default: tighter gate (was 0.5 in V8/V9)
    # ── exp_v16: multi-timeframe velocity gate — BOTH short + long window must pass ──
    # When enabled, a second (longer) lookback is checked in addition to the primary.
    # Both must pass (AND logic) to allow leverage. Back-compat: False → V9 exactly.
    vix_velocity_multi_timeframe_enabled: bool = True    # V10: ON by default; False → V9 exactly
    vix_velocity_secondary_lookback_days: int = 7        # V10 default: 7-day secondary window
    # ── exp_v15: adaptive sleeve sizing — scale leverage with VIX velocity ──────
    # When enabled (and velocity gate passes), sleeve_pct is interpolated linearly
    # between adaptive_sleeve_max (at velocity=0) and adaptive_sleeve_min (at
    # velocity=adaptive_sleeve_velocity_ceiling). More aggressive when VIX is
    # perfectly calm, less aggressive when it's borderline-passing.
    # Back-compat: adaptive_sleeve_enabled=False → V8 exactly (fixed sleeve_pct).
    adaptive_sleeve_enabled: bool = True           # V9: ON by default; False → V8 exactly
    adaptive_sleeve_min: float = 0.40             # V14 default: lower bound (was 0.35 in V10-V13)
    adaptive_sleeve_max: float = 0.92             # V14 default: upper bound (was 0.85 in V10-V13)
    adaptive_sleeve_velocity_floor: float = 0.0   # velocity ≤ this → max sleeve
    adaptive_sleeve_velocity_ceiling: float = 0.25  # V14 default: velocity scaling (was 0.20 in V10-V13)
    # ── V11: VVIX (vol-of-vol) gate — forward-looking spike warning ──
    # VVIX = CBOE Volatility of VIX. Rising VVIX in low-VIX regimes precedes VIX spikes.
    # Available ^VVIX from yfinance from 2007-03-26 forward.
    # Pre-2007 fallback: gate behaves like V10 (VVIX check skipped).
    # Back-compat: vvix_gate_enabled=False → V10 exactly.
    vvix_gate_enabled: bool = True                # V11: ON by default
    vvix_max: float = 125.0                       # VVIX must be below this to allow leverage
    vvix_velocity_max_rise_per_day: float = 1.0   # avg VVIX rise/day over lookback cap
    vvix_velocity_lookback_days: int = 2          # rolling window for VVIX velocity check
    # ── V12: CBOE SKEW gate — options tail-risk positioning signal ──
    # SKEW = CBOE SKEW Index (^SKEW). Measures OTM put premium vs ATM; rises when
    # traders pay up for downside protection (bearish positioning). Available 1990+.
    # Pre-inception fallback: gate skipped (V11 behavior).
    # Back-compat: skew_gate_enabled=False → V11 exactly.
    skew_gate_enabled: bool = False               # V12: OFF by default (search param)
    skew_max: float = 130.0                       # SKEW must be below this to allow leverage
    skew_velocity_max_rise_per_day: float = 0.5   # avg SKEW rise/day over lookback cap
    skew_velocity_lookback_days: int = 3          # rolling window for SKEW velocity check
    # ── V19: yield-curve gate — T10Y2Y (10yr-2yr spread) recession warning ──
    # T10Y2Y inverts before every US recession in the past 50 years.
    # Even when VIX is low and stable, deep inversion warns of impending market top.
    # T10Y2Y data from FRED starts 1976-06-01. Pre-1976 fallback: gate skipped.
    # Back-compat: yield_curve_gate_enabled=False → V11/V18 exactly.
    yield_curve_gate_enabled: bool = False        # V19: OFF by default (search param)
    yield_curve_min_spread: float = -0.5          # T10Y2Y must be > this (pct pts; -0.5 = mild inversion ok)
    yield_curve_smoothing_days: int = 5           # rolling mean window to filter daily noise
    # ── V20: credit-spread gate — BAA10Y (Moody's BAA minus 10Y Treasury) ──
    # Wide credit spreads signal corporate stress even when VIX is low.
    # BAA10Y (Moody's BAA corporate yield - 10Y Treasury) available from FRED since 1953.
    # Wider spread = more credit stress. Gate blocks leverage when spread too wide.
    # Back-compat: credit_spread_gate_enabled=False → V19/V11 exactly.
    credit_spread_gate_enabled: bool = False      # V20: OFF by default (search param)
    credit_spread_max: float = 3.5               # BAA10Y smoothed value must be < this (pct pts)
    credit_spread_smoothing_days: int = 5        # rolling mean window to filter daily noise
    # ── V13: position recent-loss sleeve scaling ──────────────────────────────
    # When TQQQ's own 1-day return < threshold, scale the effective sleeve down.
    # scale=0.25 = partial dampening (retains 25% for rebound capture, V13 default).
    # Position-level filter: orthogonal to market-wide VIX/VVIX gates.
    # V16 defaults (2026-06-11). Back-compat: threshold=-0.010 → V15; threshold=-0.015 → V14; threshold=-0.02,scale=0.25 → V13; lookback=2,scale=0.0 → V12; gate_enabled=False → V11.
    position_recent_loss_gate_enabled: bool = True
    position_recent_loss_lookback_days: int = 1
    position_recent_loss_threshold: float = -0.005  # V16: tighter (was -0.010 in V15); full disable when triggered
    position_recent_loss_scale: float = 0.0         # V14/V15/V16: full disable (was 0.25 partial in V13)
    # ── V23: multi-day position filter stack (3d / 5d complementary gates) ───────
    # Catches slow attrition (e.g. TQQQ -1%/day × 3d) that the 1d gate misses.
    # stack_mode="any": OR — any triggered gate disables leverage.
    # stack_mode="all": AND — all enabled gates must trigger to disable.
    # Back-compat: both enabled=False → V14 exactly.
    position_filter_3d_enabled: bool = False
    position_filter_3d_threshold: float = -0.04   # 3d cumulative return < this → dampen
    position_filter_5d_enabled: bool = False
    position_filter_5d_threshold: float = -0.05   # 5d cumulative return < this → dampen
    position_filter_stack_mode: str = "any"        # "any" (OR) or "all" (AND)
    # ── V21B: TQQQ momentum gate — only lever when TQQQ is above own moving average ──
    # Blocks leverage when TQQQ price is below MA * (1 + tqqq_momentum_min_above_pct).
    # Prevents trend-fighting; min_above_pct < 0 adds tolerance for brief dips.
    # Back-compat: tqqq_momentum_gate_enabled=False → V11 exactly.
    tqqq_momentum_gate_enabled: bool = False
    tqqq_momentum_ma_window: int = 50
    tqqq_momentum_min_above_pct: float = -0.05      # TQQQ must be >= MA * (1 + this); negative = tolerance
    # ── Look-ahead remediation (STRATEGY_AUDIT_2026-06-11, T1.1) ──────────────
    # overlay_signal_lag_days: shift ALL overlay decision series (cash_w, trigger,
    # velocity_ok, vix_mask, band_mask, position_loss_scale, adaptive sleeve) by
    # this many days before they touch day-t returns. Semantics: decide at close
    # t-N, hold day t. Default 1 = honest/tradeable (no same-day look-ahead).
    # Back-compat: overlay_signal_lag_days=0 reproduces the legacy (look-ahead)
    # overlay behavior bit-for-bit, for old-number comparison runs only.
    overlay_signal_lag_days: int = 1
    # strict_data (T1.4): when True, any gate-input fetch failure (VVIX/SKEW/
    # T10Y2Y/BAA10Y/BIL/leveraged-ETF) raises RuntimeError instead of silently
    # skipping the gate. Default False preserves graceful-degradation behavior;
    # experiment scripts should set True so configs can't silently differ.
    strict_data: bool = False
    # Display / labeling
    label: str = "full_strategy"


@dataclass
class TradeRecord:
    date: str
    ticker: str
    action: str              # "BUY" or "SELL"
    shares: float
    price: float
    dollars: float
    reason: str


@dataclass
class BacktestResult:
    config: BacktestConfig
    equity_curve: pd.Series  # date → portfolio $
    trades: list[TradeRecord]
    metrics: dict
    caveats: dict
    # Benchmark comparisons
    benchmark_metrics: dict = field(default_factory=dict)


# ── Decision-engine replay (post-refactor logic from runner.py) ────────────

def _replay_buy_decision(ticker: str, price_features: dict,
                         composite_score: float,
                         inst_score: float,
                         crash_score: float,
                         days_to_earnings: Optional[int],
                         ml_prob: float,
                         config: BacktestConfig,
                         effective_inst_threshold: Optional[float] = None,
                         bypass_crash_filter: bool = False,
                         pead_supports_buy_flag: Optional[bool] = None) -> tuple[str, str]:
    """
    Replay the post-refactor BUY/SELL/HOLD decision logic.
    Returns (signal, reason).

    effective_inst_threshold overrides config.inst_supports_buy_threshold when set
    (used by recovery mode to lower the bar post-drawdown).
    bypass_crash_filter skips the crash score gate (used by recovery mode, exp25).
    """
    # ETF check (ETFs not in stock signal pipeline)
    if config.enable_etf_routing:
        from asset_class_policy import is_etf
        if is_etf(ticker):
            return ("HOLD", "etf_uses_allocation_not_signal")

    # Earnings filter
    if (config.enable_earnings_filter and days_to_earnings is not None
            and 0 <= days_to_earnings <= 7):
        return ("HOLD", "earnings_within_7d")

    # Crash filter (blocks all new buys when score too high)
    # Skipped during recovery mode when recovery_bypass_crash_filter=True (exp25)
    if config.enable_crash_filter and crash_score >= config.crash_filter_threshold and not bypass_crash_filter:
        return ("HOLD", f"crash_score_{crash_score:.0f}_above_filter")

    # Composite gate
    quality_supports_buy = (composite_score >= config.composite_threshold) if config.enable_composite_gate else True

    # Institutional support — use override threshold if provided (recovery mode)
    inst_threshold = effective_inst_threshold if effective_inst_threshold is not None else config.inst_supports_buy_threshold
    inst_supports_buy = (inst_score > inst_threshold) if config.enable_13f else False

    # ML confirm
    ml_buy_signal = (ml_prob >= 0.55) if config.enable_ml_confirm else False
    ml_sell_signal = ml_prob <= 0.42

    # PEAD gate (additional BUY filter, research; off by default)
    # If config.enable_pead_gate, BUY also requires pead_supports_buy_flag=True.
    if config.enable_pead_gate and not pead_supports_buy_flag:
        return ("HOLD", "pead_gate_not_supported")

    # Decision
    if quality_supports_buy and (inst_supports_buy or ml_buy_signal):
        recovery_tag = "_recovery" if effective_inst_threshold is not None else ""
        return ("BUY", f"composite_{composite_score:.0f}_pass{recovery_tag}")
    if ml_sell_signal:
        return ("SELL_REVIEW", f"ml_sell_{ml_prob:.2f}")
    return ("HOLD", "no_buy_conditions")


# ── Data loading (uses what's available; documents lookahead) ──────────────

def _load_price_panel(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Load close prices for all tickers. Returns DataFrame indexed by date."""
    import yfinance as yf
    panel = {}
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start=start, end=end, auto_adjust=True)
            if df is not None and not df.empty:
                panel[t] = df["Close"]
        except Exception as e:
            logger.debug("Price load failed for %s: %s", t, e)
    if not panel:
        return pd.DataFrame()
    return pd.DataFrame(panel).ffill().dropna(how="all")


def _trailing_composite_proxy(prices: pd.Series, idx: int) -> float:
    """
    Compute a price-only composite proxy at point-in-time.

    Real composite uses fundamentals (yfinance.info) which are CURRENT, not PIT.
    To avoid lookahead in this v1 backtest, we use a price-derived proxy:
      - momentum: 200dMA position + 21d / 63d returns
      - volatility: 60d realized vol (lower = higher score)
      - drawdown: distance from 1y high (closer = lower score for a buy)

    This is a v1 simplification. A future paid-data integration could swap
    in true point-in-time fundamentals.
    """
    if idx < 200:
        return 50.0    # not enough history; neutral
    window = prices.iloc[max(0, idx-252):idx+1]
    if len(window) < 200:
        return 50.0
    last = float(window.iloc[-1])
    ma200 = float(window.iloc[-200:].mean())
    r21 = (last / float(window.iloc[-22]) - 1) if len(window) >= 22 else 0
    r63 = (last / float(window.iloc[-66]) - 1) if len(window) >= 66 else 0
    vol = float(window.pct_change().tail(60).std() * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(window) >= 60 else 0.3
    high_1y = float(window.max())
    dd = (last - high_1y) / high_1y    # negative if below high

    # Combine into a 0-100 score
    ma_score = 70 if last > ma200 else 30
    momentum_score = 50 + min(50, max(-50, (r21 + r63) * 100))
    vol_score = max(0, 100 - vol * 200)    # lower vol = higher score
    dd_score = 50 + min(50, dd * 250)      # at -20% from high → score 0; at peak → 50

    composite = ma_score * 0.30 + momentum_score * 0.30 + vol_score * 0.20 + dd_score * 0.20
    return round(min(100, max(0, composite)), 1)


def _trailing_crash_proxy(spy_prices: pd.Series, idx: int) -> float:
    """
    Crash-score proxy using SPY drawdown from 90d high + realized vol.
    No FRED data (would have revision lookahead).
    """
    if idx < 90:
        return 45.0
    window = spy_prices.iloc[max(0, idx-180):idx+1]
    if len(window) < 90:
        return 45.0
    peak90 = float(window.iloc[-90:].max())
    last = float(window.iloc[-1])
    dd = (last - peak90) / peak90 * 100    # 0 to negative
    vol60 = float(window.pct_change().tail(60).std() * math.sqrt(TRADING_DAYS_PER_YEAR)) * 100 if len(window) >= 60 else 16
    # Combine into rough crash score
    crash = 30 + max(0, -dd * 1.0) + max(0, (vol60 - 15) * 0.8)
    return round(min(100, max(0, crash)), 1)


def _trailing_ml_proxy(prices: pd.Series, idx: int) -> float:
    """ML probability proxy: simple momentum + reversal blend.
    Real ML uses ensemble; for v1 backtest we use deterministic features."""
    if idx < 21:
        return 0.5
    last = float(prices.iloc[idx])
    r5 = last / float(prices.iloc[max(0, idx-5)]) - 1 if idx >= 5 else 0
    r21 = last / float(prices.iloc[max(0, idx-21)]) - 1 if idx >= 21 else 0
    # Mild trend-following
    score = 0.5 + 0.4 * np.tanh(r21 * 5) + 0.1 * np.tanh(r5 * 10)
    return float(np.clip(score, 0.05, 0.95))


# ── Main backtest ──────────────────────────────────────────────────────────

def compute_position_sizes(
    candidates: list[dict],
    config: BacktestConfig,
    base_size: float,
    leverage_cap: float = 0.95,
) -> list[float]:
    """Return per-candidate position size pcts (parallel to candidates list).

    Modes:
      flat   : every position gets `base_size`.
      linear : clip(inst_score * k_linear, min, max).
      rank   : top inst_score -> max, bottom -> min, linear interp; ties keep order.
      sqrt   : clip(sqrt(max(0,inst_score)) * k_sqrt, min, max).

    Non-flat modes renormalize proportionally if sum > leverage_cap.
    Missing/negative inst_score is treated as 0.0 -> falls back to min size.
    """
    n = len(candidates)
    if n == 0:
        return []
    mode = (config.position_sizing_mode or "flat").lower()
    mn, mx = float(config.position_sizing_min), float(config.position_sizing_max)
    if mode == "flat":
        return [float(base_size)] * n

    def _safe(v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.0
        if x != x:    # NaN
            return 0.0
        return max(0.0, x)

    scores = [_safe(c.get("inst_score", 0.0)) for c in candidates]

    if mode == "linear":
        k = float(config.position_sizing_k_linear)
        sizes = [min(mx, max(mn, s * k)) for s in scores]
    elif mode == "sqrt":
        k = float(config.position_sizing_k_sqrt)
        sizes = [min(mx, max(mn, math.sqrt(s) * k)) for s in scores]
    elif mode == "rank":
        if n == 1:
            sizes = [mx]
        else:
            # Rank by inst_score descending; rank 0 = top (max), rank n-1 = bottom (min)
            order = sorted(range(n), key=lambda i: (-scores[i], i))
            rank = [0] * n
            for r, i in enumerate(order):
                rank[i] = r
            sizes = [mx - (mx - mn) * (rank[i] / (n - 1)) for i in range(n)]
    elif mode == "inv_vol":
        # Inverse-vol: lower trailing-vol names get larger weight (exp177).
        tgt = float(config.sizing_inv_vol_target_daily)
        vols = [_safe(c.get("vol_20d", 0.0)) for c in candidates]
        sizes = []
        for v in vols:
            if v <= 1e-6:
                sizes.append(base_size)          # no vol estimate -> base size
            else:
                sizes.append(min(mx, max(mn, base_size * (tgt / v))))
    elif mode == "kelly":
        # Fractional Kelly with inst_score win-prob tilt (exp177).
        mult = float(config.sizing_kelly_multiplier)
        avg_win = float(config.sizing_kelly_avg_win)
        avg_loss = float(config.sizing_kelly_avg_loss)
        b = (avg_win / avg_loss) if avg_loss > 0 else 2.0
        p0 = float(config.sizing_kelly_win_rate)
        tilt = float(config.sizing_kelly_inst_tilt)
        sizes = []
        for s in scores:
            p = min(0.75, max(0.40, p0 + s * tilt))
            f = mult * (p * b - (1.0 - p)) / b
            sizes.append(min(mx, max(mn, f)))
    else:
        logger.warning("Unknown position_sizing_mode=%r; falling back to flat", mode)
        return [float(base_size)] * n

    total = sum(sizes)
    if total > leverage_cap and total > 0:
        scale = leverage_cap / total
        sizes = [s * scale for s in sizes]
    return sizes


def _fetch_t10y3m_historical() -> Optional[pd.Series]:
    """Fetch full T10Y3M (10yr-3mo Treasury spread) history from FRED. None on failure."""
    try:
        import requests
        from io import StringIO
    except ImportError:
        return None
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y3M"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        raw = pd.read_csv(StringIO(resp.text))
        date_col = next((c for c in raw.columns if "date" in c.lower()), None)
        if not date_col:
            return None
        raw[date_col] = pd.to_datetime(raw[date_col])
        raw = raw.set_index(date_col).replace(".", np.nan)
        raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
        s = raw.iloc[:, 0].sort_index()
        return s
    except Exception as e:
        logger.warning("T10Y3M fetch failed: %s", e)
        return None


def _fetch_vix3m_historical(start, end) -> Optional[pd.Series]:
    """Fetch ^VIX3M (3-month VIX) daily close with cache + 3-retry. None on failure.

    ^VIX3M history starts 2006-07-17 on yfinance (^VXV is delisted/empty). Cached to
    output/vix3m_history.parquet covering the full available history; sliced per call.
    """
    import time as _time
    cache = Path(__file__).parent / "output" / "vix3m_history.parquet"
    full: Optional[pd.Series] = None
    if cache.exists():
        try:
            full = pd.read_parquet(cache).iloc[:, 0]
            full.index = pd.DatetimeIndex(full.index)
        except Exception:
            full = None
    if full is None or full.empty:
        try:
            import yfinance as yf
        except ImportError:
            return None
        for delay in (0, 30, 60):
            if delay:
                _time.sleep(delay)
            try:
                df = yf.Ticker("^VIX3M").history(
                    start="2006-01-01", end="2026-12-31", auto_adjust=True
                )
                if df is None or df.empty:
                    continue
                full = df["Close"].copy()
                try:
                    full.index = full.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                full = full.sort_index()
                try:
                    full.to_frame("vix3m").to_parquet(cache)
                except Exception:
                    pass
                break
            except Exception as e:
                logger.debug("VIX3M fetch attempt failed (delay=%ds): %s", delay, e)
        if full is None or full.empty:
            return None
    full.index = pd.DatetimeIndex(full.index)
    if full.index.tz is not None:
        full.index = full.index.tz_localize(None)
    s_ts = pd.Timestamp(start).tz_localize(None) if pd.Timestamp(start).tz else pd.Timestamp(start)
    e_ts = pd.Timestamp(end).tz_localize(None) if pd.Timestamp(end).tz else pd.Timestamp(end)
    sub = full.loc[(full.index >= s_ts) & (full.index <= e_ts)]
    return sub if not sub.empty else full


def _graduated_cash_w_from_vix(v: pd.Series, config=None) -> pd.Series:
    """Piecewise graduated cash sleeve by VIX bracket. V4 defaults: 0/25/50/75/100%.

    When leverage_entry_speed_days > 1 and cash_buffer_band_low < 0 (leveraged
    equity band active), the transition into and out of the VIX<14 band is ramped
    linearly over N days instead of an instant snap.  N=1 reproduces old behavior.

    When cash_reentry_speed_days > 1 (exp_v8), VIX band DECREASES are graduated:
    when VIX falls from a higher-cash band into a lower-cash band, interpolate
    the cash weight over N days. VIX band INCREASES (defensive entry) remain
    instant.  N=1 reproduces current instant behavior.
    """
    low  = getattr(config, "cash_buffer_band_low",  0.00) if config else 0.00
    mid  = getattr(config, "cash_buffer_band_mid",  0.25) if config else 0.25
    high = getattr(config, "cash_buffer_band_high", 0.50) if config else 0.50
    N_lev   = int(getattr(config, "leverage_entry_speed_days",  1)) if config else 1
    N_renty = int(getattr(config, "cash_reentry_speed_days",    1)) if config else 1

    def _vix_to_band(vix_val: float) -> float:
        """Map a scalar VIX to its target cash weight."""
        if vix_val >= 30:
            return 1.00
        if vix_val >= 22:
            return 0.75
        if vix_val >= 18:
            return high
        if vix_val >= 14:
            return mid
        return low

    # Fast path: both ramps instant — fully vectorized
    if N_lev <= 1 and N_renty <= 1:
        cash_w = pd.Series(low, index=v.index)
        cash_w = cash_w.mask((v >= 14) & (v < 18), mid)
        cash_w = cash_w.mask((v >= 18) & (v < 22), high)
        cash_w = cash_w.mask((v >= 22) & (v < 30), 0.75)
        cash_w = cash_w.mask(v >= 30, 1.00)
        return cash_w

    # Scalar loop path — handles leverage ramp (v6) and/or asymmetric re-entry (v8).
    #
    # Leverage ramp (v6): when low < 0, the VIX<14 transition ramps both ways.
    # Re-entry ramp (v8): when VIX *decreases* into a lower-cash band, interpolate
    #   from prior_cash to target_cash over N_renty days.
    #   When VIX *increases* into a higher-cash band, snap instantly (existing behavior).

    vix_vals = v.values
    n = len(vix_vals)

    # Leverage progress for v6 (only meaningful when low < 0)
    lev_step = 1.0 / max(N_lev, 1)
    leverage_progress = 0.0  # 0 = unlevered (100% equity), 1 = fully levered (150%)

    # Re-entry state for v8
    renty_step = 1.0 / max(N_renty, 1)
    # renty_days_elapsed: how many days since the band fell; -1 = no active ramp
    renty_days_elapsed = -1
    renty_prior_cash   = 0.0
    renty_target_cash  = 0.0
    prev_target        = _vix_to_band(float(vix_vals[0]))

    result = []
    for i in range(n):
        vv = float(vix_vals[i])
        target_cash = _vix_to_band(vv)

        # ── Leverage ramp (v6, low < 0, VIX<14 band only) ──────────────────
        if low < 0.0:
            in_low = (vv < 14)
            if in_low:
                leverage_progress = min(leverage_progress + lev_step, 1.0)
            else:
                leverage_progress = max(leverage_progress - lev_step, 0.0)
            # Unlevered cash weight for current band (excluding leverage effect)
            unlevered_cash = target_cash if not in_low else 0.0
            # Blend in leverage: when fully in low band, cash_w = low (negative)
            lev_cash = unlevered_cash + low * leverage_progress
        else:
            lev_cash = target_cash

        # ── Asymmetric re-entry ramp (v8) ───────────────────────────────────
        if N_renty > 1:
            # Band decreased (cash target dropped) → start/continue re-entry ramp
            # Band increased (cash target rose)    → snap instantly, cancel ramp
            if target_cash < prev_target:
                # VIX fell into a lower-cash band — start graduated re-entry
                renty_prior_cash  = prev_target
                renty_target_cash = target_cash
                renty_days_elapsed = 0

            if renty_days_elapsed >= 0:
                progress = min((renty_days_elapsed + 1) * renty_step, 1.0)
                # Interpolate between prior (high-cash) and target (low-cash)
                renty_days_elapsed += 1
                interp_cash = renty_prior_cash + (renty_target_cash - renty_prior_cash) * progress
                # If VIX rises during ramp, cancel immediately and snap to new target
                if target_cash > prev_target:
                    renty_days_elapsed = -1
                    interp_cash = target_cash
                # Apply ramp on top of leverage adjustment (only the cash portion, not leverage)
                if low < 0.0:
                    # For leverage band: interp only in non-low bands
                    if vv >= 14:
                        lev_cash = interp_cash
                else:
                    lev_cash = interp_cash

                if progress >= 1.0 or renty_days_elapsed < 0:
                    # Ramp complete or cancelled
                    if renty_days_elapsed >= 0:
                        renty_days_elapsed = -1

        prev_target = target_cash
        result.append(lev_cash)

    return pd.Series(result, index=v.index)


def _vix_term_structure_ratio(vix: pd.Series) -> pd.Series:
    """ts = VIX / VIX3M aligned to vix.index. NaN where VIX3M unavailable (pre-2006-07).

    ts > 1 = backwardation (front > back, acute stress); ts < 1 = contango (calm).
    """
    if vix is None or vix.empty:
        return pd.Series(dtype=float)
    vidx = pd.DatetimeIndex(vix.index)
    if vidx.tz is not None:
        vidx = vidx.tz_localize(None)
        vix = pd.Series(vix.values, index=vidx)
    vix3m = _fetch_vix3m_historical(vix.index[0], vix.index[-1])
    if vix3m is None or vix3m.empty:
        logger.warning("VIX3M unavailable — term-structure modes degrade to plain graduated")
        return pd.Series(np.nan, index=vix.index)
    vix3m_aligned = vix3m.reindex(vix.index).ffill()
    ts = (vix / vix3m_aligned).replace([np.inf, -np.inf], np.nan)
    return ts


def _compute_cash_buffer_weights(
    vix: pd.Series, beta: pd.Series, config: BacktestConfig,
) -> tuple[pd.Series, pd.Series]:
    """Dispatch to per-mode trigger/cash_w calculation. Returns (cash_w, trigger_bool).

    Modes:
      vix_only        — baseline V3 (existing semantics)
      multi_condition — VIX>thr AND T10Y3M<thr
      time_capped     — VIX>thr but cash_w reduced after N consecutive trigger days
      asymmetric      — hysteresis (enter at hi VIX, exit at lo VIX)
      graduated       — piecewise cash_w by VIX bracket (overrides beta scaling)
      combined        — asymmetric AND time_capped stacked
    """
    mode = getattr(config, "cash_buffer_mode", "vix_only")
    beta_pos = beta.clip(lower=0.0)

    if mode == "vix_only":
        trigger = (vix > config.vix_threshold).astype(bool).fillna(False)
        cash_w = (trigger.astype(float) * beta_pos).clip(0.0, 1.0)
        return cash_w, trigger

    if mode == "multi_condition":
        t10y3m = _fetch_t10y3m_historical()
        if t10y3m is None or t10y3m.empty:
            logger.warning("multi_condition mode: T10Y3M unavailable — falling back to vix_only")
            trigger = (vix > config.vix_threshold).astype(bool).fillna(False)
        else:
            try:
                t10y3m.index = t10y3m.index.tz_localize(None)
            except (AttributeError, TypeError):
                pass
            t10y_aligned = t10y3m.reindex(vix.index).ffill()
            yc_inverted = (t10y_aligned < config.multi_condition_t10y3m_threshold)
            trigger = ((vix > config.vix_threshold) & yc_inverted).astype(bool).fillna(False)
        cash_w = (trigger.astype(float) * beta_pos).clip(0.0, 1.0)
        return cash_w, trigger

    if mode == "time_capped":
        raw_trig = (vix > config.vix_threshold).astype(bool).fillna(False)
        cap = int(config.time_cap_days)
        reduction = float(config.time_cap_reduction)
        run_len = 0
        scale = []
        for v in raw_trig.values:
            if v:
                run_len += 1
                scale.append(reduction if run_len > cap else 1.0)
            else:
                run_len = 0
                scale.append(1.0)
        scale_s = pd.Series(scale, index=raw_trig.index)
        cash_w = (raw_trig.astype(float) * beta_pos * scale_s).clip(0.0, 1.0)
        return cash_w, raw_trig

    if mode == "asymmetric":
        hi = float(config.asym_enter_vix)
        lo = float(config.asym_exit_vix)
        state = False
        trig_vals = []
        for v in vix.fillna(0.0).values:
            if state:
                if v < lo:
                    state = False
            else:
                if v > hi:
                    state = True
            trig_vals.append(state)
        trigger = pd.Series(trig_vals, index=vix.index, dtype=bool)
        cash_w = (trigger.astype(float) * beta_pos).clip(0.0, 1.0)
        return cash_w, trigger

    if mode == "graduated":
        v = vix.fillna(0.0)
        cash_w = _graduated_cash_w_from_vix(v, config)
        # Allow negative cash_w (leveraged equity) through without clipping to 0
        trigger = (cash_w != 0).astype(bool)
        return cash_w, trigger

    if mode in ("graduated_ts_confirm", "graduated_ts_early", "graduated_ts_blend"):
        v = vix.fillna(0.0)
        base = _graduated_cash_w_from_vix(v, config)
        ts = _vix_term_structure_ratio(vix)  # NaN where VIX3M missing

        if mode == "graduated_ts_confirm":
            # Engage cash only when backwardated; when VIX3M missing, default to engage
            # (preserve protection pre-2006-07). More selective → less false-positive cash.
            thr = float(config.ts_backwardation_threshold)
            backward = (ts > thr) | ts.isna()
            cash_w = base.where(backward, 0.0)

        elif mode == "graduated_ts_early":
            # Bump ONE band higher when backwardation appears (catch stress sooner).
            thr = float(config.ts_early_threshold)
            band_up = {0.0: 0.25, 0.25: 0.50, 0.50: 0.75, 0.75: 1.0, 1.0: 1.0}
            bumped = base.map(lambda x: band_up.get(round(x, 2), x))
            early = (ts > thr).fillna(False)
            cash_w = base.where(~early, bumped)

        else:  # graduated_ts_blend
            # cash_w = graduated(vix) * ts_mult; ts_mult scales 0.5..1.5 contango→backwardation.
            center = float(config.ts_blend_center)
            scale = float(config.ts_blend_scale)
            ts_mult = (0.5 + (ts - center) / scale).clip(0.5, 1.5)
            ts_mult = ts_mult.fillna(1.0)  # neutral where VIX3M missing
            cash_w = base * ts_mult

        cash_w = cash_w.clip(0.0, 1.0)
        trigger = (cash_w > 0).astype(bool)
        return cash_w, trigger

    if mode == "combined":
        # asymmetric hysteresis + time-cap reduction stacked.
        hi = float(config.asym_enter_vix)
        lo = float(config.asym_exit_vix)
        state = False
        trig_vals = []
        for v in vix.fillna(0.0).values:
            if state:
                if v < lo:
                    state = False
            else:
                if v > hi:
                    state = True
            trig_vals.append(state)
        trigger = pd.Series(trig_vals, index=vix.index, dtype=bool)
        cap = int(config.time_cap_days)
        reduction = float(config.time_cap_reduction)
        run_len = 0
        scale = []
        for v in trigger.values:
            if v:
                run_len += 1
                scale.append(reduction if run_len > cap else 1.0)
            else:
                run_len = 0
                scale.append(1.0)
        scale_s = pd.Series(scale, index=trigger.index)
        cash_w = (trigger.astype(float) * beta_pos * scale_s).clip(0.0, 1.0)
        return cash_w, trigger

    # Unknown mode → fall back to baseline.
    logger.warning("Unknown cash_buffer_mode=%s; falling back to vix_only", mode)
    trigger = (vix > config.vix_threshold).astype(bool).fillna(False)
    cash_w = (trigger.astype(float) * beta_pos).clip(0.0, 1.0)
    return cash_w, trigger


def _apply_cash_buffer_overlay(
    equity_series: pd.Series,
    spy_prices: pd.Series,
    vix: Optional[pd.Series],
    config: BacktestConfig,
    recovery_windows: Optional[list] = None,
) -> pd.Series:
    """V3 cash-buffer overlay (exp136/exp138).

    On days where VIX > config.vix_threshold, reallocate cash_w = clip(beta, 0, 1)
    of the portfolio's daily return into a BIL (1-3mo T-bill ETF) return; remaining
    (1 - cash_w) stays in the strategy. Long-side slippage charged on every
    trigger transition. Returns the reconstituted equity curve (same index/start
    value).

    If VIX or BIL data unavailable, returns equity_series unchanged with a warn.
    """
    if vix is None or vix.dropna().empty:
        logger.warning("cash_buffer_enabled but VIX unavailable — overlay skipped")
        return equity_series
    eq_ret = equity_series.pct_change().fillna(0.0)
    spy_ret = spy_prices.pct_change().fillna(0.0)
    spy_ret = spy_ret.reindex(eq_ret.index).fillna(0.0)

    # ── T1.1 (STRATEGY_AUDIT_2026-06-11): overlay signal lag ──────────────────
    # Every overlay decision series is computed from day-t signals, then shifted
    # by `lag` days at the single choke point where it touches day-t returns, so
    # decisions use only information available at close t-lag. lag=0 is an exact
    # identity (legacy look-ahead behavior preserved bit-for-bit).
    lag = int(getattr(config, "overlay_signal_lag_days", 1))

    def _lag_bool(s: pd.Series) -> pd.Series:
        if lag <= 0:
            return s
        return s.shift(lag).fillna(False).astype(bool)

    def _lag_float(s: pd.Series, fill: float) -> pd.Series:
        if lag <= 0:
            return s
        return s.shift(lag).fillna(fill)

    # Fetch BIL daily return (with retry); if unavailable, fall back to flat 2% annual
    bil_ret = _fetch_bil_with_retry(eq_ret.index[0], eq_ret.index[-1])
    if bil_ret is None or bil_ret.empty:
        if getattr(config, "strict_data", False):
            raise RuntimeError("strict_data: BIL fetch failed in cash-buffer overlay")
        annual_yield = 0.02
        daily_yield = annual_yield / TRADING_DAYS_PER_YEAR
        bil_ret = pd.Series(daily_yield, index=eq_ret.index)
        logger.warning("BIL unavailable — using flat %.2f%% annual yield proxy", annual_yield * 100)
    else:
        bil_ret = bil_ret.reindex(eq_ret.index).fillna(0.0)

    # Rolling beta (portfolio vs SPY) over window
    window = max(20, int(config.cash_buffer_beta_window))
    cov = eq_ret.rolling(window).cov(spy_ret)
    var = spy_ret.rolling(window).var()
    beta = (cov / var).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-2.0, 3.0)

    vix_aligned = vix.reindex(eq_ret.index).ffill()

    cash_w, trigger = _compute_cash_buffer_weights(vix_aligned, beta, config)

    # exp195: recovery wins the tension — force cash sleeve to 0% on recovery days.
    if getattr(config, "recovery_override_cash_buffer", False) and recovery_windows:
        rec_mask = pd.Series(False, index=cash_w.index)
        for w_start, w_end in recovery_windows:
            rec_mask |= (cash_w.index >= pd.Timestamp(w_start)) & (cash_w.index <= pd.Timestamp(w_end))
        cash_w = cash_w.mask(rec_mask, 0.0)
        trigger = trigger & (~rec_mask)

    # exp_v7: cash-band suppression during strong-trend periods.
    # When trend_override is active (SPY > MA% above 252d MA AND VIX < vix_max),
    # multiply mid/high bands by (1 - suppress). The >=22 crash band is never touched.
    suppress = getattr(config, "trend_override_cash_band_suppress", 0.0)
    if suppress > 0.0 and getattr(config, "trend_override_enabled", False):
        spy_aligned = spy_prices.reindex(cash_w.index).ffill()
        spy_252ma = spy_aligned.rolling(252, min_periods=252).mean()
        spy_above = (spy_aligned / spy_252ma - 1.0).fillna(0.0)
        trend_active = (
            (spy_above >= config.trend_override_spy_ma_pct)
            & (vix_aligned < config.trend_override_vix_max)
            & (vix_aligned < 22.0)   # never suppress the >=22 crash band
        )
        suppress_mult = 1.0 - suppress * trend_active.astype(float)
        cash_w = (cash_w * suppress_mult).clip(0.0, 1.0)

    # T1.1: lag the finalized cash-buffer decision before it touches day-t returns.
    cash_w = _lag_float(cash_w, 0.0)
    trigger = _lag_bool(trigger)
    equity_w = 1.0 - cash_w

    # ── exp_v10: leveraged ETF sleeve ────────────────────────────────────────
    # When enabled and VIX < vix_max, replace sleeve_pct of the equity return
    # with actual SSO/QLD returns minus daily decay drag. Days pre-inception
    # (no SSO/QLD data) fall back to unleveraged (sleeve_pct=0 for that day).
    eq_ret_effective = eq_ret.copy()
    # T1.2: portfolio-level effective leveraged-ETF weight series (sum over bands in
    # banded mode). Drives turnover-based slippage below. Stays all-zero when the
    # leveraged sleeve is disabled (then only cash-buffer turnover is charged).
    lev_weight_total = pd.Series(0.0, index=eq_ret.index)
    if getattr(config, "leveraged_etf_enabled", False):
        decay_drag = float(getattr(config, "leveraged_etf_decay_bps_per_day", 5.0)) / 10_000.0
        banded = bool(getattr(config, "leveraged_etf_banded_enabled", False))

        # ── exp_v13: VIX velocity gate ─────────────────────────────────────
        # When enabled, compute a boolean Series velocity_ok where True means
        # VIX is stable or falling (safe to lever). False masks out leverage
        # even when VIX < vix_max, falling back to V5 unleveraged return.
        velocity_gate = bool(getattr(config, "vix_velocity_gate_enabled", False))
        velocity_ok = pd.Series(True, index=vix_aligned.index)
        if velocity_gate:
            vix_vel_mode = str(getattr(config, "vix_velocity_mode", "lookback"))
            vix_vel_lookback = int(getattr(config, "vix_velocity_lookback_days", 3))
            vix_vel_max_rise = float(getattr(config, "vix_velocity_max_rise_per_day", 2.0))
            # vix_max used for the velocity gate; in banded mode we use the widest band ceiling
            if banded:
                vel_vix_ceiling = float(getattr(config, "leveraged_etf_band3_vix_max", 18.0))
            else:
                vel_vix_ceiling = float(getattr(config, "leveraged_etf_vix_max", 18.0))

            if vix_vel_mode == "lookback":
                # All of the past N days must also be below the relevant vix_max.
                # rolling(N+1).min() gives the min over [t-N .. t]; all below ceiling
                # means the rolling min is also below ceiling.
                rolling_min = vix_aligned.rolling(window=vix_vel_lookback + 1, min_periods=vix_vel_lookback + 1).min()
                velocity_ok = rolling_min < vel_vix_ceiling
                velocity_ok = velocity_ok.fillna(False)
            else:
                # max_rise mode: avg VIX change per day over lookback must be < threshold
                vix_change_per_day = (vix_aligned - vix_aligned.shift(vix_vel_lookback)) / vix_vel_lookback
                velocity_ok = vix_change_per_day < vix_vel_max_rise
                velocity_ok = velocity_ok.fillna(False)

            # ── exp_v16: multi-timeframe velocity gate (AND logic) ──────────────
            # Optionally require a second (longer) lookback to also pass the same
            # max_rise threshold. Both primary AND secondary must be True to lever.
            if bool(getattr(config, "vix_velocity_multi_timeframe_enabled", False)) and vix_vel_mode == "max_rise":
                sec_lookback = int(getattr(config, "vix_velocity_secondary_lookback_days", 10))
                vix_change_secondary = (vix_aligned - vix_aligned.shift(sec_lookback)) / sec_lookback
                velocity_ok_secondary = vix_change_secondary < vix_vel_max_rise
                velocity_ok_secondary = velocity_ok_secondary.fillna(False)
                velocity_ok = velocity_ok & velocity_ok_secondary

        # ── exp_v17: VVIX (vol-of-vol) gate ───────────────────────────────────
        # VVIX available from 2007-03-26; pre-inception dates default to allowed
        # (gate is skipped) so 30yr backtests degrade gracefully to V10 behavior.
        if bool(getattr(config, "vvix_gate_enabled", False)):
            vvix_max_lvl  = float(getattr(config, "vvix_max", 110.0))
            vvix_vel_rise = float(getattr(config, "vvix_velocity_max_rise_per_day", 3.0))
            vvix_vel_lb   = int(getattr(config, "vvix_velocity_lookback_days", 3))
            vvix_raw = _fetch_vvix_with_retry(eq_ret.index[0], eq_ret.index[-1])
            if vvix_raw is not None and not vvix_raw.empty:
                eq_idx_tz_free = (
                    pd.DatetimeIndex(eq_ret.index.date)
                    if eq_ret.index.tz is not None
                    else eq_ret.index
                )
                vvix_aligned = vvix_raw.reindex(eq_idx_tz_free).ffill()
                vvix_aligned.index = eq_ret.index
                # Level check: VVIX must be below vvix_max
                vvix_level_ok = vvix_aligned < vvix_max_lvl
                # Velocity check: avg VVIX rise/day over lookback
                vvix_change = (vvix_aligned - vvix_aligned.shift(vvix_vel_lb)) / vvix_vel_lb
                vvix_vel_ok = vvix_change < vvix_vel_rise
                # On pre-inception dates (NaN after reindex): allow leverage (graceful fallback)
                vvix_gate_ok = (vvix_level_ok & vvix_vel_ok).fillna(True)
                velocity_ok = velocity_ok & vvix_gate_ok
            elif getattr(config, "strict_data", False):
                raise RuntimeError("strict_data: VVIX fetch failed for vvix_gate")
            # If VVIX data is None (fetch failure), silently skip gate → V10 behavior

        # ── exp_v18: CBOE SKEW gate — options tail-risk positioning ──────────
        # SKEW measures OTM put premium vs ATM. Elevated SKEW means traders are
        # paying up for downside protection (bearish positioning). Available 1990+.
        # Pre-inception fallback: gate skipped → V11 behavior.
        if bool(getattr(config, "skew_gate_enabled", False)):
            skew_max_lvl  = float(getattr(config, "skew_max", 130.0))
            skew_vel_rise = float(getattr(config, "skew_velocity_max_rise_per_day", 0.5))
            skew_vel_lb   = int(getattr(config, "skew_velocity_lookback_days", 3))
            skew_raw = _fetch_skew_with_retry(eq_ret.index[0], eq_ret.index[-1])
            if skew_raw is not None and not skew_raw.empty:
                eq_idx_tz_free = (
                    pd.DatetimeIndex(eq_ret.index.date)
                    if eq_ret.index.tz is not None
                    else eq_ret.index
                )
                skew_aligned = skew_raw.reindex(eq_idx_tz_free).ffill()
                skew_aligned.index = eq_ret.index
                # Level check: SKEW must be below skew_max
                skew_level_ok = skew_aligned < skew_max_lvl
                # Velocity check: avg SKEW rise/day over lookback
                skew_change = (skew_aligned - skew_aligned.shift(skew_vel_lb)) / skew_vel_lb
                skew_vel_ok = skew_change < skew_vel_rise
                # Pre-inception NaN: allow leverage (graceful fallback)
                skew_gate_ok = (skew_level_ok & skew_vel_ok).fillna(True)
                velocity_ok = velocity_ok & skew_gate_ok
            elif getattr(config, "strict_data", False):
                raise RuntimeError("strict_data: SKEW fetch failed for skew_gate")
            # If SKEW data is None (fetch failure), silently skip gate → V11 behavior

        # ── exp_v19: yield-curve gate (T10Y2Y) — macro recession warning ──────
        # T10Y2Y (10yr-2yr spread) inverts before every US recession.
        # When smoothed spread <= yield_curve_min_spread: no leverage → V5 fallback.
        # T10Y2Y starts 1976; pre-1976 dates use V11 behavior (gate skipped).
        if bool(getattr(config, "yield_curve_gate_enabled", False)):
            yc_min   = float(getattr(config, "yield_curve_min_spread", -0.5))
            yc_smooth = int(getattr(config, "yield_curve_smoothing_days", 5))
            yc_raw = _fetch_t10y2y_with_retry(eq_ret.index[0], eq_ret.index[-1])
            if yc_raw is not None and not yc_raw.empty:
                eq_idx_tz_free = (
                    pd.DatetimeIndex(eq_ret.index.date)
                    if eq_ret.index.tz is not None
                    else eq_ret.index
                )
                yc_aligned = yc_raw.reindex(eq_idx_tz_free).ffill()
                yc_aligned.index = eq_ret.index
                if yc_smooth > 1:
                    yc_smoothed = yc_aligned.rolling(window=yc_smooth, min_periods=1).mean()
                else:
                    yc_smoothed = yc_aligned
                # Allow leverage only when spread is sufficiently positive
                yc_gate_ok = (yc_smoothed > yc_min).fillna(True)
                velocity_ok = velocity_ok & yc_gate_ok
            elif getattr(config, "strict_data", False):
                raise RuntimeError("strict_data: T10Y2Y fetch failed for yield_curve_gate")
            # If T10Y2Y fetch fails, silently skip gate → V11 behavior

        # ── exp_v20: credit-spread gate (BAA10Y) — corporate credit stress warning ──
        # BAA10Y = Moody's BAA corporate yield - 10Y Treasury (FRED, data from 1953).
        # Wide spread signals credit stress even when VIX is low (leads equity by weeks).
        # When smoothed BAA10Y >= credit_spread_max: no leverage → V5 fallback.
        # Pre-1953 fallback: gate skipped (V19/V11 behavior).
        if bool(getattr(config, "credit_spread_gate_enabled", False)):
            cs_max    = float(getattr(config, "credit_spread_max", 3.5))
            cs_smooth = int(getattr(config, "credit_spread_smoothing_days", 5))
            cs_raw = _fetch_baa10y_with_retry(eq_ret.index[0], eq_ret.index[-1])
            if cs_raw is not None and not cs_raw.empty:
                eq_idx_tz_free_cs = (
                    pd.DatetimeIndex(eq_ret.index.date)
                    if eq_ret.index.tz is not None
                    else eq_ret.index
                )
                cs_aligned = cs_raw.reindex(eq_idx_tz_free_cs).ffill()
                cs_aligned.index = eq_ret.index
                if cs_smooth > 1:
                    cs_smoothed = cs_aligned.rolling(window=cs_smooth, min_periods=1).mean()
                else:
                    cs_smoothed = cs_aligned
                # Allow leverage only when credit spread is below threshold
                cs_gate_ok = (cs_smoothed < cs_max).fillna(True)
                velocity_ok = velocity_ok & cs_gate_ok
            elif getattr(config, "strict_data", False):
                raise RuntimeError("strict_data: BAA10Y fetch failed for credit_spread_gate")
            # If BAA10Y fetch fails, silently skip gate → V19 behavior

        if banded:
            # ── exp_v12: multi-ETF VIX-banded basket ──────────────────────────
            # Pre-fetch all three band ETFs, then apply them per-day using VIX masks.
            bands = [
                (
                    str(getattr(config, "leveraged_etf_band1_ticker", "TQQQ")),
                    float(getattr(config, "leveraged_etf_band1_vix_max", 12.0)),
                    float(getattr(config, "leveraged_etf_band1_sleeve", 0.55)),
                    None,    # lower bound: 0 (implied)
                ),
                (
                    str(getattr(config, "leveraged_etf_band2_ticker", "UPRO")),
                    float(getattr(config, "leveraged_etf_band2_vix_max", 15.0)),
                    float(getattr(config, "leveraged_etf_band2_sleeve", 0.55)),
                    float(getattr(config, "leveraged_etf_band1_vix_max", 12.0)),  # lower = band1 ceiling
                ),
                (
                    str(getattr(config, "leveraged_etf_band3_ticker", "SSO")),
                    float(getattr(config, "leveraged_etf_band3_vix_max", 18.0)),
                    float(getattr(config, "leveraged_etf_band3_sleeve", 0.50)),
                    float(getattr(config, "leveraged_etf_band2_vix_max", 15.0)),  # lower = band2 ceiling
                ),
            ]

            eq_idx_tz_free = (
                pd.DatetimeIndex(eq_ret.index.date)
                if eq_ret.index.tz is not None
                else eq_ret.index
            )

            # Cache fetched returns keyed by ticker to avoid duplicate fetches
            band_ret_cache: dict[str, pd.Series] = {}
            for ticker_b, vix_ceil, sleeve_b, vix_floor in bands:
                if sleeve_b <= 0.0:
                    continue
                if ticker_b not in band_ret_cache:
                    ret_b = _fetch_leveraged_etf_with_retry(ticker_b, eq_ret.index[0], eq_ret.index[-1])
                    band_ret_cache[ticker_b] = ret_b
                else:
                    ret_b = band_ret_cache[ticker_b]

                if ret_b is None or ret_b.empty:
                    if getattr(config, "strict_data", False):
                        raise RuntimeError(f"strict_data: leveraged ETF {ticker_b} fetch failed (banded)")
                    logger.warning("leveraged_etf_banded: %s data unavailable — band skipped", ticker_b)
                    continue

                ret_b_aligned = ret_b.reindex(eq_idx_tz_free).fillna(0.0)
                ret_b_aligned.index = eq_ret.index

                # Build VIX mask for this band: [vix_floor, vix_ceil) with data present
                above_floor = (vix_aligned >= vix_floor) if vix_floor is not None else pd.Series(True, index=vix_aligned.index)
                band_mask = above_floor & (vix_aligned < vix_ceil) & ret_b_aligned.ne(0.0) & velocity_ok
                band_mask = _lag_bool(band_mask)   # T1.1: decide at close t-lag, hold day t

                eff_b = (1.0 - sleeve_b) * eq_ret + sleeve_b * (ret_b_aligned - decay_drag)
                eq_ret_effective = eq_ret_effective.where(~band_mask, eff_b)
                # T1.2: portfolio-level leveraged-ETF weight contributed by this band
                lev_weight_total = lev_weight_total + equity_w * band_mask.astype(float) * sleeve_b

        else:
            # ── Single-ticker mode (V6/V7 back-compat) ────────────────────────
            sleeve_pct = float(getattr(config, "leveraged_etf_sleeve_pct", 0.0))
            lev_vix_max = float(getattr(config, "leveraged_etf_vix_max", 14.0))
            lev_ticker = str(getattr(config, "leveraged_etf_ticker", "SSO"))
            if sleeve_pct > 0.0:
                lev_ret = _fetch_leveraged_etf_with_retry(lev_ticker, eq_ret.index[0], eq_ret.index[-1])
                if lev_ret is not None and not lev_ret.empty:
                    # eq_ret.index may be tz-aware (America/New_York from yfinance); lev_ret
                    # is tz-naive (loaded from parquet). tz_convert(None) would shift to UTC
                    # (midnight NY → 4am UTC), breaking alignment. Use .date to extract the
                    # calendar date and rebuild a tz-naive midnight index instead.
                    eq_idx_tz_free = (
                        pd.DatetimeIndex(eq_ret.index.date)
                        if eq_ret.index.tz is not None
                        else eq_ret.index
                    )
                    lev_ret_aligned = lev_ret.reindex(eq_idx_tz_free).fillna(0.0)
                    lev_ret_aligned.index = eq_ret.index

                    # ── exp_v21B: TQQQ momentum gate ──────────────────────────
                    # Block leverage when TQQQ is below its own MA (trend-fighting prevention).
                    # Reconstruct TQQQ price index from daily returns, compute rolling MA,
                    # require price >= MA * (1 + min_above_pct). Pre-warmup NaN → allow.
                    if bool(getattr(config, "tqqq_momentum_gate_enabled", False)):
                        tqqq_ma_win = int(getattr(config, "tqqq_momentum_ma_window", 50))
                        tqqq_min_pct = float(getattr(config, "tqqq_momentum_min_above_pct", -0.05))
                        tqqq_price_idx = (1.0 + lev_ret_aligned).cumprod()
                        tqqq_rolling_ma = tqqq_price_idx.rolling(
                            window=tqqq_ma_win, min_periods=tqqq_ma_win
                        ).mean()
                        tqqq_mom_ok = tqqq_price_idx >= tqqq_rolling_ma * (1.0 + tqqq_min_pct)
                        tqqq_mom_ok = tqqq_mom_ok.fillna(True)  # pre-warmup: allow
                        velocity_ok = velocity_ok & tqqq_mom_ok

                    # ── exp_v21A/V23: position recent-loss sleeve scaling ─────
                    # V21A: 1d gate (V14 default). V23 stacks 3d/5d gates on top.
                    # When any/all enabled gates trigger, sleeve is scaled by rl_scale.
                    # Uses rolling product of (1+ret). Pre-warmup NaN → no trigger.
                    position_loss_scale = pd.Series(1.0, index=lev_ret_aligned.index)
                    if bool(getattr(config, "position_recent_loss_gate_enabled", False)):
                        rl_lookback = int(getattr(config, "position_recent_loss_lookback_days", 3))
                        rl_threshold = float(getattr(config, "position_recent_loss_threshold", -0.03))
                        rl_scale = float(getattr(config, "position_recent_loss_scale", 0.5))
                        stack_mode = str(getattr(config, "position_filter_stack_mode", "any"))

                        def _cumret_gate(lookback: int, threshold: float) -> pd.Series:
                            cr = (1.0 + lev_ret_aligned).rolling(
                                window=lookback, min_periods=lookback
                            ).apply(lambda x: float(np.prod(x)) - 1.0, raw=True)
                            return (cr < threshold).fillna(False)

                        triggered = _cumret_gate(rl_lookback, rl_threshold)

                        # V23 extended gates
                        if bool(getattr(config, "position_filter_3d_enabled", False)):
                            t3 = _cumret_gate(3, float(getattr(config, "position_filter_3d_threshold", -0.04)))
                            if stack_mode == "all":
                                triggered = triggered & t3
                            else:
                                triggered = triggered | t3

                        if bool(getattr(config, "position_filter_5d_enabled", False)):
                            t5 = _cumret_gate(5, float(getattr(config, "position_filter_5d_threshold", -0.05)))
                            if stack_mode == "all":
                                triggered = triggered & t5
                            else:
                                triggered = triggered | t5

                        position_loss_scale = triggered.map(
                            lambda b: rl_scale if b else 1.0
                        ).fillna(1.0)

                    vix_mask = (vix_aligned < lev_vix_max) & lev_ret_aligned.ne(0.0) & velocity_ok

                    # ── exp_v15: adaptive sleeve sizing ───────────────────────
                    # Build the (unlagged) effective sleeve size series, then lag the
                    # leverage decision (mask + sized sleeve) once before it touches
                    # day-t returns. Lagging the product is equivalent to lagging
                    # adaptive_sleeve and position_loss_scale separately (same shift).
                    adaptive = bool(getattr(config, "adaptive_sleeve_enabled", False))
                    if adaptive and velocity_gate:
                        vel_floor   = float(getattr(config, "adaptive_sleeve_velocity_floor", 0.0))
                        vel_ceiling = float(getattr(config, "adaptive_sleeve_velocity_ceiling", 0.5))
                        slv_min     = float(getattr(config, "adaptive_sleeve_min", 0.50))
                        slv_max     = float(getattr(config, "adaptive_sleeve_max", 0.70))
                        # velocity series already computed above for max_rise mode
                        vix_change_per_day = (vix_aligned - vix_aligned.shift(vix_vel_lookback)) / vix_vel_lookback
                        vel_clamped = vix_change_per_day.clip(lower=vel_floor, upper=vel_ceiling)
                        span = max(vel_ceiling - vel_floor, 1e-9)
                        t_series = (vel_clamped - vel_floor) / span
                        adaptive_sleeve = slv_max - t_series * (slv_max - slv_min)
                        # Apply V21A position-loss scale to adaptive sleeve
                        sleeve_series = adaptive_sleeve * position_loss_scale
                    else:
                        # On VIX<vix_max days with available data (and velocity OK): blend equity and leveraged ETF
                        # On pre-inception, VIX≥vix_max, or velocity-gate-blocked days: eq_ret unchanged
                        sleeve_series = sleeve_pct * position_loss_scale

                    # T1.1: lag the leverage decision; fill leading NaNs with no-leverage.
                    vix_mask_l = _lag_bool(vix_mask)
                    sleeve_series_l = _lag_float(sleeve_series, 0.0)
                    eff = (1.0 - sleeve_series_l) * eq_ret + sleeve_series_l * (lev_ret_aligned - decay_drag)
                    eq_ret_effective = eq_ret_effective.where(~vix_mask_l, eff)
                    # T1.2: portfolio-level effective leveraged-ETF weight
                    lev_weight_total = equity_w * vix_mask_l.astype(float) * sleeve_series_l
                else:
                    if getattr(config, "strict_data", False):
                        raise RuntimeError(f"strict_data: leveraged ETF {lev_ticker} fetch failed")
                    logger.warning("leveraged_etf_enabled=True but %s data unavailable — sleeve skipped", lev_ticker)

    new_ret = equity_w * eq_ret_effective + cash_w * bil_ret

    # ── T1.2 (STRATEGY_AUDIT_2026-06-11): turnover-based transaction costs ─────
    # The legacy charge hit only cash-buffer trigger transitions, leaving the
    # leveraged sleeve (VIX/velocity/VVIX flips + continuous adaptive resizing +
    # the ~36%-of-days position-loss gate) entirely costless. Charge slippage on
    # the daily change in BOTH the effective leveraged-ETF weight and the cash
    # weight. lev_weight_total / cash_w are already lagged (held weights on day t).
    slip = float(config.slippage_bps_per_side) / 10000.0
    lev_turnover = lev_weight_total.diff().abs().fillna(0.0)
    cash_turnover = cash_w.diff().abs().fillna(0.0)
    new_ret = new_ret - (lev_turnover + cash_turnover) * slip

    start_val = float(equity_series.iloc[0])
    nav = (1.0 + new_ret).cumprod() * start_val
    nav.iloc[0] = start_val
    return nav


def _fetch_bil_with_retry(start, end) -> Optional[pd.Series]:
    """Fetch BIL daily total return with exponential-backoff retry. None on failure."""
    import time
    try:
        import yfinance as yf
    except ImportError:
        return None
    start_str = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_str = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for delay in (0, 30, 60):
        if delay:
            time.sleep(delay)
        try:
            df = yf.download("BIL", start=start_str, end=end_str,
                             auto_adjust=True, progress=False)
            if df is None or df.empty:
                continue
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            ret = close.pct_change().dropna()
            # Strip tz to match strategy index
            try:
                ret.index = ret.index.tz_localize(None)
            except (AttributeError, TypeError):
                pass
            return ret
        except Exception as e:
            logger.debug("BIL fetch attempt failed (delay=%ds): %s", delay, e)
    return None


def _fetch_leveraged_etf_with_retry(ticker: str, start, end) -> Optional[pd.Series]:
    """Fetch leveraged ETF (SSO/QLD) daily total returns with retry. None on failure.

    SSO and QLD both incepted ~2006-06-21. For dates before inception the caller
    should treat missing rows as sleeve_pct=0 (unleveraged fallback).
    Cached to output/<ticker>_lev_etf_history.parquet to avoid re-fetching.
    """
    import time
    cache = Path(__file__).parent / "output" / f"{ticker.lower()}_lev_etf_history.parquet"
    full: Optional[pd.Series] = None
    if cache.exists():
        try:
            full = pd.read_parquet(cache).iloc[:, 0]
            full.index = pd.DatetimeIndex(full.index)
            try:
                full.index = full.index.tz_localize(None)
            except (AttributeError, TypeError):
                pass
        except Exception:
            full = None
    if full is None or full.empty:
        try:
            import yfinance as yf
        except ImportError:
            return None
        for delay in (0, 30, 60):
            if delay:
                time.sleep(delay)
            try:
                df = yf.download(ticker, start="2006-01-01", end="2026-12-31",
                                 auto_adjust=True, progress=False)
                if df is None or df.empty:
                    continue
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                try:
                    close.index = close.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                full = close.pct_change().dropna()
                full = full.sort_index()
                try:
                    full.to_frame(ticker).to_parquet(cache)
                except Exception:
                    pass
                break
            except Exception as e:
                logger.debug("Leveraged ETF %s fetch attempt failed (delay=%ds): %s", ticker, delay, e)
        if full is None or full.empty:
            return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    try:
        start_ts = start_ts.tz_localize(None)
        end_ts = end_ts.tz_localize(None)
    except (AttributeError, TypeError):
        pass
    sub = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    return sub if not sub.empty else None


def _fetch_vvix_with_retry(start, end) -> Optional[pd.Series]:
    """Fetch ^VVIX daily close levels with retry. None on failure or pre-inception dates.

    VVIX incepted 2007-03-26. Returns None for date ranges before inception.
    Cached to output/vvix_history.parquet.
    """
    import time
    VVIX_INCEPTION = pd.Timestamp("2007-03-26")
    cache = Path(__file__).parent / "output" / "vvix_history.parquet"
    full: Optional[pd.Series] = None
    if cache.exists():
        try:
            full = pd.read_parquet(cache).iloc[:, 0]
            full.index = pd.DatetimeIndex(full.index)
            try:
                full.index = full.index.tz_localize(None)
            except (AttributeError, TypeError):
                pass
        except Exception:
            full = None
    if full is None or full.empty:
        try:
            import yfinance as yf
        except ImportError:
            return None
        for delay in (0, 30, 60):
            if delay:
                time.sleep(delay)
            try:
                df = yf.download("^VVIX", start="2007-01-01", end="2026-12-31",
                                 auto_adjust=True, progress=False)
                if df is None or df.empty:
                    continue
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                try:
                    close.index = close.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                full = close.dropna().sort_index()
                try:
                    full.to_frame("vvix").to_parquet(cache)
                except Exception:
                    pass
                break
            except Exception as e:
                logger.debug("VVIX fetch attempt failed (delay=%ds): %s", delay, e)
        if full is None or full.empty:
            return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    # Strip timezone before comparisons (full.index is tz-naive after parquet round-trip)
    try:
        start_ts = start_ts.tz_localize(None)
    except TypeError:
        start_ts = start_ts.tz_convert(None)
    except AttributeError:
        pass
    try:
        end_ts = end_ts.tz_localize(None)
    except TypeError:
        end_ts = end_ts.tz_convert(None)
    except AttributeError:
        pass
    # Return None if backtest range predates VVIX inception
    if end_ts < VVIX_INCEPTION:
        return None
    sub = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    return sub if not sub.empty else None


def _fetch_skew_with_retry(start, end) -> Optional[pd.Series]:
    """Fetch ^SKEW daily close levels with retry. None on failure.

    SKEW available from 1990-01-02 (full backtest window coverage).
    Cached to output/skew_history.parquet.
    """
    import time
    cache = Path(__file__).parent / "output" / "skew_history.parquet"
    full: Optional[pd.Series] = None
    if cache.exists():
        try:
            full = pd.read_parquet(cache).iloc[:, 0]
            full.index = pd.DatetimeIndex(full.index)
            try:
                full.index = full.index.tz_localize(None)
            except (AttributeError, TypeError):
                pass
        except Exception:
            full = None
    if full is None or full.empty:
        try:
            import yfinance as yf
        except ImportError:
            return None
        for delay in (0, 30, 60):
            if delay:
                time.sleep(delay)
            try:
                df = yf.download("^SKEW", start="1990-01-01", end="2027-12-31",
                                 auto_adjust=True, progress=False)
                if df is None or df.empty:
                    continue
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                try:
                    close.index = close.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                full = close.dropna().sort_index()
                try:
                    full.to_frame("skew").to_parquet(cache)
                except Exception:
                    pass
                break
            except Exception as e:
                logger.debug("SKEW fetch attempt failed (delay=%ds): %s", delay, e)
        if full is None or full.empty:
            return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    try:
        start_ts = start_ts.tz_localize(None)
    except TypeError:
        start_ts = start_ts.tz_convert(None)
    except AttributeError:
        pass
    try:
        end_ts = end_ts.tz_localize(None)
    except TypeError:
        end_ts = end_ts.tz_convert(None)
    except AttributeError:
        pass
    sub = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    return sub if not sub.empty else None


def _fetch_t10y2y_with_retry(start, end) -> Optional[pd.Series]:
    """Fetch T10Y2Y (10yr-2yr Treasury spread) with cache. None on failure.

    Primary: yfinance — compute T10Y2Y ≈ ^TNX − (0.6×^IRX + 0.4×^FVX).
      ^TNX=10yr, ^IRX=13wk, ^FVX=5yr; linear interpolation to approximate 2yr yield.
      yfinance coverage: 1993-01-04 onward. Values in percentage points (e.g. 0.6 = 60bps).
    Fallback: FRED fredgraph.csv?id=T10Y2Y (may be rate-limited).
    Cached to output/fred_cache_t10y2y.parquet (24h TTL).
    Pre-1993 date ranges fall back silently (gate skipped in caller).
    """
    import time as _time
    T10Y2Y_INCEPTION = pd.Timestamp("1993-01-04")
    cache = Path(__file__).parent / "output" / "fred_cache_t10y2y.parquet"
    CACHE_TTL_HOURS = 24
    full: Optional[pd.Series] = None
    if cache.exists():
        age_hours = (_time.time() - cache.stat().st_mtime) / 3600
        if age_hours < CACHE_TTL_HOURS:
            try:
                full = pd.read_parquet(cache).iloc[:, 0]
                full.index = pd.DatetimeIndex(full.index)
                try:
                    full.index = full.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
            except Exception:
                full = None
    if full is None or full.empty:
        # Primary: compute from yfinance Treasury yield tickers
        try:
            import yfinance as yf
            _yf_fetch = getattr(yf, "download", None)
            if _yf_fetch is not None:
                tnx = _yf_fetch("^TNX", start="1993-01-01", end="2027-12-31", auto_adjust=True)
                irx = _yf_fetch("^IRX", start="1993-01-01", end="2027-12-31", auto_adjust=True)
                fvx = _yf_fetch("^FVX", start="1993-01-01", end="2027-12-31", auto_adjust=True)
                if tnx is not None and not tnx.empty:
                    def _extract(df):
                        s = df["Close"]
                        if isinstance(s, pd.DataFrame):
                            s = s.iloc[:, 0]
                        try:
                            s.index = s.index.tz_localize(None)
                        except (AttributeError, TypeError):
                            pass
                        return s.dropna().sort_index()
                    tnx_s = _extract(tnx)
                    irx_s = _extract(irx)
                    fvx_s = _extract(fvx)
                    # Align to common index
                    common_idx = tnx_s.index.intersection(irx_s.index).intersection(fvx_s.index)
                    if len(common_idx) > 0:
                        # 2yr ≈ 0.6 × 3mo + 0.4 × 5yr (linear interpolation on maturity)
                        y2_approx = 0.6 * irx_s.loc[common_idx] + 0.4 * fvx_s.loc[common_idx]
                        full = (tnx_s.loc[common_idx] - y2_approx).rename("t10y2y")
                        try:
                            full.to_frame("t10y2y").to_parquet(cache)
                        except Exception:
                            pass
        except Exception as e:
            logger.debug("T10Y2Y yfinance compute failed: %s", e)
    if full is None or full.empty:
        # Fallback: FRED CSV endpoint
        try:
            import requests
            from io import StringIO
        except ImportError:
            return None
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y2Y"
        for delay in (0, 30, 60):
            if delay:
                _time.sleep(delay)
            try:
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                raw = pd.read_csv(StringIO(resp.text))
                date_col = next((c for c in raw.columns if "date" in c.lower()), None)
                if not date_col:
                    continue
                raw[date_col] = pd.to_datetime(raw[date_col])
                raw = raw.set_index(date_col).replace(".", np.nan)
                raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
                full = raw.iloc[:, 0].sort_index()
                try:
                    full.index = full.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                try:
                    full.to_frame("t10y2y").to_parquet(cache)
                except Exception:
                    pass
                break
            except Exception as e:
                logger.debug("T10Y2Y FRED fetch attempt failed (delay=%ds): %s", delay, e)
    if full is None or full.empty:
        return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    try:
        start_ts = start_ts.tz_localize(None)
    except TypeError:
        start_ts = start_ts.tz_convert(None)
    except AttributeError:
        pass
    try:
        end_ts = end_ts.tz_localize(None)
    except TypeError:
        end_ts = end_ts.tz_convert(None)
    except AttributeError:
        pass
    if end_ts < T10Y2Y_INCEPTION:
        return None
    sub = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    return sub if not sub.empty else None


def _fetch_baa10y_with_retry(start, end) -> Optional[pd.Series]:
    """Fetch BAA10Y (IG corporate credit spread proxy) in percentage points.

    Primary: FRED BAA10Y (Moody's BAA yield - 10Y Treasury), available 1953+.
    Fallback: LQD/IEF yfinance ETF-based proxy when FRED is unreachable.
      - LQD = iShares IG Corporate Bond ETF (inception 2002-07-26)
      - IEF = iShares 7-10yr Treasury Bond ETF (inception 2002-07-26)
      - Proxy = duration-adjusted 252d return differential, scaled to spread-like units
      - Pre-2002 fallback: gate silently skipped in caller
    Cached to output/fred_cache_baa10y.parquet (24h TTL).
    """
    import time as _time
    PROXY_INCEPTION = pd.Timestamp("2002-07-26")  # LQD/IEF inception
    cache = Path(__file__).parent / "output" / "fred_cache_baa10y.parquet"
    CACHE_TTL_HOURS = 24
    full: Optional[pd.Series] = None
    if cache.exists():
        age_hours = (_time.time() - cache.stat().st_mtime) / 3600
        if age_hours < CACHE_TTL_HOURS:
            try:
                full = pd.read_parquet(cache).iloc[:, 0]
                full.index = pd.DatetimeIndex(full.index)
                try:
                    full.index = full.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
            except Exception:
                full = None
    if full is None or full.empty:
        # Primary: FRED BAA10Y CSV (fastest, most accurate, 1953+)
        try:
            import requests
            from io import StringIO
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y"
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            raw = pd.read_csv(StringIO(resp.text))
            date_col = next((c for c in raw.columns if "date" in c.lower()), None)
            if date_col:
                raw[date_col] = pd.to_datetime(raw[date_col])
                raw = raw.set_index(date_col).replace(".", np.nan)
                raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
                full = raw.iloc[:, 0].sort_index()
                try:
                    full.index = full.index.tz_localize(None)
                except (AttributeError, TypeError):
                    pass
                try:
                    full.to_frame("baa10y").to_parquet(cache)
                except Exception:
                    pass
        except Exception as e:
            logger.debug("BAA10Y FRED fetch failed, trying yfinance proxy: %s", e)
    if full is None or full.empty:
        # Fallback: LQD/IEF duration-adjusted return differential (yfinance, 2002+)
        # Proxy formula: (IEF_252d_return - LQD_252d_return) * 100 / LQD_duration + base
        # LQD effective duration ≈ 8.5yr; 1pp credit spread widening → -8.5% LQD relative price drop
        # Proxy is anchored to typical BAA10Y base level (~1.5pp) to keep units comparable.
        try:
            import yfinance as yf
            _yf_dl = getattr(yf, "download", None)
            if _yf_dl is not None:
                lqd_raw = _yf_dl("LQD", start="2002-01-01", end="2027-12-31", auto_adjust=True)
                ief_raw = _yf_dl("IEF", start="2002-01-01", end="2027-12-31", auto_adjust=True)
                if lqd_raw is not None and not lqd_raw.empty and ief_raw is not None and not ief_raw.empty:
                    def _get_close(df):
                        s = df["Close"]
                        if isinstance(s, pd.DataFrame):
                            s = s.iloc[:, 0]
                        try:
                            s.index = s.index.tz_localize(None)
                        except (AttributeError, TypeError):
                            pass
                        return s.dropna().sort_index()
                    lqd_c = _get_close(lqd_raw)
                    ief_c = _get_close(ief_raw)
                    common = lqd_c.index.intersection(ief_c.index)
                    if len(common) > 252:
                        lqd_r = lqd_c.loc[common].pct_change(252).fillna(0) * 100
                        ief_r = ief_c.loc[common].pct_change(252).fillna(0) * 100
                        # Credit spread widens when LQD underperforms IEF; divide by duration
                        LQD_DUR = 8.5
                        spread_proxy = (ief_r - lqd_r) / LQD_DUR + 1.5
                        # Clip to reasonable BAA10Y-like range [0.5, 8.0]
                        spread_proxy = spread_proxy.clip(0.5, 8.0)
                        full = spread_proxy.rename("baa10y_proxy")
                        try:
                            full.to_frame("baa10y").to_parquet(cache)
                        except Exception:
                            pass
                        logger.debug("BAA10Y proxy from LQD/IEF: rows=%d", len(full))
        except Exception as e:
            logger.debug("BAA10Y yfinance proxy failed: %s", e)
    if full is None or full.empty:
        return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    try:
        start_ts = start_ts.tz_localize(None)
    except TypeError:
        start_ts = start_ts.tz_convert(None)
    except AttributeError:
        pass
    try:
        end_ts = end_ts.tz_localize(None)
    except TypeError:
        end_ts = end_ts.tz_convert(None)
    except AttributeError:
        pass
    # Use whichever inception applies: FRED 1953 or LQD/IEF proxy 2002
    # Determine which source was used from the data's actual start
    actual_inception = full.index[0] if full is not None and not full.empty else PROXY_INCEPTION
    if end_ts < actual_inception:
        return None
    sub = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    return sub if not sub.empty else None


def run_strategy_backtest(config: BacktestConfig) -> BacktestResult:
    """
    Walk forward day-by-day, replaying the post-refactor decision logic.
    Returns equity curve + trade list + metrics.
    """
    # Load price data for universe + benchmarks + VIX (for recovery mode trigger)
    benchmark_tickers = ["SPY", "VTI", "BND"]
    all_tickers = sorted(set(config.universe + benchmark_tickers))
    prices = _load_price_panel(all_tickers, config.start_date, config.end_date)
    if prices.empty or "SPY" not in prices.columns:
        raise RuntimeError("Insufficient price data (SPY missing)")

    spy = prices["SPY"]

    # Load VIX for recovery-mode trigger (^VIX); gracefully absent if unavailable
    vix: Optional[pd.Series] = None
    if config.enable_recovery_mode:
        try:
            import yfinance as yf
            vix_df = yf.Ticker("^VIX").history(
                start=config.start_date, end=config.end_date, auto_adjust=True
            )
            if vix_df is not None and not vix_df.empty:
                vix_close = vix_df["Close"]
                # VIX uses America/Chicago midnight; SPY uses America/New_York midnight.
                # Aligning on timezone-aware timestamps fails (1h offset). Instead,
                # normalize to calendar date (tz-naive) then reattach to spy.index.
                spy_dates = spy.index.normalize().tz_localize(None)
                vix_dates = vix_close.index.normalize().tz_localize(None)
                vix_tz_free = pd.Series(vix_close.values, index=vix_dates)
                vix_aligned = vix_tz_free.reindex(spy_dates).ffill()
                vix = pd.Series(vix_aligned.values, index=spy.index)
                logger.info("VIX loaded: %d/%d non-null values", vix.notna().sum(), len(vix))
        except Exception as _ve:
            logger.warning("VIX load failed for recovery mode: %s; recovery mode disabled", _ve)
            vix = None
    universe_prices = prices[[t for t in config.universe if t in prices.columns]]
    if universe_prices.empty:
        raise RuntimeError("No universe tickers loaded")

    # PEAD lookup if requested (research; default OFF)
    pead_lookup: dict = {}
    if config.enable_pead_gate:
        try:
            from pead_signal import precompute_pead_lookup
            pead_lookup = precompute_pead_lookup(
                tickers=list(config.universe),
                prices_df=prices,
                start_date=config.start_date,
                end_date=config.end_date,
            )
            logger.info("Loaded PEAD lookup with %d (ticker,date) entries", len(pead_lookup))
        except Exception as e:
            logger.warning("PEAD lookup failed, gate will block all buys: %s", e)
            pead_lookup = {}

    # Load Form 4 insider-buy ranking lookup (research, exp38)
    form4_lookup: dict = {}
    if config.enable_form4_ranking:
        try:
            from form4_signal import precompute_form4_lookup
            form4_lookup = precompute_form4_lookup(
                tickers=list(config.universe),
                start_date=config.start_date,
                end_date=config.end_date,
            )
            logger.info("Loaded form4 lookup with %d entries", len(form4_lookup))
        except Exception as e:
            logger.warning("form4 lookup failed, ranking disabled: %s", e)
            form4_lookup = {}

    # Load historical inst_score lookup if requested (Experiment 4)
    inst_score_lookup: dict = {}
    if config.enable_real_inst_score:
        try:
            from inst_score_lookup import compute_inst_score_history
            inst_score_lookup = compute_inst_score_history(
                tickers=list(config.universe),
                start_date=config.start_date,
                end_date=config.end_date,
            )
            logger.info("Loaded inst_score lookup with %d entries", len(inst_score_lookup))
        except Exception as e:
            logger.warning("inst_score lookup failed, falling back to 0.0: %s", e)
            inst_score_lookup = {}

    # Precompute per-ticker rolling SMA for momentum override (exp_v9).
    # Vectorised up-front to avoid per-bar recomputation inside the daily loop.
    ticker_sma: Optional[pd.DataFrame] = None
    if getattr(config, "per_ticker_momentum_override_enabled", False):
        win = config.per_ticker_momentum_ma_window
        ticker_sma = prices.rolling(window=win, min_periods=win).mean()

    dates = prices.index
    cash = config.initial_capital
    positions: dict[str, float] = {}    # ticker → shares
    entry_dates: dict[str, str] = {}    # ticker → ISO date
    equity_curve = []
    trades: list[TradeRecord] = []

    # Recovery-mode state (Experiment 21)
    # recovery_end_date is set when trigger fires; None means not in recovery
    recovery_end_date: Optional[datetime] = None
    # exp195: record (start, end) datetime of each recovery window for reporting
    # and for the cash-buffer override overlay.
    recovery_windows: list[tuple[datetime, datetime]] = []

    # Velocity-exit state (exp183) — ticker -> exit datetime, for re-entry tracking
    if config.enable_velocity_exit:
        from drawdown_alerts import compute_velocity_score
    velocity_exit_tracking: dict[str, datetime] = {}

    # DD-cooling state (exp29) — per-ticker entry price, min-price during hold,
    # and cooling_until date (set on exit if drawdown breached threshold).
    entry_prices: dict[str, float] = {}
    min_price_during_hold: dict[str, float] = {}
    cooling_until: dict[str, datetime] = {}

    # Profit-taking state (exp30) — separate from DD-cooling entry_prices to avoid
    # cross-contamination. pt_entry_price resets to trim price after each trim.
    pt_entry_prices: dict[str, float] = {}   # ticker -> price basis for gain calculation
    pt_trims_count: dict[str, int] = {}      # ticker -> number of trims executed so far
    pt_total_trims: int = 0                  # aggregate trim events
    pt_total_dollars: float = 0.0            # aggregate dollars realized from trims

    # Rebalance schedule
    rebalance_days = _rebalance_indices(dates, config.rebalance_frequency)

    for i, d in enumerate(dates):
        # Mark portfolio to market
        portfolio_value = cash
        for tk, sh in list(positions.items()):
            if tk in prices.columns and not pd.isna(prices[tk].iloc[i]):
                px = float(prices[tk].iloc[i])
                portfolio_value += sh * px
                # Track min price during hold for DD-cooling
                if config.enable_dd_cooling and tk in min_price_during_hold:
                    if px < min_price_during_hold[tk]:
                        min_price_during_hold[tk] = px
        equity_curve.append((d, portfolio_value))

        # Rebalance day?
        if i not in rebalance_days:
            continue
        if i < 200:
            continue    # need enough history for trailing indicators

        # Recovery-mode state machine (Experiment 21)
        in_recovery = False
        if config.enable_recovery_mode and vix is not None:
            # Check trigger: SPY >= 5% below recent 90d peak AND VIX rose >= 3pts in 5 days
            if i >= 90:
                spy_window = spy.iloc[max(0, i-90):i+1]
                spy_peak = float(spy_window.max())
                spy_now = float(spy.iloc[i])
                spy_dd = (spy_now - spy_peak) / spy_peak
                vix_now = float(vix.iloc[i]) if not pd.isna(vix.iloc[i]) else 0.0
                vix_5d_ago = float(vix.iloc[i-5]) if (i >= 5 and not pd.isna(vix.iloc[i-5])) else vix_now
                vix_delta = vix_now - vix_5d_ago
                triggered = (
                    spy_dd <= config.recovery_trigger_spy_dd
                    and vix_delta >= config.recovery_trigger_vix_delta_5d
                )
                if triggered and recovery_end_date is None:
                    # Trigger: enter recovery mode
                    recovery_end_date = d.to_pydatetime() + timedelta(days=config.recovery_duration_days)
                    recovery_windows.append((d.to_pydatetime(), recovery_end_date))
                    logger.debug("Recovery mode triggered on %s: spy_dd=%.2f%% vix_delta=%.1f; active until %s",
                                 d.date(), spy_dd*100, vix_delta, recovery_end_date.date())
            if recovery_end_date is not None:
                if d.to_pydatetime() <= recovery_end_date:
                    in_recovery = True
                else:
                    recovery_end_date = None  # recovery window expired

        # Score each ticker in universe
        scored = []
        crash_score = _trailing_crash_proxy(spy, i)
        for tk in universe_prices.columns:
            if tk not in prices.columns:
                continue
            tk_prices = prices[tk]
            if pd.isna(tk_prices.iloc[i]):
                continue
            composite = _trailing_composite_proxy(tk_prices, i)
            ml_prob = _trailing_ml_proxy(tk_prices, i)
            if config.enable_real_inst_score:
                date_str = d.date().isoformat()
                inst_score = inst_score_lookup.get((tk, date_str), 0.0)
            else:
                inst_score = 0.0    # 13F historical not yet integrated; v1 keeps neutral
            days_to_earnings = None    # not modeled in v1 (lookahead risk)

            # Recovery mode lowers threshold post-drawdown (existing logic).
            # Trend override lowers threshold in calm bull markets (exp_v5 lever #2).
            # Per-ticker momentum override lowers threshold when ticker > its own MA (exp_v9 lever #5).
            # Recovery takes precedence when both fire simultaneously.
            if in_recovery:
                effective_inst_threshold = config.recovery_inst_threshold
            else:
                best_threshold: Optional[float] = None
                # Global SPY trend override (exp_v5)
                if config.trend_override_enabled and i >= 252:
                    spy_252ma = float(spy.iloc[max(0, i - 252):i + 1].mean())
                    spy_above_ma_pct = float(spy.iloc[i]) / spy_252ma - 1.0
                    vix_now_to = float(vix.iloc[i]) if (vix is not None and not pd.isna(vix.iloc[i])) else 999.0
                    if (spy_above_ma_pct >= config.trend_override_spy_ma_pct
                            and vix_now_to < config.trend_override_vix_max):
                        best_threshold = config.trend_override_relaxed_inst
                # Per-ticker momentum override (exp_v9)
                if getattr(config, "per_ticker_momentum_override_enabled", False) and ticker_sma is not None:
                    win = config.per_ticker_momentum_ma_window
                    if i >= win and tk in ticker_sma.columns:
                        sma_val = ticker_sma[tk].iloc[i]
                        if not pd.isna(sma_val) and sma_val > 0:
                            momentum_pct = float(tk_prices.iloc[i]) / float(sma_val) - 1.0
                            if momentum_pct >= config.per_ticker_momentum_pct:
                                t = config.per_ticker_momentum_relaxed_inst
                                best_threshold = t if best_threshold is None else min(best_threshold, t)
                effective_inst_threshold = best_threshold
            # PEAD support lookup (only consulted when enable_pead_gate is True)
            pead_flag = None
            if config.enable_pead_gate:
                entry = pead_lookup.get((tk, d.date().isoformat()))
                pead_flag = bool(
                    entry and entry.get("drift_active")
                    and entry.get("classification") == "SURPRISE_POS"
                )
            sig, reason = _replay_buy_decision(
                ticker=tk,
                price_features={"price": float(tk_prices.iloc[i])},
                composite_score=composite,
                inst_score=inst_score,
                crash_score=crash_score,
                days_to_earnings=days_to_earnings,
                ml_prob=ml_prob,
                config=config,
                effective_inst_threshold=effective_inst_threshold,
                bypass_crash_filter=(in_recovery and config.recovery_bypass_crash_filter),
                pead_supports_buy_flag=pead_flag,
            )
            form4_score = float(form4_lookup.get((tk, d.date().isoformat()), 0.0))
            # Trailing 21d daily-return stdev (exp177 inv_vol sizing input; cheap, harmless when unused)
            _vw = tk_prices.iloc[max(0, i - 21):i + 1]
            _vr = _vw.pct_change().dropna()
            vol_20d = float(_vr.std()) if len(_vr) >= 5 else 0.0
            scored.append({
                "ticker": tk, "signal": sig, "reason": reason,
                "composite": composite, "ml_prob": ml_prob,
                "inst_score": float(inst_score),
                "form4_score": form4_score,
                "vol_20d": vol_20d,
                "price": float(tk_prices.iloc[i]),
            })

        # Profit-taking trims (exp30) — partial sells before full exit logic.
        # Runs at each rebalance day for all open positions.
        if config.enable_profit_taking:
            for tk in list(positions.keys()):
                if tk not in prices.columns or pd.isna(prices[tk].iloc[i]):
                    continue
                current_price = float(prices[tk].iloc[i])
                basis = pt_entry_prices.get(tk)
                if basis is None or basis <= 0:
                    continue
                gain = (current_price - basis) / basis
                trims_done = pt_trims_count.get(tk, 0)
                if gain >= config.profit_taking_trigger_pct and trims_done < config.profit_taking_max_trims:
                    shares_held = positions[tk]
                    trim_shares = shares_held * config.profit_taking_trim_pct
                    if trim_shares * current_price < 1.0:
                        continue
                    _sl, _sp, _comm = _effective_costs(config, d)
                    _slip = _sl / 10_000
                    sell_fill = current_price * (1 - _slip)
                    gross = trim_shares * sell_fill
                    net = gross * (1 - _sp / 10000) - _comm
                    cash += max(0.0, net)
                    positions[tk] = shares_held - trim_shares
                    # Reset basis to fill price so next trigger needs a fresh gain cycle
                    pt_entry_prices[tk] = sell_fill
                    pt_trims_count[tk] = trims_done + 1
                    # Reset entry_date to trim date (task requirement: no double-counting)
                    entry_dates[tk] = d.date().isoformat()
                    pt_total_trims += 1
                    pt_total_dollars += gross
                    trades.append(TradeRecord(
                        date=d.date().isoformat(), ticker=tk, action="SELL",
                        shares=trim_shares, price=sell_fill, dollars=gross,
                        reason=f"profit_taking_trim_{trims_done+1}_gain_{gain:.2f}",
                    ))

        # SELL exits first — exit any held position whose signal turned non-BUY
        # or that's been held > 90 days (mean-reversion exit)
        for tk in list(positions.keys()):
            held_signal = next((s for s in scored if s["ticker"] == tk), None)
            should_exit = False
            exit_reason = ""

            # Velocity exit (exp183) — 3d-velocity z-score accelerating downward
            velocity_triggered = False
            if config.enable_velocity_exit and tk in prices.columns:
                tk_hist = prices[tk].iloc[:i + 1].dropna()
                vz = compute_velocity_score(tk_hist)
                r3d = (float(tk_hist.iloc[-1] / tk_hist.iloc[-4]) - 1) if len(tk_hist) >= 4 else 0.0
                if vz <= config.velocity_exit_z_threshold and r3d <= config.velocity_exit_3d_threshold:
                    velocity_triggered = True

            signal_exit = held_signal is not None and held_signal["signal"] != "BUY"

            def _time_exit() -> tuple[bool, str]:
                entry = entry_dates.get(tk)
                if entry:
                    days_held = (d.date() - datetime.fromisoformat(entry).date()).days
                    if days_held > 90:
                        return True, "time_exit_90d"
                return False, ""

            if config.enable_velocity_exit and config.velocity_exit_mode == "only":
                # Velocity REPLACES the signal-based exit; 90d time-exit stays as safety.
                if velocity_triggered:
                    should_exit, exit_reason = True, "velocity_exit"
                else:
                    should_exit, exit_reason = _time_exit()
            else:
                # Baseline exits (signal!=BUY, then 90d); velocity layered on in "add" mode.
                if signal_exit:
                    should_exit, exit_reason = True, held_signal["reason"]
                elif config.enable_velocity_exit and velocity_triggered:
                    should_exit, exit_reason = True, "velocity_exit"
                else:
                    should_exit, exit_reason = _time_exit()
            if should_exit and held_signal:
                shares = positions.pop(tk)
                close_price = held_signal["price"]
                _sl, _sp, _comm = _effective_costs(config, d)
                _slip = _sl / 10_000
                sell_fill = close_price * (1 - _slip)
                gross = shares * sell_fill
                net = gross * (1 - _sp / 10000) - _comm
                cash += max(0.0, net)
                trades.append(TradeRecord(
                    date=d.date().isoformat(), ticker=tk, action="SELL",
                    shares=shares, price=sell_fill, dollars=gross,
                    reason=exit_reason,
                ))
                # Velocity-exit re-entry tracking (exp183)
                if (config.enable_velocity_exit and config.velocity_exit_reentry
                        and exit_reason == "velocity_exit"):
                    velocity_exit_tracking[tk] = d.to_pydatetime()
                # DD-cooling: if max drawdown during hold breached threshold, arm cooling
                if config.enable_dd_cooling and tk in entry_prices:
                    entry_p = entry_prices.get(tk, price)
                    min_p = min(min_price_during_hold.get(tk, price), price)
                    realized_dd = (min_p - entry_p) / entry_p if entry_p > 0 else 0.0
                    if realized_dd <= config.dd_cooling_threshold:
                        cooling_until[tk] = d.to_pydatetime() + timedelta(
                            days=config.dd_cooling_duration_days
                        )
                entry_dates.pop(tk, None)
                entry_prices.pop(tk, None)
                min_price_during_hold.pop(tk, None)
                pt_entry_prices.pop(tk, None)
                pt_trims_count.pop(tk, None)

        # Velocity-exit re-entry (exp183) — force re-buy tickers whose velocity
        # normalized (z >= velocity_reentry_z) within the re-entry window. Runs before
        # normal BUYs so re-entries get first claim on open slots.
        if config.enable_velocity_exit and config.velocity_exit_reentry and velocity_exit_tracking:
            for tk in list(velocity_exit_tracking.keys()):
                exit_dt = velocity_exit_tracking[tk]
                if (d.date() - exit_dt.date()).days > config.velocity_reentry_window_days:
                    velocity_exit_tracking.pop(tk, None)
                    continue
                if tk in positions or tk not in prices.columns or pd.isna(prices[tk].iloc[i]):
                    continue
                tk_hist = prices[tk].iloc[:i + 1].dropna()
                if compute_velocity_score(tk_hist) < config.velocity_reentry_z:
                    continue
                if len(positions) >= config.max_positions:
                    continue
                px = float(prices[tk].iloc[i])
                size_pct = config.recovery_position_size_pct if in_recovery else config.position_size_pct
                target_dollars = portfolio_value * size_pct
                if target_dollars > cash * 0.95:
                    target_dollars = cash * 0.95
                if target_dollars < 100:
                    continue
                _sl, _sp, _comm = _effective_costs(config, d)
                _slip = _sl / 10_000
                buy_fill = px * (1 + _slip)
                shares = target_dollars / buy_fill
                cost = shares * buy_fill * (1 + _sp / 10000) + _comm
                if cost > cash:
                    continue
                cash -= cost
                positions[tk] = positions.get(tk, 0) + shares
                entry_dates[tk] = d.date().isoformat()
                if config.enable_dd_cooling:
                    entry_prices[tk] = buy_fill
                    min_price_during_hold[tk] = buy_fill
                if config.enable_profit_taking:
                    pt_entry_prices[tk] = buy_fill
                    pt_trims_count[tk] = 0
                trades.append(TradeRecord(
                    date=d.date().isoformat(), ticker=tk, action="BUY",
                    shares=shares, price=buy_fill, dollars=cost,
                    reason="velocity_reentry",
                ))
                velocity_exit_tracking.pop(tk, None)

        # BUY new positions — pick top candidates by composite, fill up to max_positions
        # form4_score adds a fractional boost to sort composite when enable_form4_ranking
        # is True (exp38). Weight=0.10 → form4_score=100 adds 10pts to effective composite.
        candidates = [s for s in scored if s["signal"] == "BUY" and s["ticker"] not in positions]
        if config.enable_form4_ranking:
            w = config.form4_sort_weight
            candidates.sort(key=lambda x: -(x["composite"] + x.get("form4_score", 0.0) * w))
        else:
            candidates.sort(key=lambda x: -x["composite"])
        # Position correlation gate (exp_correlation_gate, opt-in).
        # Drops candidates whose lookback-window pairwise correlation with the
        # average of current positions is >= threshold. Skipped during recovery
        # so the bounce-capture window is not narrowed further.
        if config.enable_correlation_gate and positions and not in_recovery and candidates:
            try:
                from correlation_gate import compute_marginal_correlation
                lb = config.correlation_gate_lookback
                start_idx = max(0, i - lb)
                window_prices = prices.iloc[start_idx:i + 1]
                returns_df = window_prices.pct_change().dropna(how="all")
                # Build map only for tickers we need
                needed = set(positions.keys()) | {c["ticker"] for c in candidates}
                returns_map = {}
                for tk in needed:
                    if tk in returns_df.columns:
                        s = returns_df[tk].dropna()
                        if len(s) >= 30:
                            returns_map[tk] = s.tolist()
                holdings_list = list(positions.keys())
                filtered = []
                for c in candidates:
                    avg = compute_marginal_correlation(
                        c["ticker"], holdings_list,
                        returns_map=returns_map, lookback=lb,
                    )
                    if avg < config.correlation_gate_threshold:
                        filtered.append(c)
                candidates = filtered
            except Exception as _cge:
                logger.debug("correlation gate skipped at %s: %s", d.date(), _cge)

        slots_open = config.max_positions - len(positions)
        effective_position_size = (
            config.recovery_position_size_pct if in_recovery else config.position_size_pct
        )
        # Portfolio vol-target gross scaling (exp177, opt-in). Scale base size so realized
        # portfolio vol moves toward target. Uses trailing daily portfolio returns only
        # (causal). Disabled in recovery to preserve exp26 sizing behavior.
        if config.enable_vol_target and not in_recovery:
            lb = config.vol_target_lookback
            recent_vals = [v for _, v in equity_curve[-(lb + 1):]]
            if len(recent_vals) >= lb + 1:
                rv = pd.Series(recent_vals).pct_change().dropna()
                realized_daily = float(rv.std())
                if realized_daily > 1e-6:
                    tgt_daily = config.vol_target_annual / math.sqrt(252.0)
                    scale = tgt_daily / realized_daily
                    scale = min(config.vol_target_scale_max,
                                max(config.vol_target_scale_min, scale))
                    effective_position_size = effective_position_size * scale
        # Conviction-weighted sizing. Recovery mode falls back to flat recovery size
        # to preserve exp26 behavior.
        if in_recovery:
            picked = candidates[:slots_open]
            picked_sizes = [effective_position_size] * len(picked)
        else:
            picked = candidates[:slots_open]
            picked_sizes = compute_position_sizes(picked, config, effective_position_size)
        for c, base_pct in zip(picked, picked_sizes):
            size_pct = base_pct
            cool_tag = ""
            # DD-cooling: apply size factor if this ticker is in cooling window
            if config.enable_dd_cooling:
                cu = cooling_until.get(c["ticker"])
                if cu is not None and d.to_pydatetime() <= cu:
                    size_pct = size_pct * config.dd_cooling_size_factor
                    cool_tag = "_cooled"
                elif cu is not None:
                    cooling_until.pop(c["ticker"], None)
            target_dollars = portfolio_value * size_pct
            if target_dollars > cash * 0.95:
                target_dollars = cash * 0.95
            if target_dollars < 100:    # skip if too small (also skips size_factor=0)
                continue
            _sl, _sp, _comm = _effective_costs(config, d)
            _slip = _sl / 10_000
            buy_fill = c["price"] * (1 + _slip)
            shares = target_dollars / buy_fill
            cost = shares * buy_fill * (1 + _sp / 10000) + _comm
            if cost > cash:
                continue
            cash -= cost
            positions[c["ticker"]] = positions.get(c["ticker"], 0) + shares
            entry_dates[c["ticker"]] = d.date().isoformat()
            if config.enable_dd_cooling:
                entry_prices[c["ticker"]] = buy_fill
                min_price_during_hold[c["ticker"]] = buy_fill
            if config.enable_profit_taking:
                pt_entry_prices[c["ticker"]] = buy_fill
                pt_trims_count[c["ticker"]] = 0
            trades.append(TradeRecord(
                date=d.date().isoformat(), ticker=c["ticker"], action="BUY",
                shares=shares, price=buy_fill, dollars=cost,
                reason=c["reason"] + cool_tag,
            ))

    # Final equity curve
    equity_series = pd.Series({d: v for d, v in equity_curve}).sort_index()

    # ── V3 Cash-buffer overlay (exp136/exp138 semantics) ─────────────────────
    # Apply post-simulation: on VIX > threshold days, reallocate equity_w of the
    # daily portfolio return into BIL. Matches exp136 apply_cash_buffer().
    if config.cash_buffer_enabled:
        equity_series = _apply_cash_buffer_overlay(
            equity_series=equity_series,
            spy_prices=spy,
            vix=vix,
            config=config,
            recovery_windows=recovery_windows,
        )

    metrics = compute_metrics(equity_series, trades, config.initial_capital)
    # exp195: recovery-mode reporting — count trading days inside any recovery window
    if recovery_windows and not equity_series.empty:
        idx = equity_series.index
        rec_mask = pd.Series(False, index=idx)
        for w_start, w_end in recovery_windows:
            rec_mask |= (idx >= pd.Timestamp(w_start)) & (idx <= pd.Timestamp(w_end))
        metrics["n_recovery_days"] = int(rec_mask.sum())
        metrics["n_recovery_windows"] = len(recovery_windows)
        if rec_mask.any():
            rec_eq = equity_series[rec_mask]
            metrics["recovery_window_return_pct"] = round(
                float(rec_eq.pct_change().fillna(0.0).add(1).prod() - 1) * 100, 3
            )
        else:
            metrics["recovery_window_return_pct"] = 0.0
    else:
        metrics["n_recovery_days"] = 0
        metrics["n_recovery_windows"] = 0
        metrics["recovery_window_return_pct"] = 0.0
    metrics["profit_taking_trims_count"] = pt_total_trims
    metrics["profit_taking_dollars_realized"] = round(pt_total_dollars, 2)

    # Deflated Sharpe Ratio + PBO — additive output fields
    _add_dsr_pbo(metrics, equity_series, config.dsr_n_trials)

    benchmarks = _compute_benchmark_metrics(prices, config.start_date, config.end_date,
                                            config.initial_capital)

    # Tax-drag estimate (assumes taxable Brokerage; ignored for IRA accounts at the
    # caller's discretion). Per audit Q14.
    try:
        from tax_model import estimate_backtest_tax_drag, TaxProfile
        trade_dicts = [
            {"action": t.action, "ticker": t.ticker, "shares": t.shares,
             "price": t.price, "dollars": t.dollars, "date": t.date}
            for t in trades
        ]
        tax_drag = estimate_backtest_tax_drag(
            trade_dicts, profile=TaxProfile(),    # default: CA single $200k AGI
        )
        metrics["estimated_tax_drag"] = tax_drag.get("estimated_total_tax_post_offset", 0)
        metrics["after_tax_total_return"] = round(
            metrics["total_return"] -
            (tax_drag.get("estimated_total_tax_post_offset", 0) / config.initial_capital),
            4
        )
    except Exception as _te:
        logger.debug("tax_model unavailable: %s", _te)
        tax_drag = None

    return BacktestResult(
        config=config,
        equity_curve=equity_series,
        trades=trades,
        metrics=metrics,
        benchmark_metrics=benchmarks,
        caveats={
            "has_survivorship_bias": True,
            "has_lookahead_in_fundamentals": False,    # v1 uses price-derived composite proxy
            "has_macro_revision_lookahead": False,     # v1 uses SPY-only crash proxy
            "uses_real_ml_model": False,               # v1 uses deterministic ML proxy
            "uses_real_13f_data": config.enable_real_inst_score,
            "transaction_cost_bps": config.transaction_cost_bps,
            "slippage_bps_per_side": config.slippage_bps_per_side,
            "commission_per_trade": config.commission_per_trade,
            "gross_cost_bps_per_side": config.transaction_cost_bps + config.slippage_bps_per_side,
            "tax_drag_modeled": tax_drag is not None,
            "tax_drag_summary": tax_drag,
            "v1_simplifications": (
                "Composite scoring uses price-derived proxy (no fundamentals lookahead). "
                "ML probability uses deterministic momentum-reversal proxy (not real ensemble). "
                "13F sentiment held neutral. Earnings calendar not consulted. "
                "These v1 simplifications keep the framework lookahead-free; richer "
                "data sources can plug in without rewriting the harness."
            ),
        },
    )


def _rebalance_indices(dates, frequency: str) -> set[int]:
    """Return set of indices into `dates` where rebalance fires.

    Supported frequencies:
      "daily"         — every trading day.
      "signal_driven" — every trading day (the buy/sell logic only trades on a
                        signal *change*, so daily evaluation == act-when-signal-fires).
      "weekly"        — first trading day of each ISO week (production default).
      "biweekly"      — first trading day of every other ISO week.
      "monthly"       — first trading day of each calendar month.
      "quarterly"     — first trading day of each calendar quarter.
    """
    if frequency in ("daily", "signal_driven"):
        return set(range(len(dates)))
    out = set()
    last_period = None
    week_counter = -1
    last_iso_week = None
    for i, d in enumerate(dates):
        if frequency == "weekly":
            period_key = (d.year, d.isocalendar()[1])
        elif frequency == "biweekly":
            iso = (d.year, d.isocalendar()[1])
            if iso != last_iso_week:
                week_counter += 1
                last_iso_week = iso
            period_key = week_counter // 2
        elif frequency == "quarterly":
            period_key = (d.year, (d.month - 1) // 3)
        else:  # monthly
            period_key = (d.year, d.month)
        if period_key != last_period:
            out.add(i)
            last_period = period_key
    return out


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(equity: pd.Series, trades: list[TradeRecord],
                    initial_capital: float,
                    rf_daily: float | pd.Series = 0.02 / TRADING_DAYS_PER_YEAR) -> dict:
    """Standard quant metrics.

    T1.3 (STRATEGY_AUDIT_2026-06-11): Sharpe/Sortino numerators use EXCESS returns
    over the risk-free rate. `rf_daily` is a per-day risk-free return — either a
    flat float (default 2%/yr ÷ 252) or a Series aligned (by reindex) to the daily
    returns. Volatility/downside vol are still measured on raw returns (standard
    convention). `sharpe_raw` (no rf leg) is also reported for old-number comparison.
    """
    if equity.empty or len(equity) < 2:
        return {"error": "insufficient_data"}

    daily_returns = equity.pct_change().dropna()
    final_value = float(equity.iloc[-1])
    total_return = final_value / initial_capital - 1

    days = (equity.index[-1] - equity.index[0]).days
    years = max(days / 365.25, 0.001)
    cagr = (final_value / initial_capital) ** (1 / years) - 1

    # Risk-free leg: align a per-day rf series to the return index.
    if isinstance(rf_daily, pd.Series):
        rf_aligned = rf_daily.reindex(daily_returns.index).ffill().fillna(0.0)
    else:
        rf_aligned = pd.Series(float(rf_daily), index=daily_returns.index)
    excess_returns = daily_returns - rf_aligned

    vol_ann = float(daily_returns.std() * math.sqrt(TRADING_DAYS_PER_YEAR))
    mean_ret = float(daily_returns.mean() * TRADING_DAYS_PER_YEAR)
    mean_excess = float(excess_returns.mean() * TRADING_DAYS_PER_YEAR)
    sharpe = mean_excess / vol_ann if vol_ann > 0 else 0
    sharpe_raw = mean_ret / vol_ann if vol_ann > 0 else 0

    # Sortino — excess-return numerator, downside vol of raw returns.
    downside = daily_returns[daily_returns < 0]
    downside_vol = float(downside.std() * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) > 0 else 0
    sortino = mean_excess / downside_vol if downside_vol > 0 else 0

    # Max drawdown
    rolling_peak = equity.expanding().max()
    drawdown = (equity - rolling_peak) / rolling_peak
    max_dd = float(drawdown.min())

    calmar = cagr / abs(max_dd) if max_dd != 0 else 0

    # Worst month / year
    monthly = equity.resample("ME").last().pct_change().dropna()
    yearly = equity.resample("YE").last().pct_change().dropna()
    worst_month = float(monthly.min()) if len(monthly) > 0 else 0
    worst_year = float(yearly.min()) if len(yearly) > 0 else 0

    # Trade-level stats
    n_trades = len(trades)
    n_buys = sum(1 for t in trades if t.action == "BUY")
    n_sells = sum(1 for t in trades if t.action == "SELL")

    # Pair buys to sells per ticker for win/loss analysis
    wins, losses = [], []
    open_buys: dict[str, list[TradeRecord]] = {}
    for t in trades:
        if t.action == "BUY":
            open_buys.setdefault(t.ticker, []).append(t)
        elif t.action == "SELL":
            buys = open_buys.get(t.ticker, [])
            if buys:
                buy = buys.pop(0)    # FIFO
                pl_pct = (t.price / buy.price) - 1
                if pl_pct > 0:
                    wins.append(pl_pct)
                else:
                    losses.append(pl_pct)
    win_rate = len(wins) / (len(wins) + len(losses)) if (len(wins) + len(losses)) > 0 else 0

    avg_gain = float(np.mean(wins)) if wins else 0
    avg_loss = float(np.mean(losses)) if losses else 0

    # Turnover (annualized)
    total_buy_dollars = sum(t.dollars for t in trades if t.action == "BUY")
    avg_aum = float(equity.mean())
    turnover = (total_buy_dollars / avg_aum) / years if avg_aum > 0 else 0

    return {
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "volatility_ann": round(vol_ann, 4),
        "sharpe": round(sharpe, 2),
        "sharpe_raw": round(sharpe_raw, 2),
        "sortino": round(sortino, 2),
        "max_drawdown": round(max_dd, 4),
        "calmar": round(calmar, 2),
        "worst_month": round(worst_month, 4),
        "worst_year": round(worst_year, 4),
        "n_trades": n_trades,
        "n_buys": n_buys,
        "n_sells": n_sells,
        "win_rate": round(win_rate, 3),
        "avg_gain": round(avg_gain, 4),
        "avg_loss": round(avg_loss, 4),
        "annual_turnover": round(turnover, 2),
        "final_value": round(final_value, 2),
        "years": round(years, 2),
    }


def _add_dsr_pbo(metrics: dict, equity: pd.Series, n_trials: int) -> None:
    """Append DSR and PBO fields to an existing metrics dict (in-place).

    PBO requires a returns matrix of multiple strategy paths; a single backtest
    run has only one path so pbo is always None here.  Call
    backtest_stats.combinatorially_symmetric_cv() externally with a returns
    matrix from a multi-config run (e.g. exp19 grid) to compute PBO.
    """
    try:
        from backtest_stats import deflated_sharpe as _dsr
        from scipy.stats import skew as _skew, kurtosis as _kurt
        daily_ret = equity.pct_change().dropna()
        if len(daily_ret) < 30:
            metrics["dsr"] = None
            metrics["pbo"] = None
            return
        r = daily_ret.values.astype(float)
        sk = float(_skew(r))
        ku = float(_kurt(r))        # Fisher (excess) convention
        T = int(len(r))
        sharpe_ann = metrics.get("sharpe", 0.0)
        metrics["dsr"] = _dsr(sharpe=sharpe_ann, T=T, n_trials=n_trials, skew=sk, kurt=ku)
        metrics["pbo"] = None  # requires multi-path returns matrix; N/A for single run
    except Exception as e:
        logger.debug("DSR/PBO computation failed: %s", e)
        metrics["dsr"] = None
        metrics["pbo"] = None


def _compute_benchmark_metrics(prices: pd.DataFrame, start: str, end: str,
                                initial_capital: float) -> dict:
    """Compute metrics for SPY, VTI, 80/20, target-date glide."""
    benchmarks = {}
    for tk in ("SPY", "VTI"):
        if tk in prices.columns:
            p = prices[tk].dropna()
            if not p.empty:
                eq = (p / float(p.iloc[0])) * initial_capital
                benchmarks[tk] = compute_metrics(eq, trades=[], initial_capital=initial_capital)

    # 80/20 rebalanced quarterly
    if "VTI" in prices.columns and "BND" in prices.columns:
        vti = prices["VTI"].dropna()
        bnd = prices["BND"].dropna()
        common = vti.index.intersection(bnd.index)
        if len(common) > 100:
            vti = vti.loc[common]
            bnd = bnd.loc[common]
            shares_vti = (initial_capital * 0.80) / float(vti.iloc[0])
            shares_bnd = (initial_capital * 0.20) / float(bnd.iloc[0])
            equity_8020 = shares_vti * vti + shares_bnd * bnd
            # Rebalance quarterly
            qtrs = pd.Series(common).dt.to_period("Q").unique()
            for q in qtrs[1:]:
                # Find first date in this quarter
                in_q = [d for d in common if d.to_period("Q") == q]
                if not in_q:
                    continue
                d0 = in_q[0]
                idx = common.get_loc(d0)
                v = float(equity_8020.iloc[idx])
                shares_vti = (v * 0.80) / float(vti.iloc[idx])
                shares_bnd = (v * 0.20) / float(bnd.iloc[idx])
                # Re-express forward
                future_eq = shares_vti * vti.iloc[idx:] + shares_bnd * bnd.iloc[idx:]
                equity_8020 = pd.concat([equity_8020.iloc[:idx], future_eq])
            benchmarks["80_20_quarterly"] = compute_metrics(
                equity_8020, trades=[], initial_capital=initial_capital
            )

    return benchmarks


# ── Ablation grid ──────────────────────────────────────────────────────────

def run_ablation_grid(base_config: BacktestConfig) -> dict[str, BacktestResult]:
    """Run the strategy with each gate disabled in turn."""
    results = {}
    results["full_strategy"] = run_strategy_backtest(base_config)

    knobs = [
        ("no_composite_gate", "enable_composite_gate"),
        ("no_ml_confirm", "enable_ml_confirm"),
        ("no_13f", "enable_13f"),
        ("no_crash_filter", "enable_crash_filter"),
        ("no_caps", "enable_caps"),
    ]
    for label, attr in knobs:
        cfg = BacktestConfig(**asdict(base_config))
        setattr(cfg, attr, False)
        cfg.label = label
        try:
            results[label] = run_strategy_backtest(cfg)
        except Exception as e:
            logger.warning("Ablation %s failed: %s", label, e)
    return results


# ── Output & comparison ────────────────────────────────────────────────────

def save_result(result: BacktestResult, path: Path | None = None) -> Path:
    if path is None:
        path = OUTPUT_DIR / f"strategy_backtest_{result.config.label}.json"
    OUTPUT_DIR.mkdir(exist_ok=True)
    payload = {
        "config": asdict(result.config),
        "metrics": result.metrics,
        "benchmark_metrics": result.benchmark_metrics,
        "caveats": result.caveats,
        "trade_count": len(result.trades),
        "first_date": result.equity_curve.index[0].isoformat() if not result.equity_curve.empty else None,
        "last_date": result.equity_curve.index[-1].isoformat() if not result.equity_curve.empty else None,
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def comparison_table(results: dict[str, BacktestResult]) -> str:
    """Render a comparison table across strategy variants + benchmarks."""
    lines = [
        f"{'Variant':<22} {'CAGR':>7} {'Sharpe':>7} {'MaxDD':>8} {'Sortino':>8} {'Vol':>7} {'Trades':>7} {'Win%':>6}",
        "-" * 80,
    ]
    for label, r in results.items():
        m = r.metrics
        lines.append(
            f"{label:<22} {m.get('cagr',0)*100:>6.1f}% "
            f"{m.get('sharpe',0):>7.2f} {m.get('max_drawdown',0)*100:>7.1f}% "
            f"{m.get('sortino',0):>8.2f} {m.get('volatility_ann',0)*100:>6.1f}% "
            f"{m.get('n_trades',0):>7} {m.get('win_rate',0)*100:>5.0f}%"
        )
    # Pull benchmarks from full_strategy result
    if "full_strategy" in results:
        for bk, bm in results["full_strategy"].benchmark_metrics.items():
            lines.append(
                f"  bench: {bk:<14} {bm.get('cagr',0)*100:>6.1f}% "
                f"{bm.get('sharpe',0):>7.2f} {bm.get('max_drawdown',0)*100:>7.1f}% "
                f"{bm.get('sortino',0):>8.2f} {bm.get('volatility_ann',0)*100:>6.1f}% "
                f"{'-':>7} {'-':>6}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    # Quick smoke test on a small universe + 2-year window
    small_universe = ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "JNJ", "WMT", "JPM",
                       "XOM", "PG", "KO", "INTC"]
    cfg = BacktestConfig(
        start_date="2023-01-01",
        end_date="2025-12-31",
        universe=small_universe,
        initial_capital=100_000,
        rebalance_frequency="weekly",
    )
    result = run_strategy_backtest(cfg)
    save_result(result)
    print(f"\n{comparison_table({'full_strategy': result})}")
    print(f"\nCaveats: {result.caveats['v1_simplifications']}")
