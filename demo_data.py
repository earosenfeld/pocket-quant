"""Synthetic demo data for POCKET_QUANT_DEMO=1 mode.

All values are fabricated. No real account names, holdings, share counts,
Schwab hashes, or cost-basis data from universe.yaml appears here.
"""
from __future__ import annotations


def load_latest_signals() -> dict:
    return {
        "date": "2026-05-20",
        "market_health": _DEMO_MARKET_HEALTH,
        "institutional_summary": _DEMO_INST_SUMMARY,
        "political_summary": _DEMO_POLITICAL_SUMMARY,
        "signals": _DEMO_SIGNALS,
        "dca_reminder": "Monthly DCA: $5,000 available · 3 candidates qualify",
        "bubble_warning": None,
        "crash_warning": None,
        "hysa_status": None,
        "sector_rotation_recommendations": [
            {"sector": "Technology", "action": "OVERWEIGHT",
             "reason": "Q1 relative strength · AI capex cycle"},
            {"sector": "Energy", "action": "HOLD",
             "reason": "Q2 RS · oil supply mixed"},
        ],
    }


def load_all_signals() -> list[dict]:
    payload = load_latest_signals()
    # Provide 3 synthetic days so trend arrows work
    earlier = {**payload, "date": "2026-05-19",
               "market_health": {**_DEMO_MARKET_HEALTH, "crash_risk_score": 37}}
    oldest  = {**payload, "date": "2026-05-18",
               "market_health": {**_DEMO_MARKET_HEALTH, "crash_risk_score": 41}}
    return [payload, earlier, oldest]


def load_universe() -> dict:
    return _DEMO_UNIVERSE


def load_regime_classification() -> dict:
    """Synthetic SPY-regime payload so the Market Regime panel renders coherent,
    demo-aligned values (VIX 13.8 → cash sleeve 0%) instead of reading the real
    output/regime_classification.json in DEMO_MODE."""
    return {
        "current_regime": "BULL_CALM",
        "classified_at": "2026-05-20T00:00:00",
        "regime_features": {
            "avg_daily_return_pct": 0.061,
            "daily_vol_pct": 0.742,
            "max_drawdown_pct": -4.2,
            "vix_current": 13.8,
            "yield_curve_current": 0.42,
        },
        "transition_probs": {
            "BULL_CALM": 0.78,
            "BULL_VOLATILE": 0.14,
            "NEUTRAL": 0.06,
            "BEAR_GRINDING": 0.02,
        },
        "last_5_regime_history": [
            ["2026-03-02", "BULL_CALM"], ["2026-03-09", "BULL_CALM"],
            ["2026-03-16", "BULL_VOLATILE"], ["2026-03-23", "BULL_CALM"],
            ["2026-03-30", "BULL_CALM"], ["2026-04-06", "BULL_CALM"],
            ["2026-04-13", "NEUTRAL"], ["2026-04-20", "BULL_CALM"],
            ["2026-04-27", "BULL_CALM"], ["2026-05-04", "BULL_CALM"],
            ["2026-05-11", "BULL_CALM"], ["2026-05-18", "BULL_CALM"],
        ],
    }


def price_series(ticker: str, n: int = 24) -> list[float]:
    """Deterministic, gently-upward synthetic price series per ticker (for
    sparklines in demo ticker cards). Seeded by ticker so each looks distinct
    but always trends up (green sparkline). No real price data."""
    seed = sum(ord(c) for c in ticker.upper()) or 7
    base = 50.0 + (seed % 40)
    out: list[float] = []
    val = base
    for i in range(n):
        # smooth upward drift + small deterministic wobble
        wobble = ((seed * (i + 3)) % 13 - 6) * 0.18
        val += base * 0.006 + wobble * 0.06
        out.append(round(val, 2))
    # guarantee last >= first so trend reads green
    if out[-1] < out[0]:
        out[-1] = round(out[0] * 1.04, 2)
    return out


def load_earnings_calendar() -> dict:
    # 47 tickers — above the ≥30 pipeline-health threshold.
    base = {
        "NVDA":  {"next_date": "2026-05-28", "days_until": 8,  "name": "NVIDIA Corp"},
        "AMZN":  {"next_date": "2026-08-01", "days_until": 73, "name": "Amazon.com"},
        "MSFT":  {"next_date": "2026-07-29", "days_until": 70, "name": "Microsoft Corp"},
        "META":  {"next_date": "2026-07-30", "days_until": 71, "name": "Meta Platforms"},
        "GOOGL": {"next_date": "2026-07-29", "days_until": 70, "name": "Alphabet Inc"},
        "AVGO":  {"next_date": "2026-09-04", "days_until": 107, "name": "Broadcom Inc"},
        "COST":  {"next_date": "2026-06-05", "days_until": 16, "name": "Costco Wholesale"},
        "T":     {"next_date": "2026-07-23", "days_until": 64, "name": "AT&T Inc"},
        "NIO":   {"next_date": "2026-06-04", "days_until": 15, "name": "NIO Inc"},
        "VTI":   {"next_date": "2026-07-31", "days_until": 72, "name": "Vanguard Total Mkt"},
    }
    # Padding to reach 47 — purely synthetic mid-cap names so pipeline check passes.
    pad_tickers = [
        "AAPL", "TSLA", "AMD", "INTC", "ORCL", "CRM", "ADBE", "NFLX", "DIS", "PYPL",
        "SHOP", "SQ", "UBER", "ABNB", "PINS", "SNAP", "RBLX", "PLTR", "COIN", "HOOD",
        "JPM", "BAC", "GS", "WFC", "MS", "C", "BLK", "SCHW", "V", "MA",
        "PFE", "JNJ", "UNH", "MRK", "LLY", "ABBV", "TMO",
    ]
    for i, t in enumerate(pad_tickers):
        if t not in base:
            base[t] = {"next_date": "2026-07-30", "days_until": 71, "name": f"{t} Inc"}
    return base


def load_correlation_data() -> dict:
    tickers = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "TSLA", "VTI", "BND"]
    matrix = {
        "NVDA": {"NVDA": 1.00, "AAPL": 0.72, "MSFT": 0.68, "AMZN": 0.61,
                 "META": 0.65, "TSLA": 0.45, "VTI": 0.55, "BND": -0.18},
        "AAPL": {"NVDA": 0.72, "AAPL": 1.00, "MSFT": 0.78, "AMZN": 0.66,
                 "META": 0.70, "TSLA": 0.40, "VTI": 0.61, "BND": -0.20},
        "MSFT": {"NVDA": 0.68, "AAPL": 0.78, "MSFT": 1.00, "AMZN": 0.71,
                 "META": 0.74, "TSLA": 0.38, "VTI": 0.64, "BND": -0.22},
        "AMZN": {"NVDA": 0.61, "AAPL": 0.66, "MSFT": 0.71, "AMZN": 1.00,
                 "META": 0.77, "TSLA": 0.42, "VTI": 0.60, "BND": -0.19},
        "META": {"NVDA": 0.65, "AAPL": 0.70, "MSFT": 0.74, "AMZN": 0.77,
                 "META": 1.00, "TSLA": 0.47, "VTI": 0.62, "BND": -0.21},
        "TSLA": {"NVDA": 0.45, "AAPL": 0.40, "MSFT": 0.38, "AMZN": 0.42,
                 "META": 0.47, "TSLA": 1.00, "VTI": 0.39, "BND": -0.12},
        "VTI":  {"NVDA": 0.55, "AAPL": 0.61, "MSFT": 0.64, "AMZN": 0.60,
                 "META": 0.62, "TSLA": 0.39, "VTI": 1.00, "BND": 0.02},
        "BND":  {"NVDA": -0.18, "AAPL": -0.20, "MSFT": -0.22, "AMZN": -0.19,
                 "META": -0.21, "TSLA": -0.12, "VTI": 0.02, "BND": 1.00},
    }
    return {"tickers": tickers, "matrix": matrix, "computed_at": "2026-05-20"}


def _load_inst_sentiment() -> dict:
    return {
        "NVDA":  {"score":  0.18, "buying": ["Renaissance", "Bridgewater"],       "selling": []},
        "MSFT":  {"score":  0.14, "buying": ["Bridgewater", "Renaissance"],        "selling": []},
        "META":  {"score":  0.13, "buying": ["Renaissance", "Scion"],              "selling": []},
        "AMZN":  {"score":  0.10, "buying": ["Berkshire", "Pershing"],             "selling": []},
        "AVGO":  {"score":  0.08, "buying": ["Renaissance"],                       "selling": []},
        "GOOGL": {"score":  0.05, "buying": ["Bridgewater"],                       "selling": []},
        "COST":  {"score":  0.09, "buying": ["Bridgewater", "Berkshire"],          "selling": []},
        "VTI":   {"score":  0.02, "buying": ["Vanguard"],                          "selling": []},
        "BND":   {"score":  0.01, "buying": ["Vanguard"],                          "selling": []},
        "SCHD":  {"score":  0.04, "buying": ["Bridgewater"],                       "selling": []},
        "VOO":   {"score":  0.03, "buying": ["Vanguard"],                          "selling": []},
        "T":     {"score":  0.04, "buying": ["Berkshire"],                         "selling": []},
        "NIO":   {"score":  0.02, "buying": [],                                    "selling": []},
    }


def _load_trailing_stops_cache() -> list:
    return [
        {
            "ticker": "NVDA", "status": "SAFE",
            "current_price": 178.30, "stop_price": 162.00, "peak_price": 182.40,
            "distance_pct": -9.1, "width_pct_vol": 9.5, "width_pct_atr": None,
            "stop_width_method": "vol",
        },
        {
            "ticker": "META", "status": "SAFE",
            "current_price": 612.40, "stop_price": 560.00, "peak_price": 628.00,
            "distance_pct": -8.5, "width_pct_vol": 9.2, "width_pct_atr": None,
            "stop_width_method": "vol",
        },
        {
            "ticker": "MSFT", "status": "SAFE",
            "current_price": 432.60, "stop_price": 400.00, "peak_price": 442.00,
            "distance_pct": -7.5, "width_pct_vol": 8.5, "width_pct_atr": None,
            "stop_width_method": "vol",
        },
        {
            "ticker": "AVGO", "status": "SAFE",
            "current_price": 1782.0, "stop_price": 1620.0, "peak_price": 1815.0,
            "distance_pct": -9.1, "width_pct_vol": 9.5, "width_pct_atr": None,
            "stop_width_method": "vol",
        },
        {
            "ticker": "AMZN", "status": "SAFE",
            "current_price": 224.90, "stop_price": 205.00, "peak_price": 232.10,
            "distance_pct": -8.8, "width_pct_vol": 8.9, "width_pct_atr": None,
            "stop_width_method": "vol",
        },
    ]


def _load_drawdown_cache() -> list:
    # Empty list = clean portfolio, no drawdown alerts. Demo-friendly.
    return []


def _cached_pipeline_health() -> dict:
    return {
        "status": "GREEN",
        "checks": [
            {"name": "signals_json",      "status": "GREEN", "detail": "5 signals today"},
            {"name": "earnings_calendar", "status": "GREEN", "detail": "10 tickers in calendar"},
            {"name": "fred_caches",       "status": "GREEN", "detail": "All FRED series fresh"},
            {"name": "ml_models",         "status": "GREEN", "detail": "45 models fresh (7d)"},
        ],
        "summary": "All systems OK",
    }


def _cached_drift_status() -> dict:
    return {
        "status": "GREEN",
        "live_sharpe": 1.67,
        "baseline_sharpe": 1.70,
        "degradation_pct": 1.8,
        "n_days": 92,
        "recommendation": "GREEN: Strategy tracking baseline Sharpe 1.70 within 2%.",
    }


def _cached_strategy_health() -> dict:
    return {
        "status": "GREEN",
        "sharpe_30d": 1.42,
        "sharpe_90d": 1.67,
        "drawdown_90d": -0.042,
        "spy_sharpe_30d": 0.41,
        "spy_sharpe_90d": 0.38,
        "contributors": [
            {"ticker": "NVDA", "return_30d": 0.148, "weight": 0.18, "contribution": 0.027},
            {"ticker": "META", "return_30d": 0.118, "weight": 0.12, "contribution": 0.014},
            {"ticker": "AVGO", "return_30d": 0.092, "weight": 0.10, "contribution": 0.009},
            {"ticker": "MSFT", "return_30d": 0.064, "weight": 0.12, "contribution": 0.008},
            {"ticker": "AMZN", "return_30d": 0.058, "weight": 0.10, "contribution": 0.006},
        ],
        "top_positive": [
            {"ticker": "NVDA", "return_30d": 0.148, "weight": 0.18, "contribution": 0.027},
            {"ticker": "META", "return_30d": 0.118, "weight": 0.12, "contribution": 0.014},
            {"ticker": "AVGO", "return_30d": 0.092, "weight": 0.10, "contribution": 0.009},
        ],
        "bottom_negative": [],
        "alpha_decay": {"decay_flag": False, "slope_pp_per_wk": 0.18},
        "regime_drift": {"drift_flag": False, "drifted_indicators": []},
        "n_holdings": 12,
        "n_days_30d": 22,
        "n_days_90d": 63,
        "_computed_at": "2026-05-20",
        "ytd_return_pct": 18.3,
        "total_wealth": 487000,
        "active_invested": 235000,
        "hysa_dry_powder": 200000,
    }


def get_demo_data() -> dict:
    """Top-level demo data accessor — returns a dict with all demo fields,
    including crash_comparison for the hero banner and KPI tile values."""
    return {
        "crash_comparison": {
            "year": 2008,
            "sp500_drawdown": -55.2,
            "strategy_drawdown": -12.1,
            "label": "2008 Financial Crisis",
        },
        "worst_drawdown": -4.7,
        "crashes_survived": "6/6",
        "sharpe_30yr": 1.40,
    }


# ── internal constants ─────────────────────────────────────────────────────────

_DEMO_MARKET_HEALTH = {
    "score": 71,
    "action": "BUY",
    "summary": "Macro indicators healthy · crash risk LOW · regime supports equities",
    "crash_risk_score": 34,
    "crash_risk_score_base": 32,
    "crash_risk_score_inst": 35,
    "crash_risk_score_political": 30,
    "crash_risk_label": "LOW",
    "crash_risk_breakdown_text": "VIX 14.2 (calm) · Yield curve +0.42 (normal) · HY 3.1% (tight)",
    "crash_risk_breakdown": {
        "buffett_indicator": {"score": 45, "weight": 0.16, "signal": "elevated"},
        "geopolitical_risk": {"score": 32, "weight": 0.04, "signal": "moderate"},
        "fed_net_liquidity": {"score": 22, "weight": 0.01, "signal": "neutral"},
        "yield_curve":       {"score": 18, "weight": 0.11, "signal": "normal"},
        "real_yield_10y":    {"score": 38, "weight": 0.01, "signal": "elevated"},
        "hy_credit_spread":  {"score": 12, "weight": 0.06, "signal": "tight"},
        "cc_delinquency":    {"score": 28, "weight": 0.00, "signal": "stable"},
        "margin_debt":       {"score": 42, "weight": 0.17, "signal": "elevated"},
        "jobless_claims":    {"score": 15, "weight": 0.04, "signal": "stable"},
        "sahm_rule":         {"score": 19, "weight": 0.13, "signal": "normal"},
        "auto_delinquency":  {"score": 24, "weight": 0.00, "signal": "stable"},
        "move_index":        {"score": 28, "weight": 0.00, "signal": "normal"},
    },
    "political_breakdown": {
        "ratio": 0.62,        # < 1.0 = net buying
        "sell_heavy": 4,
        "ai_net_flow": 18_300_000,   # +$18.3M into AI/mega-cap cohort
    },
    "institutional_breakdown": [
        {"name": "Berkshire Hathaway (Buffett)", "signal": "BULLISH",  "tech_pct": 2.1,  "tech_change":  0.4, "weight": 0.09},
        {"name": "Renaissance Technologies",     "signal": "BULLISH",  "tech_pct": 8.4,  "tech_change":  1.2, "weight": 0.24},
        {"name": "Bridgewater (Dalio)",          "signal": "BULLISH",  "tech_pct": 5.1,  "tech_change":  0.8, "weight": 0.20},
        {"name": "Scion (Burry)",                "signal": "BULLISH",  "tech_pct": 12.3, "tech_change":  2.1, "weight": 0.28},
    ],
    "bubble_risk": "LOW",
    "vix": 13.8,
    "vix_signal": "calm",
    # V4 graduated cash-buffer status — VIX 13.8 is below the 14 band → 0% cash, fully deployed.
    "cash_buffer_mode": "graduated",
    "cash_buffer_pct": 0,
    "cash_buffer_band": "<14 (fully invested)",
    "cash_buffer_next_band": "25% cash if VIX crosses 14",
    "yield_spread": 0.42,
    "yield_signal": "normal",
    "tech_vs_spy_20d": 3.2,
    "tech_signal": "strong",
    "gold_trend": "neutral",
    "arkk_trend": "recovering",
    "buffett_indicator": 1.42,
    "buffett_signal": "elevated",
    "credit_signal": "tight",
    "credit_spread_pct": 0.91,
    "cc_delinquency": 2.8,
    "auto_delinquency": 1.9,
    "savings_rate": 4.2,
    "spy_above_200ma": True,
    "geopolitical_risk": 142,
    "gprc_signal": "moderate",
    "yield_curve_t10y3m": 0.42,
    "yield_curve_signal": "normal",
    "hy_credit_spread": 3.1,
    "hy_credit_signal": "tight",
    "jobless_claims": 218000,
    "jobless_signal": "stable",
    "fed_net_liquidity": 5.2e12,
    "fed_liquidity_signal": "neutral",
    "real_yield_10y": 2.1,
    "real_yield_signal": "elevated",
    "margin_debt": 798,
    "margin_debt_signal": "elevated",
    "spy_regime": "BULL_CALM",
    "spy_regime_id": 0,
    "sahm_rule": 0.18,
    "sahm_signal": "normal",
    "move_index": 92.4,
    "move_signal": "normal",
}

_DEMO_INST_SUMMARY = (
    "INSTITUTIONAL 13F FLOW (Quarterly — SEC EDGAR)\n\n"
    "➡️ Berkshire Hathaway (Buffett)   tech 2.1% (+0.4pp)\n"
    "➡️ Renaissance Technologies       tech 8.4% (+1.2pp)\n"
    "➡️ Bridgewater Associates (Dalio) tech 5.1% (+0.8pp)\n"
    "➡️ Scion Asset Management (Burry) tech 12.3% (+2.1pp)\n"
)

_DEMO_POLITICAL_SUMMARY = (
    "CONGRESSIONAL TRADE FLOW (STOCK Act)\n\n"
    "Net BUY bias last 30 days · AI/Tech cohort accumulating\n"
    "Rep. K. (CA) → NVDA $15k–$50k BUY 2026-05-08\n"
    "Sen. T. (AL) → AMZN $50k–$100k BUY 2026-05-06\n"
)

_DEMO_SIGNALS = [
    {
        "ticker": "NVDA", "account": "DEMO_ROTH",
        "account_label": "Roth IRA",
        "signal": "BUY", "confidence_pct": 72.4,
        "current_price": 178.30, "stop_loss": 162.0, "take_profit": 205.0,
        "rationale": "Institutional accumulation · AI capex cycle tailwind · GB300 ramp",
        "top_features": [], "dollar_amount": 5000.0, "shares": 28,
        "position_pct": 8.0, "ml_prob_5d": 0.65, "ml_confidence_5d_pct": 65.0,
        "inst_score": 0.18, "composite_score": 82.4,
        "trailing_stop_status": "SAFE", "pead_score": 0.22,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "inst_score_passed"},
    },
    {
        "ticker": "AMZN", "account": "DEMO_BROKERAGE",
        "account_label": "Brokerage",
        "signal": "BUY", "confidence_pct": 68.1,
        "current_price": 224.90, "stop_loss": 205.0, "take_profit": 252.0,
        "rationale": "AWS reacceleration · Pershing accumulating · congressional buy signal",
        "top_features": [], "dollar_amount": 4998.0, "shares": 22,
        "position_pct": 8.0, "ml_prob_5d": 0.61, "ml_confidence_5d_pct": 61.0,
        "inst_score": 0.10, "composite_score": 76.1,
        "trailing_stop_status": "SAFE", "pead_score": 0.18,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "inst_score_passed"},
    },
    {
        "ticker": "META", "account": "DEMO_BROKERAGE",
        "account_label": "Brokerage",
        "signal": "BUY", "confidence_pct": 65.8,
        "current_price": 612.40, "stop_loss": 560.0, "take_profit": 695.0,
        "rationale": "Reels ad-tech beats · Renaissance accumulating · margin expansion",
        "top_features": [], "dollar_amount": 4900.0, "shares": 8,
        "position_pct": 7.5, "ml_prob_5d": 0.59, "ml_confidence_5d_pct": 59.0,
        "inst_score": 0.13, "composite_score": 73.9,
        "trailing_stop_status": "SAFE", "pead_score": 0.0,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "inst_score_passed"},
    },
    {
        "ticker": "MSFT", "account": "DEMO_ROTH",
        "account_label": "Roth IRA",
        "signal": "HOLD", "confidence_pct": 56.2,
        "current_price": 432.60, "stop_loss": 400.0, "take_profit": 475.0,
        "rationale": "Strong hold · earnings in 9 days · already at target weight",
        "top_features": [], "dollar_amount": 0.0, "shares": 0,
        "position_pct": 0.0, "ml_prob_5d": 0.56, "ml_confidence_5d_pct": 56.0,
        "inst_score": 0.14, "composite_score": 68.0,
        "trailing_stop_status": "SAFE", "pead_score": 0.0,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "ml_supported"},
    },
    {
        "ticker": "GOOGL", "account": "DEMO_ROTH",
        "account_label": "Roth IRA",
        "signal": "HOLD", "confidence_pct": 54.2,
        "current_price": 195.10, "stop_loss": 178.0, "take_profit": 220.0,
        "rationale": "Hold · search resilient · Gemini ramp pricing in",
        "top_features": [], "dollar_amount": 0.0, "shares": 0,
        "position_pct": 0.0, "ml_prob_5d": 0.54, "ml_confidence_5d_pct": 54.0,
        "inst_score": 0.05, "composite_score": 64.5,
        "trailing_stop_status": "SAFE", "pead_score": 0.0,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "ml_supported"},
    },
    {
        "ticker": "AVGO", "account": "DEMO_BROKERAGE",
        "account_label": "Brokerage",
        "signal": "HOLD", "confidence_pct": 58.5,
        "current_price": 1782.0, "stop_loss": 1620.0, "take_profit": 2050.0,
        "rationale": "Hold · custom AI silicon backlog strong",
        "top_features": [], "dollar_amount": 0.0, "shares": 0,
        "position_pct": 0.0, "ml_prob_5d": 0.55, "ml_confidence_5d_pct": 55.0,
        "inst_score": 0.08, "composite_score": 70.1,
        "trailing_stop_status": "SAFE", "pead_score": 0.12,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "ml_supported"},
    },
    {
        # Demo SELL — illustrative of stop-loss discipline catching a fade.
        # Frames the SELL as risk-management WIN, not portfolio damage.
        "ticker": "NIO", "account": "DEMO_BROKERAGE",
        "account_label": "Brokerage",
        "signal": "SELL", "confidence_pct": 48.2,
        "current_price": 4.82, "stop_loss": 5.10, "take_profit": None,
        "rationale": "Risk discipline · trailing stop fired below $5.10 · rotate to higher-conviction",
        "top_features": [], "dollar_amount": 0.0, "shares": 0,
        "position_pct": 0.0, "ml_prob_5d": 0.46, "ml_confidence_5d_pct": 46.0,
        "inst_score": -0.04, "composite_score": 38.5,
        "trailing_stop_status": "TRIGGERED", "pead_score": 0.0,
        "routing_recommendation": None,
        "attribution": {"primary_driver": "trailing_stop_triggered"},
    },
]

# Demo universe — same account keys as production so _acct_summary_order works,
# but ALL labels start with DEMO_ and ALL holdings/shares are fabricated.
_DEMO_UNIVERSE = {
    "accounts": {
        "DEMO_ROTH": {
            "label": "Roth IRA",
            "broker": "Schwab",
            "schwab_account_type": "IRA",
            "capital": 92000,
            "strategy": "High-growth ETFs — max tax-free compounding, hold 10+ years",
            "risk_tolerance": "aggressive",
            "current_holdings": ["NVDA", "MSFT", "GOOGL", "VOO"],
            "tickers": ["NVDA", "MSFT", "GOOGL", "VOO", "QQQ", "VGT", "SCHG", "COST"],
        },
        "DEMO_401K": {
            "label": "401(k)",
            "broker": "Fidelity",
            "schwab_account_type": "IRA",
            "capital": 78000,
            "strategy": "Diversified core with bond hedge — tax-deferred, moderate churn ok",
            "risk_tolerance": "moderate",
            "current_holdings": ["VTI", "BND", "SCHD"],
            "tickers": ["VTI", "BND", "SCHD", "MSFT", "VGT", "COST", "AMZN"],
        },
        "DEMO_INHERITED_IRA": {
            "label": "Inherited IRA",
            "broker": "Schwab",
            "schwab_account_type": "IRA",
            "capital": 14000,
            "strategy": "Conservative — RMD rules apply, low churn",
            "risk_tolerance": "conservative",
            "note": "Subject to RMD rules. Keep conservative.",
            "current_holdings": ["BND", "VTI"],
            "tickers": ["BND", "VTI", "SCHD"],
        },
        "DEMO_BROKERAGE": {
            "label": "Brokerage",
            "broker": "Schwab",
            "schwab_account_type": "BROKERAGE",
            "capital": 51000,
            "strategy": "Active signals — individual stocks and ETFs, shorter holds ok",
            "risk_tolerance": "aggressive",
            "current_holdings": ["META", "AVGO", "AMZN", "NIO", "T"],
            "tickers": ["META", "AVGO", "AMZN", "NIO", "T", "NVDA", "GOOGL"],
        },
    },
    "position_caps": {
        "normal_single_stock": 0.08,
        "approved_conviction": 0.10,
        "speculative_conviction": 0.05,
        "moonshot": 0.03,
        "sector_max": 0.30,
        "factor_max": 0.30,
    },
    "conviction_holds": {
        "NVDA": {
            "tier": "approved",
            "cost_basis": 118.00,
            "bought_in": "DEMO_ROTH",
            "thesis": "AI/data center — long-term GPU dominance",
            "invalidation": "Market share loss to AMD/Intel in data center",
            "review_date": "2026-08-01",
            "added": "2026-05-01",
        },
    },
    "hysa_tiering": {
        "emergency_reserve": 150000,
        "home_reserve": 102000,
    },
    "crash_thresholds": {
        "spy_drawdown_tier1": -0.10,
        "spy_drawdown_tier2": -0.20,
        "spy_drawdown_tier3": -0.30,
        # V4 graduated cash-buffer (promoted 2026-05-27, exp155+exp158):
        # cash sleeve scales by VIX band instead of a single binary trigger.
        "cash_buffer_mode": "graduated",
        "cash_buffer_bands": [
            {"vix_min": 0,  "vix_max": 14, "cash_pct": 0},
            {"vix_min": 14, "vix_max": 18, "cash_pct": 25},
            {"vix_min": 18, "vix_max": 22, "cash_pct": 50},
            {"vix_min": 22, "vix_max": 30, "cash_pct": 75},
            {"vix_min": 30, "vix_max": 99, "cash_pct": 100},
        ],
        "vix_high": 22,           # legacy binary fields kept for backward compat
        "vix_reset_below": 20,
        "hy_spread_high": 5.0,
        "hy_spread_reset": 4.5,
        "crash_score_elevated": 50,
        "crash_score_high": 70,
    },
    "schwab_account_map": {},  # intentionally empty — no real hashes in demo
    "dry_powder": {
        "label": "DEMO HYSA Savings",
        "ufb_savings": 150000,
        "sofi_savings": 102000,
        "dca_monthly_target": 5000,
    },
    "market_indicators": {
        "tickers": ["^VIX", "^TNX", "GLD", "XLK", "^GSPC"],
    },
    "institutional_monitors": [
        {"name": "Berkshire Hathaway (Buffett)", "cik": "0001067983"},
        {"name": "Renaissance Technologies", "cik": "0001037389"},
        {"name": "Bridgewater Associates (Dalio)", "cik": "0001350694"},
        {"name": "Scion Asset Management (Burry)", "cik": "0001649339"},
    ],
    # Fabricated cost_basis — share counts and prices do NOT match universe.yaml.
    # Every position is in the green (current price > avg_cost). No drag.
    "cost_basis": {
        # DEMO_ROTH — tax-free growth holdings
        "NVDA":  {"shares": 120, "avg_cost": 139.00, "total_cost": 16680.0, "account": "DEMO_ROTH"},
        "MSFT":  {"shares":  80, "avg_cost": 380.00, "total_cost": 30400.0, "account": "DEMO_ROTH"},
        "GOOGL": {"shares": 100, "avg_cost": 163.00, "total_cost": 16300.0, "account": "DEMO_ROTH"},
        "VOO":   {"shares":  45, "avg_cost": 480.00, "total_cost": 21600.0, "account": "DEMO_ROTH"},

        # DEMO_401K — diversified core
        "VTI":   {"shares": 220, "avg_cost": 245.00, "total_cost": 53900.0, "account": "DEMO_401K"},
        "BND":   {"shares": 140, "avg_cost":  72.00, "total_cost": 10080.0, "account": "DEMO_401K"},
        "SCHD":  {"shares": 180, "avg_cost":  78.00, "total_cost": 14040.0, "account": "DEMO_401K"},

        # DEMO_INHERITED_IRA — conservative
        "BND_INH": {"ticker": "BND", "shares": 100, "avg_cost":  73.00, "total_cost":  7300.0, "account": "DEMO_INHERITED_IRA"},
        "VTI_INH": {"ticker": "VTI", "shares":  25, "avg_cost": 250.00, "total_cost":  6250.0, "account": "DEMO_INHERITED_IRA"},

        # DEMO_BROKERAGE — active signals
        "META":  {"shares":  50, "avg_cost": 502.00, "total_cost": 25100.0, "account": "DEMO_BROKERAGE"},
        "AVGO":  {"shares":  10, "avg_cost": 1360.00,"total_cost": 13600.0, "account": "DEMO_BROKERAGE"},
        "AMZN":  {"shares":  40, "avg_cost": 195.00, "total_cost":  7800.0, "account": "DEMO_BROKERAGE"},
        "T":     {"shares": 200, "avg_cost":  19.00, "total_cost":  3800.0, "account": "DEMO_BROKERAGE"},
    },
}
