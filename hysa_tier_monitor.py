"""
HYSA tier monitor — daily crash dry-powder unlock status.

Checks SPY drawdown from 60-day peak and FRED macro conditions to determine
which HYSA deployment tier is active per STRATEGY.md §11.

Tiers (mirroring universe.yaml crash_thresholds):
  Tier 0: SPY < 10% drawdown — hold dry powder
  Tier 1: SPY -10% from 60d peak  → Rollover IRA cash (~$20k)
  Tier 2: SPY -20%               → HYSA crash dry powder (~$50-75k)
  Tier 3: SPY -30% + all macro conditions green → aggressive HYSA deploy
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml
import yfinance as yf

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 60
UNIVERSE_YAML = Path(__file__).parent / "universe.yaml"

TIER1_DRAWDOWN = -0.10
TIER2_DRAWDOWN = -0.20
TIER3_DRAWDOWN = -0.30

# Tier 3 macro condition thresholds
JOBLESS_CLAIMS_GREEN = 250_000    # ICSA below this = strong labor market
HY_SPREAD_GREEN = 5.0             # BAMLH0A0HYM2 below this = credit not stressed
PERSONAL_CASH_FLOOR = 100_000     # minimum deployable HYSA buffer required


def _load_config() -> dict:
    try:
        with open(UNIVERSE_YAML) as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("Failed to load universe.yaml: %s", e)
        return {}


def _latest_fred(series_id: str) -> Optional[float]:
    """Thin wrapper — import at call time so test patches resolve correctly."""
    try:
        from market_health import _latest_fred as mh_fred
        return mh_fred(series_id)
    except Exception as e:
        logger.warning("FRED fetch failed for %s: %s", series_id, e)
        return None


def compute_spy_drawdown(asof_date: Optional[str] = None, lookback_days: int = LOOKBACK_DAYS) -> dict:
    """
    Compute SPY drawdown from its lookback_days peak.

    Returns dict with keys: drawdown_pct, peak_date, peak_close, current_close.
    On data failure, returns error key instead of raising.
    """
    end = datetime.today() if asof_date is None else datetime.strptime(asof_date, "%Y-%m-%d")
    start = end - timedelta(days=lookback_days + 10)  # buffer for weekends/holidays

    try:
        raw = yf.download(
            "SPY",
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        if raw is None or raw.empty:
            logger.warning("SPY download returned empty — cannot compute drawdown")
            return {"drawdown_pct": 0.0, "peak_date": None, "peak_close": None,
                    "current_close": None, "error": "no_data"}

        closes = raw["Close"]
        if isinstance(closes, pd.DataFrame):
            closes = closes.iloc[:, 0]
        closes = closes.squeeze().dropna()

        if closes.empty:
            logger.warning("SPY close series empty after dropna")
            return {"drawdown_pct": 0.0, "peak_date": None, "peak_close": None,
                    "current_close": None, "error": "empty_series"}

        peak_idx = closes.idxmax()
        peak_close = float(closes.max())
        current_close = float(closes.iloc[-1])
        drawdown_pct = (current_close - peak_close) / peak_close

        return {
            "drawdown_pct": round(drawdown_pct, 4),
            "peak_date": str(peak_idx.date()) if hasattr(peak_idx, "date") else str(peak_idx),
            "peak_close": round(peak_close, 2),
            "current_close": round(current_close, 2),
        }

    except Exception as e:
        logger.warning("SPY drawdown computation failed: %s", e)
        return {"drawdown_pct": 0.0, "peak_date": None, "peak_close": None,
                "current_close": None, "error": str(e)}


def _evaluate_tier3_conditions(config: dict) -> tuple[list[str], list[str]]:
    """
    Check Tier 3 macro gates. Returns (conditions_met, conditions_failed).
    Skips any condition where FRED data is unavailable (graceful degradation).
    """
    met: list[str] = []
    failed: list[str] = []

    # Gate 1: Jobless claims (FRED ICSA) — labor market health
    jobless = _latest_fred("ICSA")
    if jobless is not None:
        if jobless < JOBLESS_CLAIMS_GREEN:
            met.append(f"jobless_claims {jobless:,.0f} < {JOBLESS_CLAIMS_GREEN:,.0f} GREEN")
        else:
            failed.append(f"jobless_claims {jobless:,.0f} >= {JOBLESS_CLAIMS_GREEN:,.0f} WEAK")
    else:
        logger.warning("Tier 3: ICSA unavailable — skipping jobless gate")

    # Gate 2: HY credit spread (FRED BAMLH0A0HYM2) — credit market stress
    hy_spread = _latest_fred("BAMLH0A0HYM2")
    if hy_spread is not None:
        if hy_spread < HY_SPREAD_GREEN:
            met.append(f"hy_spread {hy_spread:.2f}% < {HY_SPREAD_GREEN}% GREEN")
        else:
            failed.append(f"hy_spread {hy_spread:.2f}% >= {HY_SPREAD_GREEN}% STRESS")
    else:
        logger.warning("Tier 3: BAMLH0A0HYM2 unavailable — skipping credit gate")

    # Gate 3: Personal cash buffer (total HYSA minus reserved amounts)
    try:
        dp = config.get("dry_powder", {})
        ht = config.get("hysa_tiering", {})
        total_hysa = dp.get("ufb_savings", 0) + dp.get("sofi_savings", 0)
        emergency = ht.get("emergency_reserve", 100_000)
        home = ht.get("home_reserve", 35_000)
        personal_cash = total_hysa - emergency - home
        if personal_cash >= PERSONAL_CASH_FLOOR:
            met.append(f"personal_cash ${personal_cash:,.0f} >= ${PERSONAL_CASH_FLOOR:,.0f} GREEN")
        else:
            failed.append(f"personal_cash ${personal_cash:,.0f} < ${PERSONAL_CASH_FLOOR:,.0f} LOW")
    except Exception as e:
        logger.warning("Tier 3 personal cash check failed: %s", e)

    return met, failed


def compute_hysa_tier_status(asof_date: Optional[str] = None) -> dict:
    """
    Determine which HYSA deployment tier (if any) is currently unlocked.

    Returns dict with: tier, unlocked_amount, conditions_met, conditions_failed,
    spy_drawdown_pct, peak_date, peak_close, current_close, crash_dry_powder_total.
    """
    config = _load_config()
    spy_dd = compute_spy_drawdown(asof_date=asof_date)
    drawdown_pct = spy_dd.get("drawdown_pct", 0.0)

    # Compute available amounts from config
    dp = config.get("dry_powder", {})
    ht = config.get("hysa_tiering", {})
    total_hysa = dp.get("ufb_savings", 0) + dp.get("sofi_savings", 0)
    emergency = ht.get("emergency_reserve", 100_000)
    home = ht.get("home_reserve", 35_000)
    crash_dry_powder = max(0, total_hysa - emergency - home)

    # Tier 1: Rollover IRA cash portion (~$20k per STRATEGY.md §11)
    tier1_amount = 20_000

    # Hard fallback if SPY data unavailable
    if spy_dd.get("error"):
        return {
            "tier": 0,
            "unlocked_amount": 0,
            "conditions_met": [],
            "conditions_failed": [f"SPY data unavailable: {spy_dd['error']}"],
            "spy_drawdown_pct": 0.0,
            "peak_date": None,
            "peak_close": None,
            "current_close": None,
            "crash_dry_powder_total": crash_dry_powder,
            "tier1_amount": tier1_amount,
            "recommendation": "HOLD_DRY",
            "reason": "Cannot determine drawdown — defaulting to hold",
        }

    conditions_met: list[str] = []
    conditions_failed: list[str] = []
    tier = 0
    unlocked_amount = 0

    if drawdown_pct <= TIER1_DRAWDOWN:
        tier = 1
        unlocked_amount = tier1_amount
        conditions_met.append(
            f"SPY drawdown {drawdown_pct:.1%} <= {TIER1_DRAWDOWN:.0%} (Tier 1 threshold met)"
        )

    if drawdown_pct <= TIER2_DRAWDOWN:
        tier = 2
        unlocked_amount = crash_dry_powder
        conditions_met = [
            f"SPY drawdown {drawdown_pct:.1%} <= {TIER2_DRAWDOWN:.0%} (Tier 2 threshold met)"
        ]

    if drawdown_pct <= TIER3_DRAWDOWN:
        t3_met, t3_failed = _evaluate_tier3_conditions(config)
        spy_label = f"SPY drawdown {drawdown_pct:.1%} <= {TIER3_DRAWDOWN:.0%} (SPY meets Tier 3)"
        if t3_failed:
            # SPY qualifies but macro conditions prevent Tier 3 — cap at Tier 2
            conditions_met = [spy_label] + [f"[T3 OK] {c}" for c in t3_met]
            conditions_failed = t3_failed
        else:
            tier = 3
            unlocked_amount = crash_dry_powder
            conditions_met = [spy_label] + [f"[T3 OK] {c}" for c in t3_met]
            conditions_failed = []

    return {
        "tier": tier,
        "unlocked_amount": unlocked_amount,
        "conditions_met": conditions_met,
        "conditions_failed": conditions_failed,
        "spy_drawdown_pct": drawdown_pct,
        "peak_date": spy_dd.get("peak_date"),
        "peak_close": spy_dd.get("peak_close"),
        "current_close": spy_dd.get("current_close"),
        "crash_dry_powder_total": crash_dry_powder,
        "tier1_amount": tier1_amount,
    }


def should_deploy_today(asof_date: Optional[str] = None) -> dict:
    """
    Daily dashboard wrapper — returns a single deploy/hold recommendation.

    Returns dict with: recommend, amount_eligible, reason, tier,
    spy_drawdown_pct, conditions_met, conditions_failed.
    """
    status = compute_hysa_tier_status(asof_date=asof_date)
    tier = status["tier"]
    spy_dd = status["spy_drawdown_pct"]
    amount = status["unlocked_amount"]

    if tier == 0:
        recommend = "HOLD_DRY"
        reason = (
            f"SPY drawdown {spy_dd:.1%} — below Tier 1 threshold ({TIER1_DRAWDOWN:.0%}). "
            "No deployment warranted. Hold dry powder."
        )
    elif tier == 1:
        recommend = "DEPLOY_TIER_1"
        reason = (
            f"SPY down {spy_dd:.1%} from {LOOKBACK_DAYS}d peak. "
            f"Rollover IRA cash eligible (~${amount:,.0f}). "
            "Deploy into high-quality equity/ETF per allocation plan."
        )
    elif tier == 2:
        recommend = "DEPLOY_TIER_2"
        reason = (
            f"SPY down {spy_dd:.1%} from {LOOKBACK_DAYS}d peak. "
            f"HYSA crash dry powder eligible (~${amount:,.0f}). "
            "Deploy systematically into quality names over 2-4 weeks."
        )
    else:
        recommend = "DEPLOY_TIER_3"
        reason = (
            f"SPY down {spy_dd:.1%} — AGGRESSIVE deployment authorized. "
            f"All macro conditions green. Eligible: ~${amount:,.0f}. "
            "Size up positions. Compressed timeline."
        )

    return {
        "recommend": recommend,
        "amount_eligible": amount,
        "reason": reason,
        "tier": tier,
        "spy_drawdown_pct": spy_dd,
        "conditions_met": status["conditions_met"],
        "conditions_failed": status["conditions_failed"],
    }
