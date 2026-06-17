"""
Sector rotation playbook — detect leadership flips and suggest ETF rotations.

Identifies sectors that flipped from lagging to leading (ROTATE_IN) or from
leading to lagging (ROTATE_OUT) using 60-day relative performance vs SPY.
Generates read-only ETF buy/sell recommendations with defensive bias when
crash risk is elevated.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"

# 11 GICS SPDR sectors with their recommendation ETFs
SECTOR_ETFS = {
    "XLK":  "Tech",
    "XLF":  "Financials",
    "XLV":  "Healthcare",
    "XLE":  "Energy",
    "XLI":  "Industrials",
    "XLP":  "Cons. Staples",
    "XLY":  "Cons. Discretionary",
    "XLU":  "Utilities",
    "XLB":  "Materials",
    "XLC":  "Communication",
    "XLRE": "Real Estate",
}

DEFENSIVE_ETFS = {"XLP", "XLU", "XLV"}

ROTATION_THRESHOLD_PP = 3.0  # minimum relative-return change to qualify as a flip
TOP_N = 3                    # leaders = top 3
BOT_N = 3                    # laggards = bottom 3


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _tag_leaders_laggards(sectors: list[dict]) -> None:
    """Tag is_leader / is_laggard in-place based on rank."""
    total = len(sectors)
    for s in sectors:
        s["is_leader"] = s["rank"] <= TOP_N
        s["is_laggard"] = s["rank"] > max(0, total - BOT_N)


def _compute_leadership_from_prices(asof_date: datetime) -> list[dict]:
    """
    Compute sector 60-day relative return vs SPY as of asof_date.
    Returns list sorted by rel_60d descending, tagged with rank.
    """
    from data_pipeline import fetch_ohlcv

    end = asof_date.strftime("%Y-%m-%d")
    start = (asof_date - timedelta(days=140)).strftime("%Y-%m-%d")

    spy = fetch_ohlcv("SPY", start, end)
    if spy is None or spy.empty:
        return []
    spy_close = spy["Close"].squeeze()

    def _rel60(close):
        combined = close.reindex(spy_close.index).dropna()
        spy_aligned = spy_close.reindex(combined.index).dropna()
        combined = combined.reindex(spy_aligned.index)
        if len(combined) < 62:
            return None
        ret_sector = float(combined.iloc[-1] / combined.iloc[-62] - 1) * 100
        ret_spy = float(spy_aligned.iloc[-1] / spy_aligned.iloc[-62] - 1) * 100
        return round(ret_sector - ret_spy, 2)

    results = []
    for ticker, name in SECTOR_ETFS.items():
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty:
                continue
            close = df["Close"].squeeze()
            rel = _rel60(close)
            if rel is None:
                continue
            results.append({"ticker": ticker, "name": name, "rel_60d": rel})
        except Exception as e:
            logger.debug("Leadership compute failed for %s: %s", ticker, e)

    results.sort(key=lambda x: -x["rel_60d"])
    for i, r in enumerate(results, start=1):
        r["rank"] = i
    _tag_leaders_laggards(results)
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_sector_leadership(asof_date: Optional[datetime] = None) -> list[dict]:
    """
    Return sector leadership list ranked by 60-day relative return vs SPY.

    If asof_date is None (today), reads from output/sector_momentum.json cache
    (rel_63d column, 63d ≈ 60d) so the caller doesn't need to re-fetch prices.
    Falls back to live price computation for any historical date.

    Each entry: {ticker, name, rel_60d, rank, is_leader, is_laggard}
    """
    if asof_date is None:
        cache = OUTPUT_DIR / "sector_momentum.json"
        if cache.exists():
            try:
                with open(cache) as f:
                    data = json.load(f)
                sectors = []
                for s in data.get("sectors", []):
                    if s["ticker"] not in SECTOR_ETFS:
                        continue
                    sectors.append({
                        "ticker": s["ticker"],
                        "name": s["name"],
                        "rel_60d": s["rel_63d"],   # 63d is the closest we cache
                        "rank": 0,
                    })
                if sectors:
                    sectors.sort(key=lambda x: -x["rel_60d"])
                    for i, s in enumerate(sectors, start=1):
                        s["rank"] = i
                    _tag_leaders_laggards(sectors)
                    return sectors
            except Exception as e:
                logger.debug("Failed to read sector_momentum cache: %s", e)
        asof_date = datetime.today()

    return _compute_leadership_from_prices(asof_date)


def detect_rotation_flips(current: list[dict], prior: list[dict]) -> list[dict]:
    """
    Compare two sector leadership snapshots and return rotation signals.

    ROTATE_IN:  sector was laggard in prior, is leader in current
    ROTATE_OUT: sector was leader in prior, is laggard in current

    Only qualifies if abs(rel_60d change) >= ROTATION_THRESHOLD_PP (3pp).

    Returns list sorted by abs(delta_pp) descending:
    [{ticker, name, signal, delta_pp, prior_rank, current_rank,
      rel_60d_now, rel_60d_prior}]
    """
    prior_map = {s["ticker"]: s for s in prior}
    current_map = {s["ticker"]: s for s in current}

    flips = []
    for ticker, cur in current_map.items():
        pri = prior_map.get(ticker)
        if pri is None:
            continue
        delta = cur["rel_60d"] - pri["rel_60d"]
        if abs(delta) < ROTATION_THRESHOLD_PP:
            continue

        was_laggard = pri.get("is_laggard", False)
        was_leader  = pri.get("is_leader", False)
        now_leader  = cur.get("is_leader", False)
        now_laggard = cur.get("is_laggard", False)

        signal = None
        if was_laggard and now_leader:
            signal = "ROTATE_IN"
        elif was_leader and now_laggard:
            signal = "ROTATE_OUT"

        if signal:
            flips.append({
                "ticker": ticker,
                "name": cur["name"],
                "signal": signal,
                "delta_pp": round(delta, 2),
                "prior_rank": pri["rank"],
                "current_rank": cur["rank"],
                "rel_60d_now": cur["rel_60d"],
                "rel_60d_prior": pri["rel_60d"],
            })

    flips.sort(key=lambda x: -abs(x["delta_pp"]))
    return flips


def generate_rotation_recommendations(crash_score: float = 50.0) -> dict:
    """
    Full rotation playbook: compute current vs 60d-ago sector leadership,
    detect flips, and return actionable read-only ETF recommendations.

    Defensive bias when crash_score > 65: ROTATE_IN signals for non-defensive
    sectors are downgraded to WATCH; defensive leaders are surfaced instead.

    Returns dict with keys: generated, crash_score, defensive_mode,
    leaders, laggards, flips, recommendations.
    """
    today = datetime.today()
    prior_date = today - timedelta(days=63)

    current = compute_sector_leadership(asof_date=None)
    prior   = compute_sector_leadership(asof_date=prior_date)

    if not current or not prior:
        return {
            "generated": today.isoformat(timespec="seconds"),
            "error": "insufficient sector data",
            "crash_score": crash_score,
            "defensive_mode": crash_score > 65,
            "leaders": [],
            "laggards": [],
            "flips": [],
            "recommendations": [],
        }

    flips = detect_rotation_flips(current, prior)
    defensive_mode = crash_score > 65

    recommendations = []
    for flip in flips:
        ticker = flip["ticker"]
        if flip["signal"] == "ROTATE_IN":
            if defensive_mode and ticker not in DEFENSIVE_ETFS:
                action = "WATCH"
                rationale = (
                    f"Rotation into {ticker} detected (+{flip['delta_pp']:.1f}pp) but "
                    f"crash risk is elevated ({crash_score:.0f}/100) — prefer XLP/XLU/XLV"
                )
            else:
                action = "BUY"
                rationale = (
                    f"Sector rotated from laggard (rank #{flip['prior_rank']}) to leader "
                    f"(rank #{flip['current_rank']}), +{flip['delta_pp']:.1f}pp vs 60d ago"
                )
        else:  # ROTATE_OUT
            action = "SELL"
            rationale = (
                f"Sector rotated from leader (rank #{flip['prior_rank']}) to laggard "
                f"(rank #{flip['current_rank']}), {flip['delta_pp']:.1f}pp vs 60d ago"
            )

        recommendations.append({
            "ticker": ticker,
            "name": flip["name"],
            "action": action,
            "signal": flip["signal"],
            "rationale": rationale,
            "delta_pp": flip["delta_pp"],
            "rel_60d_now": flip["rel_60d_now"],
            "rel_60d_prior": flip["rel_60d_prior"],
            "defensive_mode": defensive_mode,
        })

    # Defensive mode with no flips: surface leading defensive sectors as HOLD
    if defensive_mode and not recommendations:
        def_leaders = [s for s in current if s.get("is_leader") and s["ticker"] in DEFENSIVE_ETFS]
        for s in def_leaders[:2]:
            recommendations.append({
                "ticker": s["ticker"],
                "name": s["name"],
                "action": "HOLD",
                "signal": "DEFENSIVE_TILT",
                "rationale": (
                    f"Defensive sector leader in elevated crash risk environment "
                    f"({crash_score:.0f}/100)"
                ),
                "delta_pp": 0.0,
                "rel_60d_now": s["rel_60d"],
                "rel_60d_prior": None,
                "defensive_mode": True,
            })

    return {
        "generated": today.isoformat(timespec="seconds"),
        "crash_score": crash_score,
        "defensive_mode": defensive_mode,
        "leaders": [s for s in current if s.get("is_leader")],
        "laggards": [s for s in current if s.get("is_laggard")],
        "flips": flips,
        "recommendations": recommendations,
    }
