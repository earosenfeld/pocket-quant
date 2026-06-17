"""
Per-position drawdown detection.

Surfaces held positions that have:
  - Dropped >5% in the last day
  - Dropped >10% in the last week
  - Dropped >20% from their 90-day high (technical drawdown)
  - ACCELERATING_DROP: velocity z-score < -2.0 AND 3d cumulative < -3%
  - ACCELERATING_BOUNCE: velocity z-score > +2.0 AND 3d cumulative > +3%

Useful as an at-a-glance "what blew up overnight" view.
"""

import logging
import math
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"


@dataclass
class DrawdownAlert:
    ticker: str
    current_price: float
    pct_1d: float
    pct_7d: float
    pct_from_90d_high: float
    severity: str  # MAJOR / MODERATE / NOTABLE
    summary: str
    velocity_score: float = 0.0
    acceleration_tier: str = "NONE"  # NONE / ACCELERATING_DROP / ACCELERATING_BOUNCE


def compute_velocity_score(price_series: pd.Series) -> float:
    """
    Velocity z-score: 3-day cumulative return / (21d avg |daily return| * sqrt(3)).

    Returns 0.0 for n<10 or near-zero variance (denominator floored at 0.005).
    Negative = accelerating drop; positive = accelerating bounce.
    """
    s = price_series.squeeze() if hasattr(price_series, "squeeze") else price_series
    if len(s) < 10:
        return 0.0

    recent_3d_cum = float(s.iloc[-1] / s.iloc[-4] - 1) if len(s) >= 4 else 0.0

    daily_rets = s.pct_change().dropna()
    if len(daily_rets) >= 21:
        baseline_vol = float(daily_rets.iloc[-21:].abs().mean())
    elif len(daily_rets) > 0:
        baseline_vol = float(daily_rets.abs().mean())
    else:
        baseline_vol = 0.0

    denom = max(baseline_vol * math.sqrt(3), 0.005)
    return recent_3d_cum / denom


def _classify_acceleration(velocity: float, recent_3d_cum: float) -> str:
    """Return ACCELERATING_DROP, ACCELERATING_BOUNCE, or NONE."""
    if velocity < -2.0 and recent_3d_cum < -0.03:
        return "ACCELERATING_DROP"
    if velocity > 2.0 and recent_3d_cum > 0.03:
        return "ACCELERATING_BOUNCE"
    return "NONE"


def _classify_severity(pct_1d: float, pct_7d: float, pct_from_high: float) -> Optional[str]:
    """Return severity if alert-worthy, else None."""
    if pct_1d <= -10 or pct_7d <= -20 or pct_from_high <= -35:
        return "MAJOR"
    if pct_1d <= -5 or pct_7d <= -10 or pct_from_high <= -25:
        return "MODERATE"
    if pct_1d <= -3 or pct_from_high <= -15:
        return "NOTABLE"
    return None


def detect_drawdowns(tickers: list[str]) -> list[DrawdownAlert]:
    """Compute drawdown alerts for a list of tickers using daily price data."""
    from data_pipeline import fetch_ohlcv

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=120)).strftime("%Y-%m-%d")

    alerts: list[DrawdownAlert] = []
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty or len(df) < 7:
                continue
            close = df["Close"].squeeze()
            curr = float(close.iloc[-1])
            prev_1d = float(close.iloc[-2]) if len(close) >= 2 else curr
            prev_7d = float(close.iloc[-7]) if len(close) >= 7 else curr
            high_90d = float(close.iloc[-min(90, len(close)):].max())

            pct_1d = (curr - prev_1d) / prev_1d * 100 if prev_1d > 0 else 0
            pct_7d = (curr - prev_7d) / prev_7d * 100 if prev_7d > 0 else 0
            pct_from_high = (curr - high_90d) / high_90d * 100 if high_90d > 0 else 0

            severity = _classify_severity(pct_1d, pct_7d, pct_from_high)

            velocity = compute_velocity_score(close)
            recent_3d_cum = (float(close.iloc[-1] / close.iloc[-4]) - 1) if len(close) >= 4 else 0.0
            tier = _classify_acceleration(velocity, recent_3d_cum)

            if severity is None and tier == "NONE":
                continue
            if severity is None:
                severity = "NOTABLE"

            parts = []
            if pct_1d <= -3:
                parts.append(f"{pct_1d:+.1f}% today")
            if pct_7d <= -10:
                parts.append(f"{pct_7d:+.1f}% in 7d")
            if pct_from_high <= -15:
                parts.append(f"{pct_from_high:+.1f}% from 90d high")
            if tier == "ACCELERATING_DROP":
                parts.append(f"accel drop z={velocity:.1f}")
            elif tier == "ACCELERATING_BOUNCE":
                parts.append(f"accel bounce z=+{velocity:.1f}")
            summary = " · ".join(parts) if parts else f"{pct_1d:+.1f}% today"

            alerts.append(DrawdownAlert(
                ticker=ticker,
                current_price=round(curr, 2),
                pct_1d=round(pct_1d, 2),
                pct_7d=round(pct_7d, 2),
                pct_from_90d_high=round(pct_from_high, 2),
                severity=severity,
                summary=summary,
                velocity_score=round(velocity, 2),
                acceleration_tier=tier,
            ))
        except Exception as e:
            logger.debug("drawdown check failed for %s: %s", ticker, e)
            continue

    severity_order = {"MAJOR": 0, "MODERATE": 1, "NOTABLE": 2}
    alerts.sort(key=lambda a: (severity_order.get(a.severity, 99), a.pct_1d))
    return alerts


def detect_held_drawdowns(universe: dict) -> list[DrawdownAlert]:
    """Just the drawdowns on currently-held positions."""
    held = set()
    for acct in universe.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            held.add(t)
    return detect_drawdowns(sorted(held))
