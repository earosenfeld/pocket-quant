#!/usr/bin/env python3
"""
Earnings surprise direction classifier.

Purely informational. Does NOT change BUY/SELL gates. For each ticker with
an earnings event in the next N days, compute four sub-signals and emit a
direction label (BULLISH / NEUTRAL / BEARISH) with a confidence score.

Sub-signals (each in [-1.0, +1.0], or None if unavailable):
    estimate_momentum:  direction of analyst EPS estimate revisions, last 30d
    insider_buys:       Form 4 insider-buy intensity in 30d preceding event
    options_skew:       put/call skew sign (if yfinance options available)
    beat_history:       beat/miss ratio over last 4 reported quarters

Composite:
    score = weighted avg of available signals (missing dropped, weights renormed)
    label = BULLISH (>= +0.25), NEUTRAL (|score|<0.25), BEARISH (<= -0.25)
    confidence = |score| * coverage_weight  (in [0, 1])

Output shape (used as `earnings_surprise_outlook` block in signal payload):
    {
      "asof_date": "YYYY-MM-DD",
      "tickers": {
        "AAPL": {
          "ticker": "AAPL",
          "next_date": "2026-05-21",
          "days_until": 7,
          "signals": {
            "estimate_momentum": 0.4,
            "insider_buys": 0.1,
            "options_skew": null,
            "beat_history": 0.75,
          },
          "composite_score": 0.42,
          "label": "BULLISH",
          "confidence": 0.32,
          "coverage": 0.75,
          "notes": ["options_skew unavailable"],
        }, ...
      }
    }

Existing modules earnings.py and form4_signal.py are not modified.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"

# Weight per sub-signal in the composite (renormalised over those present).
SIGNAL_WEIGHTS: dict[str, float] = {
    "estimate_momentum": 0.30,
    "insider_buys":      0.25,
    "options_skew":      0.20,
    "beat_history":      0.25,
}

LABEL_THRESHOLD = 0.25
DEFAULT_HORIZON_DAYS = 14


# -- Sub-signal computations ---------------------------------------------------


def compute_estimate_momentum(ticker: str, yf_module=None) -> Optional[float]:
    """
    Sign of recent analyst EPS estimate revisions.

    Uses yfinance `Ticker.eps_trend` (or `analyst_price_targets` as a fallback).
    Returns float in [-1, +1] or None if data unavailable.
    """
    yf = yf_module or _yfinance()
    if yf is None:
        return None
    from ticker_utils import is_tradeable_symbol
    if not is_tradeable_symbol(ticker):
        return None
    try:
        t = yf.Ticker(ticker)
        trend = getattr(t, "eps_trend", None)
        if trend is not None:
            # eps_trend rows are like ['7daysAgo', '30daysAgo', '60daysAgo', '90daysAgo']
            # columns are time periods (0q, +1q, 0y, +1y). Compare current to 30d ago.
            try:
                current = float(trend.loc["current"].iloc[0])
                ago = float(trend.loc["30daysAgo"].iloc[0])
                if ago == 0:
                    return None
                pct = (current - ago) / abs(ago)
                # Clamp to +/-1; 5% revision saturates the signal.
                return max(-1.0, min(1.0, pct / 0.05))
            except Exception:
                pass
        # Fallback: price-target upgrade ratio if recommendations present.
        recs = getattr(t, "recommendations", None)
        if recs is not None and hasattr(recs, "tail"):
            tail = recs.tail(10)
            if "strongBuy" in tail.columns and "buy" in tail.columns:
                buys = tail["strongBuy"].sum() + tail["buy"].sum()
                sells = tail.get("strongSell", 0).sum() + tail.get("sell", 0).sum()
                total = buys + sells + tail.get("hold", 0).sum()
                if total > 0:
                    return max(-1.0, min(1.0, (buys - sells) / total))
        return None
    except Exception as e:
        logger.debug("estimate_momentum failed for %s: %s", ticker, e)
        return None


def compute_insider_buys(ticker: str, asof_date: str, form4_module=None) -> Optional[float]:
    """
    Form 4 insider-buy intensity in 30d preceding the event.

    Returns float in [-1, +1]. Positive = net insider buying. Returns None if
    no Form 4 data is available for the ticker.
    """
    f4 = form4_module or _form4()
    if f4 is None:
        return None
    try:
        result = f4.compute_form4_intensity(ticker, asof_date, lookback_days=30)
        status = result.get("status", "")
        if status not in ("ok",):
            return None
        score = result.get("form4_score", 0.0)
        # form4_score is 0..100, always non-negative (purchases only).
        # Map: 0 -> 0, 30+ -> +1.
        return max(0.0, min(1.0, score / 30.0))
    except Exception as e:
        logger.debug("insider_buys failed for %s: %s", ticker, e)
        return None


def compute_options_skew(ticker: str, yf_module=None) -> tuple[Optional[float], Optional[str]]:
    """
    Put/call open-interest skew from yfinance options chain.

    Returns (signal, note). signal in [-1, +1]; positive = call-heavy
    (bullish), negative = put-heavy (bearish). note is non-None when the
    signal is unavailable (e.g. options chain missing).
    """
    yf = yf_module or _yfinance()
    if yf is None:
        return None, "yfinance unavailable"
    try:
        t = yf.Ticker(ticker)
        expirations = getattr(t, "options", None) or []
        if not expirations:
            return None, "no options chain"
        # Use the nearest expiration (most relevant to near-term event).
        chain = t.option_chain(expirations[0])
        call_oi = float(chain.calls["openInterest"].sum()) if "openInterest" in chain.calls.columns else 0.0
        put_oi  = float(chain.puts["openInterest"].sum())  if "openInterest" in chain.puts.columns  else 0.0
        total = call_oi + put_oi
        if total <= 0:
            return None, "zero open interest"
        # Map call_ratio 0.5 -> 0; 0.7 -> +1; 0.3 -> -1.
        call_ratio = call_oi / total
        score = (call_ratio - 0.5) / 0.2
        return max(-1.0, min(1.0, score)), None
    except Exception as e:
        logger.debug("options_skew failed for %s: %s", ticker, e)
        return None, f"options_skew error: {type(e).__name__}"


def compute_beat_history(ticker: str, yf_module=None) -> Optional[float]:
    """
    Beat ratio over the last 4 reported quarters.

    Returns float in [-1, +1] from (beats - misses) / N, or None if no data.
    """
    yf = yf_module or _yfinance()
    if yf is None:
        return None
    try:
        t = yf.Ticker(ticker)
        hist = getattr(t, "earnings_history", None)
        if hist is None or not hasattr(hist, "tail"):
            return None
        tail = hist.tail(4)
        if "epsActual" not in tail.columns or "epsEstimate" not in tail.columns:
            return None
        actual = tail["epsActual"].astype(float)
        est    = tail["epsEstimate"].astype(float)
        diff = (actual - est)
        # Beat if actual > est; miss if actual < est; ignore exact ties.
        beats  = int((diff > 0).sum())
        misses = int((diff < 0).sum())
        n = beats + misses
        if n == 0:
            return None
        return max(-1.0, min(1.0, (beats - misses) / n))
    except Exception as e:
        logger.debug("beat_history failed for %s: %s", ticker, e)
        return None


# -- Composite -----------------------------------------------------------------


def classify(signals: dict[str, Optional[float]]) -> dict:
    """
    Combine sub-signals into a composite score, label, and confidence.

    Missing (None) signals are dropped; remaining weights are renormalised.
    """
    present = {k: v for k, v in signals.items() if v is not None}
    if not present:
        return {
            "composite_score": 0.0,
            "label": "NEUTRAL",
            "confidence": 0.0,
            "coverage": 0.0,
        }

    weight_sum = sum(SIGNAL_WEIGHTS[k] for k in present)
    if weight_sum <= 0:
        return {
            "composite_score": 0.0,
            "label": "NEUTRAL",
            "confidence": 0.0,
            "coverage": 0.0,
        }

    score = sum(SIGNAL_WEIGHTS[k] * v for k, v in present.items()) / weight_sum
    score = max(-1.0, min(1.0, score))

    if score >= LABEL_THRESHOLD:
        label = "BULLISH"
    elif score <= -LABEL_THRESHOLD:
        label = "BEARISH"
    else:
        label = "NEUTRAL"

    coverage = weight_sum / sum(SIGNAL_WEIGHTS.values())
    confidence = abs(score) * coverage

    return {
        "composite_score": round(score, 4),
        "label": label,
        "confidence": round(confidence, 4),
        "coverage": round(coverage, 4),
    }


# -- Orchestration -------------------------------------------------------------


def classify_one(
    ticker: str,
    next_date: str,
    days_until: int,
    asof_date: Optional[str] = None,
    yf_module=None,
    form4_module=None,
) -> dict:
    """Run all sub-signals for one ticker and return a classified outlook block."""
    if asof_date is None:
        asof_date = datetime.today().strftime("%Y-%m-%d")

    notes: list[str] = []

    est_mom = compute_estimate_momentum(ticker, yf_module=yf_module)
    if est_mom is None:
        notes.append("estimate_momentum unavailable")

    insider = compute_insider_buys(ticker, asof_date, form4_module=form4_module)
    if insider is None:
        notes.append("insider_buys unavailable")

    skew, skew_note = compute_options_skew(ticker, yf_module=yf_module)
    if skew is None and skew_note:
        notes.append(skew_note)

    beat = compute_beat_history(ticker, yf_module=yf_module)
    if beat is None:
        notes.append("beat_history unavailable")

    signals = {
        "estimate_momentum": est_mom,
        "insider_buys": insider,
        "options_skew": skew,
        "beat_history": beat,
    }
    composite = classify(signals)

    return {
        "ticker": ticker.upper(),
        "next_date": next_date,
        "days_until": days_until,
        "signals": signals,
        **composite,
        "notes": notes,
    }


def build_earnings_surprise_outlook(
    earnings_data: dict,
    asof_date: Optional[str] = None,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    yf_module=None,
    form4_module=None,
) -> dict:
    """
    Build the `earnings_surprise_outlook` payload block.

    earnings_data: output of earnings.fetch_earnings_calendar() — dict of
        {ticker: {"next_date": "YYYY-MM-DD", "days_until": N}}.

    Only tickers with 0 <= days_until <= horizon_days are classified.
    """
    if asof_date is None:
        asof_date = datetime.today().strftime("%Y-%m-%d")

    tickers: dict[str, dict] = {}
    for ticker, info in earnings_data.items():
        days = info.get("days_until")
        if days is None or days < 0 or days > horizon_days:
            continue
        try:
            tickers[ticker] = classify_one(
                ticker,
                next_date=info["next_date"],
                days_until=days,
                asof_date=asof_date,
                yf_module=yf_module,
                form4_module=form4_module,
            )
        except Exception as e:
            logger.warning("classify_one failed for %s: %s", ticker, e)

    return {
        "asof_date": asof_date,
        "horizon_days": horizon_days,
        "tickers": tickers,
    }


# -- Lazy imports --------------------------------------------------------------


def _yfinance():
    try:
        import yfinance  # type: ignore
        return yfinance
    except Exception:
        return None


def _form4():
    try:
        import form4_signal  # type: ignore
        return form4_signal
    except Exception:
        return None


# -- CLI -----------------------------------------------------------------------


if __name__ == "__main__":
    import json
    import sys

    from earnings import fetch_earnings_calendar  # noqa: E402

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    tickers_arg = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "MSFT", "NVDA"]
    cal = fetch_earnings_calendar(tickers_arg)
    outlook = build_earnings_surprise_outlook(cal)
    print(json.dumps(outlook, indent=2, default=str))
