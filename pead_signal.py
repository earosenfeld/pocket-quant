"""
PEAD (Post-Earnings Announcement Drift) signal layer.

Academic basis: Bernard & Thomas 1989 — tickers with positive earnings surprises
drift up for 30-60 days post-announcement; negative-surprise tickers drift down.

Public API:
  - load_earnings_history(tickers, force_refresh=False) -> {ticker: [iso_date, ...]}
  - compute_pead_signal(ticker, asof_date, prices=None, earnings_dates_iso=None) -> dict
  - precompute_pead_lookup(tickers, prices, start_date, end_date) -> dict[(ticker,date_iso)] -> entry

PIT discipline: only earnings dates strictly <= asof_date are visible. Reaction
window E-1 / E+1 must also be <= asof_date (no future close lookup).

Cache: output/pead_cache.json (TTL 24h, just like earnings_calendar.json).

ASCII output only.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_PATH = OUTPUT_DIR / "pead_cache.json"
CACHE_TTL_HOURS = 24

SURPRISE_THRESHOLD_PCT = 3.0   # +/-3% reaction defines a "surprise"
DRIFT_MIN_DAYS = 5             # drift starts ~1 week after announcement
DRIFT_MAX_DAYS = 60            # drift fades by ~3 months


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < CACHE_TTL_HOURS


def _fetch_earnings_dates_for_ticker(ticker: str, limit: int = 40) -> list[str]:
    """Return ISO date strings of historical earnings events, sorted ascending.

    Uses yfinance Ticker.get_earnings_dates. Returns empty list on any failure
    (IPO, delisted, missing data, rate limit).
    """
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        ed = t.get_earnings_dates(limit=limit)
        if ed is None or ed.empty:
            return []
        dates: set[str] = set()
        for ts in ed.index:
            try:
                if hasattr(ts, "date"):
                    dates.add(ts.date().isoformat())
                else:
                    dates.add(str(ts)[:10])
            except Exception:
                continue
        return sorted(dates)
    except Exception as e:
        logger.debug("earnings_dates fetch failed for %s: %s", ticker, e)
        return []


def load_earnings_history(tickers: list[str], force_refresh: bool = False,
                          throttle_s: float = 0.25) -> dict[str, list[str]]:
    """Return {ticker: [iso_date, ...]} historical earnings dates.

    Cache merges across calls: missing tickers are fetched and appended.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cached: dict[str, list[str]] = {}
    if CACHE_PATH.exists() and not force_refresh:
        try:
            with open(CACHE_PATH) as f:
                cached = json.load(f)
        except Exception:
            cached = {}

    fresh = _cache_is_fresh(CACHE_PATH) and not force_refresh
    missing = [t for t in tickers if t not in cached or not fresh]
    # If cache is fresh and all tickers cached, no work
    if fresh and not missing:
        return {t: cached.get(t, []) for t in tickers}

    # Re-fetch missing (or all if not fresh)
    fetch_list = missing if fresh else list(tickers)
    logger.info("PEAD: fetching earnings for %d tickers (cache fresh=%s)",
                len(fetch_list), fresh)
    for tk in fetch_list:
        cached[tk] = _fetch_earnings_dates_for_ticker(tk)
        time.sleep(throttle_s)

    try:
        with open(CACHE_PATH, "w") as f:
            json.dump(cached, f, indent=2, sort_keys=True)
    except Exception as e:
        logger.warning("PEAD cache write failed: %s", e)
    return {t: cached.get(t, []) for t in tickers}


def _to_date(d) -> Optional[date]:
    if d is None:
        return None
    if isinstance(d, date) and not isinstance(d, datetime):
        return d
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, str):
        try:
            return datetime.strptime(d[:10], "%Y-%m-%d").date()
        except Exception:
            return None
    try:
        return d.date()
    except Exception:
        return None


def compute_pead_signal(ticker: str, asof_date,
                        prices: Optional[pd.Series] = None,
                        earnings_dates_iso: Optional[list[str]] = None) -> dict:
    """Compute PEAD state for ticker as of asof_date.

    Args:
      ticker: symbol
      asof_date: ISO string or date/datetime
      prices: optional pd.Series of close prices indexed by datetime; used to
              compute E-1 -> E+1 reaction. If None, reaction_pct will be None
              and classification NO_DATA.
      earnings_dates_iso: optional precomputed list; if None, fetched lazily.

    Returns dict {ticker, last_earnings_date, days_since_earnings, reaction_pct,
                  classification, drift_active}.
    """
    asof = _to_date(asof_date)
    if asof is None:
        raise ValueError(f"invalid asof_date: {asof_date!r}")

    if earnings_dates_iso is None:
        earnings_dates_iso = _fetch_earnings_dates_for_ticker(ticker)

    asof_iso = asof.isoformat()
    past = [d for d in earnings_dates_iso if d <= asof_iso]

    result = {
        "ticker": ticker,
        "last_earnings_date": None,
        "days_since_earnings": None,
        "reaction_pct": None,
        "classification": "NO_DATA",
        "drift_active": False,
    }
    if not past:
        return result

    last_iso = past[-1]
    last_dt = _to_date(last_iso)
    if last_dt is None:
        return result
    days_since = (asof - last_dt).days
    result["last_earnings_date"] = last_iso
    result["days_since_earnings"] = days_since

    reaction = _compute_reaction(prices, last_dt, asof) if prices is not None else None
    result["reaction_pct"] = reaction
    if reaction is None:
        return result

    if reaction > SURPRISE_THRESHOLD_PCT:
        classification = "SURPRISE_POS"
    elif reaction < -SURPRISE_THRESHOLD_PCT:
        classification = "SURPRISE_NEG"
    else:
        classification = "NEUTRAL"
    result["classification"] = classification
    result["drift_active"] = (DRIFT_MIN_DAYS <= days_since <= DRIFT_MAX_DAYS)
    return result


def _compute_reaction(prices: pd.Series, earnings_dt: date,
                      asof_dt: date) -> Optional[float]:
    """Return E-1 -> E+1 % return, or None if window straddles asof_dt or data missing."""
    if prices is None or len(prices) == 0:
        return None
    try:
        idx_dates: list[date] = []
        for x in prices.index:
            d = _to_date(x)
            if d is None:
                return None
            idx_dates.append(d)
    except Exception:
        return None

    pre_idx = None
    post_idx = None
    for i, dt in enumerate(idx_dates):
        if dt < earnings_dt:
            pre_idx = i  # keep advancing — we want last < earnings_dt
        elif dt > earnings_dt and post_idx is None:
            post_idx = i
            break
    if pre_idx is None or post_idx is None:
        return None
    # PIT: E+1 close must not be in the future relative to asof_dt
    if idx_dates[post_idx] > asof_dt:
        return None
    try:
        pre_close = float(prices.iloc[pre_idx])
        post_close = float(prices.iloc[post_idx])
    except Exception:
        return None
    if not (pre_close > 0):
        return None
    return (post_close - pre_close) / pre_close * 100.0


def precompute_pead_lookup(tickers: list[str], prices_df: pd.DataFrame,
                           start_date: str, end_date: str,
                           force_refresh: bool = False) -> dict:
    """Build a lookup {(ticker, date_iso): {drift_active, classification}}
    over the backtest window. Used by strategy_backtest.py for fast per-day lookup.

    Only stores dates where drift_active=True (most dates outside windows ->
    not in lookup -> treated as non-supportive by the gate). This keeps memory bounded.
    """
    history = load_earnings_history(tickers, force_refresh=force_refresh)
    if prices_df is None or prices_df.empty:
        return {}

    start_d = _to_date(start_date)
    end_d = _to_date(end_date)
    lookup: dict = {}

    for tk in tickers:
        if tk not in prices_df.columns:
            continue
        series = prices_df[tk].dropna()
        if series.empty:
            continue
        ev_dates = [_to_date(d) for d in history.get(tk, [])]
        ev_dates = [d for d in ev_dates if d is not None]
        if not ev_dates:
            continue
        # precompute reaction for each earnings event using the FULL price panel
        # (PIT-safe because we mark events stale until E+1 <= asof_dt at gate time)
        idx_dates: list[date] = []
        for x in series.index:
            d = _to_date(x)
            if d is None:
                continue
            idx_dates.append(d)

        for ev in ev_dates:
            # find E-1 and E+1
            pre_idx = None
            post_idx = None
            for i, dt in enumerate(idx_dates):
                if dt < ev:
                    pre_idx = i
                elif dt > ev and post_idx is None:
                    post_idx = i
                    break
            if pre_idx is None or post_idx is None:
                continue
            try:
                pre_close = float(series.iloc[pre_idx])
                post_close = float(series.iloc[post_idx])
            except Exception:
                continue
            if not (pre_close > 0):
                continue
            reaction = (post_close - pre_close) / pre_close * 100.0
            if reaction > SURPRISE_THRESHOLD_PCT:
                classification = "SURPRISE_POS"
            elif reaction < -SURPRISE_THRESHOLD_PCT:
                classification = "SURPRISE_NEG"
            else:
                classification = "NEUTRAL"

            # mark drift_active over the window. PIT: only days >= post_idx date
            # (i.e. once E+1 close is observable).
            post_date = idx_dates[post_idx]
            # iterate trading days where days_since(post_date->cur) corresponds to
            # days_since_earnings 5..60 calendar days from ev
            window_start = ev + timedelta(days=DRIFT_MIN_DAYS)
            window_end = ev + timedelta(days=DRIFT_MAX_DAYS)
            # also must be on or after post_date (PIT: reaction observable)
            if window_start < post_date:
                window_start = post_date
            if start_d and window_end < start_d:
                continue
            if end_d and window_start > end_d:
                continue

            # iterate trading days in the panel within [window_start, window_end]
            for cur_dt in idx_dates:
                if cur_dt < window_start:
                    continue
                if cur_dt > window_end:
                    break
                key = (tk, cur_dt.isoformat())
                # newer event overrides older (most recent earnings wins)
                prev = lookup.get(key)
                if prev is not None and prev.get("earnings_date", "") >= ev.isoformat():
                    continue
                lookup[key] = {
                    "drift_active": True,
                    "classification": classification,
                    "reaction_pct": round(reaction, 3),
                    "earnings_date": ev.isoformat(),
                }
    logger.info("PEAD precompute: %d (ticker,date) entries with drift_active=True",
                len(lookup))
    return lookup


def pead_supports_buy(lookup: dict, ticker: str, date_iso: str) -> bool:
    """Return True iff (ticker, date) has drift_active=True AND SURPRISE_POS."""
    entry = lookup.get((ticker, date_iso))
    if not entry:
        return False
    return bool(entry.get("drift_active")) and entry.get("classification") == "SURPRISE_POS"


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    tk = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    asof = sys.argv[2] if len(sys.argv) > 2 else datetime.today().date().isoformat()
    print(f"PEAD signal for {tk} asof {asof}")
    import yfinance as yf
    px = yf.Ticker(tk).history(period="2y", auto_adjust=True)["Close"]
    sig = compute_pead_signal(tk, asof, prices=px)
    for k, v in sig.items():
        print(f"  {k}: {v}")
