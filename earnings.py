"""
Earnings calendar awareness + post-earnings announcement drift (PEAD).

Why it matters: ML/RSI signals near earnings are misleading — a stock can
be oversold AND about to pop on earnings, or overbought AND about to drop.
Trading the technical signal without earnings context is a known retail
mistake.

PEAD: Stocks that beat earnings estimates by >5% tend to drift up for ~30d
(and vice versa for misses). This is a complementary BUY ranker that does
not depend on ML.

Sources:
  - yfinance Ticker.calendar (next earnings date, free)
  - yfinance Ticker.earnings_history (EPS actual vs estimate, free)
  - Cached 24h since dates rarely change

Output: per-ticker upcoming earnings dict with days-until field.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_TTL_HOURS = 24

SURPRISE_CACHE_TTL_HOURS = 24
_SURPRISE_THRESHOLD = 5.0      # percent; below this, PEAD score is 0
_PEAD_WINDOW_DAYS = 30         # drift window; score linearly decays to 0 at boundary

# In-memory cache for the session so repeated per-ticker calls in _get_signal don't re-parse file
_surprise_cache_mem: dict | None = None
_surprise_cache_mtime: float = 0.0


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    return age_hours < CACHE_TTL_HOURS


def _get_next_earnings_date(ticker: str) -> Optional[str]:
    """Return ISO date string of next earnings, or None if unavailable."""
    try:
        t = yf.Ticker(ticker)
        cal = t.calendar
        if cal is None:
            return None
        # yfinance returns either a DataFrame or a dict depending on version
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list) and ed:
                return ed[0].strftime("%Y-%m-%d") if hasattr(ed[0], "strftime") else str(ed[0])[:10]
            return None
        if isinstance(cal, pd.DataFrame):
            if "Earnings Date" in cal.index:
                ed = cal.loc["Earnings Date"]
                if hasattr(ed, "iloc"):
                    val = ed.iloc[0]
                else:
                    val = ed
                if hasattr(val, "strftime"):
                    return val.strftime("%Y-%m-%d")
                return str(val)[:10]
        return None
    except Exception as e:
        logger.debug("earnings fetch failed for %s: %s", ticker, e)
        return None


def fetch_earnings_calendar(tickers: list[str], force_refresh: bool = False) -> dict:
    """
    Returns {ticker: {"next_date": "YYYY-MM-DD", "days_until": N}} for tickers
    with available earnings dates. Tickers without data are omitted.
    """
    cache_path = OUTPUT_DIR / "earnings_calendar.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not force_refresh and _cache_is_fresh(cache_path):
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            # Recompute days_until and drop entries whose date is stale (>2d past)
            today = datetime.today().date()
            filtered: dict = {}
            for t, info in cached.items():
                try:
                    next_date = datetime.strptime(info["next_date"], "%Y-%m-%d").date()
                    days_until = (next_date - today).days
                    if days_until < -2:
                        continue
                    info["days_until"] = days_until
                    filtered[t] = info
                except Exception:
                    info["days_until"] = None
                    filtered[t] = info
            return filtered
        except Exception:
            pass

    today = datetime.today().date()
    result: dict = {}
    for ticker in tickers:
        next_date_str = _get_next_earnings_date(ticker)
        if not next_date_str:
            continue
        try:
            next_date = datetime.strptime(next_date_str, "%Y-%m-%d").date()
            days_until = (next_date - today).days
            # Skip past earnings (reported but not yet refreshed)
            if days_until < -2:
                continue
            result[ticker] = {
                "next_date": next_date_str,
                "days_until": days_until,
            }
        except Exception:
            continue

    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Fetched earnings dates for %d/%d tickers", len(result), len(tickers))
    return result


def refresh_earnings_calendar(tickers: list[str] | None = None, force: bool = False) -> dict:
    """Convenience wrapper used by signal_dashboard. Loads tickers from universe.yaml if not provided."""
    if tickers is None:
        try:
            import yaml
            with open(Path(__file__).parent / "universe.yaml") as f:
                u = yaml.safe_load(f)
            tickers_set: set[str] = set()
            for acct in u.get("accounts", {}).values():
                for t in acct.get("tickers", []):
                    tickers_set.add(t)
                for t in acct.get("current_holdings", []):
                    tickers_set.add(t)
            tickers = sorted(tickers_set)
        except Exception:
            tickers = []
    return fetch_earnings_calendar(tickers, force_refresh=force)


def get_imminent_earnings(earnings_data: dict, days_threshold: int = 14) -> list[dict]:
    """Return list of tickers with earnings in next N days, sorted by days_until."""
    imminent = []
    for ticker, info in earnings_data.items():
        days = info.get("days_until")
        if days is None:
            continue
        if -2 <= days <= days_threshold:
            imminent.append({
                "ticker": ticker,
                "next_date": info["next_date"],
                "days_until": days,
            })
    return sorted(imminent, key=lambda x: x["days_until"])


# ─────────────────────────────────────────────────────────────────────────────
# PEAD — post-earnings announcement drift
# ─────────────────────────────────────────────────────────────────────────────

def _load_surprise_cache() -> dict:
    """Load earnings surprise cache from disk into memory (session-level singleton)."""
    global _surprise_cache_mem, _surprise_cache_mtime
    cache_path = OUTPUT_DIR / "earnings_surprise_cache.json"
    if not cache_path.exists():
        return {}
    mtime = os.path.getmtime(cache_path)
    if _surprise_cache_mem is not None and mtime == _surprise_cache_mtime:
        return _surprise_cache_mem
    try:
        with open(cache_path, encoding="utf-8") as f:
            _surprise_cache_mem = json.load(f)
        _surprise_cache_mtime = mtime
        return _surprise_cache_mem
    except Exception:
        return {}


def _save_surprise_cache(data: dict) -> None:
    global _surprise_cache_mem, _surprise_cache_mtime
    cache_path = OUTPUT_DIR / "earnings_surprise_cache.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    _surprise_cache_mem = data
    _surprise_cache_mtime = os.path.getmtime(cache_path)


def _surprise_cache_entry_fresh(entry: dict) -> bool:
    cached_at = entry.get("cached_at")
    if not cached_at:
        return False
    try:
        age_hours = (time.time() - datetime.fromisoformat(cached_at).timestamp()) / 3600
        return age_hours < SURPRISE_CACHE_TTL_HOURS
    except Exception:
        return False


def fetch_earnings_history(ticker: str, n_quarters: int = 8) -> list[dict]:
    """
    Fetch recent earnings history from yfinance.
    Returns list of {date, actual_eps, estimate_eps, surprise_pct}, newest first.
    """
    try:
        t = yf.Ticker(ticker)
        hist = t.earnings_history
        if hist is None or (hasattr(hist, "empty") and hist.empty):
            return []
        records: list[dict] = []
        for idx, row in hist.iterrows():
            actual = row.get("Reported EPS") if hasattr(row, "get") else None
            estimate = row.get("EPS Estimate") if hasattr(row, "get") else None
            if actual is None or estimate is None:
                continue
            try:
                actual_f = float(actual)
                estimate_f = float(estimate)
            except (TypeError, ValueError):
                continue
            if estimate_f == 0:
                surprise_pct = None
            else:
                surprise_pct = round((actual_f - estimate_f) / abs(estimate_f) * 100, 2)
            date_str = str(idx)[:10] if idx is not None else None
            records.append({
                "date": date_str,
                "actual_eps": actual_f,
                "estimate_eps": estimate_f,
                "surprise_pct": surprise_pct,
            })
        return records[:n_quarters]
    except Exception as e:
        logger.debug("earnings_history fetch failed for %s: %s", ticker, e)
        return []


def last_earnings_surprise(ticker: str) -> Optional[float]:
    """Return most recent surprise_pct (%) or None if unavailable."""
    cache = _load_surprise_cache()
    entry = cache.get(ticker.upper(), {})
    history = entry.get("history", [])
    if history:
        return history[0].get("surprise_pct")
    # Fallback: fetch live (no cache hit)
    records = fetch_earnings_history(ticker, n_quarters=1)
    if records:
        return records[0].get("surprise_pct")
    return None


def post_earnings_drift_score(
    ticker: str,
    days_since_earnings_max: int = _PEAD_WINDOW_DAYS,
    _today: Optional[datetime] = None,
) -> float:
    """
    PEAD (post-earnings announcement drift) score in [-1.0, +1.0].

    Logic:
      - surprise > +5% within last 30d → score = +1.0 * (1 - days_since/30), decays linearly
      - surprise < -5% within last 30d → score = -1.0 * (1 - days_since/30)
      - Otherwise → 0.0

    `_today` injectable for deterministic tests.
    """
    try:
        cache = _load_surprise_cache()
        entry = cache.get(ticker.upper(), {})
        history = entry.get("history", [])

        if not history:
            # Fallback: fetch live
            history = fetch_earnings_history(ticker, n_quarters=1)
        if not history:
            return 0.0

        most_recent = history[0]
        date_str = most_recent.get("date")
        surprise_pct = most_recent.get("surprise_pct")

        if date_str is None or surprise_pct is None:
            return 0.0

        try:
            earnings_date = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return 0.0

        today = (_today or datetime.today()).date()
        days_since = (today - earnings_date).days

        if days_since < 0 or days_since > days_since_earnings_max:
            return 0.0

        decay = 1.0 - (days_since / days_since_earnings_max)

        if surprise_pct > _SURPRISE_THRESHOLD:
            return round(1.0 * decay, 4)
        elif surprise_pct < -_SURPRISE_THRESHOLD:
            return round(-1.0 * decay, 4)
        else:
            return 0.0
    except Exception as e:
        logger.debug("post_earnings_drift_score failed for %s: %s", ticker, e)
        return 0.0


def fetch_earnings_surprise_cache(tickers: list[str], force_refresh: bool = False) -> dict:
    """
    Batch-fetch earnings history for all tickers and persist to
    output/earnings_surprise_cache.json (24h TTL).

    Returns {TICKER: {history: [...], cached_at: "..."}} for all tickers.
    Per-ticker entries that are still fresh are reused from disk; stale ones
    are re-fetched.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = _load_surprise_cache() if not force_refresh else {}
    updated = dict(cache)
    fetched = 0

    for ticker in tickers:
        key = ticker.upper()
        entry = cache.get(key, {})
        if not force_refresh and _surprise_cache_entry_fresh(entry):
            continue
        history = fetch_earnings_history(ticker, n_quarters=8)
        updated[key] = {
            "history": history,
            "cached_at": datetime.utcnow().isoformat(),
        }
        fetched += 1

    if fetched:
        _save_surprise_cache(updated)
        logger.info("Fetched earnings surprise history for %d/%d tickers", fetched, len(tickers))

    return updated


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)
    tickers = set()
    for acct in u.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            tickers.add(t)
        for t in acct.get("current_holdings", []):
            tickers.add(t)
    tickers = sorted(tickers)

    print(f"Fetching earnings for {len(tickers)} tickers...")
    data = fetch_earnings_calendar(tickers, force_refresh=True)
    imminent = get_imminent_earnings(data, days_threshold=21)

    print()
    print("=" * 60)
    print(f"UPCOMING EARNINGS (next 21 days): {len(imminent)}")
    print("=" * 60)
    for e in imminent:
        flag = "⚠️ " if e["days_until"] <= 7 else "  "
        print(f"  {flag}{e['ticker']:8s}  {e['next_date']}  (in {e['days_until']:+d} days)")
