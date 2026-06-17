"""
Composite-score cache layer for multi_factor.score_ticker.

Discovery is going to scan ~1,400 tickers per run. Without caching, each scan
makes 1,400 yfinance calls + 1,400 fundamentals fetches. Unacceptable latency
and rate-limit risk.

This module wraps multi_factor.score_ticker with a 24h disk cache. Used by
discovery_engine.py (when built). Existing per-ticker dashboard calls don't
change behavior — they hit the same cache.

Cache file: output/composite_cache.json
TTL: 24 hours (configurable)
Invalidation: TTL-based; manual force_refresh kwarg
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_PATH = OUTPUT_DIR / "composite_cache.json"
CACHE_TTL_HOURS = 24


def _load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception as e:
        logger.warning("composite_cache load failed: %s", e)
        return {}


def _save_cache(cache: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    try:
        CACHE_PATH.write_text(json.dumps(cache, indent=2, default=str))
    except Exception as e:
        logger.warning("composite_cache save failed: %s", e)


def _is_fresh(entry: dict, ttl_hours: float = CACHE_TTL_HOURS) -> bool:
    cached_at = entry.get("cached_at", 0)
    age_h = (time.time() - cached_at) / 3600
    return age_h < ttl_hours


def get_composite(ticker: str,
                  inst_sentiment_dict: Optional[dict] = None,
                  force_refresh: bool = False,
                  ttl_hours: float = CACHE_TTL_HOURS) -> Optional[dict]:
    """
    Return cached or freshly-computed composite score for a ticker.

    Returns dict with keys:
      - composite, smart_money, quality, momentum, value, earnings
      - cached_at, ttl_hours
    Returns None if score_ticker fails (e.g., no data, delisted).
    """
    cache = _load_cache()
    key = ticker.upper()
    entry = cache.get(key)

    if entry and not force_refresh and _is_fresh(entry, ttl_hours):
        return entry

    # Cache miss or stale — recompute
    try:
        from multi_factor import score_ticker
        fs = score_ticker(ticker, inst_sentiment_dict=inst_sentiment_dict or {})
        if fs is None:
            return None
        entry = {
            "ticker": key,
            "composite": float(fs.composite),
            "smart_money": float(getattr(fs, "smart_money", 0)),
            "quality": float(getattr(fs, "quality", 0)),
            "momentum": float(getattr(fs, "momentum", 0)),
            "value": float(getattr(fs, "value", 0)),
            "earnings": float(getattr(fs, "earnings", 0)),
            "cached_at": time.time(),
            "ttl_hours": ttl_hours,
        }
        cache[key] = entry
        _save_cache(cache)
        return entry
    except Exception as e:
        logger.warning("composite_cache miss + compute failed for %s: %s", ticker, e)
        return None


def get_composite_batch(tickers: list[str],
                        inst_sentiment_dict: Optional[dict] = None,
                        force_refresh: bool = False) -> dict[str, dict]:
    """Batch fetch — useful for discovery scans."""
    out: dict[str, dict] = {}
    for tk in tickers:
        result = get_composite(tk, inst_sentiment_dict, force_refresh)
        if result:
            out[tk.upper()] = result
    return out


def cache_stats() -> dict:
    """Diagnostic: how many entries, hit/miss rate."""
    cache = _load_cache()
    if not cache:
        return {"entries": 0, "fresh": 0, "stale": 0}
    fresh = sum(1 for e in cache.values() if _is_fresh(e))
    return {
        "entries": len(cache),
        "fresh": fresh,
        "stale": len(cache) - fresh,
        "oldest_age_h": max((time.time() - e.get("cached_at", 0)) / 3600
                            for e in cache.values()) if cache else 0,
    }


def clear_cache() -> None:
    """Delete the cache file. Use for testing or after weight changes."""
    if CACHE_PATH.exists():
        CACHE_PATH.unlink()


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Cache stats: {cache_stats()}")
