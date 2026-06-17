"""
Discovery universe loader.

Pulls ticker constituents for the discovery scan: S&P 500, Nasdaq 100, Russell
1000 (top portion), and the curated AI infrastructure theme list. Caches to
disk weekly to avoid hitting Wikipedia / public sources on every scan.

NOT IMPORTED BY runner.py OR schwab_client.py. Discovery output is read-only
research. See DISCOVERY_SCOPE.md Section 6.

Cache: output/discovery_universe.json
Refresh: 7 days
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
UNIVERSE_CACHE = OUTPUT_DIR / "discovery_universe.json"
UNIVERSE_TTL_DAYS = 7


# ── S&P 500 — Wikipedia constituents ─────────────────────────────────────────

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NDX_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"


_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


def _fetch_html_via_ua(url: str) -> str:
    """Wikipedia rejects default User-Agent. Use a real browser UA."""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _fetch_sp500() -> list[str]:
    """Scrape S&P 500 constituents from Wikipedia."""
    try:
        import pandas as pd
        from io import StringIO
        html = _fetch_html_via_ua(SP500_URL)
        tables = pd.read_html(StringIO(html))
        df = tables[0]    # constituents table is first
        symbols = df["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        return [s.strip() for s in symbols if s.strip()]
    except Exception as e:
        logger.warning("S&P 500 fetch failed: %s", e)
        return []


def _fetch_ndx() -> list[str]:
    """Scrape Nasdaq 100 constituents from Wikipedia."""
    try:
        import pandas as pd
        from io import StringIO
        html = _fetch_html_via_ua(NDX_URL)
        tables = pd.read_html(StringIO(html))
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            for tic_col in ("ticker", "symbol"):
                if any(tic_col in c for c in cols):
                    col = next(c for c in t.columns if tic_col in str(c).lower())
                    return [str(s).strip() for s in t[col] if str(s).strip()]
        return []
    except Exception as e:
        logger.warning("NDX fetch failed: %s", e)
        return []


# ── Russell 1000 (top portion via SPY-equivalent fund) ───────────────────────

# Russell 1000 doesn't have a clean Wikipedia constituents page; we approximate
# with iShares IWB top holdings (covers ~95% of R1K by market cap). Skipped in
# v1 — will add once we have a stable source.

def _fetch_russell_top() -> list[str]:
    """Placeholder — return empty list; will integrate paid feed or iShares scrape later."""
    return []


# ── Hardcoded fallback seed lists (used if Wikipedia is unreachable) ─────────
# Last refreshed: 2026-05-07. Refresh quarterly.

SP500_FALLBACK_SEED = [
    # Mega-caps (top ~80 by market cap as of 2026-05) — covers 50%+ of S&P 500 weight
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "AVGO", "TSLA",
    "BRK-B", "JPM", "LLY", "WMT", "V", "MA", "XOM", "UNH", "ORCL", "PG",
    "JNJ", "HD", "COST", "ABBV", "BAC", "NFLX", "KO", "CRM", "MRK", "CVX",
    "AMD", "TMO", "PEP", "LIN", "ADBE", "ACN", "CSCO", "WFC", "MCD", "ABT",
    "DIS", "GE", "TXN", "IBM", "QCOM", "INTU", "PM", "VZ", "CAT", "ISRG",
    "DHR", "GS", "AXP", "RTX", "PFE", "T", "UBER", "BX", "BLK", "AMGN",
    "NOW", "BKNG", "PLD", "TJX", "SPGI", "C", "MS", "PGR", "LOW", "ETN",
    "SCHW", "BSX", "ELV", "DE", "ADP", "GILD", "BA", "CB", "VRTX", "NEE",
    "MMC", "MDLZ",
]

NDX_FALLBACK_SEED = [
    # Top Nasdaq 100 by weight
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "AVGO", "TSLA",
    "COST", "NFLX", "ADBE", "PEP", "AMD", "CSCO", "INTU", "QCOM", "TMUS",
    "TXN", "AMGN", "CMCSA", "ISRG", "BKNG", "HON", "GILD", "ADI", "VRTX",
    "REGN", "MU", "PYPL", "INTC", "PANW", "LRCX", "KLAC", "AMAT", "MELI",
    "SBUX", "CHTR", "ADP", "MAR", "NXPI", "CDNS", "SNPS", "WDAY", "MDLZ",
    "ASML", "FTNT", "CRWD", "ABNB", "MNST",
]


def _load_cached_universe_or_none() -> dict | None:
    """Layer 1 of fallback chain: prefer the cached file if any tickers populated."""
    if not UNIVERSE_CACHE.exists():
        return None
    try:
        cached = json.loads(UNIVERSE_CACHE.read_text())
        # Only trust the cache if it has real ticker counts (not just AI infra)
        if cached.get("counts", {}).get("sp500", 0) > 0:
            return cached
    except Exception:
        pass
    return None


# ── AI infrastructure theme — explicit, curated list ─────────────────────────

AI_INFRASTRUCTURE_SEED = {
    "power_grid": ["VST", "CEG", "NRG", "GEV", "ETR", "EIX", "NEE", "AEP"],
    "cooling_thermal": ["VRT", "PWR"],
    "electrical_equipment": ["ETN", "EMR", "ROK", "HUBB", "AME"],
    "optical_networking": ["ANET", "CIEN", "COHR", "LITE"],
    "memory": ["MU", "WDC", "STX"],
    "advanced_packaging_semicap": ["LRCX", "AMAT", "KLAC", "ASML", "TER"],
    "server_manufacturing": ["DELL", "SMCI", "HPE"],
    "cybersecurity": ["PANW", "CRWD", "ZS", "FTNT", "S", "OKTA", "NET"],
    "enterprise_automation": ["NOW", "MNDY", "PD", "TEAM", "WDAY"],
}


def get_ai_infrastructure_tickers() -> list[str]:
    """Flat list of all AI infrastructure tickers across categories."""
    tickers = []
    for cat, tks in AI_INFRASTRUCTURE_SEED.items():
        tickers.extend(tks)
    return sorted(set(tickers))


def get_ai_infrastructure_by_category() -> dict[str, list[str]]:
    """Categorized view for the dashboard."""
    return {k: sorted(v) for k, v in AI_INFRASTRUCTURE_SEED.items()}


# ── Universe assembly ────────────────────────────────────────────────────────

def load_discovery_universe(force_refresh: bool = False) -> dict:
    """
    Returns the full discovery universe assembled from all sources.

    Output: dict with keys:
      - all_tickers: deduplicated set of every ticker
      - by_source: {source_name: [tickers]}
      - cached_at: timestamp
    """
    # Layer 1: cached file (if fresh and populated)
    if UNIVERSE_CACHE.exists() and not force_refresh:
        try:
            cached = json.loads(UNIVERSE_CACHE.read_text())
            age_d = (time.time() - cached.get("cached_at", 0)) / 86400
            if age_d < UNIVERSE_TTL_DAYS:
                logger.info("Universe cache hit (%.1fd old)", age_d)
                return cached
        except Exception:
            pass

    # Layer 2: scrape Wikipedia
    sp500 = _fetch_sp500()
    ndx = _fetch_ndx()

    # Layer 3: fallback seeds if scrape returned nothing
    fallback_used = False
    if not sp500:
        logger.warning("S&P 500 scrape failed — using hardcoded fallback seed (%d)", len(SP500_FALLBACK_SEED))
        sp500 = SP500_FALLBACK_SEED
        fallback_used = True
    if not ndx:
        logger.warning("Nasdaq 100 scrape failed — using hardcoded fallback seed (%d)", len(NDX_FALLBACK_SEED))
        ndx = NDX_FALLBACK_SEED
        fallback_used = True

    r1k = _fetch_russell_top()
    ai_infra = get_ai_infrastructure_tickers()

    all_tickers = sorted(set(sp500 + ndx + r1k + ai_infra))

    universe = {
        "all_tickers": all_tickers,
        "by_source": {
            "sp500": sp500,
            "nasdaq_100": ndx,
            "russell_1000_top": r1k,
            "ai_infrastructure": ai_infra,
        },
        "counts": {
            "sp500": len(sp500),
            "nasdaq_100": len(ndx),
            "russell_1000_top": len(r1k),
            "ai_infrastructure": len(ai_infra),
            "total_unique": len(all_tickers),
        },
        "cached_at": time.time(),
        "ttl_days": UNIVERSE_TTL_DAYS,
        "fallback_seed_used": fallback_used,
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    UNIVERSE_CACHE.write_text(json.dumps(universe, indent=2, default=str))
    return universe


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    u = load_discovery_universe()
    print(f"Universe loaded:")
    for src, n in u["counts"].items():
        print(f"  {src}: {n} tickers")
    print(f"\nAI infrastructure by category:")
    for cat, tks in get_ai_infrastructure_by_category().items():
        print(f"  {cat}: {len(tks)} — {', '.join(tks[:5])}")
