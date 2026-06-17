"""
Sector momentum tracker — which sectors are leading vs lagging right now.

Tells you where the institutional money is flowing. If energy is strong but
tech is weak, that informs DCA decisions: deploy where momentum is positive,
avoid sectors in clear downtrends.

Methodology:
  - Track 11 GICS sector ETFs + a couple thematic ones
  - Compute 21-day, 63-day, and 252-day relative performance vs SPY
  - Flag leaders (top 3) and laggards (bottom 3)
  - Classify regime per sector: STRONG / NEUTRAL / WEAK
"""

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"

# Sector ETFs (GICS sectors + thematics commonly cited)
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
    "SMH":  "Semiconductors",
    "ARKK": "Innovation/Growth",
    "GLD":  "Gold",
    "TLT":  "Long Bonds",
}


@dataclass
class SectorMomentum:
    ticker: str
    name: str
    rel_21d: float
    rel_63d: float
    rel_252d: float
    score: float       # weighted composite — short-term gets more weight
    regime: str        # STRONG / NEUTRAL / WEAK
    rank: int


def compute_sector_momentum() -> list[SectorMomentum]:
    """Compute relative momentum for each sector vs SPY."""
    from data_pipeline import fetch_ohlcv

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=400)).strftime("%Y-%m-%d")

    spy = fetch_ohlcv("SPY", start, end)
    if spy is None or spy.empty:
        return []
    spy_close = spy["Close"].squeeze()

    def _ret(s, days):
        if len(s) < days + 1:
            return 0.0
        return float((s.iloc[-1] / s.iloc[-days - 1] - 1) * 100)

    spy_21 = _ret(spy_close, 21)
    spy_63 = _ret(spy_close, 63)
    spy_252 = _ret(spy_close, 252)

    out: list[SectorMomentum] = []
    for ticker, name in SECTOR_ETFS.items():
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty:
                continue
            close = df["Close"].squeeze()
            r21 = _ret(close, 21) - spy_21
            r63 = _ret(close, 63) - spy_63
            r252 = _ret(close, 252) - spy_252
            # Weighted score: short-term momentum matters more for active decisions
            score = r21 * 0.5 + r63 * 0.3 + r252 * 0.2

            if score > 4:
                regime = "STRONG"
            elif score > -3:
                regime = "NEUTRAL"
            else:
                regime = "WEAK"

            out.append(SectorMomentum(
                ticker=ticker, name=name,
                rel_21d=round(r21, 2), rel_63d=round(r63, 2), rel_252d=round(r252, 2),
                score=round(score, 2), regime=regime, rank=0,
            ))
        except Exception as e:
            logger.debug("sector momentum failed for %s: %s", ticker, e)
            continue

    out.sort(key=lambda s: -s.score)
    for i, s in enumerate(out, start=1):
        s.rank = i
    return out


def cache_sector_momentum() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sectors = compute_sector_momentum()
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "sectors": [asdict(s) for s in sectors],
    }
    with open(OUTPUT_DIR / "sector_momentum.json", "w") as f:
        json.dump(payload, f, indent=2)
    return payload


# ── Sector-rotation BUY tilt ──────────────────────────────────────────────────

# yfinance .info.sector → SPDR ETF ticker tracked in SECTOR_ETFS above
_YFINANCE_SECTOR_TO_ETF: dict[str, str] = {
    "Technology":             "XLK",
    "Healthcare":             "XLV",
    "Financial Services":     "XLF",
    "Consumer Cyclical":      "XLY",
    "Consumer Defensive":     "XLP",
    "Industrials":            "XLI",
    "Energy":                 "XLE",
    "Utilities":              "XLU",
    "Real Estate":            "XLRE",
    "Basic Materials":        "XLB",
    "Communication Services": "XLC",
}

TICKER_SECTOR_CACHE_PATH = OUTPUT_DIR / "ticker_sector_cache.json"
_SECTOR_CACHE_TTL_SECONDS: int = 7 * 86400  # GICS sectors rarely change


def _load_ticker_sector_cache() -> dict:
    """Load ticker → sector lookup cache from disk."""
    if not TICKER_SECTOR_CACHE_PATH.exists():
        return {}
    try:
        return json.loads(TICKER_SECTOR_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_ticker_sector_cache(cache: dict) -> None:
    """Persist ticker → sector lookup cache to disk."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        TICKER_SECTOR_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_ticker_sector(ticker: str, cache: dict | None = None) -> str | None:
    """
    Return yfinance sector name for a ticker, with 7-day disk cache.

    Non-tradeable symbols (CVRs, CUSIPs) return None immediately without
    hitting yfinance. Cache dict is mutated in-place; caller must call
    _save_ticker_sector_cache() when done to persist.
    """
    from ticker_utils import is_tradeable_symbol
    if not is_tradeable_symbol(ticker):
        return None

    t = ticker.upper()
    if cache is None:
        cache = _load_ticker_sector_cache()

    now_ts = datetime.now().timestamp()
    entry = cache.get(t)
    if entry and now_ts - entry.get("ts", 0) < _SECTOR_CACHE_TTL_SECONDS:
        return entry.get("sector")

    try:
        import yfinance as yf
        info = yf.Ticker(t).info or {}
        sector: str | None = info.get("sector") or None
    except Exception:
        sector = None

    cache[t] = {"sector": sector, "ts": now_ts}
    return sector


def sector_rs_quartile(sector_name: str, sector_momentum_data: dict) -> str | None:
    """
    Return relative-strength quartile for a sector vs SPY.

    Args:
        sector_name:          yfinance sector name (e.g. "Technology") or
                              SPDR ETF ticker (e.g. "XLK").
        sector_momentum_data: Parsed sector_momentum.json dict (has "sectors" list).

    Returns:
        "Q1" (top 25% RS) ... "Q4" (bottom 25%), or None if sector not in data.
    """
    sectors = sector_momentum_data.get("sectors", [])
    if not sectors:
        return None

    etf = _YFINANCE_SECTOR_TO_ETF.get(sector_name, sector_name)

    rank = None
    for s in sectors:
        if s["ticker"] == etf:
            rank = s["rank"]
            break

    if rank is None:
        return None

    n = len(sectors)
    if rank <= max(1, n // 4):
        return "Q1"
    if rank <= max(1, n // 2):
        return "Q2"
    if rank <= max(1, (3 * n) // 4):
        return "Q3"
    return "Q4"


_TILT_MAP: dict[str, float] = {"Q1": 1.10, "Q2": 1.05, "Q3": 1.00, "Q4": 0.95}


def ticker_sector_tilt(
    ticker: str,
    sector_lookup: "dict[str, str | None]",
    sector_momentum_data: dict,
) -> "float | None":
    """
    Return sector-rotation tilt multiplier for a BUY candidate ticker.

    Args:
        ticker:               Candidate ticker symbol.
        sector_lookup:        {TICKER_UPPER: yfinance_sector_name} pre-built mapping.
        sector_momentum_data: Parsed sector_momentum.json dict.

    Returns:
        1.10 (Q1), 1.05 (Q2), 1.00 (Q3 or unknown sector), 0.95 (Q4).
        None for non-tradeable symbols (CVRs, CUSIPs).
    """
    from ticker_utils import is_tradeable_symbol
    if not is_tradeable_symbol(ticker):
        return None

    sector = sector_lookup.get(ticker.upper())
    if not sector:
        return 1.00  # neutral fallback for unknown/missing sector

    q = sector_rs_quartile(sector, sector_momentum_data)
    return _TILT_MAP.get(q, 1.00)


def apply_sector_tilt_to_ranking(buy_candidates_df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Enrich a BUY candidates DataFrame with sector-rotation tilt factors.

    For each row, looks up the ticker's GICS sector via yfinance (7-day cached),
    computes its RS quartile from sector_momentum.json, and derives a tilt
    multiplier: Q1=1.10, Q2=1.05, Q3=1.00, Q4=0.95.

    Added columns:
        sector              yfinance sector name (None if unavailable)
        sector_rs_quartile  Q1/Q2/Q3/Q4 or None
        sector_tilt         1.10 / 1.05 / 1.00 / 0.95
        tilted_score        base_score x sector_tilt

    ``base_score`` is the first found among: base_score, inst_score,
    composite_score. Sector lookups are cached in
    output/ticker_sector_cache.json (7-day TTL).

    Returns the DataFrame sorted by tilted_score descending.
    """
    if buy_candidates_df is None or buy_candidates_df.empty:
        return buy_candidates_df

    sm_path = OUTPUT_DIR / "sector_momentum.json"
    try:
        sm_data = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.exists() else {}
    except Exception:
        sm_data = {}

    cache = _load_ticker_sector_cache()
    sector_lookup: dict = {}
    cache_dirty = False
    now_ts = datetime.now().timestamp()

    for ticker in buy_candidates_df["ticker"].tolist():
        t = ticker.upper()
        entry = cache.get(t)
        if entry and now_ts - entry.get("ts", 0) < _SECTOR_CACHE_TTL_SECONDS:
            sector_lookup[t] = entry.get("sector")
        else:
            sector = get_ticker_sector(t, cache)
            sector_lookup[t] = sector
            cache_dirty = True

    if cache_dirty:
        _save_ticker_sector_cache(cache)

    df = buy_candidates_df.copy()
    df["sector"] = df["ticker"].apply(lambda t: sector_lookup.get(t.upper()))
    df["sector_rs_quartile"] = df["sector"].apply(
        lambda s: sector_rs_quartile(s, sm_data) if s else None
    )
    df["sector_tilt"] = df.apply(
        lambda row: ticker_sector_tilt(row["ticker"], sector_lookup, sm_data) or 1.0,
        axis=1,
    )

    base_col = next(
        (c for c in ("base_score", "inst_score", "composite_score") if c in df.columns),
        None,
    )
    df["tilted_score"] = df[base_col] * df["sector_tilt"] if base_col else df["sector_tilt"]

    return df.sort_values("tilted_score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = cache_sector_momentum()
    sectors = p["sectors"]
    print()
    print("=" * 70)
    print(f"SECTOR MOMENTUM (relative to SPY)")
    print("=" * 70)
    print(f"{'Rank':<5}{'Ticker':<8}{'Name':<24}{'21d':<10}{'63d':<10}{'252d':<10}{'Regime'}")
    for s in sectors:
        print(f"{s['rank']:<5}{s['ticker']:<8}{s['name']:<24}"
              f"{s['rel_21d']:+7.2f}%  {s['rel_63d']:+7.2f}%  {s['rel_252d']:+7.2f}%   {s['regime']}")
