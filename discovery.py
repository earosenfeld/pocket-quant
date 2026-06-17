"""
Stock discovery beyond the personal watchlists.

Problem: our DCA candidate logic only screens tickers already in
universe.yaml (~50 tickers). The rest of the market (~3000+ liquid
US stocks) is invisible. This module screens a broad universe with
the same rule-based logic and surfaces candidates not yet on the radar.

Methodology:
  - Curated broad universe (~250 most-liquid US stocks + top ETFs)
  - Fetch recent prices via yfinance (cached 4h)
  - Apply discovery rules:
      * RSI < 40 (oversold)
      * Price above 200-day MA (trend filter — don't catch falling knives)
      * Not in any account's current watchlist
      * Optional: institutional sentiment >= 0 (no big-fish exits)
  - Rank by combination of oversold magnitude + trend strength

Result is cached to output/discovery_candidates.json.
"""

import json
import logging
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_TTL_HOURS = 4

# Broad universe — most-liquid US stocks + popular ETFs.
# Curated to capture: S&P 100 mega-caps, popular growth, sector ETFs,
# defensive plays, semis, biotech, fintech, EV/clean tech.
BROAD_UNIVERSE: list[str] = sorted(set([
    # --- Mega-cap tech ---
    "AAPL", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "NVDA", "TSLA",
    "AVGO", "ORCL", "CRM", "ADBE", "AMD", "QCOM", "INTC", "MU", "TXN",
    "AMAT", "LRCX", "KLAC", "MRVL", "PANW", "FTNT", "CRWD", "SNPS",
    "CDNS", "ANET", "CSCO", "NOW", "WDAY", "ADP", "INTU", "IBM",
    # --- Communication/Media ---
    "DIS", "NFLX", "CMCSA", "T", "VZ", "TMUS", "WBD", "PARA",
    # --- Consumer discretionary ---
    "HD", "MCD", "NKE", "SBUX", "LOW", "TJX", "BKNG", "ABNB", "UBER",
    "LYFT", "DASH", "CMG", "RCL", "CCL", "MAR",
    # --- Consumer staples ---
    "PG", "KO", "PEP", "WMT", "COST", "MDLZ", "MO", "PM", "CL", "KMB",
    # --- Healthcare ---
    "UNH", "JNJ", "LLY", "PFE", "ABBV", "TMO", "DHR", "ABT", "MRK",
    "BMY", "AMGN", "GILD", "REGN", "VRTX", "BIIB", "MRNA", "ILMN",
    "ISRG", "EW", "BSX", "CI", "CVS", "ELV",
    # --- Financials ---
    "JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "TFC", "PNC", "BLK",
    "SCHW", "AXP", "V", "MA", "PYPL", "SQ", "COF", "AIG", "MET", "PRU",
    "BRK-B", "SPGI", "CME", "ICE", "MCO",
    # --- Energy ---
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "OXY", "PXD",
    # --- Industrials ---
    "CAT", "BA", "HON", "RTX", "LMT", "GD", "DE", "UPS", "FDX",
    "MMM", "GE", "EMR", "ETN", "PH", "ITW",
    # --- Materials ---
    "LIN", "APD", "FCX", "NEM", "DOW", "DD",
    # --- Real estate ---
    "PLD", "AMT", "EQIX", "PSA", "O", "SPG", "WELL",
    # --- Utilities ---
    "NEE", "DUK", "SO", "AEP", "D",
    # --- Growth / speculative names commonly in 13F filings ---
    "PLTR", "SHOP", "COIN", "HOOD", "RBLX", "U", "SOFI", "RKLB",
    "DKNG", "ROKU", "PINS", "SNAP", "SPOT", "ZM", "DOCU", "TWLO",
    "NET", "OKTA", "DDOG", "MDB", "SNOW", "AI", "SMCI", "BABA",
    "JD", "PDD", "NIO", "LI", "XPEV", "BIDU", "ARM", "COIN",
    # --- ETFs (broad market) ---
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "IVV", "RSP",
    "VEA", "VWO", "VXUS", "EFA", "EEM", "IEMG",
    # --- ETFs (sector / thematic) ---
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB", "XLC",
    "VGT", "SCHG", "SCHD", "VYM", "MGK", "IWY", "SMH", "SOXX",
    "ARKK", "ARKW", "ARKG", "BOTZ", "AIQ",
    # --- ETFs (bonds + hedge) ---
    "BND", "AGG", "TLT", "BIL", "IEI", "HYG", "GLD", "GLDM", "SLV",
    # --- ETFs (REITs, international) ---
    "VNQ", "SCHH", "VEU",
]))


@dataclass
class DiscoveryCandidate:
    ticker: str
    price: float
    rsi: float
    pct_above_200ma: float
    forward_3m_momentum: float    # 90d return — context, not the trigger
    inst_sentiment: float          # from cached 13F data, 0 if unknown
    inst_buyers: list[str]
    score: float                   # combined ranking
    reason: str


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < CACHE_TTL_HOURS


def _compute_rsi(prices: pd.Series, period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def _load_inst_sentiment() -> dict:
    cache = OUTPUT_DIR / "institutional_cache.json"
    if not cache.exists():
        return {}
    try:
        with open(cache) as f:
            return json.load(f).get("ticker_sentiment", {})
    except Exception:
        return {}


def _load_personal_universe(universe_yaml_path: str = "universe.yaml") -> set[str]:
    """Tickers already in any account watchlist — these are NOT new discoveries."""
    import yaml
    with open(universe_yaml_path) as f:
        u = yaml.safe_load(f)
    known = set()
    for acct in u.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            known.add(t)
        for t in acct.get("current_holdings", []):
            known.add(t)
    return known


def screen_universe(rsi_max: float = 40.0,
                    require_above_200ma: bool = True,
                    exclude_known: bool = True,
                    use_inst_filter: bool = True) -> list[DiscoveryCandidate]:
    """
    Screen broad universe for DCA candidates not in personal watchlist.

    Filters:
      - RSI < rsi_max (oversold)
      - Price above 200-day MA (trend filter — avoid falling knives)
      - Not already in any account's watchlist
      - If institutional data available: sentiment >= 0 (no big fish exits)

    Returns list ranked by score (high = best candidate).
    """
    from data_pipeline import fetch_ohlcv

    known = _load_personal_universe() if exclude_known else set()
    inst_sentiment = _load_inst_sentiment()

    candidates: list[DiscoveryCandidate] = []
    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=320)).strftime("%Y-%m-%d")  # 320d covers 200 trading days

    n_screened = 0
    for ticker in BROAD_UNIVERSE:
        if exclude_known and ticker in known:
            continue
        try:
            df = fetch_ohlcv(ticker, start_date, end_date)
            if df is None or df.empty or len(df) < 50:
                continue
            close = df["Close"].squeeze()
            price = float(close.iloc[-1])
            rsi = _compute_rsi(close)
            if rsi >= rsi_max:
                continue
            n_screened += 1

            # 200-day MA check
            if len(close) >= 200:
                ma200 = float(close.iloc[-200:].mean())
                pct_above = (price - ma200) / ma200 * 100
            else:
                pct_above = 0.0

            if require_above_200ma and pct_above < -5:
                continue   # too far below MA = falling knife

            # 90-day momentum context
            if len(close) >= 63:
                fwd_mom = (price - float(close.iloc[-63])) / float(close.iloc[-63]) * 100
            else:
                fwd_mom = 0.0

            # Institutional check
            sent = inst_sentiment.get(ticker, {})
            sent_score = float(sent.get("score", 0.0))
            buyers = list(sent.get("buying", []))[:3]

            if use_inst_filter and sent_score < -0.05:
                continue

            # Score: oversold magnitude + above-200MA bonus + institutional bonus
            score = (40 - rsi) + max(pct_above, 0) * 0.3 + sent_score * 20

            reason_parts = [f"RSI {rsi:.0f}"]
            if pct_above >= 0:
                reason_parts.append(f"above 200MA ({pct_above:+.0f}%)")
            if buyers:
                reason_parts.append(f"institutions buying ({', '.join(buyers[:2])})")

            candidates.append(DiscoveryCandidate(
                ticker=ticker,
                price=round(price, 2),
                rsi=round(rsi, 1),
                pct_above_200ma=round(pct_above, 1),
                forward_3m_momentum=round(fwd_mom, 1),
                inst_sentiment=round(sent_score, 3),
                inst_buyers=buyers,
                score=round(score, 2),
                reason=" · ".join(reason_parts),
            ))
        except Exception as e:
            logger.debug("skip %s: %s", ticker, e)
            continue

    candidates.sort(key=lambda c: -c.score)
    logger.info("Screened %d/%d tickers, found %d candidates",
                n_screened, len(BROAD_UNIVERSE), len(candidates))
    return candidates


def run_discovery(force_refresh: bool = False) -> dict:
    """Run discovery, cache result, return dict suitable for JSON."""
    cache_path = OUTPUT_DIR / "discovery_candidates.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not force_refresh and _cache_is_fresh(cache_path):
        try:
            with open(cache_path) as f:
                return json.load(f)
        except Exception:
            pass

    candidates = screen_universe()
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "candidates": [asdict(c) for c in candidates],
        "universe_size": len(BROAD_UNIVERSE),
    }
    with open(cache_path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    print(f"Screening {len(BROAD_UNIVERSE)} ticker broad universe...")
    print("(Excludes tickers already in your account watchlists)")
    print()

    result = run_discovery(force_refresh=True)
    candidates = result["candidates"]

    print("=" * 70)
    print(f"DISCOVERY: {len(candidates)} candidates passing filters")
    print("=" * 70)
    print(f"{'Rank':<5}{'Ticker':<8}{'Price':<10}{'RSI':<7}{'200MA':<10}{'90d':<9}{'Reason'}")
    for i, c in enumerate(candidates[:20], start=1):
        print(f"{i:<5}{c['ticker']:<8}${c['price']:<9.2f}"
              f"{c['rsi']:<7.0f}{c['pct_above_200ma']:+.0f}%      "
              f"{c['forward_3m_momentum']:+.0f}%     {c['reason']}")
