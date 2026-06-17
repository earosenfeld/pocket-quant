"""
Institutional Universe — pull every ticker the tracked 13F filers are
investing in, aggregate, rank by total institutional conviction.

This dramatically expands our screening universe beyond the ~115 hardcoded
tickers in discovery.py. Now we screen what BUFFETT, DALIO, BURRY, RENAISSANCE,
etc. are actually holding — that's where the smart money is, by definition.

Methodology:
  - Read each institution's most recent 13F top_changes
  - Map nameOfIssuer → ticker (via sec_monitor._NAME_TO_TICKER)
  - Aggregate: ticker → (n_institutions_holding, weighted_score, total_value)
  - Filter: tickers held by ≥1 tracked institution
  - Result: 200-500 tickers with smart-money provenance

Cached to output/institutional_universe.json (24h TTL).
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"


def build_institutional_universe(use_cache: bool = True, cache_age_hours: float = 24) -> dict:
    """
    Returns dict with:
      universe: set of all tickers held by tracked institutions
      ticker_breakdown: {ticker: {institutions_holding: [names], total_score: float}}
      generated: timestamp
    """
    cache = OUTPUT_DIR / "institutional_universe.json"
    if use_cache and cache.exists():
        import time
        age = (time.time() - cache.stat().st_mtime) / 3600
        if age < cache_age_hours:
            try:
                with open(cache) as f:
                    return json.load(f)
            except Exception:
                pass

    # Fetch fresh institutional reports + full holdings (not just top_changes)
    import yaml
    from sec_monitor import (get_latest_13f_filings, _fetch_holdings,
                              _match_ticker, INSTITUTION_WEIGHTS)
    with open("universe.yaml") as f:
        config = yaml.safe_load(f)

    institutions = config.get("institutional_monitors", [])
    logger.info("Building institutional universe from %d filers (FULL holdings)...",
                len(institutions))

    # Aggregate ticker → institutions holding (using FULL portfolios)
    ticker_breakdown: dict = {}
    for inst in institutions:
        name = inst["name"]
        cik = inst["cik"]
        try:
            filings = get_latest_13f_filings(cik, n=2)
            if len(filings) < 2:
                logger.warning("Skipping %s: insufficient filings", name)
                continue

            curr = _fetch_holdings(cik, filings[0])
            prev = _fetch_holdings(cik, filings[1])
            if not curr:
                continue

            name_lower = name.lower()
            weight = next(
                (w for key, w in INSTITUTION_WEIGHTS.items() if key in name_lower),
                0.02,
            )

            # Build prev value map for diff
            prev_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0))
                        for h in prev} if prev else {}

            short_name = name.split("(")[0].strip()
            for h in curr:
                issuer = h.get("nameOfIssuer", "")
                ticker = _match_ticker(issuer)
                if not ticker:
                    continue

                curr_v = int(h.get("value", 0))
                prev_v = prev_map.get(issuer, 0)

                # Determine direction for this position
                if prev_v == 0 and curr_v > 0:
                    direction = "NEW"
                elif curr_v > prev_v * 1.10:
                    direction = "INCREASED"
                elif curr_v > 0:
                    direction = "HELD"   # stable holding
                else:
                    continue

                if ticker not in ticker_breakdown:
                    ticker_breakdown[ticker] = {
                        "institutions_holding": [],
                        "total_weighted_score": 0.0,
                        "n_holding": 0,
                        "n_increasing": 0,
                        "n_decreasing": 0,
                        "n_new": 0,
                        "n_exited": 0,
                    }
                entry = ticker_breakdown[ticker]
                if short_name not in entry["institutions_holding"]:
                    entry["institutions_holding"].append(short_name)

                # Direction-weighted score
                direction_score = {
                    "NEW": 1.0,
                    "INCREASED": 0.5,
                    "HELD": 0.1,         # small positive — institution chose to hold
                    "DECREASED": -0.5,
                    "EXITED": -1.0,
                }.get(direction, 0.0)
                entry["total_weighted_score"] += weight * direction_score

                if direction == "NEW":
                    entry["n_new"] += 1
                elif direction == "INCREASED":
                    entry["n_increasing"] += 1
                elif direction == "HELD":
                    entry["n_holding"] += 1

            # Also track exits (prev had it, curr doesn't)
            curr_issuers = {h.get("nameOfIssuer", "") for h in curr}
            for prev_issuer, prev_v in prev_map.items():
                if prev_issuer in curr_issuers or prev_v == 0:
                    continue
                # Was held, now exited
                ticker = _match_ticker(prev_issuer)
                if not ticker or ticker not in ticker_breakdown:
                    continue
                entry = ticker_breakdown[ticker]
                entry["n_exited"] += 1
                entry["total_weighted_score"] += weight * -1.0
        except Exception as e:
            logger.warning("Failed to fetch %s: %s", name, e)
            continue

    # Round scores
    for t in ticker_breakdown:
        ticker_breakdown[t]["total_weighted_score"] = round(
            ticker_breakdown[t]["total_weighted_score"], 3
        )

    universe = sorted(ticker_breakdown.keys())
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "universe":  universe,
        "n_tickers": len(universe),
        "ticker_breakdown": ticker_breakdown,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def get_institutional_universe_tickers() -> list[str]:
    """Just return the list of tickers (for use as multi-factor input universe)."""
    p = build_institutional_universe(use_cache=True)
    return p.get("universe", [])


def get_top_smart_money_picks(n: int = 20) -> list[dict]:
    """
    Return the top N tickers ranked by total weighted institutional buying.
    These are 'smart money is accumulating' candidates.
    """
    p = build_institutional_universe(use_cache=True)
    bd = p.get("ticker_breakdown", {})
    ranked = sorted(
        bd.items(),
        key=lambda x: -x[1].get("total_weighted_score", 0)
    )
    return [
        {
            "ticker": t,
            "score":  data["total_weighted_score"],
            "institutions_holding": data["institutions_holding"],
            "n_increasing": data["n_increasing"],
            "n_new":        data["n_new"],
            "n_decreasing": data["n_decreasing"],
            "n_exited":     data["n_exited"],
        }
        for t, data in ranked[:n]
    ]


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    print("Building institutional universe (will fetch ~12 13F filings)...")
    p = build_institutional_universe(use_cache=False)
    print()
    print(f"Universe size: {p['n_tickers']} unique tickers held by tracked institutions")
    print()
    print("Top 25 by weighted institutional buying:")
    print(f"{'Rank':<5}{'Ticker':<8}{'Score':<8}{'+/-':<10}{'Institutions'}")
    top = get_top_smart_money_picks(25)
    for i, p in enumerate(top, start=1):
        net = f"{p['n_increasing']+p['n_new']:+d}/-{p['n_decreasing']+p['n_exited']}"
        institutions = ", ".join(p["institutions_holding"][:3])
        print(f"{i:<5}{p['ticker']:<8}{p['score']:+6.2f}  {net:<10}{institutions}")
