"""
Form 4 insider-buy discovery scanner.

Scans tickers OUTSIDE the current watchlist/holdings for C-suite open-market
purchases. Uses form4_signal.compute_form4_intensity as the filter.

Output: output/discovery_form4_candidates.json (24h TTL)
Isolation: read-only research. NEVER modifies universe.yaml.

Alpha basis: IC validation showed 30d IC=0.0816 (t=6.25), top-quintile 90d
return 7.2%. Alpha cycle is 12w+, so this is for discovery/DCA research, not
the trade pipeline (which holds shorter).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import yaml

from form4_signal import compute_form4_intensity, seed_form4_cache_from_legacy

logger = logging.getLogger(__name__)

CWD = Path(__file__).parent
OUTPUT_DIR = CWD / "output"
FORM4_CANDIDATES_PATH = OUTPUT_DIR / "discovery_form4_candidates.json"

CACHE_TTL_SECONDS = 24 * 3600
FORM4_SCORE_THRESHOLD = 5.0   # minimum form4_score (any meaningful insider activity)
DEFAULT_TOP_N = 20
MAX_UNIVERSE_SIZE = 150        # cap to limit EDGAR rate-limit exposure
DISCOVERY_LOOKBACK_DAYS = 730  # 2-year window for discovery (vs pipeline's 90d).
                               # Cached data from exp10/exp16 covers 2022-2025;
                               # 730d from today reaches back to 2024-05 which is
                               # within that window. Alpha cycle for form4 is 12w+.
                               # Transactions from 2025 get full credit; 2024 get
                               # lower absolute scores from smaller time-weighted
                               # clustering — still surfaceable as historical conviction.


# ── Universe helpers ──────────────────────────────────────────────────────────

def _existing_universe_tickers() -> set[str]:
    """Return tickers already in universe.yaml watchlist/holdings — excluded from discovery."""
    try:
        uni = yaml.safe_load(open(CWD / "universe.yaml"))
    except Exception:
        return set()
    seen: set[str] = set()
    for acct in (uni.get("accounts") or {}).values():
        for tk in acct.get("watchlist", []) or []:
            if isinstance(tk, str):
                seen.add(tk.upper())
        for tk in acct.get("current_holdings", []) or []:
            if isinstance(tk, str):
                seen.add(tk.upper())
    return seen


def _load_compact_universe() -> list[str]:
    """
    Return deduplicated ordered list capped at MAX_UNIVERSE_SIZE.

    Priority order: S&P 500 (by weight, large-cap first), then Nasdaq 100, then
    AI infrastructure names. Fallback seed lists are already sorted by market
    cap so the first MAX_UNIVERSE_SIZE entries are the most liquid.
    """
    from discovery_universe import load_discovery_universe
    universe = load_discovery_universe()
    sp500 = universe["by_source"].get("sp500", [])
    ndx = universe["by_source"].get("nasdaq_100", [])
    ai = universe["by_source"].get("ai_infrastructure", [])

    seen: set[str] = set()
    ordered: list[str] = []
    for tk in sp500 + ndx + ai:
        tk = tk.upper()
        if tk not in seen:
            seen.add(tk)
            ordered.append(tk)
        if len(ordered) >= MAX_UNIVERSE_SIZE:
            break
    return ordered


def _is_cache_fresh() -> bool:
    if not FORM4_CANDIDATES_PATH.exists():
        return False
    return (time.time() - FORM4_CANDIDATES_PATH.stat().st_mtime) < CACHE_TTL_SECONDS


# ── Main scanner ──────────────────────────────────────────────────────────────

def scan_form4_discovery_candidates(
    universe: Optional[list[str]] = None,
    asof_date: Optional[str] = None,
    top_n: int = DEFAULT_TOP_N,
    force_refresh: bool = False,
) -> dict:
    """
    Scan for Form 4 insider-buy conviction candidates outside the watchlist.

    For each ticker in universe NOT already in universe.yaml:
      1. Call compute_form4_intensity (uses per-CIK EDGAR cache where warm)
      2. Skip if form4_score < FORM4_SCORE_THRESHOLD
      3. Enrich surviving candidates with yfinance price/sector/momentum
      4. Rank by composite (form4_score + momentum bonus) with sector diversity
      5. Return top_n; write output/discovery_form4_candidates.json

    Constraints:
      - PIT-safe: asof_date defaults to today
      - Read-only: auto_promotion=False, manual_review_required=True on all records
      - Does NOT import into runner.py unless enable_form4_discovery=True in universe.yaml
    """
    if not force_refresh and _is_cache_fresh():
        try:
            return json.loads(FORM4_CANDIDATES_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    if asof_date is None:
        asof_date = date.today().isoformat()

    seeded = seed_form4_cache_from_legacy()
    if seeded:
        logger.info("Seeded %d CIK caches from legacy insider data", seeded)

    explicit_universe = universe is not None
    if universe is None:
        universe = _load_compact_universe()

    known = _existing_universe_tickers()
    candidates_universe = [t for t in universe if t.upper() not in known]
    logger.info("Form4 scan: %d in universe, %d after excluding %d known",
                len(universe), len(candidates_universe), len(universe) - len(candidates_universe))

    # Phase 1: form4 filter.
    # When no explicit universe was passed, also enumerate warm CIK cache files —
    # the legacy exp10/exp16 caches contain mid-cap names not in the top-150
    # universe and we'd miss them otherwise.  When the caller provides a universe
    # (e.g., tests), we honour it exactly so mocks work correctly.
    from form4_signal import CACHE_DIR, _load_cache

    if not explicit_universe:
        cached_tickers: list[str] = []
        for cache_file in sorted(CACHE_DIR.iterdir()):
            if not cache_file.name.startswith("CIK") or not cache_file.name.endswith(".json"):
                continue
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                txns = data.get("transactions", [])
                if not txns:
                    continue
                ticker_in_cache = txns[0].get("ticker", "").upper()
                if ticker_in_cache and ticker_in_cache not in candidates_universe:
                    cached_tickers.append(ticker_in_cache)
            except Exception:
                continue
        # Merge cache tickers (excluding known) with the universe list
        extra = [t for t in cached_tickers if t not in known]
        candidate_pool = list(dict.fromkeys(candidates_universe + extra))
    else:
        candidate_pool = candidates_universe

    form4_hits: list[dict] = []
    coverage = {
        "tickers_scanned": 0,
        "with_signal": 0,
        "skipped_no_cik": 0,
        "skipped_no_cache": 0,
        "skipped_below_threshold": 0,
        "skipped_error": 0,
    }

    for ticker in candidate_pool:
        try:
            if not explicit_universe:
                # Discovery mode: pre-filter to warm-cache tickers to avoid
                # live EDGAR network calls for tickers with no cached data.
                from form4_signal import ticker_to_cik
                cik = ticker_to_cik(ticker)
                if cik is None:
                    coverage["skipped_no_cik"] += 1
                    continue
                cached_txns = _load_cache(cik)
                if cached_txns is None:
                    coverage["skipped_no_cache"] += 1
                    continue

            coverage["tickers_scanned"] += 1
            result = compute_form4_intensity(ticker, asof_date,
                                             lookback_days=DISCOVERY_LOOKBACK_DAYS)
            status = result.get("status", "")
            if status in ("no_cik", "no_transactions"):
                coverage["skipped_below_threshold"] += 1
                continue
            if result["form4_score"] < FORM4_SCORE_THRESHOLD:
                coverage["skipped_below_threshold"] += 1
                continue
            form4_hits.append(result)
            coverage["with_signal"] += 1
        except Exception as e:
            logger.warning("form4 error on %s: %s", ticker, e)
            coverage["skipped_error"] += 1

    logger.info("Form4 scan: %d candidates above threshold (%.1f)",
                len(form4_hits), FORM4_SCORE_THRESHOLD)

    # Phase 2: enrich surviving candidates with price/sector/momentum (yfinance)
    enriched: list[dict] = []
    if form4_hits:
        try:
            import yfinance as yf  # noqa: PLC0415 — optional dep, import here to allow patching
            if yf is None:
                raise ImportError
        except (ImportError, AttributeError):
            yf = None  # type: ignore[assignment]

        for r in form4_hits:
            ticker = r["ticker"]
            current_price: Optional[float] = None
            market_cap_b: Optional[float] = None
            sector: str = "Unknown"
            momentum_63d_pct: Optional[float] = None

            if yf is not None:
                try:
                    yf_ticker = yf.Ticker(ticker)
                    info = yf_ticker.info or {}
                    hist = yf_ticker.history(period="3mo")
                    if hist is not None and not hist.empty:
                        current_price = round(float(hist["Close"].iloc[-1]), 2)
                        if len(hist) >= 63:
                            momentum_63d_pct = round(
                                float(hist["Close"].iloc[-1] / hist["Close"].iloc[-63] - 1) * 100,
                                1,
                            )
                    sector = info.get("sector") or "Unknown"
                    mc = info.get("marketCap") or 0
                    market_cap_b = round(mc / 1e9, 2) if mc else None
                except Exception as e:
                    logger.warning("yfinance enrichment failed for %s: %s", ticker, e)

            # Composite = form4_score (primary) + momentum bonus (0-10 pts)
            m63 = (momentum_63d_pct or 0) / 100
            momentum_bonus = max(0.0, min(10.0, m63 * 20))
            composite = round(r["form4_score"] + momentum_bonus, 2)

            enriched.append({
                **r,
                "current_price": current_price,
                "market_cap_b": market_cap_b,
                "sector": sector,
                "momentum_63d_pct": momentum_63d_pct,
                "composite_score": composite,
                # Isolation: mandatory non-negotiable fields
                "auto_promotion": False,
                "manual_review_required": True,
            })

    # Phase 3: sector-diverse ranking
    enriched.sort(key=lambda x: -x.get("composite_score", 0))

    sector_counts: dict[str, int] = {}
    diverse: list[dict] = []
    remainder: list[dict] = []
    for c in enriched:
        s = c.get("sector", "Unknown")
        if sector_counts.get(s, 0) < 2:
            diverse.append(c)
            sector_counts[s] = sector_counts.get(s, 0) + 1
        else:
            remainder.append(c)

    final_candidates = (diverse + remainder)[:top_n]

    output = {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(),
        "asof_date": asof_date,
        "universe_size": len(universe),
        "after_excluded_known": len(candidates_universe),
        "candidates_count": len(final_candidates),
        "form4_score_threshold": FORM4_SCORE_THRESHOLD,
        "candidates": final_candidates,
        "coverage": coverage,
        "isolation_marker": "READ_ONLY_RESEARCH",
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    FORM4_CANDIDATES_PATH.write_text(
        json.dumps(output, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Form4 discovery: wrote %d candidates to %s",
                len(final_candidates), FORM4_CANDIDATES_PATH)
    return output


# ── CLI runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s — %(message)s",
                        datefmt="%H:%M:%S")

    force = "--force" in sys.argv
    out = scan_form4_discovery_candidates(force_refresh=force)
    print(f"\nForm4 discovery: {out['candidates_count']} candidates "
          f"({out['coverage']['tickers_scanned']} scanned, "
          f"{out['coverage']['with_signal']} with signal)")
    for i, c in enumerate(out["candidates"][:10], 1):
        print(f"  {i:2}. {c['ticker']:<6}  form4={c['form4_score']:.1f}  "
              f"composite={c['composite_score']:.1f}  "
              f"insiders={c['num_insiders']}  "
              f"${c['total_dollar_buys']/1e3:.0f}k  "
              f"sector={c.get('sector','?')}")
