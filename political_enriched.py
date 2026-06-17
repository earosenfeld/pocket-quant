"""
Political enrichment: cohort flows, cluster buys, party aggregates.
Wraps political_tracker.py output without modifying it.

Cohort member seeds based on public STOCK Act disclosures (2024-2026):
  AI_TECH:  Pelosi, Crenshaw, Higgins, Greene, Burchett, Gottheimer — frequent tech traders
  DEFENSE:  Turner, Reed, Tuberville, Wittman, Banks, Waltz — armed services committee
  CRYPTO:   Emmer, McHenry, Sinema, Davidson, Lummis — crypto caucus members
"""

import json
import logging
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
QUIVER_CACHE_PATH = OUTPUT_DIR / "political_quiver.json"
ENRICHED_CACHE_PATH = OUTPUT_DIR / "political_enriched.json"

# Cohort member seeds — substring match on member name (case-insensitive)
AI_TECH_MEMBERS: set[str] = {
    "pelosi", "crenshaw", "higgins", "greene", "burchett",
    "gottheimer", "khanna", "swalwell", "lieu",
}

DEFENSE_MEMBERS: set[str] = {
    "turner", "reed", "tuberville", "wittman", "banks",
    "waltz", "moulton", "crow",
}

CRYPTO_MEMBERS: set[str] = {
    "emmer", "mchenry", "sinema", "davidson", "lummis",
    "soto", "torres",
}

_AMOUNT_RANGE_RE = re.compile(r"\$?([\d,]+)\s*[-–]\s*\$?([\d,]+)")
_AMOUNT_SINGLE_RE = re.compile(r"\$?([\d,]+)")


def _parse_amount(s: str) -> float:
    if not s:
        return 0.0
    s = str(s).strip()
    try:
        v = float(s)
        if v > 0:
            return v
    except ValueError:
        pass
    m = _AMOUNT_RANGE_RE.search(s)
    if m:
        return (float(m.group(1).replace(",", "")) + float(m.group(2).replace(",", ""))) / 2.0
    m = _AMOUNT_SINGLE_RE.search(s)
    if m:
        return float(m.group(1).replace(",", ""))
    return 0.0


def _load_raw_trades(lookback_days: int = 90) -> list[dict]:
    """Read quiver cache, normalize, filter to lookback window."""
    if not QUIVER_CACHE_PATH.exists():
        return []
    try:
        with QUIVER_CACHE_PATH.open() as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Cannot read quiver cache: %s", e)
        return []

    cutoff = datetime.now() - timedelta(days=lookback_days)
    trades = []
    for row in raw:
        date_str = row.get("TransactionDate") or row.get("ReportDate", "")
        try:
            trade_date = datetime.strptime(date_str[:10], "%Y-%m-%d")
        except (ValueError, TypeError):
            continue
        if trade_date < cutoff:
            continue

        ticker = (row.get("Ticker") or "").strip().upper()
        if not ticker or len(ticker) > 6 or not re.match(r"^[A-Z]{1,6}$", ticker):
            continue

        txn = (row.get("Transaction") or "").strip().lower()
        if "purchase" in txn or txn == "buy":
            action = "BUY"
        elif "sale" in txn or txn == "sell":
            action = "SELL"
        else:
            continue

        amount = _parse_amount(row.get("Range") or row.get("Amount", ""))

        trades.append({
            "ticker": ticker,
            "member": (row.get("Representative") or "").strip(),
            "chamber": "Senate" if row.get("House") == "Senate" else "House",
            "party": (row.get("Party") or "").strip().upper(),
            "action": action,
            "amount": amount,
            "date": trade_date.strftime("%Y-%m-%d"),
            "trade_date": trade_date,
        })
    return trades


def _in_cohort(member_name: str, seeds: set[str]) -> bool:
    name_lower = member_name.lower()
    return any(seed in name_lower for seed in seeds)


def compute_cohort_flows(
    political_data: dict,
    _trades: list[dict] | None = None,
    lookback_days: int = 90,
) -> dict:
    """
    Net flow (buys - sells) for AI-tech, defense, and crypto congressional cohorts.
    Returns 30/60/90-day windows per cohort.

    political_data: dict from get_political_trades() (kept for API symmetry; raw
    cache is read separately to access the full trade list and party field).
    _trades: injectable for tests; production leaves it None.
    """
    trades = _trades if _trades is not None else _load_raw_trades(lookback_days=lookback_days)
    now = datetime.now()

    cohorts = {
        "ai_tech": AI_TECH_MEMBERS,
        "defense": DEFENSE_MEMBERS,
        "crypto": CRYPTO_MEMBERS,
    }

    result: dict[str, dict] = {}
    for cohort_name, seeds in cohorts.items():
        cohort_trades = [t for t in trades if _in_cohort(t["member"], seeds)]

        windows: dict[str, dict] = {}
        for days in (30, 60, 90):
            cutoff = now - timedelta(days=days)
            wt = [t for t in cohort_trades if t["trade_date"] >= cutoff]
            buy_vol = sum(t["amount"] for t in wt if t["action"] == "BUY")
            sell_vol = sum(t["amount"] for t in wt if t["action"] == "SELL")
            net = buy_vol - sell_vol
            members_active = sorted({t["member"] for t in wt})
            windows[f"{days}d"] = {
                "net_flow": round(net, 0),
                "buy_volume": round(buy_vol, 0),
                "sell_volume": round(sell_vol, 0),
                "n_buys": sum(1 for t in wt if t["action"] == "BUY"),
                "n_sells": sum(1 for t in wt if t["action"] == "SELL"),
                "active_members": members_active,
                "signal": "bullish" if net > 50_000 else "bearish" if net < -50_000 else "neutral",
            }

        result[cohort_name] = {
            "seed_members": sorted(seeds),
            "windows": windows,
        }

    return result


def detect_cluster_buys(
    political_data: dict,
    threshold_members: int = 5,
    _trades: list[dict] | None = None,
    lookback_days: int = 90,
) -> list[dict]:
    """
    Find tickers where >= threshold_members bought within any 14-day window.
    Returns list sorted by member_count descending.
    """
    trades = _trades if _trades is not None else _load_raw_trades(lookback_days=lookback_days)
    buys = [t for t in trades if t["action"] == "BUY"]

    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for t in buys:
        by_ticker[t["ticker"]].append(t)

    clusters: list[dict] = []
    for ticker, ticker_buys in by_ticker.items():
        if len(ticker_buys) < threshold_members:
            continue

        ticker_buys_sorted = sorted(ticker_buys, key=lambda x: x["trade_date"])
        best: dict | None = None
        best_count = 0

        for start in ticker_buys_sorted:
            window_end = start["trade_date"] + timedelta(days=14)
            window = [
                t for t in ticker_buys_sorted
                if start["trade_date"] <= t["trade_date"] <= window_end
            ]
            unique_members = {t["member"] for t in window}
            if len(unique_members) >= threshold_members and len(unique_members) > best_count:
                best_count = len(unique_members)
                best = {
                    "ticker": ticker,
                    "window_start": start["date"],
                    "window_end": window_end.strftime("%Y-%m-%d"),
                    "member_count": len(unique_members),
                    "members": sorted(unique_members),
                    "total_volume": round(sum(t["amount"] for t in window), 0),
                    "n_trades": len(window),
                }

        if best:
            clusters.append(best)

    clusters.sort(key=lambda x: x["member_count"], reverse=True)
    return clusters


def compute_party_aggregates(
    political_data: dict,
    _trades: list[dict] | None = None,
    lookback_days: int = 90,
) -> dict[str, dict]:
    """
    Per-party net buy/sell totals + top tickers.
    Party info comes from the raw QuiverQuant cache (Party field absent in normalized output).
    """
    trades = _trades if _trades is not None else _load_raw_trades(lookback_days=lookback_days)

    stats: dict[str, dict] = defaultdict(lambda: {
        "buy_volume": 0.0,
        "sell_volume": 0.0,
        "n_buys": 0,
        "n_sells": 0,
        "tickers_bought": set(),
        "tickers_sold": set(),
    })

    for t in trades:
        party = t["party"] or "UNKNOWN"
        if t["action"] == "BUY":
            stats[party]["buy_volume"] += t["amount"]
            stats[party]["n_buys"] += 1
            stats[party]["tickers_bought"].add(t["ticker"])
        else:
            stats[party]["sell_volume"] += t["amount"]
            stats[party]["n_sells"] += 1
            stats[party]["tickers_sold"].add(t["ticker"])

    result: dict[str, dict] = {}
    for party, s in stats.items():
        net = s["buy_volume"] - s["sell_volume"]
        result[party] = {
            "net_flow": round(net, 0),
            "buy_volume": round(s["buy_volume"], 0),
            "sell_volume": round(s["sell_volume"], 0),
            "n_buys": s["n_buys"],
            "n_sells": s["n_sells"],
            "unique_tickers_bought": sorted(s["tickers_bought"])[:20],
            "unique_tickers_sold": sorted(s["tickers_sold"])[:20],
            "posture": "net_buying" if net > 100_000 else "net_selling" if net < -100_000 else "balanced",
        }

    return result


def enrich_political_output(asof_date: str | None = None) -> dict:
    """
    Full enrichment pass: loads political data, computes all three views,
    writes output/political_enriched.json, and returns the result dict.
    """
    from political_tracker import get_political_trades

    if asof_date is None:
        asof_date = datetime.now().strftime("%Y-%m-%d")

    political_data = get_political_trades(lookback_days=90)

    # Load raw trades once; pass to each function to avoid triple file read
    raw_trades = _load_raw_trades(lookback_days=90)

    cohort_flows = compute_cohort_flows(political_data, _trades=raw_trades)
    cluster_buys = detect_cluster_buys(political_data, _trades=raw_trades)
    party_aggregates = compute_party_aggregates(political_data, _trades=raw_trades)

    ai_90d = (
        cohort_flows.get("ai_tech", {})
        .get("windows", {})
        .get("90d", {})
        .get("signal")
    )

    enriched: dict = {
        "asof_date": asof_date,
        "cohort_flows": cohort_flows,
        "cluster_buys": cluster_buys,
        "party_aggregates": party_aggregates,
        "summary": {
            "n_cluster_buy_tickers": len(cluster_buys),
            "top_cluster_ticker": cluster_buys[0]["ticker"] if cluster_buys else None,
            "ai_tech_90d_signal": ai_90d,
            "party_postures": {p: v["posture"] for p, v in party_aggregates.items()},
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ENRICHED_CACHE_PATH, "w") as f:
        json.dump(enriched, f, indent=2, default=str)

    logger.info(
        "Political enrichment: %d cluster-buy tickers, ai_tech_90d=%s",
        len(cluster_buys),
        ai_90d,
    )
    return enriched
