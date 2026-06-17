"""
Congressional stock trade tracker (STOCK Act disclosures).
Fetches House and Senate member trades via free public APIs.
Used to detect smart political money flows — particularly large
sales by committee members who may have advance economic insight.

Primary source: QuiverQuant free endpoint (no key needed, both chambers).
Fallback: house-stock-watcher / senate-stock-watcher S3 buckets.
"""

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# Primary: QuiverQuant free endpoint (both chambers, ~1000 most recent records)
QUIVER_URL = "https://api.quiverquant.com/beta/live/congresstrading"

# Fallback: open-source S3 buckets (may be unavailable or region-redirected)
HOUSE_URL = "https://house-stock-watcher-data.s3-us-east-2.amazonaws.com/data/all_transactions.json"
SENATE_URL = "https://senate-stock-watcher-data.s3-us-east-2.amazonaws.com/aggregate/all_transactions.json"

OUTPUT_DIR = Path(__file__).parent / "output"
HEADERS = {"User-Agent": "personal-research you@example.com"}
MEMBER_EDGES_CACHE_PATH = OUTPUT_DIR / "political_member_edges_cache.json"
MEMBER_EDGES_CACHE_TTL_DAYS = 7

_EDGE_TIER_WEIGHT = {
    "STRONG": 1.0,
    "MILD": 0.5,
    "WEAK": 0.1,
    "INSUFFICIENT_DATA": 0.3,
}

AMOUNT_OVER_RE = re.compile(r"[Oo]ver\s+\$?([\d,]+)", re.IGNORECASE)
AMOUNT_RANGE_RE = re.compile(r"\$?([\d,]+)\s*[-–]\s*\$?([\d,]+)")
AMOUNT_SINGLE_RE = re.compile(r"\$?([\d,]+)")


def _fetch_political_trades(url: str, cache_path: Path, max_age_hours: int = 24) -> list[dict]:
    cache_path = Path(cache_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        age_hours = (datetime.now().timestamp() - cache_path.stat().st_mtime) / 3600
        if age_hours < max_age_hours:
            try:
                with cache_path.open() as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Cache read failed (%s), re-fetching: %s", cache_path, e)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array, got {type(data).__name__}")
        with cache_path.open("w") as f:
            json.dump(data, f)
        return data
    except (requests.RequestException, ValueError) as e:
        logger.error("Failed to fetch %s: %s", url, e)
        if cache_path.exists():
            logger.warning("Using stale cache for %s", cache_path)
            try:
                with cache_path.open() as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return []


def _parse_amount(amount_str: str) -> float:
    if not amount_str or str(amount_str).strip().lower() in ("unknown", "n/a", "--", "none", ""):
        return 0.0

    s = str(amount_str).strip()

    # Try numeric directly first (quiverquant Amount field is already a float string)
    try:
        val = float(s)
        if val > 0:
            return val
    except ValueError:
        pass

    over_match = AMOUNT_OVER_RE.search(s)
    if over_match:
        base = float(over_match.group(1).replace(",", ""))
        return base * 1.5

    range_match = AMOUNT_RANGE_RE.search(s)
    if range_match:
        lo = float(range_match.group(1).replace(",", ""))
        hi = float(range_match.group(2).replace(",", ""))
        return (lo + hi) / 2.0

    single_match = AMOUNT_SINGLE_RE.search(s)
    if single_match:
        return float(single_match.group(1).replace(",", ""))

    return 0.0


def _normalize_action(raw: str) -> str | None:
    raw = (raw or "").strip().lower()
    if raw in ("purchase", "buy"):
        return "BUY"
    if "sale" in raw or raw == "sell":
        return "SELL"
    return None


def _valid_ticker(ticker: str) -> bool:
    if not ticker:
        return False
    t = ticker.strip()
    if t in ("--", "N/A", "n/a", ""):
        return False
    if len(t) > 6:
        return False
    return bool(re.match(r"^[A-Z]{1,6}$", t))


def _normalize_quiver_record(row: dict) -> dict | None:
    """Map a QuiverQuant record to the internal trade dict."""
    date_str = row.get("TransactionDate") or row.get("ReportDate", "")
    try:
        trade_date = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return None

    ticker = (row.get("Ticker") or "").strip().upper()
    if not _valid_ticker(ticker):
        return None

    action = _normalize_action(row.get("Transaction", ""))
    if action is None:
        return None

    # Prefer Range midpoint over Amount (Amount is the range floor)
    amount = _parse_amount(row.get("Range") or row.get("Amount", ""))

    house_field = row.get("House", "")
    if house_field == "Senate":
        chamber = "Senate"
    else:
        chamber = "House"

    return {
        "ticker": ticker,
        "member": (row.get("Representative") or "").strip(),
        "chamber": chamber,
        "action": action,
        "amount": amount,
        "date": trade_date.strftime("%Y-%m-%d"),
        "asset_description": row.get("Description") or "",
    }


def _normalize_house_record(row: dict) -> dict | None:
    """Map a house-stock-watcher record to the internal trade dict."""
    date_str = row.get("transaction_date") or row.get("disclosure_date", "")
    try:
        trade_date = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return None

    ticker = (row.get("ticker") or "").strip().upper()
    if not _valid_ticker(ticker):
        return None

    action = _normalize_action(row.get("type", ""))
    if action is None:
        return None

    return {
        "ticker": ticker,
        "member": (row.get("representative") or "").strip(),
        "chamber": "House",
        "action": action,
        "amount": _parse_amount(row.get("amount", "")),
        "date": trade_date.strftime("%Y-%m-%d"),
        "asset_description": row.get("asset_description") or "",
    }


def _normalize_senate_record(row: dict) -> dict | None:
    """Map a senate-stock-watcher record to the internal trade dict."""
    date_str = row.get("transaction_date") or row.get("disclosure_date", "")
    try:
        trade_date = datetime.strptime(date_str[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return None

    ticker = (row.get("ticker") or "").strip().upper()
    if not _valid_ticker(ticker):
        return None

    action = _normalize_action(row.get("type", ""))
    if action is None:
        return None

    return {
        "ticker": ticker,
        "member": (row.get("senator") or "").strip(),
        "chamber": "Senate",
        "action": action,
        "amount": _parse_amount(row.get("amount", "")),
        "date": trade_date.strftime("%Y-%m-%d"),
        "asset_description": row.get("asset_description") or "",
    }


def get_political_trades(lookback_days: int = 90) -> dict:
    cutoff = datetime.now() - timedelta(days=lookback_days)
    raw_trades: list[dict] = []

    # Try primary QuiverQuant source first
    quiver_raw = _fetch_political_trades(QUIVER_URL, OUTPUT_DIR / "political_quiver.json")
    if quiver_raw:
        for row in quiver_raw:
            rec = _normalize_quiver_record(row)
            if rec is None:
                continue
            try:
                trade_date = datetime.strptime(rec["date"], "%Y-%m-%d")
            except ValueError:
                continue
            if trade_date >= cutoff:
                raw_trades.append(rec)
        logger.info("QuiverQuant: %d records in window", len(raw_trades))
    else:
        # Fallback to house/senate-stock-watcher S3 buckets
        logger.warning("QuiverQuant unavailable, trying S3 fallback sources")

        house_raw = _fetch_political_trades(HOUSE_URL, OUTPUT_DIR / "political_house.json")
        for row in house_raw:
            rec = _normalize_house_record(row)
            if rec is None:
                continue
            try:
                trade_date = datetime.strptime(rec["date"], "%Y-%m-%d")
            except ValueError:
                continue
            if trade_date >= cutoff:
                raw_trades.append(rec)

        senate_raw = _fetch_political_trades(SENATE_URL, OUTPUT_DIR / "political_senate.json")
        for row in senate_raw:
            rec = _normalize_senate_record(row)
            if rec is None:
                continue
            try:
                trade_date = datetime.strptime(rec["date"], "%Y-%m-%d")
            except ValueError:
                continue
            if trade_date >= cutoff:
                raw_trades.append(rec)

        logger.info("S3 fallback: %d records in window", len(raw_trades))

    if not raw_trades:
        return {
            "summary": "WARNING: Could not fetch congressional trade data from any source.",
            "top_buys": [],
            "top_sells": [],
            "net_by_ticker": {},
            "sell_heavy_members": [],
            "notable_trades": [],
            "data_date": datetime.now().strftime("%Y-%m-%d"),
        }

    buys = [t for t in raw_trades if t["action"] == "BUY"]
    sells = [t for t in raw_trades if t["action"] == "SELL"]

    top_buys = sorted(buys, key=lambda x: x["amount"], reverse=True)[:20]
    top_sells = sorted(sells, key=lambda x: x["amount"], reverse=True)[:20]

    net_by_ticker: dict[str, float] = {}
    for t in raw_trades:
        sign = 1 if t["action"] == "BUY" else -1
        net_by_ticker[t["ticker"]] = net_by_ticker.get(t["ticker"], 0.0) + sign * t["amount"]

    member_buy_total: dict[str, float] = {}
    member_sell_total: dict[str, float] = {}
    for t in raw_trades:
        key = f"{t['member']} ({t['chamber']})"
        if t["action"] == "BUY":
            member_buy_total[key] = member_buy_total.get(key, 0.0) + t["amount"]
        else:
            member_sell_total[key] = member_sell_total.get(key, 0.0) + t["amount"]

    all_members = set(member_buy_total) | set(member_sell_total)
    sell_heavy_members = []
    for m in all_members:
        buy_val = member_buy_total.get(m, 0.0)
        sell_val = member_sell_total.get(m, 0.0)
        total = buy_val + sell_val
        if total >= 100_000 and sell_val / total > 0.70:
            sell_heavy_members.append(m)
    sell_heavy_members.sort()

    notable_trades = sorted(
        [t for t in raw_trades if t["amount"] > 250_000],
        key=lambda x: x["amount"],
        reverse=True,
    )

    total_buy_val = sum(t["amount"] for t in buys)
    total_sell_val = sum(t["amount"] for t in sells)
    summary = (
        f"Congressional trades (last {lookback_days}d): "
        f"{len(buys)} buys (${total_buy_val:,.0f}), "
        f"{len(sells)} sells (${total_sell_val:,.0f}). "
        f"{len(notable_trades)} notable trades >$250k. "
        f"{len(sell_heavy_members)} sell-heavy members."
    )

    return {
        "summary": summary,
        "top_buys": top_buys,
        "top_sells": top_sells,
        "net_by_ticker": net_by_ticker,
        "sell_heavy_members": sell_heavy_members,
        "notable_trades": notable_trades,
        "data_date": datetime.now().strftime("%Y-%m-%d"),
    }


# Mega-cap tech that AI-bubble repricing would hit hardest.
# When congress is net-selling these specifically, weight more heavily.
_AI_COHORT = {"NVDA", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "AAPL", "TSLA",
              "AMD", "AVGO", "CRM", "ORCL", "PLTR"}


def score_political_signal(data: dict) -> tuple[float, dict]:
    """
    Convert congressional trade aggregates into a 0-100 crash signal.
    Higher = more bearish positioning by government insiders.

    Components (each 0-100, then weighted):
      1. Aggregate sell/buy ratio (50%) — broad selling pressure
      2. Sell-heavy members count (30%) — breadth of bearish positioning
      3. Net selling in AI/mega-cap cohort (20%) — bubble-specific signal

    Returns (score, breakdown_dict) for transparency in the UI.
    """
    if not data or not data.get("top_buys") and not data.get("top_sells"):
        return 50.0, {"reason": "no data", "ratio": 0, "sell_heavy": 0, "ai_net": 0}

    total_buy = sum(t.get("amount", 0) for t in data.get("top_buys", []))
    total_sell = sum(t.get("amount", 0) for t in data.get("top_sells", []))

    # 1. Aggregate sell/buy ratio
    if total_buy + total_sell == 0:
        ratio = 1.0
        ratio_score = 50.0
    else:
        ratio = total_sell / max(total_buy, 1)
        if ratio < 0.7:        # buying more than selling
            ratio_score = 0.0
        elif ratio < 1.2:      # roughly balanced
            ratio_score = 25.0
        elif ratio < 2.0:      # net selling
            ratio_score = 60.0
        elif ratio < 3.5:      # heavy selling
            ratio_score = 85.0
        else:                  # extreme selling
            ratio_score = 100.0

    # 2. Sell-heavy member count (members >70% sellers, $100k+ activity)
    sell_heavy = len(data.get("sell_heavy_members", []))
    if sell_heavy < 3:
        members_score = 10.0
    elif sell_heavy < 8:
        members_score = 35.0
    elif sell_heavy < 15:
        members_score = 65.0
    elif sell_heavy < 25:
        members_score = 85.0
    else:
        members_score = 100.0

    # 3. AI/mega-cap net selling — bubble-specific
    net_by_ticker = data.get("net_by_ticker", {})
    ai_net_flow = sum(v for t, v in net_by_ticker.items() if t in _AI_COHORT)
    # Negative = net sold. Magnitude vs $1M = baseline scale.
    if ai_net_flow > 500_000:
        ai_score = 0.0
    elif ai_net_flow > -500_000:
        ai_score = 30.0
    elif ai_net_flow > -2_000_000:
        ai_score = 65.0
    elif ai_net_flow > -10_000_000:
        ai_score = 85.0
    else:
        ai_score = 100.0

    weighted_score = ratio_score * 0.50 + members_score * 0.30 + ai_score * 0.20
    final_score = round(min(100.0, max(0.0, weighted_score)), 1)

    breakdown = {
        "ratio":          round(ratio, 2),
        "ratio_score":    ratio_score,
        "sell_heavy":     sell_heavy,
        "members_score":  members_score,
        "ai_net_flow":    round(ai_net_flow, 0),
        "ai_score":       ai_score,
        "total_buy":      round(total_buy, 0),
        "total_sell":     round(total_sell, 0),
    }
    return final_score, breakdown


def get_political_ticker_sentiment(
    data: dict,
    member_edges: Optional[dict] = None,
    all_trades: Optional[list[dict]] = None,
) -> dict[str, dict]:
    """
    Per-ticker congressional trade sentiment.
    Returns {ticker: {score, net_dollars, n_buys, n_sells, members, weighted_political_score}}.
    Score is normalized to [-1, 1] using $1M as the saturation point.

    When `member_edges` and `all_trades` are supplied the per-ticker
    `weighted_political_score` is also computed (edge-weighted version of score).

    Used by multi_factor.py to incorporate congressional flow as a signal source.
    Higher absolute net dollar flow = stronger signal. Filters out noise-level
    activity (<$50k aggregate) to focus on material political positioning.
    """
    net_by_ticker = data.get("net_by_ticker", {})
    top_buys = data.get("top_buys", [])
    top_sells = data.get("top_sells", [])

    # Build per-ticker: count buys/sells + member list
    by_ticker_buys: dict[str, list] = {}
    by_ticker_sells: dict[str, list] = {}
    for t in top_buys:
        ticker = t.get("ticker", "")
        by_ticker_buys.setdefault(ticker, []).append(t.get("member", ""))
    for t in top_sells:
        ticker = t.get("ticker", "")
        by_ticker_sells.setdefault(ticker, []).append(t.get("member", ""))

    out: dict[str, dict] = {}
    for ticker, net in net_by_ticker.items():
        if abs(net) < 50_000:   # noise-level activity, skip
            continue
        # Saturation: $1M = full +/- 1.0 score
        magnitude = min(abs(net) / 1_000_000.0, 1.0)
        score = magnitude if net > 0 else -magnitude

        buyers = list(set(by_ticker_buys.get(ticker, [])))[:3]
        sellers = list(set(by_ticker_sells.get(ticker, [])))[:3]

        entry: dict = {
            "score": round(score, 3),
            "net_dollars": round(net, 0),
            "n_buys": len(by_ticker_buys.get(ticker, [])),
            "n_sells": len(by_ticker_sells.get(ticker, [])),
            "buying_members": buyers,
            "selling_members": sellers,
        }

        if member_edges is not None and all_trades is not None:
            entry["weighted_political_score"] = weighted_political_score(
                ticker, all_trades, member_edges
            )

        out[ticker] = entry
    return out


def format_political_summary(data: dict) -> str:
    lines = [f"[{data['data_date']}] {data['summary']}"]

    if data["notable_trades"]:
        top_notable = data["notable_trades"][:3]
        parts = ", ".join(
            f"{t['ticker']} ${t['amount']:,.0f} {t['action']} by {t['member']}"
            for t in top_notable
        )
        lines.append(f"Notable trades: {parts}")

    if data["sell_heavy_members"]:
        lines.append(f"Sell-heavy members: {', '.join(data['sell_heavy_members'][:5])}")

    net_sells = {k: v for k, v in data["net_by_ticker"].items() if v < 0}
    if net_sells:
        top_net_sells = sorted(net_sells.items(), key=lambda x: x[1])[:3]
        parts = ", ".join(f"{tk} (${abs(v):,.0f} net sold)" for tk, v in top_net_sells)
        lines.append(f"Most net-sold tickers: {parts}")

    if data["top_sells"]:
        top = data["top_sells"][0]
        lines.append(
            f"Largest single sell: {top['ticker']} ${top['amount']:,.0f}"
            f" by {top['member']} ({top['chamber']})"
        )

    return "\n".join(lines[:5])


def compute_per_member_edge(
    quiver_trades_history: list[dict],
    lookback_days: int = 365,
    _yf_download=None,
) -> dict:
    """
    For each Congress member, compute 90-day forward return vs SPY on their BUY disclosures.

    Only trades that are >= 90 days old (so forward returns are realised) and within
    lookback_days are included.  Members with fewer than 5 qualifying trades get
    edge_tier="INSUFFICIENT_DATA".

    Returns:
        {member_name: {n_trades, avg_outperf_pct, hit_rate, edge_tier}}
        edge_tier ∈ {"STRONG" (avg>+3pp), "MILD" (avg>0), "WEAK" (avg≤0), "INSUFFICIENT_DATA"}
    """
    import yfinance as yf
    import pandas as pd

    FORWARD_HOLD_DAYS = 90
    MIN_TRADES = 5

    now = datetime.now()
    cutoff_early = now - timedelta(days=lookback_days)
    cutoff_late = now - timedelta(days=FORWARD_HOLD_DAYS)

    buy_trades = []
    for t in quiver_trades_history:
        if t.get("action") != "BUY":
            continue
        member = (t.get("member") or "").strip()
        ticker = (t.get("ticker") or "").strip()
        if not member or not ticker:
            continue
        try:
            td = datetime.strptime(t["date"], "%Y-%m-%d")
        except (ValueError, KeyError):
            continue
        if td < cutoff_early or td > cutoff_late:
            continue
        buy_trades.append({**t, "_td": td})

    if not buy_trades:
        return {}

    tickers_needed = sorted(set(t["ticker"] for t in buy_trades) | {"SPY"})
    all_dates = [t["_td"] for t in buy_trades]
    start_str = (min(all_dates) - timedelta(days=5)).strftime("%Y-%m-%d")
    end_str = (max(all_dates) + timedelta(days=FORWARD_HOLD_DAYS + 15)).strftime("%Y-%m-%d")

    download = _yf_download if _yf_download is not None else yf.download
    try:
        raw = download(
            tickers_needed,
            start=start_str,
            end=end_str,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        logger.error("price fetch failed for member edge: %s", exc)
        return {}

    # Normalise to DataFrame[ticker → close prices]
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = raw.columns.get_level_values(0)
            if "Close" in level0:
                closes = raw["Close"]
            else:
                logger.error("No Close in MultiIndex columns")
                return {}
        elif "Close" in raw.columns:
            # Single ticker returned as flat DataFrame
            closes = raw[["Close"]].rename(columns={"Close": tickers_needed[0]})
        else:
            logger.error("Unexpected price DataFrame shape")
            return {}
    except Exception as exc:
        logger.error("price extraction failed: %s", exc)
        return {}

    if "SPY" not in closes.columns:
        logger.warning("SPY prices missing — cannot compute member edge")
        return {}

    member_outperfs: dict[str, list[float]] = {}
    for trade in buy_trades:
        ticker = trade["ticker"]
        member = trade["member"]
        td = trade["_td"]

        if ticker not in closes.columns:
            continue

        ticker_s = closes[ticker].dropna()
        spy_s = closes["SPY"].dropna()

        entry_i = ticker_s.index.searchsorted(pd.Timestamp(td))
        if entry_i >= len(ticker_s):
            continue
        exit_target = pd.Timestamp(td + timedelta(days=FORWARD_HOLD_DAYS))
        exit_i = min(ticker_s.index.searchsorted(exit_target), len(ticker_s) - 1)
        if entry_i == exit_i:
            continue

        spy_entry_i = spy_s.index.searchsorted(pd.Timestamp(td))
        spy_exit_i = min(spy_s.index.searchsorted(exit_target), len(spy_s) - 1)
        if spy_entry_i >= len(spy_s) or spy_exit_i >= len(spy_s):
            continue
        if spy_entry_i == spy_exit_i:
            continue

        ticker_ret = (
            float(ticker_s.iloc[exit_i]) - float(ticker_s.iloc[entry_i])
        ) / float(ticker_s.iloc[entry_i]) * 100
        spy_ret = (
            float(spy_s.iloc[spy_exit_i]) - float(spy_s.iloc[spy_entry_i])
        ) / float(spy_s.iloc[spy_entry_i]) * 100

        member_outperfs.setdefault(member, []).append(ticker_ret - spy_ret)

    result: dict[str, dict] = {}
    for member, outperfs in member_outperfs.items():
        n = len(outperfs)
        avg = sum(outperfs) / n
        hit = sum(1 for x in outperfs if x > 0) / n
        if n < MIN_TRADES:
            tier = "INSUFFICIENT_DATA"
        elif avg > 3.0:
            tier = "STRONG"
        elif avg > 0.0:
            tier = "MILD"
        else:
            tier = "WEAK"
        result[member] = {
            "n_trades": n,
            "avg_outperf_pct": round(avg, 2),
            "hit_rate": round(hit, 3),
            "edge_tier": tier,
        }
    return result


def get_member_edges(
    quiver_trades_history: list[dict],
    lookback_days: int = 365,
    _yf_download=None,
) -> dict:
    """Load member edges from cache (7-day TTL) or recompute."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if MEMBER_EDGES_CACHE_PATH.exists():
        age_days = (
            datetime.now().timestamp() - MEMBER_EDGES_CACHE_PATH.stat().st_mtime
        ) / 86400
        if age_days < MEMBER_EDGES_CACHE_TTL_DAYS:
            try:
                with MEMBER_EDGES_CACHE_PATH.open(encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Member edges cache read failed: %s", exc)

    edges = compute_per_member_edge(quiver_trades_history, lookback_days, _yf_download)
    try:
        with MEMBER_EDGES_CACHE_PATH.open("w", encoding="utf-8") as f:
            json.dump(edges, f, indent=2)
    except OSError as exc:
        logger.warning("Could not write member edges cache: %s", exc)
    return edges


def weighted_political_score(
    ticker: str,
    recent_trades: list[dict],
    member_edges: dict,
) -> float:
    """
    Compute a [-1, +1] political score for ticker weighted by each member's edge tier.

    BUY disclosures contribute positively; SELL disclosures negatively.
    Each trade's contribution = direction × edge_tier_weight × amount_norm ($1M sat).
    Contributions are summed and clamped to [-1, 1].
    A STRONG member's buy produces a larger signal than a WEAK member's buy.
    Returns 0.0 when no recent trades exist for the ticker.
    """
    relevant = [t for t in recent_trades if t.get("ticker") == ticker]
    if not relevant:
        return 0.0

    raw_score = 0.0
    for t in relevant:
        member = (t.get("member") or "").strip()
        tier = (member_edges.get(member) or {}).get("edge_tier", "INSUFFICIENT_DATA")
        edge_w = _EDGE_TIER_WEIGHT.get(tier, 0.3)
        amount_w = max(min(t.get("amount", 0) / 1_000_000.0, 1.0), 0.05)
        direction = 1.0 if t.get("action") == "BUY" else -1.0
        raw_score += direction * edge_w * amount_w

    return round(max(-1.0, min(1.0, raw_score)), 3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = get_political_trades(lookback_days=90)
    print(format_political_summary(data))
    print("\nTop sells:")
    for t in data["top_sells"][:10]:
        print(f"  {t['ticker']:8} ${t['amount']:>12,.0f}  {t['member']} ({t['chamber']})")
