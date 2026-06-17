"""
Discovery Engine — read-only Research Queue generator.

CRITICAL CONSTRAINTS (enforced by tests/test_discovery_isolation.py):
  - This module is NEVER imported by runner.py, notifier.py, or schwab_client.py.
  - Output goes ONLY to output/discovery_candidates.json (v2 schema).
  - No BUY signals are emitted. No orders are placed.
  - universe.yaml is NEVER auto-modified.
  - Manual promotion goes through promotion_queue.json (a review workflow), not
    direct watchlist insertion.

Per DISCOVERY_SCOPE.md and STRATEGY.md:
  - Rules-based scoring only. No ML.
  - Quality filters applied BEFORE scoring (eliminates ~60% of universe).
  - Promoted candidates need composite ≥ 65 + at least one opportunity tag.
  - Output is a Research Queue, not a Buy List.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
CANDIDATES_PATH = OUTPUT_DIR / "discovery_candidates.json"
PROMOTION_QUEUE_PATH = OUTPUT_DIR / "promotion_queue.json"

SCHEMA_VERSION = 2
PROMOTION_THRESHOLD = 45.0          # TIER_3 minimum floor (was 65; tiers provide quality gating)
MAX_CANDIDATES_PER_RUN = 30
MIN_MARKET_CAP = 2_000_000_000
MIN_PRICE = 5.0
MIN_AVG_DOLLAR_VOLUME = 20_000_000
MAX_DEBT_TO_EQUITY = 5.0


# ── Reason taxonomy ──────────────────────────────────────────────────────────

class DiscoveryReason:
    INSTITUTIONAL_BUY  = "INSTITUTIONAL_BUY"   # smart_money score top decile (>= 90/100)
    QUALITY_DEEP_VALUE = "QUALITY_DEEP_VALUE"  # trailing P/E < 15, quality > 60
    MOMENTUM_BREAKOUT  = "MOMENTUM_BREAKOUT"   # above 200dma and 21d return > 5%
    EARNINGS_GROWTH    = "EARNINGS_GROWTH"     # yoy_rev > 15% AND yoy_eps > 15%
    SECTOR_ROTATION    = "SECTOR_ROTATION"     # ticker sector ETF in top quartile
    OVERSOLD_BOUNCE    = "OVERSOLD_BOUNCE"     # RSI < 30, composite > 50

ALL_REASONS = (
    DiscoveryReason.INSTITUTIONAL_BUY,
    DiscoveryReason.QUALITY_DEEP_VALUE,
    DiscoveryReason.MOMENTUM_BREAKOUT,
    DiscoveryReason.EARNINGS_GROWTH,
    DiscoveryReason.SECTOR_ROTATION,
    DiscoveryReason.OVERSOLD_BOUNCE,
)

# Tier thresholds
TIER_1_MIN_COMPOSITE    = 70.0
TIER_1_MIN_MARKET_CAP_B = 10.0
TIER_1_FWD_PE_MIN       = 5.0
TIER_1_FWD_PE_MAX       = 35.0
TIER_1_SMART_MONEY_MIN  = 0.5   # 0-1 scale (divide composite smart_money/100)
TIER_2_MIN_COMPOSITE    = 55.0
TIER_2_MIN_MARKET_CAP_B = 2.0
TIER_3_MIN_COMPOSITE    = 45.0   # == PROMOTION_THRESHOLD

# yfinance sector -> SPDR ETF ticker mapping for SECTOR_ROTATION reason
_SECTOR_TO_ETF: dict[str, str] = {
    "Technology":            "XLK",
    "Healthcare":            "XLV",
    "Financial Services":    "XLF",
    "Consumer Cyclical":     "XLY",
    "Consumer Defensive":    "XLP",
    "Industrials":           "XLI",
    "Energy":                "XLE",
    "Utilities":             "XLU",
    "Real Estate":           "XLRE",
    "Basic Materials":       "XLB",
    "Communication Services": "XLC",
}


# ── Quality filters ──────────────────────────────────────────────────────────

def apply_quality_filters(ticker: str, info: dict,
                          price_data: dict) -> tuple[bool, str]:
    """
    Apply hard quality filters BEFORE scoring. Returns (passed, rejection_reason).

    Rejects penny stocks, micro-caps, illiquid names, OTC, distressed balance
    sheets, etc. — names that shouldn't waste compute on full scoring.
    """
    if not info or "regularMarketPrice" not in info:
        return False, "no_data"

    market_cap = info.get("marketCap") or 0
    if market_cap < MIN_MARKET_CAP:
        return False, f"market_cap_too_low (${market_cap/1e9:.1f}B < $2B)"

    price = info.get("regularMarketPrice") or 0
    if price < MIN_PRICE:
        return False, f"price_too_low (${price:.2f} < ${MIN_PRICE})"

    avg_dollar_volume = price_data.get("avg_dollar_volume_60d", 0)
    if avg_dollar_volume > 0 and avg_dollar_volume < MIN_AVG_DOLLAR_VOLUME:
        return False, f"low_liquidity (${avg_dollar_volume/1e6:.1f}M/day < $20M)"

    exchange = (info.get("exchange") or "").upper()
    if exchange and exchange not in ("NMS", "NYQ", "ASE", "NCM", "NGM"):
        # NMS/NCM/NGM = Nasdaq tiers; NYQ = NYSE; ASE = AMEX
        return False, f"non_major_exchange ({exchange})"

    revenue_ttm = info.get("totalRevenue") or 0
    if revenue_ttm <= 0:
        return False, "zero_revenue"

    debt_equity = info.get("debtToEquity") or 0
    if debt_equity and debt_equity > MAX_DEBT_TO_EQUITY * 100:    # yfinance gives % form
        return False, f"high_leverage (D/E {debt_equity/100:.1f}x > {MAX_DEBT_TO_EQUITY}x)"

    fcf = info.get("freeCashflow") or 0
    cash = info.get("totalCash") or 0
    if fcf <= 0 and cash < 100_000_000:
        return False, "neg_fcf_low_cash_runway"

    return True, "passed"


# ── Tier classification ──────────────────────────────────────────────────────

def classify_tier(composite_score: float,
                  market_cap_b: float,
                  forward_pe: Optional[float],
                  smart_money: float) -> str:
    """
    Classify a candidate into TIER_1, TIER_2, or TIER_3.

    Args:
        composite_score: 0-100 composite score
        market_cap_b:    market cap in billions
        forward_pe:      forward P/E ratio (None if unavailable)
        smart_money:     smart money score on 0-1 scale (composite smart_money / 100)

    Returns:
        "TIER_1", "TIER_2", or "TIER_3"
    """
    if (composite_score >= TIER_1_MIN_COMPOSITE
            and market_cap_b >= TIER_1_MIN_MARKET_CAP_B
            and forward_pe is not None
            and TIER_1_FWD_PE_MIN <= forward_pe <= TIER_1_FWD_PE_MAX
            and smart_money > TIER_1_SMART_MONEY_MIN):
        return "TIER_1"
    if composite_score >= TIER_2_MIN_COMPOSITE and market_cap_b >= TIER_2_MIN_MARKET_CAP_B:
        return "TIER_2"
    return "TIER_3"


def _load_sector_rank_map() -> dict[str, int]:
    """Return {sector_etf_ticker: rank} from sector_momentum.json cache."""
    path = OUTPUT_DIR / "sector_momentum.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        return {s["ticker"]: s["rank"] for s in data.get("sectors", [])}
    except Exception:
        return {}


def classify_reasons(composite: dict,
                     info: dict,
                     price_data: dict,
                     sector_rank_map: Optional[dict] = None) -> list[str]:
    """
    Assign categorical reason codes to a discovery candidate.
    A single candidate can match multiple codes.

    Args:
        composite:       from composite_cache (smart_money/quality/etc. on 0-100 scale)
        info:            yfinance .info dict
        price_data:      dict with rsi, r21, current_price, ma200
        sector_rank_map: {etf_ticker: rank} from sector_momentum.json

    Returns:
        Sorted list of DiscoveryReason strings.
    """
    reasons: list[str] = []
    smart_money     = composite.get("smart_money", 0)
    quality         = composite.get("quality", 0)
    composite_score = composite.get("composite", 0)

    # INSTITUTIONAL_BUY — smart_money top decile (>= 90/100)
    if smart_money >= 90:
        reasons.append(DiscoveryReason.INSTITUTIONAL_BUY)

    # QUALITY_DEEP_VALUE — trailing P/E < 15, quality score > 60
    trailing_pe = info.get("trailingPE") if info else None
    if trailing_pe and trailing_pe > 0 and trailing_pe < 15 and quality > 60:
        reasons.append(DiscoveryReason.QUALITY_DEEP_VALUE)

    # MOMENTUM_BREAKOUT — price above 200dma AND 21d return > 5%
    current_price = price_data.get("current_price", 0)
    ma200         = price_data.get("ma200", 0)
    r21           = price_data.get("r21", 0)
    if current_price > 0 and ma200 > 0 and current_price > ma200 and r21 > 0.05:
        reasons.append(DiscoveryReason.MOMENTUM_BREAKOUT)

    # EARNINGS_GROWTH — yoy revenue growth > 15% AND yoy EPS growth > 15%
    rev_growth = (info.get("revenueGrowth") or 0) if info else 0
    eps_growth = (info.get("earningsGrowth") or 0) if info else 0
    if rev_growth > 0.15 and eps_growth > 0.15:
        reasons.append(DiscoveryReason.EARNINGS_GROWTH)

    # SECTOR_ROTATION — ticker's GICS sector ETF in top quartile by relative strength
    if sector_rank_map:
        sector = (info.get("sector") or "") if info else ""
        etf    = _SECTOR_TO_ETF.get(sector)
        if etf:
            rank      = sector_rank_map.get(etf)
            n_sectors = len(sector_rank_map)
            if rank is not None and n_sectors > 0 and rank <= max(1, n_sectors // 4):
                reasons.append(DiscoveryReason.SECTOR_ROTATION)

    # OVERSOLD_BOUNCE — RSI < 30 with composite > 50 (potential mean reversion)
    rsi = price_data.get("rsi", 50)
    if rsi < 30 and composite_score > 50:
        reasons.append(DiscoveryReason.OVERSOLD_BOUNCE)

    return sorted(reasons)


def _reasons_to_human_summary(reasons: list[str], composite: dict,
                              price_data: dict, info: dict) -> str:
    """Convert reason codes to a concise human-readable why_appeared string."""
    parts: list[str] = []
    for r in reasons:
        if r == DiscoveryReason.INSTITUTIONAL_BUY:
            parts.append(f"top-decile smart-money score ({composite.get('smart_money', 0):.0f}/100)")
        elif r == DiscoveryReason.QUALITY_DEEP_VALUE:
            pe = info.get("trailingPE") if info else None
            parts.append(f"deep value P/E {pe:.0f}" if pe else "deep value valuation")
        elif r == DiscoveryReason.MOMENTUM_BREAKOUT:
            pct = price_data.get("r21", 0) * 100
            parts.append(f"momentum breakout (+{pct:.0f}% 21d above 200dMA)")
        elif r == DiscoveryReason.EARNINGS_GROWTH:
            rev = (info.get("revenueGrowth") or 0) * 100 if info else 0
            parts.append(f"earnings growth (rev +{rev:.0f}% yoy)")
        elif r == DiscoveryReason.SECTOR_ROTATION:
            parts.append("sector in top-quartile relative strength")
        elif r == DiscoveryReason.OVERSOLD_BOUNCE:
            rsi = price_data.get("rsi", 50)
            parts.append(f"oversold bounce setup (RSI {rsi:.0f})")
    return "; ".join(parts) if parts else "composite score above threshold"


# ── Discovery scoring (delegates to multi_factor for consistency) ────────────

def get_discovery_score(ticker: str,
                        inst_sentiment_dict: Optional[dict] = None) -> Optional[dict]:
    """
    Compute composite + per-dimension scores via the existing multi_factor
    layer. Cached via composite_cache to avoid rescanning every run.
    """
    from composite_cache import get_composite
    return get_composite(ticker, inst_sentiment_dict=inst_sentiment_dict)


# ── Candidate record (v2 schema) ─────────────────────────────────────────────

def build_candidate_record(ticker: str,
                           composite: dict,
                           info: dict,
                           price_data: dict,
                           tags: list[str],
                           inst_data: Optional[dict] = None,
                           tier: str = "TIER_3",
                           reasons: Optional[list[str]] = None) -> dict:
    """
    Build a v2 discovery candidate record per DISCOVERY_SCOPE.md §5.

    Every record explicitly declares auto_promotion=False and
    manual_review_required=True. These are non-negotiable schema fields.
    """
    p = info.get("regularMarketPrice") or 0
    market_cap = info.get("marketCap") or 0
    pe = info.get("trailingPE")
    fwd_pe = info.get("forwardPE")
    debt_eq = info.get("debtToEquity")
    reasons = reasons or []

    # why_appeared: derive from reason codes first; fall back to tag-based prose
    if reasons:
        why_appeared = _reasons_to_human_summary(reasons, composite, price_data, info)
    else:
        why_appeared_parts = []
        quality_score = composite.get("quality", 0)
        if quality_score >= 75:
            why_appeared_parts.append(f"high quality (score {quality_score:.0f})")
        if "AI_INFRASTRUCTURE" in tags:
            why_appeared_parts.append("AI infra theme")
        if "QUALITY_COMPOUNDER_PULLBACK" in tags:
            high = price_data.get("w52_high", p)
            dd = (p - high) / high * 100 if high else 0
            why_appeared_parts.append(f"{dd:+.0f}% from 52w high — pullback in quality name")
        if "SMART_MONEY_NEW_BUY" in tags:
            why_appeared_parts.append("new 13F position from tracked institution")
        if "VALUATION_RESET" in tags:
            why_appeared_parts.append(f"value score {composite.get('value', 0):.0f}/100")
        if "TECHNICAL_WASHOUT" in tags:
            why_appeared_parts.append(f"RSI {price_data.get('rsi', 50):.0f} oversold near 200dMA")
        why_appeared = "; ".join(why_appeared_parts) or "composite score above threshold"

    what_invalidates = [
        f"Composite score drops below {PROMOTION_THRESHOLD}",
        "Tag conditions no longer met",
    ]
    if "AI_INFRASTRUCTURE" in tags:
        what_invalidates.append("Data center capex cycle reversal")
    if "QUALITY_COMPOUNDER_PULLBACK" in tags:
        what_invalidates.append("Quality score drops below 70 (thesis change)")
    if "VALUATION_RESET" in tags:
        what_invalidates.append("Multiple expansion back above sector average")

    # Risk lines
    if pe and pe > 0:
        if pe > 30:
            valuation_risk = f"P/E {pe:.0f} — elevated multiple"
        elif pe > 20:
            valuation_risk = f"P/E {pe:.0f} — moderate, near sector"
        else:
            valuation_risk = f"P/E {pe:.0f} — reasonable"
    else:
        valuation_risk = "P/E unavailable or negative"

    if debt_eq:
        de = debt_eq / 100
        balance_sheet_risk = (
            f"D/E {de:.1f}x — manageable" if de < 1.0
            else f"D/E {de:.1f}x — moderate" if de < 2.5
            else f"D/E {de:.1f}x — elevated"
        )
    else:
        balance_sheet_risk = "Debt/equity unavailable"

    # Actionable threshold (inform user when to act, not when to auto-buy)
    target_lower = round(p * 0.92, 2)    # 8% below current
    actionable_at = (
        f"Price ≤ ${target_lower} (8% pullback) "
        f"OR composite drops below {PROMOTION_THRESHOLD} "
        f"OR a primary tag condition is invalidated"
    )

    # Full audit card (Task 3): score breakdown + quality filter pass + risks + freshness
    score_breakdown = {
        "composite": round(composite.get("composite", 0), 1),
        "quality": round(composite.get("quality", 0), 1),
        "value": round(composite.get("value", 0), 1),
        "momentum": round(composite.get("momentum", 0), 1),
        "smart_money": round(composite.get("smart_money", 0), 1),
        "earnings_quality": round(composite.get("earnings", 0), 1),
    }
    quality_filters_passed = {
        "market_cap_above_2b": (market_cap or 0) >= MIN_MARKET_CAP,
        "price_above_5": p >= MIN_PRICE,
        "liquidity_ok": (price_data.get("avg_dollar_volume_60d", 0) >= MIN_AVG_DOLLAR_VOLUME),
        "revenue_positive": (info.get("totalRevenue") or 0) > 0,
        "leverage_ok": ((info.get("debtToEquity") or 0) / 100) <= MAX_DEBT_TO_EQUITY,
    }
    data_freshness = {
        "data_age_days": price_data.get("data_age_days"),
        "is_stale": (price_data.get("data_age_days") or 0) > 5,
        "info_has_fundamentals": bool(info.get("totalRevenue")),
        "rsi_computed": price_data.get("rsi", 50) != 50,    # 50 = fallback default
    }
    why_now = []
    if "AI_INFRASTRUCTURE" in tags:
        why_now.append("AI infra capex cycle still scaling — compute build-out tailwind")
    if "QUALITY_COMPOUNDER_PULLBACK" in tags:
        why_now.append("Quality name correcting without thesis change → entry opportunity")
    if "VALUATION_RESET" in tags:
        why_now.append(f"P/E in attractive zone (multi_factor value score {composite.get('value', 0):.0f}/100)")
    if "TECHNICAL_WASHOUT" in tags:
        why_now.append(f"Oversold RSI {price_data.get('rsi', 50):.0f} near 200dMA = potential mean reversion")
    if "SMART_MONEY_NEW_BUY" in tags:
        why_now.append("Tracked institution opened a new position this quarter")
    if not why_now:
        why_now.append(f"Composite {composite.get('composite', 0):.0f} above promotion threshold {PROMOTION_THRESHOLD}")

    return {
        "ticker": ticker.upper(),
        "promoted_date": datetime.now().date().isoformat(),
        "composite_score": round(composite.get("composite", 0), 1),
        "score_breakdown": score_breakdown,
        "quality_filters_passed": quality_filters_passed,
        "tags": tags,
        "current_price": round(p, 2),
        "market_cap_b": round(market_cap / 1e9, 2),
        "pe": round(pe, 1) if pe else None,
        "forward_pe": round(fwd_pe, 1) if fwd_pe else None,
        "why_appeared": why_appeared,
        "why_now": why_now,
        "what_invalidates": what_invalidates,
        "valuation_risk": valuation_risk,
        "balance_sheet_risk": balance_sheet_risk,
        "actionable_at": actionable_at,
        "data_freshness": data_freshness,
        # ─── Quality tier + reason taxonomy ───────────────────────────────
        "tier": tier,
        "reasons": reasons,
        # ─── Hard isolation markers ─── mandatory, tested, never modified
        "auto_promotion": False,
        "manual_review_required": True,
    }


# ── Universe filtering: exclude already-known names ──────────────────────────

def _existing_universe_tickers() -> set[str]:
    """Tickers already in universe.yaml watchlist or current_holdings — excluded
    from discovery to avoid re-surfacing names you already track."""
    try:
        uni = yaml.safe_load(open(Path(__file__).parent / "universe.yaml"))
    except Exception:
        return set()
    seen = set()
    for acct in (uni.get("accounts") or {}).values():
        for tk in acct.get("watchlist", []):
            if isinstance(tk, str):
                seen.add(tk.upper())
        for tk in acct.get("current_holdings", []):
            if isinstance(tk, str):
                seen.add(tk.upper())
    return seen


# ── Main entry point ─────────────────────────────────────────────────────────

def screen_universe(max_candidates: int = MAX_CANDIDATES_PER_RUN,
                    force_refresh: bool = False,
                    universe_override: Optional[list[str]] = None) -> dict:
    """
    Run the full discovery scan. Returns the v2 schema output dict and writes
    output/discovery_candidates.json.

    Pipeline:
      1. Load discovery universe (S&P 500 + NDX + AI infra)
      2. Exclude tickers already in universe.yaml
      3. Apply quality filters → reject ~60% as preprocessing
      4. Score remaining via composite_cache (rules-based)
      5. Tag each with opportunity types
      6. Filter by composite ≥ PROMOTION_THRESHOLD AND ≥1 tag
      7. Sort by composite descending, cap at max_candidates
      8. Write v2 schema output

    The output is read-only Research. It does NOT create BUY signals,
    does NOT modify universe.yaml, and is NOT consumed by runner.py.
    """
    from discovery_universe import load_discovery_universe
    from discovery_themes import classify

    # 1. Load universe
    if universe_override:
        all_tickers = list(universe_override)
    else:
        u = load_discovery_universe(force_refresh=force_refresh)
        all_tickers = u["all_tickers"]

    # 2. Exclude already-known
    known = _existing_universe_tickers()
    candidates_universe = [t for t in all_tickers if t.upper() not in known]

    logger.info("Discovery: %d tickers in universe, %d after excluding known",
                len(all_tickers), len(candidates_universe))

    # Inst sentiment (if cache file exists)
    inst_sentiment = {}
    inst_cache_path = OUTPUT_DIR / "institutional_cache.json"
    if inst_cache_path.exists():
        try:
            inst_sentiment = json.loads(inst_cache_path.read_text()).get("ticker_sentiment", {})
        except Exception:
            inst_sentiment = {}

    # Sector momentum for SECTOR_ROTATION reason code
    sector_rank_map = _load_sector_rank_map()

    rejected = []
    # Dedup map: ticker -> record; if same ticker appears from multiple sub-screens,
    # merge reasons via union rather than creating duplicate entries.
    promoted_map: dict[str, dict] = {}
    # Coverage counters (Task 2)
    coverage = {
        "tickers_requested": len(all_tickers),
        "tickers_excluded_known": len(all_tickers) - len(candidates_universe),
        "tickers_attempted": 0,
        "tickers_scanned_ok": 0,
        "tickers_failed_data": 0,
        "tickers_failed_filters": 0,
        "tickers_below_threshold": 0,
        "tickers_no_tag": 0,
        "tickers_promoted": 0,
        "stale_data_count": 0,
    }
    STALE_THRESHOLD_DAYS = 5    # last bar > 5 calendar days old = stale

    import yfinance as yf
    for ticker in candidates_universe:
        coverage["tickers_attempted"] += 1
        try:
            yf_ticker = yf.Ticker(ticker)
            info = yf_ticker.info or {}

            # Pull simple price data (most expensive but needed for filters + tags)
            hist = yf_ticker.history(period="6mo")
            if hist is None or hist.empty:
                rejected.append({"ticker": ticker, "reason": "no_price_history"})
                coverage["tickers_failed_data"] += 1
                continue

            # Data freshness check
            try:
                last_bar_date = hist.index[-1].date() if hasattr(hist.index[-1], "date") else None
                if last_bar_date:
                    age_d = (datetime.now().date() - last_bar_date).days
                    if age_d > STALE_THRESHOLD_DAYS:
                        coverage["stale_data_count"] += 1
                    data_age_days = age_d
                else:
                    data_age_days = None
            except Exception:
                data_age_days = None

            current_price = float(hist["Close"].iloc[-1])
            avg_dollar_vol = float((hist["Close"] * hist["Volume"]).tail(60).mean())
            w52_high = float(hist["Close"].max())
            ma200 = float(hist["Close"].rolling(200).mean().iloc[-1]) if len(hist) >= 200 else current_price
            r21 = (current_price / float(hist["Close"].iloc[-22]) - 1) if len(hist) >= 22 else 0
            r63 = (current_price / float(hist["Close"].iloc[-66]) - 1) if len(hist) >= 66 else 0

            # Approximate RSI
            try:
                delta = hist["Close"].diff()
                gain = delta.where(delta > 0, 0).rolling(14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                rs = gain / loss
                rsi = float((100 - 100 / (1 + rs)).iloc[-1])
            except Exception:
                rsi = 50

            price_data = {
                "current_price": current_price,
                "w52_high": w52_high,
                "ma200": ma200,
                "rsi": rsi,
                "r21": r21,
                "r63": r63,
                "avg_dollar_volume_60d": avg_dollar_vol,
                "earnings_revision_pct": 0,    # placeholder; needs earnings calendar feed
                "data_age_days": data_age_days,
            }
            coverage["tickers_scanned_ok"] += 1

            # 3. Quality filters
            passed, reason = apply_quality_filters(ticker, info, price_data)
            if not passed:
                rejected.append({"ticker": ticker, "reason": reason})
                coverage["tickers_failed_filters"] += 1
                continue

            # 4. Score
            composite = get_discovery_score(ticker, inst_sentiment)
            if not composite or composite.get("composite", 0) < PROMOTION_THRESHOLD:
                rejected.append({"ticker": ticker,
                                 "reason": f"composite_below_threshold ({composite.get('composite', 0) if composite else 'N/A'})"})
                coverage["tickers_below_threshold"] += 1
                continue

            # 5. Tags
            tags = classify(
                ticker=ticker, composite=composite,
                info=info, price_data=price_data,
                inst_data=inst_sentiment.get(ticker),
            )
            if not tags:
                rejected.append({"ticker": ticker, "reason": "no_opportunity_tag_matched"})
                coverage["tickers_no_tag"] += 1
                continue

            # 5b. Tier + reason taxonomy
            market_cap_b = (info.get("marketCap") or 0) / 1e9
            fwd_pe       = info.get("forwardPE")
            smart_money  = composite.get("smart_money", 0) / 100.0  # normalize to 0-1
            tier         = classify_tier(
                composite_score=composite.get("composite", 0),
                market_cap_b=market_cap_b,
                forward_pe=fwd_pe,
                smart_money=smart_money,
            )
            reasons = classify_reasons(composite, info, price_data, sector_rank_map)

            # 6. Build record (dedup: merge reasons if ticker already in promoted_map)
            tk_upper = ticker.upper()
            if tk_upper in promoted_map:
                existing = promoted_map[tk_upper]
                merged_reasons = sorted(set(existing["reasons"] + reasons))
                existing["reasons"] = merged_reasons
                existing["why_appeared"] = _reasons_to_human_summary(
                    merged_reasons, composite, price_data, info
                ) if merged_reasons else existing["why_appeared"]
            else:
                record = build_candidate_record(
                    ticker, composite, info, price_data, tags,
                    inst_data=inst_sentiment.get(ticker),
                    tier=tier,
                    reasons=reasons,
                )
                promoted_map[tk_upper] = record
                coverage["tickers_promoted"] += 1

        except Exception as e:
            logger.warning("Discovery error on %s: %s", ticker, e)
            rejected.append({"ticker": ticker, "reason": f"exception: {str(e)[:80]}"})
            coverage["tickers_failed_data"] += 1

    # 7. Sort by (tier priority, composite_score desc) + cap
    _tier_order = {"TIER_1": 0, "TIER_2": 1, "TIER_3": 2}
    promoted = list(promoted_map.values())
    promoted.sort(key=lambda c: (_tier_order.get(c.get("tier", "TIER_3"), 2),
                                  -c["composite_score"]))
    promoted = promoted[:max_candidates]

    # 8. Write v2 schema output (with coverage report — Task 2)
    output = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().isoformat(),
        "universe_size": len(all_tickers),
        "after_excluded_known": len(candidates_universe),
        "promoted_count": len(promoted),
        "rejected_count": len(rejected),
        "candidates": promoted,
        "promotion_threshold": PROMOTION_THRESHOLD,
        "filters_applied": {
            "min_market_cap": MIN_MARKET_CAP,
            "min_price": MIN_PRICE,
            "min_avg_dollar_volume": MIN_AVG_DOLLAR_VOLUME,
            "max_debt_to_equity": MAX_DEBT_TO_EQUITY,
        },
        "coverage": coverage,
        "isolation_marker": "READ_ONLY_RESEARCH",
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    CANDIDATES_PATH.write_text(json.dumps(output, indent=2, default=str))

    # Rejected log (separate file for debugging)
    rejected_path = OUTPUT_DIR / "discovery_rejected.json"
    rejected_path.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(),
        "rejected": rejected[:200],    # cap to avoid bloat
    }, indent=2, default=str))

    logger.info("Discovery: %d candidates promoted, %d rejected",
                len(promoted), len(rejected))
    return output


# ── Manual promotion workflow (review only — does NOT modify universe.yaml) ──

class PromotionRejected(Exception):
    """Raised when a promotion request fails the strengthened gate (Task 4)."""
    pass


# Account-role rules (mirrors schwab_client.check_account_role)
_ACCOUNT_ROLE_RULES = {
    "roth_ira": {
        "allowed_tags": None,   # any tag allowed
        "blocked_tickers_by_class": ("REIT", "MLP"),
        "preferred": "long-term compounders + asymmetric growth",
    },
    "rollover_ira": {
        "allowed_tags": None,
        "blocked_tickers_by_class": (),
        "preferred": "balanced ETFs + quality stocks",
    },
    "inherited_ira": {
        "allowed_tags": ("QUALITY_COMPOUNDER_PULLBACK", "VALUATION_RESET"),
        "blocked_speculative": True,    # block speculative growth (forced 2031 deadline)
        "preferred": "capital preservation + dividend quality only",
    },
    "brokerage": {
        "allowed_tags": None,
        "blocked_etf_classes": ("BOND",),    # bond ETFs taxed as ordinary income
        "preferred": "tax-efficient long holds, no high turnover",
    },
}


def _check_account_role_for_promotion(ticker: str, target_account: str,
                                      tags: list[str]) -> tuple[bool, str]:
    """Account-role check at promotion time. Returns (approved, reason)."""
    rules = _ACCOUNT_ROLE_RULES.get(target_account)
    if not rules:
        return False, f"Unknown target account: {target_account}"

    if rules.get("blocked_speculative") and any(
        t in tags for t in ("AI_SOFTWARE_REBOUND", "TECHNICAL_WASHOUT", "TURNAROUND")
    ):
        return False, (f"Inherited IRA (forced 2031 deadline) does not accept "
                       f"speculative tags. {ticker} has: {tags}")

    allowed = rules.get("allowed_tags")
    if allowed is not None and not any(t in allowed for t in tags):
        return False, (f"{target_account} only accepts tags {allowed}. "
                       f"{ticker} has {tags}.")

    return True, "Account role check passed"


def queue_for_promotion(ticker: str, target_account: str,
                        thesis: str = "",
                        invalidation: str = "",
                        max_position_pct: float | None = None,
                        rationale: str = "",     # legacy alias
                        skip_validation: bool = False) -> dict:
    """
    Queue a ticker for manual review and promotion to universe.yaml watchlist.

    STRENGTHENED GATE (Task 4): a candidate cannot be queued without:
      - thesis: written rationale (≥ 30 chars)
      - invalidation: explicit invalidation criteria (≥ 20 chars)
      - target_account: must be a known account
      - max_position_pct: max position size as fraction of portfolio (0 < x ≤ 0.10)
      - account role check: tags must match account role rules

    COOLING PERIOD (Task 5): every queued entry gets a `cooling_until_signal_run`
    timestamp. Tickers in the queue are NOT eligible for trade recommendations
    until at least 1 full signal cycle has completed AFTER the promotion was
    actually applied (apply_promotions.py marks cooling_passed=True).

    Per constraint: discovery cannot auto-modify universe.yaml. Queueing only
    stages the request; the user must run apply_promotions.py manually.
    """
    queue = []
    if PROMOTION_QUEUE_PATH.exists():
        try:
            queue = json.loads(PROMOTION_QUEUE_PATH.read_text())
        except Exception:
            queue = []

    # Backward-compatible: if `rationale` was passed without thesis, treat as thesis
    if not thesis and rationale:
        thesis = rationale

    if not skip_validation:
        # 1. Thesis required
        if not thesis or len(thesis.strip()) < 30:
            raise PromotionRejected(
                "Thesis required (≥ 30 chars). What is your written rationale? "
                "Why this ticker, why now, what's the edge?"
            )
        # 2. Invalidation required
        if not invalidation or len(invalidation.strip()) < 20:
            raise PromotionRejected(
                "Invalidation criteria required (≥ 20 chars). What would tell you "
                "the thesis is wrong? Be specific (price level, fundamental change)."
            )
        # 3. Max position size required, sane range
        if max_position_pct is None:
            raise PromotionRejected(
                "max_position_pct required (e.g., 0.05 = 5% of portfolio cap)."
            )
        if not (0 < max_position_pct <= 0.10):
            raise PromotionRejected(
                f"max_position_pct {max_position_pct} out of range. "
                f"Must be > 0 and ≤ 0.10 (10%)."
            )

        # 4. Account-role check
        # Look up tags from latest discovery candidates
        tags = []
        if CANDIDATES_PATH.exists():
            try:
                data = json.loads(CANDIDATES_PATH.read_text())
                for c in data.get("candidates", []):
                    if c.get("ticker") == ticker.upper():
                        tags = c.get("tags", [])
                        break
            except Exception:
                pass

        approved, reason = _check_account_role_for_promotion(
            ticker, target_account, tags
        )
        if not approved:
            raise PromotionRejected(f"Account role check failed: {reason}")

    entry = {
        "ticker": ticker.upper(),
        "target_account": target_account,
        "thesis": thesis,
        "invalidation": invalidation,
        "max_position_pct": max_position_pct,
        "rationale": rationale or thesis,    # legacy field
        "queued_at": datetime.now().isoformat(),
        "status": "PENDING_REVIEW",        # ← NEVER auto-applied
        "applied": False,
        "applied_at": None,
        # Cooling period (Task 5): ticker is in cooldown until 1 signal cycle
        # has run AFTER apply_promotions.py applies the promotion.
        "cooling_until_signal_run": None,    # set by apply_promotions.py
        "cooling_passed": False,
    }
    queue.append(entry)
    PROMOTION_QUEUE_PATH.write_text(json.dumps(queue, indent=2, default=str))
    return entry


def is_in_cooling_period(ticker: str) -> bool:
    """True if ticker was promoted but hasn't completed 1 signal cycle yet.

    Live trade recommenders SHOULD check this and treat the ticker as ineligible
    for any trade signal during cooling. Currently consulted by signal pipelines
    that opt-in (this is read-only metadata).
    """
    if not PROMOTION_QUEUE_PATH.exists():
        return False
    try:
        queue = json.loads(PROMOTION_QUEUE_PATH.read_text())
    except Exception:
        return False
    for e in queue:
        if e.get("ticker") == ticker.upper() and e.get("applied") and not e.get("cooling_passed"):
            return True
    return False


def get_promotion_queue() -> list[dict]:
    """Read the staging queue. UI reads this to render pending promotions."""
    if not PROMOTION_QUEUE_PATH.exists():
        return []
    try:
        return json.loads(PROMOTION_QUEUE_PATH.read_text())
    except Exception:
        return []


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)

    # Tiny test run on AI infrastructure subset (fast)
    from discovery_universe import get_ai_infrastructure_tickers
    sample = get_ai_infrastructure_tickers()[:5]
    out = screen_universe(max_candidates=5, universe_override=sample)
    print(f"Promoted: {out['promoted_count']}, Rejected: {out['rejected_count']}")
    for c in out["candidates"]:
        print(f"  {c['ticker']:<6} comp={c['composite_score']:.0f} tags={c['tags']}")
