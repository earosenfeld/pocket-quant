"""
Cash deployment plan — given current cash position + monthly DCA target +
all market signals, generates a concrete "where should the next $X go?"
recommendation.

Synthesizes:
  - Monthly DCA target (from universe.yaml dry_powder)
  - Crash risk regime → adjusts deployment intensity (low risk = full deploy,
    high risk = withhold)
  - DCA candidates (from existing watchlist + broad universe discovery)
  - Asset location (route to optimal account type)
  - Factor exposure (avoid adding to already-concentrated factors)
  - Earnings calendar (skip imminent earnings reports)

Output: ordered allocation plan with $ amounts and account placement.

Sizing modes:
  - "inverse_vol" (default): weight inversely to daily volatility
  - "kelly_quarter": fractional Kelly (25%) using empirical win/loss stats
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"

_TIER_S_TICKERS: set[str] | None = None
_KELLY_PARAMS: dict | None = None

_UNIVERSE_KELLY_DEFAULTS = {"win_rate": 0.547, "avg_win": 0.0232, "avg_loss": 0.0099}
_KELLY_HARD_CAP = 0.60


def _get_tier_cap(ticker: str) -> float:
    """Returns 0.60 for TIER_S tickers, 0.40 for all others. Falls back to 0.40 if file missing."""
    global _TIER_S_TICKERS
    if _TIER_S_TICKERS is None:
        path = OUTPUT_DIR / "ticker_edge_tiers.json"
        try:
            with open(path) as f:
                data = json.load(f)
            _TIER_S_TICKERS = {
                t["ticker"] for t in data.get("tickers", []) if t.get("tier") == "TIER_S"
            }
        except Exception:
            _TIER_S_TICKERS = set()
    return 0.60 if ticker in _TIER_S_TICKERS else 0.40


def _load_kelly_params() -> dict:
    """Returns {ticker: {win_rate, avg_win, avg_loss}}. Cached. Empty dict if file missing."""
    global _KELLY_PARAMS
    if _KELLY_PARAMS is None:
        path = OUTPUT_DIR / "ticker_kelly_params.json"
        try:
            with open(path) as f:
                data = json.load(f)
            _KELLY_PARAMS = {
                t["ticker"]: {
                    "win_rate": float(t["win_rate"]),
                    "avg_win": float(t["avg_win"]),
                    "avg_loss": float(t["avg_loss"]),
                }
                for t in data.get("tickers", [])
            }
        except Exception:
            _KELLY_PARAMS = {}
    return _KELLY_PARAMS


def _get_kelly_size(
    ticker: str,
    base_pct: float = 0.08,
    kelly_multiplier: float = 0.25,
) -> float:
    """
    Per-ticker fractional Kelly fraction.

    Uses measured win_rate/avg_win/avg_loss from output/ticker_kelly_params.json.
    Falls back to universe defaults (p=0.547, win=2.32%, loss=0.99%) for tickers
    not present in the file, and to base_pct on any error.

    Returns fraction clamped to [0.0, 0.60] (matches TIER_S hard cap).
    """
    try:
        params = _load_kelly_params().get(ticker) or _UNIVERSE_KELLY_DEFAULTS
        p = float(params["win_rate"])
        w = float(params["avg_win"])
        l = float(params["avg_loss"])
        if l <= 0 or w <= 0:
            return base_pct
        b = w / l
        full_kelly = (p * b - (1.0 - p)) / b
        frac = full_kelly * kelly_multiplier
        return float(max(0.0, min(_KELLY_HARD_CAP, frac)))
    except Exception:
        return base_pct


# ── Kelly criterion sizing ────────────────────────────────────────────────────

def kelly_fraction(
    p_win: float,
    avg_win_pct: float,
    avg_loss_pct: float,
    kelly_multiplier: float = 0.25,
) -> float:
    """
    Fractional Kelly criterion: fraction of budget to risk on a single bet.

    Formula: f = kelly_multiplier * (p*b - (1-p)) / b
    where b = avg_win_pct / avg_loss_pct (payoff ratio).

    Returns value clamped to [0.0, 0.3]; never allocates more than 30% even
    on an extremely high-confidence signal.
    """
    if avg_loss_pct <= 0:
        return 0.0
    b = avg_win_pct / avg_loss_pct
    raw_kelly = (p_win * b - (1.0 - p_win)) / b
    fraction = kelly_multiplier * raw_kelly
    return float(max(0.0, min(0.3, fraction)))


def _compute_portfolio_win_loss_stats(live_performance_stats: dict) -> tuple[float, float]:
    """
    Extract avg_win_pct and avg_loss_pct from raw_signals in live performance data.
    Falls back to task-description empirical defaults (2.5% / 2.0%) when insufficient data.
    """
    raw_signals = live_performance_stats.get("raw_signals", [])
    wins  = [s["return_5d"] * 100 for s in raw_signals
             if s.get("return_5d") is not None and s["return_5d"] > 0]
    losses = [abs(s["return_5d"] * 100) for s in raw_signals
              if s.get("return_5d") is not None and s["return_5d"] < 0]
    avg_win  = float(sum(wins)  / len(wins))  if wins  else 2.5
    avg_loss = float(sum(losses) / len(losses)) if losses else 2.0
    return avg_win, avg_loss


def _load_live_performance_stats() -> dict:
    path = OUTPUT_DIR / "live_signal_performance.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def kelly_size_per_candidate(
    candidate: dict,
    budget: float,
    live_performance_stats: dict | None,
    kelly_multiplier: float = 0.25,
) -> float:
    """
    Dollar allocation for one candidate using fractional Kelly.

    p_win is derived from inst_score (the 13F institutional signal) — the
    validated BUY driver since ML was retired from BUY/SELL gates (exp70,
    2026-05-20). ML confidence (`confidence_pct`) no longer feeds
    win-probability estimation: the retired `ml_conf` candidate field (which
    silently overrode this inst_score fallback on every call) was removed.
    avg_win / avg_loss come from portfolio-wide 5d empirical returns (raw_signals).
    """
    inst_score = float(candidate.get("inst_score", 0.0))
    p_win = 0.50 + min(inst_score * 2.0, 0.15)

    stats = live_performance_stats or {}
    avg_win, avg_loss = _compute_portfolio_win_loss_stats(stats)

    frac = kelly_fraction(p_win, avg_win, avg_loss, kelly_multiplier)
    return frac * budget


def _crash_intensity_multiplier(crash_score: float) -> float:
    """How much of monthly target to deploy given crash risk."""
    if crash_score >= 85:
        return 0.0    # Critical — hold all dry powder
    if crash_score >= 70:
        return 0.4    # High — minimal deployment, prep for entry
    if crash_score >= 50:
        return 0.7    # Elevated — selective
    if crash_score >= 25:
        return 1.0    # Moderate — normal cadence
    return 1.3        # Low — favorable, accelerate


def _account_for_ticker(ticker: str, universe: dict) -> str:
    """
    Determine optimal account for a new buy of `ticker` based on asset location rules.
    Returns account_key.
    """
    try:
        from asset_location import TICKER_CLASS, OPTIMAL_LOCATION, ROTH_KEYS, TRAD_IRA_KEYS, TAXABLE_KEYS
        asset_class = TICKER_CLASS.get(ticker, "UNKNOWN")
        optimal = OPTIMAL_LOCATION.get(asset_class, "OK_TAXABLE")

        accounts = universe.get("accounts", {})
        if optimal in ("ROTH_OPTIMAL",):
            for k in accounts:
                if k in ROTH_KEYS:
                    return k
        if optimal in ("IRA_ONLY", "IRA_PREFERRED"):
            for k in accounts:
                if k in TRAD_IRA_KEYS:
                    return k
        # OK_TAXABLE or fallback — use brokerage if available
        for k in accounts:
            if k in TAXABLE_KEYS:
                return k
    except Exception:
        pass
    # Last resort — first account
    return next(iter(universe.get("accounts", {}).keys()), "brokerage")


def _factor_for_ticker(ticker: str) -> str:
    try:
        from factor_exposure import _ticker_to_factor
        return _ticker_to_factor(ticker)
    except Exception:
        return "Unclassified"


def _fetch_volatilities(tickers: list[str], days: int = 30) -> dict[str, float]:
    """Fetch recent daily-return volatility for each ticker. Returns {ticker: stdev}."""
    if not tickers:
        return {}
    try:
        from data_pipeline import fetch_ohlcv
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - __import__("datetime").timedelta(days=days * 2)).strftime("%Y-%m-%d")
        out = {}
        for t in tickers:
            try:
                df = fetch_ohlcv(t, start, end)
                if df is None or df.empty:
                    continue
                close = df["Close"].squeeze()
                returns = close.pct_change().dropna().tail(days)
                if len(returns) >= 5:
                    out[t] = float(returns.std())
            except Exception:
                continue
        return out
    except Exception:
        return {}


def _ticker_has_imminent_earnings(ticker: str, days_threshold: int = 7) -> bool:
    earnings_path = OUTPUT_DIR / "earnings_calendar.json"
    if not earnings_path.exists():
        return False
    try:
        with open(earnings_path) as f:
            earnings = json.load(f)
        info = earnings.get(ticker)
        if not info:
            return False
        nd = datetime.strptime(info["next_date"], "%Y-%m-%d").date()
        days = (nd - datetime.today().date()).days
        return -2 <= days <= days_threshold
    except Exception:
        return False


def generate_deployment_plan(
    universe: dict,
    payload: dict,
    monthly_budget: float | None = None,
    sizing_mode: str = "inverse_vol",
) -> dict:
    """
    Generate concrete cash deployment plan.

    Args:
        universe: loaded universe.yaml dict
        payload: signals payload from runner.py
        monthly_budget: override monthly DCA target (None = read from universe)
        sizing_mode: "inverse_vol" (default) or "kelly_quarter" (opt-in Kelly sizing)

    Returns dict:
      - posture: AGGRESSIVE / NORMAL / SELECTIVE / DEFER
      - total_to_deploy: $ amount this month
      - allocations: list of {ticker, dollars, account, factor, reason, sizing_method}
      - hold_back: $ amount to keep in HYSA
      - notes: list of explanation strings
      - sizing_mode: which sizing method was applied
    """
    if monthly_budget is None:
        monthly_budget = float(universe.get("dry_powder", {}).get("dca_monthly_target", 5000))

    mh = payload.get("market_health", {})
    crash_score = mh.get("crash_risk_score", 50)
    intensity = _crash_intensity_multiplier(crash_score)
    total_to_deploy = round(monthly_budget * intensity, -1)

    if intensity == 0:
        posture = "DEFER"
    elif intensity <= 0.4:
        posture = "DEFENSIVE"
    elif intensity <= 0.7:
        posture = "SELECTIVE"
    elif intensity <= 1.0:
        posture = "NORMAL"
    else:
        posture = "AGGRESSIVE"

    notes = [f"Crash risk {crash_score:.0f} → deploy {intensity*100:.0f}% of ${monthly_budget:,.0f} target."]

    # Get factor concentration to avoid piling onto over-concentrated factors
    over_concentrated_factors = set()
    try:
        from factor_exposure import compute_factor_exposure
        exp = compute_factor_exposure(universe)
        for factor, data in exp.items():
            if data["pct"] >= 30:
                over_concentrated_factors.add(factor)
        if over_concentrated_factors:
            notes.append(f"Avoiding factors already >30% concentrated: {', '.join(sorted(over_concentrated_factors))}.")
    except Exception:
        pass

    if total_to_deploy <= 0:
        return {
            "posture": posture,
            "total_to_deploy": 0,
            "monthly_budget": monthly_budget,
            "allocations": [],
            "hold_back": monthly_budget,
            "notes": notes + ["No deployment recommended — keep dry powder in HYSA."],
            "sizing_mode": sizing_mode,
        }

    # Gather candidates: existing watchlist DCA + broad-universe discovery
    candidates: list[dict] = []

    # Existing watchlist DCA candidates from signals
    signals = payload.get("signals", [])
    inst_path = OUTPUT_DIR / "institutional_cache.json"
    inst_sentiment = {}
    if inst_path.exists():
        try:
            inst_sentiment = json.load(open(inst_path)).get("ticker_sentiment", {})
        except Exception:
            pass

    held = set()
    for ac in universe.get("accounts", {}).values():
        for t in ac.get("current_holdings", []):
            held.add(t)

    seen_tickers = set()
    for sig in signals:
        ticker = sig.get("ticker")
        if not ticker or ticker in seen_tickers:
            continue
        if sig.get("signal") != "BUY":
            continue
        if _ticker_has_imminent_earnings(ticker):
            continue
        sent = inst_sentiment.get(ticker, {})
        sent_score = sent.get("score", 0.0)
        if sent_score < 0:
            continue
        # NOTE (2026-07-07): a former `crash_score >= 70 and confidence_pct < 70`
        # gate was removed here. It suppressed candidates on retired ML
        # confidence, which no longer correlates with the inst_score BUY
        # driver post-exp70. Crash-risk protection is already applied via
        # `_crash_intensity_multiplier` (cuts total_to_deploy to 40% at
        # crash>=70) and the `sent_score < 0` institutional filter above —
        # mirrors the runner.py gate removal in f6ca84d3.
        factor = _factor_for_ticker(ticker)
        if factor in over_concentrated_factors and not sent_score > 0.10:
            continue   # skip unless big-fish strongly buying
        seen_tickers.add(ticker)
        candidates.append({
            "ticker": ticker,
            "source": "watchlist",
            "factor": factor,
            "is_held": ticker in held,
            "inst_score": sent_score,
            "price": sig.get("current_price", 0),
            # Ranked by inst_score alone — confidence_pct is retired-ML
            # output and no longer correlates with the BUY driver (exp70).
            "rank_score": sent_score * 100,
        })

    # PREFER multi-factor scored candidates over RSI-only discovery.
    # Multi-factor combines Quality + Value + Momentum + Sentiment + Earnings —
    # research showed RSI alone has 47.7% hit rate (noise).
    mf_path = OUTPUT_DIR / "multi_factor_scores.json"
    used_multi_factor = False
    if mf_path.exists():
        try:
            mf_data = json.load(open(mf_path))
            for s in mf_data.get("scores", [])[:15]:
                ticker = s["ticker"]
                if ticker in seen_tickers:
                    continue
                if s["conviction"] == "LOW":
                    break   # ranked by composite; below LOW = skip rest
                if _ticker_has_imminent_earnings(ticker):
                    continue
                factor = _factor_for_ticker(ticker)
                if factor in over_concentrated_factors:
                    continue
                seen_tickers.add(ticker)

                # Need price for sizing
                price = 0
                try:
                    from data_pipeline import fetch_ohlcv
                    end = datetime.today().strftime("%Y-%m-%d")
                    start = (datetime.today() - timedelta(days=10)).strftime("%Y-%m-%d")
                    df = fetch_ohlcv(ticker, start, end)
                    if df is not None and not df.empty:
                        price = float(df["Close"].iloc[-1])
                except Exception:
                    pass

                # Use composite score directly as rank_score (already weighted 0-100)
                # Higher composite = preferred
                inst_score = inst_sentiment.get(ticker, {}).get("score", 0.0)
                candidates.append({
                    "ticker": ticker,
                    "source": "multi-factor",
                    "factor": factor,
                    "is_held": ticker in held,
                    "inst_score": inst_score,
                    "composite": s["composite"],
                    "conviction": s["conviction"],
                    "price": price,
                    "rank_score": s["composite"],   # 0-100, higher = better
                })
                used_multi_factor = True
            if used_multi_factor:
                notes.append("Using multi-factor scoring (Quality+Value+Momentum+Sentiment) over RSI-only.")
        except Exception:
            pass

    # Fall back to RSI-only discovery if no multi-factor available
    if not used_multi_factor:
        disc_path = OUTPUT_DIR / "discovery_candidates.json"
        if disc_path.exists():
            try:
                disc = json.load(open(disc_path))
                for c in disc.get("candidates", [])[:10]:
                    ticker = c["ticker"]
                    if ticker in seen_tickers or ticker in held:
                        continue
                    if _ticker_has_imminent_earnings(ticker):
                        continue
                    factor = _factor_for_ticker(ticker)
                    if factor in over_concentrated_factors:
                        continue
                    seen_tickers.add(ticker)
                    candidates.append({
                        "ticker": ticker,
                        "source": "discovery",
                        "factor": factor,
                        "is_held": False,
                        "inst_score": c.get("inst_sentiment", 0),
                        "rsi": c.get("rsi", 50),
                        "price": c.get("price", 0),
                        "rank_score": (40 - c.get("rsi", 50)) + c.get("pct_above_200ma", 0) * 0.2,
                    })
            except Exception:
                pass

    if not candidates:
        return {
            "posture": posture,
            "total_to_deploy": total_to_deploy,
            "monthly_budget": monthly_budget,
            "allocations": [],
            "hold_back": monthly_budget,
            "notes": notes + ["No suitable DCA candidates today — defer this month's deployment."],
            "sizing_mode": sizing_mode,
        }

    # Rank and allocate
    candidates.sort(key=lambda c: -c["rank_score"])
    top_candidates = candidates[:4]   # max 4 buys per month for focus

    vols = _fetch_volatilities([c["ticker"] for c in top_candidates])

    # ── Sizing: inverse-vol (default), Kelly quarter, or Kelly half ──────────
    if sizing_mode in ("kelly_quarter", "kelly_half"):
        mult = 0.25 if sizing_mode == "kelly_quarter" else 0.50
        raw_kelly_dollars = []
        for c in top_candidates:
            frac = _get_kelly_size(c["ticker"], kelly_multiplier=mult)
            frac = min(frac, _get_tier_cap(c["ticker"]))
            raw_kelly_dollars.append(frac * total_to_deploy)

        total_kelly = sum(raw_kelly_dollars)
        if total_kelly <= 0:
            n = len(top_candidates)
            raw_kelly_dollars = [total_to_deploy / n] * n
            total_kelly = total_to_deploy

        scale = min(1.0, total_to_deploy / total_kelly)
        scaled_dollars = [d * scale for d in raw_kelly_dollars]
        weights = [d / total_to_deploy for d in scaled_dollars]
        sizing_label = "Kelly ¼" if sizing_mode == "kelly_quarter" else "Kelly ½"
    elif sizing_mode == "kelly_quarter_portfolio":
        live_perf_stats = _load_live_performance_stats()
        raw_kelly_dollars = []
        for c in top_candidates:
            kd = kelly_size_per_candidate(c, total_to_deploy, live_perf_stats)
            kd = min(kd, _get_tier_cap(c["ticker"]) * total_to_deploy)   # tier-aware cap (TIER_S: 60%, others: 40%)
            raw_kelly_dollars.append(kd)

        total_kelly = sum(raw_kelly_dollars)
        if total_kelly <= 0:
            # Kelly says no edge — fall back to equal weight
            n = len(top_candidates)
            raw_kelly_dollars = [total_to_deploy / n] * n
            total_kelly = total_to_deploy

        # Scale down if Kelly wants more than crash-adjusted budget
        scale = min(1.0, total_to_deploy / total_kelly)
        scaled_dollars = [d * scale for d in raw_kelly_dollars]
        weights = [d / total_to_deploy for d in scaled_dollars]
        sizing_label = "Kelly ¼"
    else:
        # Vol-adjusted allocation: high-vol gets less, low-vol gets more.
        # NIO at 5%/day shouldn't get same $ as KO at 0.5%/day.
        inverse_vols = []
        for c in top_candidates:
            v = vols.get(c["ticker"], 0.025)   # default 2.5%/day
            v = max(v, 0.005)                  # floor to avoid div-by-zero
            rank_boost = max(c["rank_score"], 1.0)
            inverse_vols.append(rank_boost / v)

        inv_sum = sum(inverse_vols)
        weights = [iv / inv_sum for iv in inverse_vols]

        # Cap any single position — TIER_S: 60%, all others: 40%
        weights = [min(w, _get_tier_cap(c["ticker"])) for c, w in zip(top_candidates, weights)]
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]   # renormalize
        sizing_label = "Inv-Vol"

    allocations = []
    for c, w in zip(top_candidates, weights):
        ticker = c["ticker"]
        dollars = round(total_to_deploy * w, -1)
        account = _account_for_ticker(ticker, universe)
        account_label = universe["accounts"].get(account, {}).get("label", account)
        shares = int(dollars / c["price"]) if c["price"] > 0 else 0
        ticker_vol = vols.get(ticker, 0.025)
        reason_parts = []
        if c.get("source") == "multi-factor":
            reason_parts.append(f"{c.get('conviction', 'MED')} multi-factor ({c.get('composite', 0):.0f}/100)")
        elif c.get("source") == "discovery":
            reason_parts.append(f"discovery (RSI {c.get('rsi', 0):.0f})")
        else:
            reason_parts.append(f"watchlist (inst_score {c.get('inst_score', 0):.3f})")
        if c["inst_score"] > 0.05:
            reason_parts.append("institutions buying")
        reason_parts.append(f"vol {ticker_vol*100:.1f}%/d")
        if c["is_held"]:
            reason_parts.append("ADD to existing")
        else:
            reason_parts.append("NEW position")
        allocations.append({
            "ticker": ticker,
            "dollars": dollars,
            "shares": shares,
            "price": c["price"],
            "account": account,
            "account_label": account_label,
            "factor": c["factor"],
            "weight_pct": round(w * 100, 1),
            "vol_daily": round(ticker_vol * 100, 2),
            "reason": " · ".join(reason_parts),
            "sizing_method": sizing_label,
        })

    deployed = sum(a["dollars"] for a in allocations)
    hold_back = round(monthly_budget - deployed, -1)

    if not allocations:
        notes.append("No allocations — defer this month's contribution.")

    return {
        "posture": posture,
        "total_to_deploy": deployed,
        "monthly_budget": monthly_budget,
        "allocations": allocations,
        "hold_back": hold_back,
        "notes": notes,
        "sizing_mode": sizing_mode,
    }
