"""
Position correlation gate for BUY decisions.

Rationale: factor buckets group tickers by category but do not measure
real co-movement. A new BUY whose returns correlate >= 0.7 with the
average of existing holdings adds little diversification — the gate
suggests an equivalent BUY with lower marginal correlation instead.

Default runtime flag (config["enable_correlation_gate"]) is False:
opt-in only. When True, runner.py augments each BUY routing
recommendation with a `correlation_check` block.

Pure-Python: callers supply either a returns DataFrame (preferred, no
network) or rely on the fetch_ohlcv path used by correlation.py.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.7
DEFAULT_LOOKBACK = 120


# ----- public dataclasses ---------------------------------------------------


@dataclass
class CorrelationCheck:
    candidate: str
    avg_corr: float
    threshold: float
    breach: bool
    n_holdings_compared: int
    alternatives: list[dict]    # ranked [{ticker, avg_corr}] lower-is-better


# ----- core math ------------------------------------------------------------


def _pairwise_corr(a: list[float], b: list[float]) -> float | None:
    """Pearson correlation of two aligned float series. None if undefined."""
    n = min(len(a), len(b))
    if n < 5:
        return None
    a = a[-n:]
    b = b[-n:]
    ma = sum(a) / n
    mb = sum(b) / n
    da = [x - ma for x in a]
    db = [x - mb for x in b]
    num = sum(x * y for x, y in zip(da, db))
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    denom = math.sqrt(va * vb)
    if denom <= 0:
        return None
    return num / denom


def _align_returns(returns_map: dict, tickers: Iterable[str]) -> dict[str, list[float]]:
    """Restrict returns_map to requested tickers, drop missing entries."""
    out = {}
    for t in tickers:
        r = returns_map.get(t)
        if r is None:
            continue
        if hasattr(r, "tolist"):
            r = r.tolist()
        if len(r) >= 5:
            out[t] = list(r)
    return out


# ----- returns loading (optional fallback) ----------------------------------


def _load_returns(tickers: Iterable[str], lookback: int = DEFAULT_LOOKBACK) -> dict[str, list[float]]:
    """Fetch daily returns via data_pipeline.fetch_ohlcv. Used only when
    callers do not pass a pre-built returns_map (e.g. runner.py runtime)."""
    try:
        from data_pipeline import fetch_ohlcv
    except Exception as e:    # pragma: no cover
        logger.warning("data_pipeline unavailable for correlation gate: %s", e)
        return {}
    end = datetime.today().strftime("%Y-%m-%d")
    # generous calendar window so lookback trading days fit
    start = (datetime.today() - timedelta(days=int(lookback * 1.7) + 14)).strftime("%Y-%m-%d")
    out: dict[str, list[float]] = {}
    for t in tickers:
        try:
            df = fetch_ohlcv(t, start, end)
            if df is None or df.empty or len(df) < 30:
                continue
            close = df["Close"].squeeze()
            r = close.pct_change().dropna().tail(lookback).tolist()
            if len(r) >= 30:
                out[t] = r
        except Exception as e:
            logger.debug("correlation_gate: skip %s: %s", t, e)
    return out


# ----- public API -----------------------------------------------------------


def compute_marginal_correlation(
    candidate_ticker: str,
    current_holdings: Iterable[str],
    returns_map: dict | None = None,
    lookback: int = DEFAULT_LOOKBACK,
) -> float:
    """Average pairwise correlation of candidate vs current holdings.

    Returns 0.0 when there are no holdings or the candidate has no data.
    """
    holdings = [h for h in current_holdings if h and h != candidate_ticker]
    if not holdings:
        return 0.0

    if returns_map is None:
        returns_map = _load_returns([candidate_ticker, *holdings], lookback=lookback)

    rm = _align_returns(returns_map, [candidate_ticker, *holdings])
    if candidate_ticker not in rm:
        return 0.0

    cand = rm[candidate_ticker]
    corrs: list[float] = []
    for h in holdings:
        if h not in rm:
            continue
        c = _pairwise_corr(cand, rm[h])
        if c is None:
            continue
        corrs.append(c)
    if not corrs:
        return 0.0
    return sum(corrs) / len(corrs)


def would_breach_threshold(
    candidate_ticker: str,
    current_holdings: Iterable[str],
    threshold: float = DEFAULT_THRESHOLD,
    returns_map: dict | None = None,
    lookback: int = DEFAULT_LOOKBACK,
) -> bool:
    """True if candidate's avg pairwise correlation vs holdings >= threshold."""
    avg = compute_marginal_correlation(
        candidate_ticker, current_holdings, returns_map=returns_map, lookback=lookback
    )
    return avg >= threshold


def suggest_alternatives(
    candidate_ticker: str,
    buy_universe: Iterable[str],
    current_holdings: Iterable[str],
    threshold: float = DEFAULT_THRESHOLD,
    returns_map: dict | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    limit: int = 5,
) -> list[dict]:
    """Rank equivalent BUYs in `buy_universe` by lower marginal correlation.

    Returns at most `limit` alternatives with avg_corr < threshold, sorted
    ascending. Excludes the candidate itself and any current holdings.
    """
    holdings = list(current_holdings)
    holdings_set = set(holdings)
    pool = [t for t in buy_universe if t and t != candidate_ticker and t not in holdings_set]
    if not pool:
        return []

    needed = list({candidate_ticker, *holdings, *pool})
    if returns_map is None:
        returns_map = _load_returns(needed, lookback=lookback)

    ranked: list[dict] = []
    for t in pool:
        avg = compute_marginal_correlation(
            t, holdings, returns_map=returns_map, lookback=lookback
        )
        if avg < threshold:
            ranked.append({"ticker": t, "avg_corr": round(avg, 3)})
    ranked.sort(key=lambda x: x["avg_corr"])
    return ranked[:limit]


def evaluate(
    candidate_ticker: str,
    current_holdings: Iterable[str],
    buy_universe: Iterable[str] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    returns_map: dict | None = None,
    lookback: int = DEFAULT_LOOKBACK,
) -> CorrelationCheck:
    """One-shot decision helper: compute, classify, suggest alternatives.

    Used by runner.py wiring so the routing payload gets a single object.
    """
    holdings = [h for h in current_holdings if h and h != candidate_ticker]
    avg = compute_marginal_correlation(
        candidate_ticker, holdings, returns_map=returns_map, lookback=lookback
    )
    breach = avg >= threshold
    alts: list[dict] = []
    if breach and buy_universe:
        alts = suggest_alternatives(
            candidate_ticker, buy_universe, holdings,
            threshold=threshold, returns_map=returns_map, lookback=lookback,
        )
    return CorrelationCheck(
        candidate=candidate_ticker,
        avg_corr=round(avg, 3),
        threshold=threshold,
        breach=breach,
        n_holdings_compared=len(holdings),
        alternatives=alts,
    )


# ----- runner.py wiring -----------------------------------------------------


def apply_to_routing(
    routing_map: dict,
    buy_signals: list,
    holdings_per_account: dict,
    threshold: float = DEFAULT_THRESHOLD,
    lookback: int = DEFAULT_LOOKBACK,
) -> dict:
    """Augment routing_map entries in-place with `correlation_check` block.

    routing_map keys are (ticker, account); values are dicts written by
    runner.py. buy_signals is the list of actionable BUY signal objects
    (used to derive the universe of alternative tickers).
    """
    if not routing_map:
        return routing_map

    # Aggregate union of holdings across accounts (gate is portfolio-level)
    all_holdings: set[str] = set()
    for acct in holdings_per_account.values():
        for t in acct.get("tickers", []) or []:
            all_holdings.add(t)

    buy_universe = [getattr(s, "ticker", None) for s in buy_signals if getattr(s, "ticker", None)]
    buy_universe = list(dict.fromkeys(buy_universe))    # dedup, preserve order

    needed = list({*all_holdings, *buy_universe})
    returns_map = _load_returns(needed, lookback=lookback) if needed else {}

    for (ticker, account), rec in routing_map.items():
        check = evaluate(
            ticker, all_holdings, buy_universe=buy_universe,
            threshold=threshold, returns_map=returns_map, lookback=lookback,
        )
        rec["correlation_check"] = {
            "avg_corr": check.avg_corr,
            "threshold": check.threshold,
            "breach": check.breach,
            "n_holdings_compared": check.n_holdings_compared,
            "alternatives": check.alternatives,
        }
        if check.breach and check.alternatives:
            alt_msg = ", ".join(
                f"{a['ticker']}({a['avg_corr']:+.2f})" for a in check.alternatives[:3]
            )
            warn = (
                f"correlation gate: {ticker} avg_corr={check.avg_corr:+.2f} "
                f">= {threshold:.2f}; consider {alt_msg}"
            )
            rec.setdefault("warnings", []).append(warn)
    return routing_map
