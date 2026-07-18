"""
Historical inst_score lookup for strategy_backtest.py (Experiment 4).

Builds a per-(ticker, date) institutional sentiment score from SEC EDGAR
historical 13F filings, respecting the 45-day public visibility lag.

Public API
----------
compute_inst_score_history(tickers, start_date, end_date, ...)
    -> dict[(ticker_str, date_str), float]

Design notes
------------
- Direction scores per LOGIC_SPEC §3:
    NEW position:        +1.0
    INCREASED >10%:      +0.5
    HELD (±10%):         +0.1
    DECREASED >10%:     -0.5
    EXITED entirely:    -1.0

- Filing lag: a 13F with period Q1-end (e.g. 2024-03-31) is filed within
  45 days, so public visibility = period_end + 45 days (≈2024-05-15).
  The lookup only activates from that visibility date.  This eliminates
  lookahead bias from using the as-of date.

- Decay window: each filing's signal is active for up to SIGNAL_DAYS (90)
  after visibility date, or until the NEXT filing's visibility date for
  that (institution, ticker) pair — whichever comes first.  After that
  window, the contribution decays to 0 (HELD + 0.1 placeholder).

- Coverage: institutions with n<50 buys across available history are
  included at their assigned weight (which is small: ≤0.03) per the
  post-2026-05-10 INSTITUTION_WEIGHTS table in sec_monitor.py.

- Cache: raw holdings per (cik, accession) stored in
  output/inst_score_raw_cache.json to avoid repeated EDGAR calls.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
DEFAULT_CACHE_PATH = OUTPUT_DIR / "inst_score_raw_cache.json"

SIGNAL_DAYS = 90           # how long one filing's signal stays active
FILING_LAG_DAYS = 45       # SEC 45-day filing deadline after quarter-end
INCREASE_THRESHOLD = 0.10  # >10% value change = INCREASED/DECREASED

DIRECTION_SCORES = {
    "NEW":       1.0,
    "INCREASED": 0.5,
    "HELD":      0.1,
    "DECREASED": -0.5,
    "EXITED":    -1.0,
}

# ── Helpers ────────────────────────────────────────────────────────────────

def _classify_direction(curr_val: int, prev_val: int) -> tuple[str, float]:
    """Return (direction_label, score) given two quarterly values ($ thousands)."""
    if prev_val == 0 and curr_val > 0:
        return "NEW", DIRECTION_SCORES["NEW"]
    if curr_val == 0 and prev_val > 0:
        return "EXITED", DIRECTION_SCORES["EXITED"]
    if curr_val == 0 and prev_val == 0:
        return "HELD", DIRECTION_SCORES["HELD"]
    pct = (curr_val - prev_val) / prev_val
    if pct > INCREASE_THRESHOLD:
        return "INCREASED", DIRECTION_SCORES["INCREASED"]
    if pct < -INCREASE_THRESHOLD:
        return "DECREASED", DIRECTION_SCORES["DECREASED"]
    return "HELD", DIRECTION_SCORES["HELD"]


def _get_inst_weight(inst_name: str) -> float:
    """Look up institution weight from sec_monitor.INSTITUTION_WEIGHTS."""
    try:
        from sec_monitor import INSTITUTION_WEIGHTS
        name_lower = inst_name.lower()
        for key, w in INSTITUTION_WEIGHTS.items():
            if key in name_lower:
                return w
        return 0.02
    except Exception:
        return 0.02


def _period_to_visibility(period_str: str) -> Optional[date]:
    """Convert a 13F period string ('YYYY-MM-DD') to its public visibility date."""
    try:
        d = datetime.strptime(period_str, "%Y-%m-%d").date()
        return d + timedelta(days=FILING_LAG_DAYS)
    except Exception:
        return None


def _filing_visibility(filing: dict) -> Optional[date]:
    """Public visibility date for a filing: the true SEC filingDate when present
    (PIT-correct — no look-ahead), falling back to reportDate+45d only when the
    real filingDate is missing/unparseable. See 2026-07-08 PIT audit
    (output/exp_cluster_buy_findings.md) — the true filingDate was already being
    fetched via get_latest_13f_filings() but discarded in favor of the +45d
    assumption, which is wrong for the ~17% of filings that post later than 45
    days after period-end (max observed lag 416 days).
    """
    filing_date_str = filing.get("date", "")
    try:
        return datetime.strptime(filing_date_str, "%Y-%m-%d").date()
    except Exception:
        return _period_to_visibility(filing.get("period", ""))


# ── Cache management ───────────────────────────────────────────────────────

def _load_raw_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_raw_cache(cache: dict, cache_path: Path) -> None:
    cache_path.parent.mkdir(exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


# ── Core build logic ───────────────────────────────────────────────────────

def _build_events_for_institution(
    inst_name: str,
    cik: str,
    raw_cache: dict,
    n_filings: int = 40,
) -> list[dict]:
    """
    Fetch up to n_filings historical 13Fs for one institution and produce
    a list of 'events': dicts with keys:
        ticker, visible_date, next_visible_date, direction, score_contrib
    where score_contrib = weight × direction_score.

    Writes newly fetched holdings into raw_cache (mutates in place).
    """
    from sec_monitor import get_latest_13f_filings, _fetch_holdings, _match_ticker

    weight = _get_inst_weight(inst_name)
    if weight == 0.0:
        return []

    cik_key = f"cik_{cik}"
    # Skip EDGAR if this CIK previously returned no usable filings (no_filings sentinel)
    if raw_cache.get(cik_key, {}).get("__no_filings__"):
        return []

    try:
        filings = get_latest_13f_filings(cik, n=n_filings)
    except Exception as e:
        logger.warning("Could not fetch filings for %s (CIK %s): %s", inst_name, cik, e)
        raw_cache[cik_key] = {"__no_filings__": True}
        return []

    if len(filings) < 2:
        raw_cache[cik_key] = {"__no_filings__": True}
        return []

    # Pre-fetch holdings for each filing, using cache
    if cik_key not in raw_cache:
        raw_cache[cik_key] = {}

    holdings_by_acc: dict[str, list[dict]] = {}
    for f in filings:
        acc = f.get("accession", "")
        if acc in raw_cache[cik_key]:
            holdings_by_acc[acc] = raw_cache[cik_key][acc]
        else:
            logger.debug("Fetching holdings for %s accession %s", inst_name, acc)
            holdings = _fetch_holdings(cik, f)
            time.sleep(0.3)
            raw_cache[cik_key][acc] = holdings
            holdings_by_acc[acc] = holdings

    events: list[dict] = []
    # Compute visibility dates for all filings so we can bound each signal window
    vis_dates: list[Optional[date]] = [
        _filing_visibility(f) for f in filings
    ]

    for i, curr_f in enumerate(filings[:-1]):
        prev_f = filings[i + 1]
        curr_acc = curr_f.get("accession", "")
        prev_acc = prev_f.get("accession", "")

        curr_holdings = holdings_by_acc.get(curr_acc, [])
        prev_holdings = holdings_by_acc.get(prev_acc, [])
        if not curr_holdings:
            continue

        vis = vis_dates[i]
        if vis is None:
            continue

        # Next filing's visibility date (bounds the signal window)
        next_vis = vis_dates[i - 1] if i > 0 else None  # i-1 because list is newest-first

        # Compute signal end date
        max_end = vis + timedelta(days=SIGNAL_DAYS)
        if next_vis is not None and next_vis < max_end:
            signal_end = next_vis
        else:
            signal_end = max_end

        # Build prev map (name → value)
        prev_map = {
            h.get("nameOfIssuer", "").upper(): int(h.get("value", 0) or 0)
            for h in prev_holdings
        }
        curr_map = {
            h.get("nameOfIssuer", "").upper(): int(h.get("value", 0) or 0)
            for h in curr_holdings
        }

        all_names = set(prev_map) | set(curr_map)
        for name in all_names:
            curr_v = curr_map.get(name, 0)
            prev_v = prev_map.get(name, 0)
            direction, raw_score = _classify_direction(curr_v, prev_v)
            if raw_score == 0.0:
                continue

            ticker = _match_ticker(name)
            if not ticker:
                continue

            events.append({
                "ticker": ticker,
                "visible_date": vis.isoformat(),
                "signal_end": signal_end.isoformat(),
                "direction": direction,
                "score_contrib": round(weight * raw_score, 4),
                "institution": inst_name,
            })

    return events


# ── Public API ─────────────────────────────────────────────────────────────

def compute_inst_score_history(
    tickers: list[str],
    start_date: str,
    end_date: str,
    institutions: Optional[list[dict]] = None,
    cache_path: Optional[Path] = None,
    n_filings: int = 40,
    refresh: bool = False,
) -> dict[tuple[str, str], float]:
    """
    Build a per-(ticker, date) inst_score lookup over [start_date, end_date].

    Parameters
    ----------
    tickers:
        List of ticker symbols to compute scores for.
    start_date, end_date:
        ISO date strings ('YYYY-MM-DD').
    institutions:
        List of dicts with 'name' and 'cik' keys.  If None, reads from
        universe.yaml.
    cache_path:
        Where to cache raw EDGAR holdings data.  Defaults to
        output/inst_score_raw_cache.json.
    n_filings:
        How many historical filings to fetch per institution (default 40
        ≈ 10 years of quarterly data).
    refresh:
        If True, ignores existing cache and re-fetches from EDGAR.

    Returns
    -------
    dict keyed by (ticker_str, 'YYYY-MM-DD') → float in [-1, 1].
    Missing entries: 0.0 (caller should use .get(key, 0.0)).

    Coverage note: Only dates where at least one institution had an active
    13F filing visible are non-zero.  The 45-day lag means no 13F data is
    available in the first 45 days after a quarter ends.
    """
    if cache_path is None:
        cache_path = DEFAULT_CACHE_PATH

    # Load institutions from universe.yaml if not supplied
    if institutions is None:
        try:
            import yaml
            with open(Path(__file__).parent / "universe.yaml", encoding="utf-8") as f:
                u = yaml.safe_load(f)
            institutions = u.get("institutional_monitors", [])
        except Exception as e:
            logger.warning("Could not load institutions from universe.yaml: %s", e)
            institutions = []

    if not institutions:
        logger.warning("No institutions configured — returning empty lookup.")
        return {}

    raw_cache = {} if refresh else _load_raw_cache(cache_path)
    ticker_set = set(tickers)

    # Collect all events across institutions
    all_events: list[dict] = []
    for inst in institutions:
        inst_name = inst.get("name", "")
        inst_cik = str(inst.get("cik", "")).strip()
        if not inst_cik or not inst_name:
            continue
        logger.info("Building inst_score events for %s...", inst_name)
        try:
            events = _build_events_for_institution(inst_name, inst_cik, raw_cache, n_filings)
            all_events.extend(events)
        except Exception as e:
            logger.warning("Failed building events for %s: %s", inst_name, e)

    # Save updated raw cache
    _save_raw_cache(raw_cache, cache_path)

    # Filter to tickers of interest
    relevant = [e for e in all_events if e["ticker"] in ticker_set]

    if not relevant:
        logger.info("No inst_score events for requested tickers — returning empty lookup.")
        return {}

    # Build calendar
    try:
        start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_d = datetime.strptime(end_date, "%Y-%m-%d").date()
    except Exception as e:
        raise ValueError(f"Invalid date format: {e}") from e

    # Pre-parse event dates for speed
    parsed_events = []
    for e in relevant:
        try:
            vis = datetime.strptime(e["visible_date"], "%Y-%m-%d").date()
            sig_end = datetime.strptime(e["signal_end"], "%Y-%m-%d").date()
            parsed_events.append((e["ticker"], vis, sig_end, e["score_contrib"]))
        except Exception:
            continue

    # Build lookup: for each (ticker, date) accumulate active contributions
    lookup: dict[tuple[str, str], float] = {}
    current = start_d
    while current <= end_d:
        date_str = current.isoformat()
        for ticker, vis, sig_end, contrib in parsed_events:
            if vis <= current <= sig_end:
                key = (ticker, date_str)
                lookup[key] = lookup.get(key, 0.0) + contrib
        current += timedelta(days=1)

    # Clamp to [-1, 1]
    for k in lookup:
        lookup[k] = round(max(-1.0, min(1.0, lookup[k])), 4)

    total_cells = len(ticker_set) * max(1, (end_d - start_d).days + 1)
    coverage_pct = round(len(lookup) / total_cells * 100, 1)
    logger.info(
        "inst_score lookup built: %d non-zero cells / %d total (%.1f%% coverage)",
        len(lookup), total_cells, coverage_pct,
    )

    return lookup


def coverage_stats(
    lookup: dict[tuple[str, str], float],
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> dict:
    """Return coverage statistics for the lookup table."""
    try:
        start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_d = datetime.strptime(end_date, "%Y-%m-%d").date()
    except Exception:
        return {}
    n_days = (end_d - start_d).days + 1
    total_cells = len(tickers) * n_days
    nonzero = sum(1 for v in lookup.values() if v != 0.0)
    return {
        "tickers": len(tickers),
        "days": n_days,
        "total_cells": total_cells,
        "nonzero_cells": len(lookup),
        "coverage_pct": round(len(lookup) / max(1, total_cells) * 100, 2),
        "nonzero_nonheld_pct": round(nonzero / max(1, total_cells) * 100, 2),
    }
