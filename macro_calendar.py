"""
Macro event calendar: FOMC, CPI, NFP proximity warnings.

Why it matters: a BUY signal 1 day before FOMC carries very different risk
than one generated 10 days away. Knowing proximity lets the dashboard flag
signals that hit in the window of maximum macro uncertainty.

Approach:
- FOMC: hardcoded Fed schedule (announced ~12 months in advance).
- CPI:  hardcoded BLS approximate schedule (mid-month, ~10th–15th).
- NFP:  computed as first Friday of each month.
- PCE/PPI/Retail Sales: hardcoded approximate schedule (MEDIUM impact).
- Cache to output/macro_calendar.json; rebuilt monthly (events are deterministic).
"""

import json
import logging
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
_CACHE_PATH = OUTPUT_DIR / "macro_calendar.json"
_CACHE_TTL_DAYS = 30  # deterministic events — monthly rebuild is sufficient

# ── FOMC 2026 (second day = formal decision date) ────────────────────────────
# Source: Federal Reserve official calendar
# Meeting spans two days; we use the SECOND day (decision announcement).
_FOMC_2026 = [
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 16),
]

# ── CPI 2026 (BLS approximate release schedule, 8:30 ET) ─────────────────────
# BLS publishes the schedule in advance; these are approximate dates based on
# the typical mid-month pattern.  Actual dates shift ±1 day — treat as signals.
_CPI_2026 = [
    date(2026, 1, 15),
    date(2026, 2, 12),
    date(2026, 3, 12),
    date(2026, 4, 10),
    date(2026, 5, 13),
    date(2026, 6, 11),
    date(2026, 7, 15),
    date(2026, 8, 13),
    date(2026, 9, 10),
    date(2026, 10, 15),
    date(2026, 11, 13),
    date(2026, 12, 10),
]

# ── PCE 2026 (BEA ~last Friday of each month, MEDIUM impact) ─────────────────
_PCE_2026 = [
    date(2026, 1, 30),
    date(2026, 2, 27),
    date(2026, 3, 27),
    date(2026, 4, 30),
    date(2026, 5, 29),
    date(2026, 6, 26),
    date(2026, 7, 31),
    date(2026, 8, 28),
    date(2026, 9, 25),
    date(2026, 10, 30),
    date(2026, 11, 25),
    date(2026, 12, 23),
]

# ── PPI 2026 (BLS ~12th–14th of each month, MEDIUM impact) ───────────────────
_PPI_2026 = [
    date(2026, 1, 14),
    date(2026, 2, 13),
    date(2026, 3, 13),
    date(2026, 4, 11),
    date(2026, 5, 14),
    date(2026, 6, 12),
    date(2026, 7, 14),
    date(2026, 8, 14),
    date(2026, 9, 11),
    date(2026, 10, 14),
    date(2026, 11, 12),
    date(2026, 12, 11),
]

# ── Retail Sales 2026 (Census ~15th–17th of each month, MEDIUM impact) ───────
_RETAIL_SALES_2026 = [
    date(2026, 1, 16),
    date(2026, 2, 13),
    date(2026, 3, 13),
    date(2026, 4, 15),
    date(2026, 5, 15),
    date(2026, 6, 12),
    date(2026, 7, 16),
    date(2026, 8, 14),
    date(2026, 9, 11),
    date(2026, 10, 16),
    date(2026, 11, 13),
    date(2026, 12, 11),
]


def _first_friday(year: int, month: int) -> date:
    """Return the first Friday of the given year/month."""
    d = date(year, month, 1)
    # weekday(): Monday=0, Friday=4
    days_until_friday = (4 - d.weekday()) % 7
    return d + timedelta(days=days_until_friday)


def _build_nfp_dates(year: int) -> list[date]:
    return [_first_friday(year, m) for m in range(1, 13)]


def _all_events(year: int = 2026) -> list[dict]:
    """Return all macro events for a given year as a flat list."""
    events = []

    for d in _FOMC_2026 if year == 2026 else []:
        events.append({"event_type": "FOMC", "date": d, "impact_tier": "HIGH", "time_et": "14:00"})

    for d in _CPI_2026 if year == 2026 else []:
        events.append({"event_type": "CPI", "date": d, "impact_tier": "HIGH", "time_et": "08:30"})

    for d in _build_nfp_dates(year):
        events.append({"event_type": "NFP", "date": d, "impact_tier": "HIGH", "time_et": "08:30"})

    if year == 2026:
        for d in _PCE_2026:
            events.append({"event_type": "PCE", "date": d, "impact_tier": "MEDIUM", "time_et": "08:30"})
        for d in _PPI_2026:
            events.append({"event_type": "PPI", "date": d, "impact_tier": "MEDIUM", "time_et": "08:30"})
        for d in _RETAIL_SALES_2026:
            events.append({"event_type": "Retail Sales", "date": d, "impact_tier": "MEDIUM", "time_et": "08:30"})

    events.sort(key=lambda e: e["date"])
    return events


def upcoming_macro_events(
    today: date,
    days_ahead: int = 14,
    include_medium: bool = True,
) -> list[dict]:
    """Return macro events within the next `days_ahead` days.

    Each entry: {event_type, date, hours_until, impact_tier, time_et}
    """
    cutoff = today + timedelta(days=days_ahead)
    year = today.year
    # Include events from current + following year to avoid year-boundary gaps
    candidates = _all_events(year)
    if year < 2026:
        candidates += _all_events(2026)
    elif year == 2026:
        pass  # already included
    # For dates beyond 2026 we have no hardcoded events — caller should update

    results = []
    for ev in candidates:
        ev_date = ev["date"]
        if today <= ev_date <= cutoff:
            if not include_medium and ev["impact_tier"] == "MEDIUM":
                continue
            delta = ev_date - today
            hours_until = delta.days * 24
            results.append({
                "event_type": ev["event_type"],
                "date": ev_date.isoformat(),
                "hours_until": hours_until,
                "days_until": delta.days,
                "impact_tier": ev["impact_tier"],
                "time_et": ev["time_et"],
            })
    return results


def event_proximity_warning(
    today: date,
    event_date: date,
    threshold_days: int = 2,
) -> Optional[dict]:
    """Return a warning dict if `today` is within `threshold_days` of `event_date`.

    Returns None if outside the threshold or if the event has already passed.
    """
    delta = (event_date - today).days
    if 0 <= delta <= threshold_days:
        return {
            "warning": f"Within {threshold_days}d of macro event on {event_date.isoformat()}",
            "days_until": delta,
        }
    return None


def signal_event_caveat(signal: dict, today: date, threshold_days: int = 2) -> str:
    """Return a human-readable caveat if a macro event is imminent.

    signal must have at least {"action": "BUY"/"SELL"/"HOLD"}.
    Returns "OK" when no events are within threshold.
    """
    action = signal.get("action", "").upper()
    events = upcoming_macro_events(today, days_ahead=threshold_days, include_medium=False)
    if not events:
        return "OK"
    # Pick the nearest HIGH-impact event
    high = [e for e in events if e["impact_tier"] == "HIGH"]
    if not high:
        return "OK"
    nearest = min(high, key=lambda e: e["days_until"])
    days = nearest["days_until"]
    etype = nearest["event_type"]
    label = "today" if days == 0 else f"in {days} day{'s' if days != 1 else ''}"
    verb = "on" if days == 0 else "pre"
    return (
        f"{action} signal {verb}-{etype} ({label}) — consider waiting for clarity"
    )


# ── Cache ─────────────────────────────────────────────────────────────────────

def _cache_is_fresh() -> bool:
    if not _CACHE_PATH.exists():
        return False
    age_days = (time.time() - os.path.getmtime(_CACHE_PATH)) / 86400
    return age_days < _CACHE_TTL_DAYS


def load_macro_calendar(today: Optional[date] = None, days_ahead: int = 90) -> list[dict]:
    """Load upcoming events from cache or rebuild.

    Returns sorted list of {event_type, date, hours_until, days_until,
    impact_tier, time_et}.
    """
    if _cache_is_fresh():
        try:
            data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
            _today = today or date.today()
            # Re-filter by days_ahead since cache covers 90 days
            return [
                e for e in data.get("events", [])
                if 0 <= e.get("days_until", 999) <= days_ahead
            ]
        except Exception as exc:
            logger.debug("macro_calendar cache read error: %s", exc)

    return _refresh_cache(today=today, days_ahead=days_ahead)


def _refresh_cache(today: Optional[date] = None, days_ahead: int = 90) -> list[dict]:
    _today = today or date.today()
    events = upcoming_macro_events(_today, days_ahead=days_ahead)
    payload = {
        "generated_at": datetime.utcnow().isoformat(),
        "as_of_date": _today.isoformat(),
        "days_ahead": days_ahead,
        "events": events,
    }
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("macro_calendar cache write failed: %s", exc)
    return events


def refresh_macro_calendar(today: Optional[date] = None) -> list[dict]:
    """Force-rebuild the cache and return events for the next 90 days."""
    # Delete existing cache to force rebuild
    if _CACHE_PATH.exists():
        try:
            _CACHE_PATH.unlink()
        except Exception:
            pass
    return _refresh_cache(today=today, days_ahead=90)
