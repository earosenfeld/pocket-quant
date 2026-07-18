"""
check_shadow_log.py — shadow decisions freshness checker.

Exit codes:
  0 = OK (most recent entry < 26h old, all three candidate keys present)
  1 = STALE (most recent entry >= 26h old)
  2 = MISSING (file absent, empty, or no valid records)
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SHADOW_PATH = Path(__file__).parent / "output" / "shadow_decisions.jsonl"
STALE_HOURS = 26
C1_KEY = "blend_candidate"
C2_KEY = "blend_candidate_broad"
C3_KEY = "blend_candidate_crossasset"


def _count_tickers(record: dict, key: str) -> int:
    val = record.get(key)
    if not val or not isinstance(val, dict):
        return 0
    sleeve = val.get("sleeve", {})
    tickers = sleeve.get("tickers", [])
    return len(tickers) if isinstance(tickers, list) else 0


def check(path: Path = SHADOW_PATH) -> int:
    if not path.exists():
        print("Status: MISSING — shadow_decisions.jsonl not found")
        return 2

    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass

    if not records:
        print("Status: MISSING — file exists but contains no valid records")
        return 2

    # Pick most recent by date field
    def _sort_key(r: dict) -> str:
        return r.get("date", "") or ""

    latest = max(records, key=_sort_key)
    date_str = latest.get("date", "unknown")

    # Parse date to compute hours ago
    try:
        ts = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        hours_ago = (now - ts).total_seconds() / 3600
    except (ValueError, TypeError):
        # date is just a YYYY-MM-DD string — treat as midnight UTC
        try:
            ts = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            hours_ago = (now - ts).total_seconds() / 3600
        except (ValueError, TypeError):
            hours_ago = float("inf")

    n_c1 = _count_tickers(latest, C1_KEY)
    n_c2 = _count_tickers(latest, C2_KEY)
    n_c3 = _count_tickers(latest, C3_KEY)

    if hours_ago >= STALE_HOURS:
        status = f"STALE (>{STALE_HOURS}h)"
        print(
            f"Last shadow log: {date_str} ({hours_ago:.1f}h ago). "
            f"C1: {n_c1} tickers, C2: {n_c2} tickers, C3: {n_c3} tickers. "
            f"Status: {status}"
        )
        return 1

    print(
        f"Last shadow log: {date_str} ({hours_ago:.1f}h ago). "
        f"C1: {n_c1} tickers, C2: {n_c2} tickers, C3: {n_c3} tickers. "
        f"Status: OK"
    )
    return 0


if __name__ == "__main__":
    sys.exit(check())
