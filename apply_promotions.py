"""
Manual promotion-application script.

Reads output/promotion_queue.json (staged by discovery_engine.queue_for_promotion)
and applies promotions to universe.yaml watchlists. This is intentionally a
SEPARATE script from discovery_engine.py — discovery itself never modifies
universe.yaml. The user runs this script manually after reviewing pending
promotions.

Usage:
    python apply_promotions.py                  # interactive review + apply
    python apply_promotions.py --dry-run        # show what would change
    python apply_promotions.py --auto-yes       # apply all pending without prompts (NOT recommended)

Per STRATEGY.md and DISCOVERY_SCOPE.md: promotion is a manual review workflow.
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
QUEUE_PATH = ROOT / "output" / "promotion_queue.json"
UNIVERSE_PATH = ROOT / "universe.yaml"


def load_queue() -> list[dict]:
    if not QUEUE_PATH.exists():
        return []
    return json.loads(QUEUE_PATH.read_text())


def save_queue(queue: list[dict]) -> None:
    QUEUE_PATH.write_text(json.dumps(queue, indent=2, default=str))


def apply_one(entry: dict, dry_run: bool = False) -> bool:
    """Apply a single queued promotion to universe.yaml.

    Per constraint #4: this script (run manually by the user) is the ONLY
    code path that modifies universe.yaml. Discovery itself never writes here.

    Per constraint #5: every applied promotion gets a cooling marker — the
    ticker is NOT eligible for trade recommendations until 1 full signal
    cycle has completed AFTER application.
    """
    ticker = entry["ticker"]
    target_account = entry["target_account"]

    # Strengthened-gate fields must be present (Task 4)
    if not entry.get("thesis") or len(entry["thesis"].strip()) < 30:
        logger.error("%s: missing thesis — refusing to apply", ticker)
        return False
    if not entry.get("invalidation") or len(entry["invalidation"].strip()) < 20:
        logger.error("%s: missing invalidation criteria — refusing to apply", ticker)
        return False
    if entry.get("max_position_pct") is None:
        logger.error("%s: missing max_position_pct — refusing to apply", ticker)
        return False

    with open(UNIVERSE_PATH) as f:
        uni = yaml.safe_load(f)

    accounts = uni.get("accounts", {}) or {}
    if target_account not in accounts:
        logger.error("Target account %s not found in universe.yaml", target_account)
        return False

    watchlist = accounts[target_account].setdefault("watchlist", [])
    if ticker in watchlist:
        logger.info("%s already in %s watchlist — skipping", ticker, target_account)
        return True

    if dry_run:
        print(f"  [dry-run] would add {ticker} to {target_account}.watchlist with "
              f"max position {entry['max_position_pct']*100:.1f}% + cooling period")
        return True

    watchlist.append(ticker)
    accounts[target_account]["watchlist"] = sorted(set(watchlist))

    # Set cooling period marker — ticker not eligible for trade recs until next signal cycle
    entry["cooling_until_signal_run"] = "next_full_cycle"
    entry["cooling_passed"] = False

    with open(UNIVERSE_PATH, "w") as f:
        yaml.safe_dump(uni, f, sort_keys=False, default_flow_style=False)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would change without modifying universe.yaml")
    parser.add_argument("--auto-yes", action="store_true",
                        help="Apply all pending without interactive review (NOT recommended)")
    args = parser.parse_args()

    queue = load_queue()
    pending = [e for e in queue if e.get("status") == "PENDING_REVIEW" and not e.get("applied")]

    if not pending:
        print("No pending promotions in queue.")
        return

    print(f"\n{len(pending)} pending promotion(s) in queue:\n")
    for i, entry in enumerate(pending, 1):
        print(f"  [{i}] {entry['ticker']} → {entry['target_account']}")
        print(f"      Rationale: {entry.get('rationale', '—')}")
        print(f"      Queued at: {entry.get('queued_at', '?')}")
        print()

    if args.dry_run:
        print("Dry-run mode — showing changes only:\n")
        for entry in pending:
            apply_one(entry, dry_run=True)
        return

    if not args.auto_yes:
        confirm = input("Apply these promotions to universe.yaml? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Aborted. Queue unchanged.")
            return

    applied_count = 0
    for entry in pending:
        if apply_one(entry, dry_run=False):
            entry["applied"] = True
            entry["applied_at"] = datetime.now().isoformat()
            entry["status"] = "APPLIED"
            applied_count += 1

    save_queue(queue)
    print(f"\n✓ Applied {applied_count} promotion(s) to universe.yaml.")
    print("  Restart the dashboard / next signal run will include the new tickers.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
