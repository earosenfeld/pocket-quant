"""
APScheduler-based daily job scheduler.

Runs automatically:
  - Weekdays at 5:00 PM ET: signal run (daily alerts)
  - Sundays at 11:00 PM ET: model retrain (weekly)

Run this in the background to keep alerts going:
  python scheduler.py

Or use the cron alternative in docs/setup.md for a lighter footprint.
"""

import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("scheduler")

PYTHON = sys.executable
RUNNER = str(Path(__file__).parent / "runner.py")
LOG_DIR = Path(__file__).parent / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _run(mode: str) -> None:
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = LOG_DIR / f"{mode}_{today}.log"
    cmd = [PYTHON, RUNNER, "--mode", mode]

    logger.info("Starting %s run — logging to %s", mode, log_file)
    with open(log_file, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

    if result.returncode == 0:
        logger.info("%s run completed successfully", mode)
    else:
        logger.error("%s run exited with code %d — check %s", mode, result.returncode, log_file)


def signal_job() -> None:
    logger.info("=== Daily signal job triggered ===")
    _run("signal")


def train_job() -> None:
    logger.info("=== Weekly model retrain triggered ===")
    _run("train")


def main() -> None:
    scheduler = BlockingScheduler(timezone="America/New_York")

    # Daily signal: Mon–Fri at 5:00 PM ET (after market close, fresh EOD data)
    scheduler.add_job(
        signal_job,
        CronTrigger(day_of_week="mon-fri", hour=17, minute=0, timezone="America/New_York"),
        id="daily_signal",
        name="Daily Signal Run",
        max_instances=1,
        misfire_grace_time=600,
    )

    # Weekly retrain: Sunday at 11:00 PM ET
    scheduler.add_job(
        train_job,
        CronTrigger(day_of_week="sun", hour=23, minute=0, timezone="America/New_York"),
        id="weekly_train",
        name="Weekly Model Retrain",
        max_instances=1,
        misfire_grace_time=3600,
    )

    logger.info("Scheduler started.")
    logger.info("  Daily signals:  Mon–Fri at 5:00 PM ET")
    logger.info("  Weekly retrain: Sundays at 11:00 PM ET")
    logger.info("  Press Ctrl+C to stop.")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
