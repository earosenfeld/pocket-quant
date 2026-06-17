"""
paper_backfill.py
Loads all output/signals_*.json from 2026-05-01 onward, replays them through
the paper portfolio, and saves the resulting state + dashboard metrics.

Run once (or re-run to rebuild from scratch):
    python paper_backfill.py [--start-date YYYY-MM-DD]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)

OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill paper trading portfolio")
    parser.add_argument("--start-date", default="2026-05-01",
                        help="Earliest signal date to include (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing paper_portfolio.json if present")
    args = parser.parse_args()

    paper_path = OUTPUT_DIR / "paper_portfolio.json"
    if paper_path.exists() and not args.force:
        logging.info("paper_portfolio.json already exists — use --force to overwrite")
        # Still print current NAV so the verify step works
        state = json.loads(paper_path.read_text(encoding="utf-8"))
        from paper_trading import PaperPortfolio, _compute_dashboard_metrics
        portfolio = PaperPortfolio()
        portfolio.from_state(state)
        metrics = _compute_dashboard_metrics(portfolio)
        logging.info("Existing portfolio: NAV=%.2f  cum_return=%.2f%%  n_fills=%d",
                     metrics["nav"], metrics["cumulative_return_pct"],
                     metrics["n_signals_executed"])
        return

    from paper_trading import (
        replay_all_signals, PAPER_PORTFOLIO_PATH, PAPER_DASHBOARD_PATH,
        _compute_dashboard_metrics,
    )

    logging.info("Starting backfill from %s ...", args.start_date)
    portfolio = replay_all_signals(start_date=args.start_date)

    state = portfolio.get_state()
    PAPER_PORTFOLIO_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    logging.info("Saved paper_portfolio.json (%d fills, %d nav snapshots)",
                 len(portfolio.fills), len(portfolio.nav_history))

    metrics = _compute_dashboard_metrics(portfolio)
    PAPER_DASHBOARD_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logging.info("Saved paper_dashboard.json")
    logging.info("cumulative_return_pct = %.4f%%", metrics["cumulative_return_pct"])
    logging.info("n_signals_executed    = %d",     metrics["n_signals_executed"])
    logging.info("max_drawdown          = %.4f%%", metrics["max_drawdown"])
    logging.info("positions_held        = %s",     metrics["positions_held"])


if __name__ == "__main__":
    main()
