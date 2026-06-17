"""
Exp42 — Pooled model + signal feature enrichment + target encoding.

Combines exp39 (pooled cross-sectional model) and exp40 (signal enrichment):
- inst_score varies cross-sectionally in the pooled model (unlike per-ticker).
- Label-encoded ticker_id replaced by target encoding (mean forward-Sharpe
  rate per ticker, smoothed, computed on training data only).

CLI:
    python exp42_pooled_enriched.py          # full run
    python exp42_pooled_enriched.py --quick  # 8-ticker smoke run

Writes output/exp42_findings.md.
"""
from __future__ import annotations

import argparse
import logging

from pooled_model import run_experiment_42


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp42 pooled model + enrichment + target encoding")
    parser.add_argument("--quick", action="store_true", help="8-ticker smoke run")
    args = parser.parse_args()
    run_experiment_42(quick=args.quick)


if __name__ == "__main__":
    main()
