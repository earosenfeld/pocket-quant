"""
Exp47 — Full 40-ticker pooled 20d model.

Exp44 used only 14 tickers in the pooled model and got BUY@0.55=53.7%. The
full watchlist has ~40 tickers — 3x more training data for the cross-sectional
model.  Hypothesis: the extra cross-sectional diversity further raises AUC and
BUY precision without adding same-ticker lookahead.

Differences from exp44:
- Ticker universe: full load_watchlist_tickers() (~40) vs EXP44_TICKERS (14).
- Same horizon=20, same W5/W6 windows, same HGBM architecture.

SHIP threshold: W6 BUY@0.55 > 55%.

Usage:
    .venv/Scripts/python.exe exp47_full_universe_pool.py
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import logging
from datetime import datetime, timedelta
from functools import partial

import numpy as np

from pooled_model import (
    TRAIN_LOOKBACK_YEARS,
    load_watchlist_tickers,
    pool_tickers,
    train_pooled_model,
    buy_hit_rate,
)
from data_pipeline import build_feature_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Walk-forward windows: (name, test_start, test_end)
EXP47_WINDOWS = [
    ("W5", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

# Exp44 baseline for comparison (14-ticker pooled 20d)
EXP44_W5_HIT55 = 0.533
EXP44_W6_HIT55 = 0.537
# Exp41 per-ticker 20d (the best prior model)
EXP41_W6_HIT55 = 0.589


def _verdict(w6_res: dict) -> tuple[str, str]:
    hit55 = w6_res["buy_hit_rate_055"]
    hit50 = w6_res["buy_hit_rate_050"]
    if not np.isnan(hit55) and hit55 >= 0.55:
        return "SHIP", (
            f"W6 BUY hit rate @0.55 = {hit55:.3f} — clears the 55%+ SHIP bar. "
            "Full 40-ticker pool delivers actionable lift over the 14-ticker exp44."
        )
    if not np.isnan(hit50) and hit50 >= 0.52:
        return "PARK", (
            f"W6 BUY hit rate @0.50 = {hit50:.3f} (>=52%) but @0.55 = {hit55:.3f} — "
            "beats per-ticker baseline but misses the 55% SHIP threshold."
        )
    return "NO-SHIP", (
        f"W6 BUY hit rate @0.50 = {hit50:.3f} — below 52% threshold. "
        "Full universe pooling provides no material lift over exp44."
    )


def _write_findings(results: dict[str, dict], tickers_used: list[str]) -> None:
    w5 = results.get("W5", {})
    w6 = results.get("W6", {})
    verdict, rationale = _verdict(w6)

    def fmt_row(wname: str, wres: dict) -> str:
        if not wres:
            return f"| {wname} | — | — | — | — | — |"
        return (
            f"| {wname}"
            f" | {wres['cv_auc_mean']:.3f} +/- {wres['cv_auc_std']:.3f}"
            f" | {wres['w6_test_auc']:.3f}"
            f" | {wres['buy_hit_rate_050']:.3f}"
            f" | {wres['buy_hit_rate_055']:.3f}"
            f" | {wres['test_base_rate']:.3f}"
            f" | {wres['n_train_rows']:,}"
            f" | {wres['n_tickers']} |"
        )

    lines = [
        "# Exp47 — Full 40-Ticker Pooled 20d Model",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        "## Setup",
        "",
        "- Full watchlist universe (~40 tickers) vs exp44's 14-ticker subset.",
        "- Hypothesis: 3x more cross-sectional diversity raises AUC and BUY precision.",
        "- Single `HistGradientBoostingClassifier` on pooled 40-ticker frame, horizon=20d.",
        "- Same scale-free feature allowlist as exp39/exp44.",
        "- Tickers that fail yfinance are skipped (pool_tickers warning, not abort).",
        f"- Successfully loaded tickers ({len(tickers_used)}): {', '.join(tickers_used)}",
        "- CV: PurgedTimeSeriesSplit(n_splits=5, embargo=20) on training portion.",
        "",
        "## Results",
        "",
        "| Window | CV AUC | Holdout AUC | BUY hit @0.50 | BUY hit @0.55 | base rate | n_train_rows | n_tickers |",
        "|---|---|---|---|---|---|---|---|",
        fmt_row("W5", w5),
        fmt_row("W6", w6),
        "",
        "## Comparison vs prior experiments",
        "",
        "| Model | W6 holdout AUC | W6 BUY hit @0.50 | W6 BUY hit @0.55 |",
        "|---|---|---|---|",
        "| Per-ticker 5d baseline | ~0.536 | 0.477 | — |",
        "| Exp39: pooled 5d (40-tk) | 0.522 | 0.518 | 0.525 |",
        "| Exp41: per-ticker 20d | 0.590 | 0.536 | **0.589** |",
        "| Exp44: pooled 20d (14-tk) | 0.549 | 0.520 | 0.537 |",
        f"| **Exp47: pooled 20d (40-tk)** | **{w6.get('w6_test_auc', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_050', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_055', float('nan')):.3f}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- W5 (2020-04 -> 2023-04): COVID recovery + rate-shock regimes.",
        "- W6 (2022-04 -> 2025-04): primary evaluation window (post-rate-hike bull).",
        "- SHIP threshold: W6 BUY@0.55 > 55%.",
        "- ETFs (QQQ, VGT, SCHG, VOO, VTI, SCHD, BND, EEM, ARKK) included in pool;",
        "  they have lower volatility and different regime sensitivity — may dilute",
        "  or enrich the cross-sectional signal depending on feature distribution.",
    ]

    out_path = "output/exp47_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def main() -> None:
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    logger.info("Exp47: loading full watchlist — %d tickers total", len(tickers))
    logger.info("Tickers: %s", ", ".join(tickers))

    # horizon=20 baked in via partial — no signature changes to pool_tickers.
    feature_fn_20d = partial(build_feature_matrix, horizon=20)

    logger.info("Exp47: fetching pooled frame %s -> %s (horizon=20d)", start, end)
    pooled = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    tickers_used = sorted(pooled["Ticker"].unique().tolist())
    logger.info(
        "Pooled frame: %d rows, %d tickers (skipped %d that failed)",
        len(pooled), len(tickers_used), len(tickers) - len(tickers_used),
    )

    results: dict[str, dict] = {}
    for window_name, test_start, test_end in EXP47_WINDOWS:
        logger.info(
            "Exp47: training model for %s (test %s -> %s)", window_name, test_start, test_end
        )
        res = train_pooled_model(pooled, test_start=test_start, test_end=test_end)
        results[window_name] = res
        logger.info(
            "Exp47 %s — CV AUC %.4f +/- %.4f | holdout AUC %.4f | BUY @0.50 %.4f"
            " | BUY @0.55 %.4f | n_train=%d | n_tickers=%d",
            window_name,
            res["cv_auc_mean"],
            res["cv_auc_std"],
            res["w6_test_auc"],
            res["buy_hit_rate_050"],
            res["buy_hit_rate_055"],
            res["n_train_rows"],
            res["n_tickers"],
        )

    _write_findings(results, tickers_used)

    # Save JSON results (strip non-serialisable model/scaler objects).
    json_results = {}
    for wname, wres in results.items():
        row = {k: v for k, v in wres.items() if k not in ("model", "scaler", "ticker_mapping")}
        json_results[wname] = row
    out_json = "output/exp47_results.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(json_results, fh, indent=2)
    logger.info("Wrote %s", out_json)

    w6 = results.get("W6", {})
    verdict, _ = _verdict(w6)
    print(f"\nExp47 VERDICT: {verdict}")
    print(f"  W5 BUY@0.55={results.get('W5', {}).get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 BUY@0.55={w6.get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 holdout AUC={w6.get('w6_test_auc', float('nan')):.4f}")
    print(f"  Total rows pooled: {len(pooled):,}")
    print(f"  Tickers used: {len(tickers_used)}")


if __name__ == "__main__":
    main()
