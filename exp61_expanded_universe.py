"""
Exp61 — Expanded universe pooled model: 40 → 100+ tickers.

Exp47 used the full 40-ticker watchlist and got W6 BUY@0.55=57.0%. Adding
60+ diverse S&P 500 tickers (Healthcare, Consumer Staples, Industrials, Energy,
Utilities) should give the pooled model more cross-sectional training rows and
better sector diversity. Hypothesis: more diverse training data → better
generalization.

Differences from exp47:
- universe.yaml now includes top-level `watchlist:` with 66 new tickers.
- load_watchlist_tickers() reads both accounts + top-level watchlist.
- Expected pool: ~106 tickers → ~3x more rows than exp47.

SHIP threshold: W6 BUY@0.55 > 58% (closing in on per-ticker champion 58.9%).

Usage:
    .venv/Scripts/python.exe exp61_expanded_universe.py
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
)
from data_pipeline import build_feature_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXP61_WINDOWS = [
    ("W5", "2020-04-01", "2023-04-01"),
    ("W6", "2022-04-01", "2025-04-01"),
]

# Baselines
EXP47_W6_HIT55 = 0.570   # 40-ticker pooled
EXP41_W6_HIT55 = 0.589   # per-ticker champion
SHIP_THRESHOLD = 0.58


def _verdict(w6_res: dict) -> tuple[str, str]:
    hit55 = w6_res.get("buy_hit_rate_055", float("nan"))
    hit50 = w6_res.get("buy_hit_rate_050", float("nan"))
    if not np.isnan(hit55) and hit55 >= SHIP_THRESHOLD:
        return "SHIP", (
            f"W6 BUY@0.55 = {hit55:.3f} — clears {SHIP_THRESHOLD:.0%} SHIP bar "
            f"(delta vs exp47: {hit55 - EXP47_W6_HIT55:+.3f})."
        )
    if not np.isnan(hit50) and hit50 >= 0.52:
        return "PARK", (
            f"W6 BUY@0.50 = {hit50:.3f} (>=52%) but @0.55 = {hit55:.3f} — "
            f"beats exp47 in recall but misses {SHIP_THRESHOLD:.0%} SHIP bar."
        )
    return "NO-SHIP", (
        f"W6 BUY@0.55 = {hit55:.3f} (delta vs exp47: {hit55 - EXP47_W6_HIT55:+.3f}). "
        "Expanded universe provides no material BUY precision lift."
    )


def _write_findings(results: dict[str, dict], tickers_used: list[str], n_candidates: int) -> None:
    w5 = results.get("W5", {})
    w6 = results.get("W6", {})
    verdict, rationale = _verdict(w6)

    def fmt_row(wname: str, wres: dict) -> str:
        if not wres:
            return f"| {wname} | — | — | — | — | — | — | — |"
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
        "# Exp61 — Expanded Universe Pooled Model (40 → 100+ tickers)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        "## Setup",
        "",
        f"- Candidate tickers: {n_candidates} (from accounts + new watchlist section).",
        f"- Successfully loaded: {len(tickers_used)} tickers.",
        "- New sectors added: Healthcare, Consumer Staples, Industrials, Energy, Utilities.",
        "- Same horizon=20d, same HGBM architecture as exp47.",
        "- Same scale-free feature allowlist (no absolute-level leakage).",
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
        "| Model | W6 holdout AUC | W6 BUY@0.50 | W6 BUY@0.55 |",
        "|---|---|---|---|",
        "| Per-ticker 5d baseline | ~0.536 | 0.477 | — |",
        "| Exp41: per-ticker 20d | 0.590 | 0.536 | **0.589** |",
        "| Exp44: pooled 20d (14-tk) | 0.549 | 0.520 | 0.537 |",
        "| Exp47: pooled 20d (40-tk) | — | — | 0.570 |",
        f"| **Exp61: pooled 20d ({len(tickers_used)}-tk)** | **{w6.get('w6_test_auc', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_050', float('nan')):.3f}**"
        f" | **{w6.get('buy_hit_rate_055', float('nan')):.3f}** |",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {rationale}",
        "",
        "## Notes",
        "",
        "- W5 (2020-04 → 2023-04): COVID recovery + rate-shock regimes.",
        "- W6 (2022-04 → 2025-04): primary evaluation window (post-rate-hike bull).",
        f"- SHIP threshold: W6 BUY@0.55 > {SHIP_THRESHOLD:.0%} (vs exp47's 57.0%, closing in on 58.9% per-ticker champion).",
        "- New tickers validated: yfinance ≥500 rows, starts ≤2015.",
        "- 3 candidates dropped (K, IR, HES failed yfinance validation).",
        f"- Tickers used: {', '.join(tickers_used)}",
    ]

    out_path = "output/exp61_findings.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Wrote %s (verdict: %s)", out_path, verdict)


def main() -> None:
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    logger.info("Exp61: full expanded universe — %d candidate tickers", len(tickers))
    n_candidates = len(tickers)

    feature_fn_20d = partial(build_feature_matrix, horizon=20)

    logger.info("Exp61: fetching pooled frame %s -> %s (horizon=20d)", start, end)
    pooled = pool_tickers(tickers, start, end, feature_fn=feature_fn_20d)
    tickers_used = sorted(pooled["Ticker"].unique().tolist())
    logger.info(
        "Pooled frame: %d rows, %d tickers (skipped %d that failed)",
        len(pooled), len(tickers_used), len(tickers) - len(tickers_used),
    )

    results: dict[str, dict] = {}
    for window_name, test_start, test_end in EXP61_WINDOWS:
        logger.info(
            "Exp61: training model for %s (test %s -> %s)", window_name, test_start, test_end
        )
        res = train_pooled_model(pooled, test_start=test_start, test_end=test_end)
        results[window_name] = res
        logger.info(
            "Exp61 %s — CV AUC %.4f +/- %.4f | holdout AUC %.4f | BUY@0.50 %.4f"
            " | BUY@0.55 %.4f | n_train=%d | n_tickers=%d",
            window_name,
            res["cv_auc_mean"],
            res["cv_auc_std"],
            res["w6_test_auc"],
            res["buy_hit_rate_050"],
            res["buy_hit_rate_055"],
            res["n_train_rows"],
            res["n_tickers"],
        )

    _write_findings(results, tickers_used, n_candidates)

    json_results = {}
    for wname, wres in results.items():
        row = {k: v for k, v in wres.items() if k not in ("model", "scaler", "ticker_mapping")}
        json_results[wname] = row
    out_json = "output/exp61_results.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(json_results, fh, indent=2)
    logger.info("Wrote %s", out_json)

    w6 = results.get("W6", {})
    verdict, _ = _verdict(w6)
    print(f"\nExp61 VERDICT: {verdict}")
    print(f"  W5 BUY@0.55={results.get('W5', {}).get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 BUY@0.55={w6.get('buy_hit_rate_055', float('nan')):.4f}")
    print(f"  W6 holdout AUC={w6.get('w6_test_auc', float('nan')):.4f}")
    print(f"  Total rows pooled: {len(pooled):,}")
    print(f"  Tickers used: {len(tickers_used)} / {n_candidates} candidates")
    print(f"  Delta vs exp47: {w6.get('buy_hit_rate_055', float('nan')) - EXP47_W6_HIT55:+.4f}")
    print(f"  Delta vs exp41 (per-ticker champion): {w6.get('buy_hit_rate_055', float('nan')) - EXP41_W6_HIT55:+.4f}")


if __name__ == "__main__":
    main()
