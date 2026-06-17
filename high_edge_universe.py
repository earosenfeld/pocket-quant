"""
High-Edge Universe — per-ticker inst_score > 0.03 gate edge measurement.

Extends exp69's 10-ticker analysis to the full universe.yaml watchlist.
Classifies each ticker into TIER_S/A/B/C/D based on W6 holdout performance
and writes actionable recommendations for universe pruning.
"""

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from scipy import stats as scipy_stats

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILINGS_CACHE = OUTPUT_DIR / "exp69_filings_cache.json"
EDGE_TIERS_JSON = OUTPUT_DIR / "ticker_edge_tiers.json"
EDGE_REPORT_MD = OUTPUT_DIR / "high_edge_universe_2026-05-20.md"

W6_START = datetime(2022, 4, 1)
W6_END   = datetime(2025, 4, 1)
INST_GATE = 0.03
HOLD_DAYS = 20
CHANGE_THRESH = 0.05
MIN_GATE_FIRES = 5   # minimum observations for non-TIER_B classification


# ---------------------------------------------------------------------------
# Tier classification
# ---------------------------------------------------------------------------

def classify_tier(n_gate_fires: int, hit_rate: float, vs_spy: float) -> str:
    """
    Classify a ticker's edge tier from W6 holdout metrics.

    TIER_S: hit_rate > 60% AND vs_spy > +1pp AND n >= MIN_GATE_FIRES
    TIER_A: hit_rate 55-60% AND vs_spy > 0 AND n >= MIN_GATE_FIRES
    TIER_B: insufficient sample (n < MIN_GATE_FIRES) OR 50-55% hit
    TIER_C: hit_rate <= 50% with n >= MIN_GATE_FIRES (no edge)
    TIER_D: hit_rate <= 40% AND avg_return < 0 with n >= MIN_GATE_FIRES (harmful)
    """
    if n_gate_fires < MIN_GATE_FIRES:
        return "TIER_B"
    if hit_rate <= 0.40:
        return "TIER_D"   # note: avg_return check happens in caller
    if hit_rate <= 0.50:
        return "TIER_C"
    if hit_rate <= 0.55:
        return "TIER_B"
    if hit_rate <= 0.60 and vs_spy > 0:
        return "TIER_A"
    if hit_rate > 0.60 and vs_spy > 0.01:
        return "TIER_S"
    if hit_rate > 0.55 and vs_spy > 0:
        return "TIER_A"
    return "TIER_B"


def classify_tier_with_return(
    n_gate_fires: int,
    hit_rate: float,
    vs_spy: float,
    avg_return: float,
) -> str:
    """Full classification including avg_return for TIER_D detection."""
    if n_gate_fires < MIN_GATE_FIRES:
        return "TIER_B"
    if hit_rate <= 0.40 and avg_return < 0:
        return "TIER_D"
    if hit_rate <= 0.50:
        return "TIER_C"
    if hit_rate <= 0.55:
        return "TIER_B"
    if hit_rate > 0.60 and vs_spy > 0.01:
        return "TIER_S"
    if hit_rate > 0.55 and vs_spy > 0:
        return "TIER_A"
    return "TIER_B"


# ---------------------------------------------------------------------------
# Universe loading
# ---------------------------------------------------------------------------

def load_full_universe() -> list[str]:
    """
    Load all unique tradeable tickers from universe.yaml (accounts + watchlist).
    Excludes CVR/CUSIP formats, ETFs, and benchmark instruments.
    """
    cfg_path = Path(__file__).parent / "universe.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tickers: set[str] = set()

    # Account tickers
    for acct in cfg.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            tickers.add(t)

    # Watchlist (ML universe)
    for t in cfg.get("watchlist", []):
        tickers.add(t)

    # Filter out non-equity / benchmark / ETF instruments
    _skip = {
        "^VIX", "^TNX", "^IRX", "^GSPC", "GLD", "UUP", "XLK", "XLF", "XLE",
        "ARKK", "QQQ", "VGT", "SCHG", "VOO", "VTI", "SCHD", "BND", "EEM",
        "PRVMF", "BF-B",
    }
    _skip_patterns = ("^", "CVR")

    result = []
    for t in sorted(tickers):
        if t in _skip:
            continue
        if any(t.startswith(p) for p in _skip_patterns):
            continue
        if len(t) > 8:   # CUSIP-like
            continue
        result.append(t)

    logger.info("Full universe: %d tickers", len(result))
    return result


# ---------------------------------------------------------------------------
# inst_score reconstruction (reuses exp69 filings cache)
# ---------------------------------------------------------------------------

def _compute_period_scores(all_data: dict) -> dict[str, dict[str, float]]:
    """
    Reconstruct historical inst_scores from cached 13F filings.
    Returns {visibility_date_str: {ticker: inst_score}}.
    """
    from sec_monitor import INSTITUTION_WEIGHTS, _match_ticker

    _dir_score = {"NEW": 1.0, "INCREASED": 0.5, "DECREASED": -0.5, "EXITED": -1.0}
    period_scores: dict[str, dict[str, float]] = {}

    for inst_name, inst_data in all_data.items():
        name_lower = inst_name.lower()
        weight = next(
            (w for key, w in INSTITUTION_WEIGHTS.items() if key in name_lower),
            0.02,
        )
        if weight == 0.0:
            continue

        filings = inst_data["filings"]
        for i in range(len(filings) - 1):
            curr_f = filings[i]
            prev_f = filings[i + 1]

            period = curr_f["period"]
            try:
                period_d = datetime.strptime(period, "%Y-%m-%d")
            except ValueError:
                continue

            visible = period_d + timedelta(days=45)
            if visible < W6_START or visible > W6_END:
                continue

            vis_str = visible.strftime("%Y-%m-%d")

            prev_map = {
                h.get("nameOfIssuer", ""): int(h.get("value", 0))
                for h in prev_f["holdings"]
            }
            curr_map = {
                h.get("nameOfIssuer", ""): int(h.get("value", 0))
                for h in curr_f["holdings"]
            }

            if vis_str not in period_scores:
                period_scores[vis_str] = {}

            all_names = set(curr_map) | set(prev_map)
            for name_field in all_names:
                curr_val = curr_map.get(name_field, 0)
                prev_val = prev_map.get(name_field, 0)
                if curr_val == 0 and prev_val == 0:
                    continue

                if prev_val == 0 and curr_val > 0:
                    direction = "NEW"
                elif curr_val == 0 and prev_val > 0:
                    direction = "EXITED"
                else:
                    pct = (curr_val - prev_val) / prev_val if prev_val > 0 else 0.0
                    if pct >= CHANGE_THRESH:
                        direction = "INCREASED"
                    elif pct <= -CHANGE_THRESH:
                        direction = "DECREASED"
                    else:
                        continue

                ticker = _match_ticker(name_field)
                if not ticker:
                    continue

                d = _dir_score.get(direction, 0.0)
                period_scores[vis_str][ticker] = (
                    period_scores[vis_str].get(ticker, 0.0) + weight * d
                )

    for vis_str in period_scores:
        for tk in period_scores[vis_str]:
            period_scores[vis_str][tk] = round(
                max(-1.0, min(1.0, period_scores[vis_str][tk])), 4
            )

    logger.info(
        "Period scores: %d visibility dates, %d ticker-date pairs",
        len(period_scores),
        sum(len(v) for v in period_scores.values()),
    )
    return period_scores


def _measure_returns(
    period_scores: dict[str, dict[str, float]],
    universe: list[str],
) -> list[dict]:
    """Measure 20d forward returns for each (visibility_date, ticker) pair."""
    from data_pipeline import fetch_ohlcv

    records = []
    spy_cache: dict[str, Optional[object]] = {}
    sorted_dates = sorted(period_scores)

    logger.info(
        "Measuring 20d forward returns for %d dates × %d tickers…",
        len(sorted_dates), len(universe),
    )

    for vis_str in sorted_dates:
        ticker_scores = period_scores[vis_str]

        if vis_str not in spy_cache:
            end_str = (
                datetime.strptime(vis_str, "%Y-%m-%d") + timedelta(days=60)
            ).strftime("%Y-%m-%d")
            spy_df = fetch_ohlcv("SPY", vis_str, end_str)
            if spy_df is not None and not spy_df.empty and len(spy_df) >= HOLD_DAYS + 1:
                spy_cache[vis_str] = spy_df["Close"].squeeze().reset_index(drop=True)
            else:
                spy_cache[vis_str] = None

        spy_close = spy_cache[vis_str]
        if spy_close is None:
            continue

        spy_ret = (
            float(spy_close.iloc[HOLD_DAYS]) / float(spy_close.iloc[0]) - 1
            if len(spy_close) > HOLD_DAYS else None
        )

        end_str = (
            datetime.strptime(vis_str, "%Y-%m-%d") + timedelta(days=60)
        ).strftime("%Y-%m-%d")

        for ticker in universe:
            inst_score = ticker_scores.get(ticker, 0.0)
            try:
                df = fetch_ohlcv(ticker, vis_str, end_str)
                if df is None or df.empty or len(df) < HOLD_DAYS + 1:
                    continue
                close = df["Close"].squeeze().reset_index(drop=True)
                entry = float(close.iloc[0])
                ret_20d = float(close.iloc[HOLD_DAYS]) / entry - 1

                records.append({
                    "date":       vis_str,
                    "ticker":     ticker,
                    "inst_score": inst_score,
                    "above_gate": inst_score > INST_GATE,
                    "ret_20d":    ret_20d,
                    "spy_20d":    spy_ret,
                })
            except Exception as e:
                logger.debug("Error fetching %s @ %s: %s", ticker, vis_str, e)

    logger.info("Records collected: %d", len(records))
    return records


# ---------------------------------------------------------------------------
# Per-ticker edge analysis
# ---------------------------------------------------------------------------

def compute_per_ticker_edge(records: list[dict]) -> list[dict]:
    """
    For each ticker, compute edge metrics for the gate-fires group (inst_score > 0.03).
    Returns list of per-ticker result dicts.
    """
    df = pd.DataFrame(records)
    if df.empty:
        return []

    results = []
    for ticker, grp in df.groupby("ticker"):
        above = grp[grp["above_gate"] == True]
        below = grp[grp["above_gate"] == False]

        n_total = len(grp)
        n_above = len(above)
        n_below = len(below)

        if n_above == 0:
            results.append({
                "ticker": ticker,
                "n_total": n_total,
                "n_gate_fires": 0,
                "hit_rate": None,
                "avg_return": None,
                "vs_spy": None,
                "p_value": None,
                "tier": "TIER_B",
                "note": "gate never fired",
            })
            continue

        hit_rate = float((above["ret_20d"] > 0).mean())
        avg_return = float(above["ret_20d"].mean())

        # vs SPY excess return
        valid_spy = above.dropna(subset=["spy_20d"])
        vs_spy = float((above["ret_20d"] - above["spy_20d"]).mean()) if not valid_spy.empty else 0.0

        # Binomial test vs 50%
        n_hits = int((above["ret_20d"] > 0).sum())
        binom = scipy_stats.binomtest(n_hits, n=n_above, p=0.5, alternative="greater")
        p_value = float(binom.pvalue)

        tier = classify_tier_with_return(n_above, hit_rate, vs_spy, avg_return)

        # Also compute below-gate stats for context
        below_hit = float((below["ret_20d"] > 0).mean()) if n_below > 0 else None

        results.append({
            "ticker":       ticker,
            "n_total":      n_total,
            "n_gate_fires": n_above,
            "n_below_gate": n_below,
            "hit_rate":     round(hit_rate, 4),
            "avg_return":   round(avg_return * 100, 2),   # percent
            "vs_spy":       round(vs_spy * 100, 2),        # percent
            "below_hit_rate": round(below_hit, 4) if below_hit is not None else None,
            "p_value":      round(p_value, 4),
            "tier":         tier,
        })

    results.sort(key=lambda r: (
        {"TIER_S": 0, "TIER_A": 1, "TIER_B": 2, "TIER_C": 3, "TIER_D": 4}.get(r["tier"], 5),
        -(r["hit_rate"] or 0),
    ))
    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _tier_emoji(tier: str) -> str:
    return {"TIER_S": "🟢", "TIER_A": "🔵", "TIER_B": "⚪", "TIER_C": "🟡", "TIER_D": "🔴"}.get(tier, "—")


def write_markdown_report(results: list[dict]) -> None:
    tier_s = [r for r in results if r["tier"] == "TIER_S"]
    tier_a = [r for r in results if r["tier"] == "TIER_A"]
    tier_b = [r for r in results if r["tier"] == "TIER_B"]
    tier_c = [r for r in results if r["tier"] == "TIER_C"]
    tier_d = [r for r in results if r["tier"] == "TIER_D"]

    # Profit impact estimate for TIER_D: sum of avg_return × n_gate_fires (as position-months)
    tier_d_impact = sum(
        r["avg_return"] * r["n_gate_fires"]
        for r in tier_d
        if r["avg_return"] is not None and r["n_gate_fires"] is not None
    )

    lines = [
        "# High-Edge Universe Analysis — 2026-05-20",
        "",
        "_Generated by high_edge_universe.py_",
        "",
        "## Overview",
        "",
        "Extends exp69's 10-ticker analysis to the full universe.yaml watchlist (~100 tickers).",
        "For each ticker we measure W6 holdout (2022-04-01 → 2025-04-01) performance when inst_score > 0.03.",
        "",
        "| Tier | Criteria | Count |",
        "|------|----------|-------|",
        f"| 🟢 TIER_S (high-edge) | hit_rate > 60% AND vs_SPY > +1pp AND n ≥ 5 | {len(tier_s)} |",
        f"| 🔵 TIER_A (good edge) | hit_rate 55-60% AND vs_SPY > 0 AND n ≥ 5 | {len(tier_a)} |",
        f"| ⚪ TIER_B (marginal / insufficient) | hit_rate 50-55% OR n < 5 | {len(tier_b)} |",
        f"| 🟡 TIER_C (no edge) | hit_rate ≤ 50%, n ≥ 5 | {len(tier_c)} |",
        f"| 🔴 TIER_D (loser — remove) | hit_rate ≤ 40% AND avg_return < 0, n ≥ 5 | {len(tier_d)} |",
        "",
        "---",
        "",
        "## Full Tier Rankings",
        "",
        "| Tier | Ticker | n_gate_fires | Hit Rate | Avg Return | vs SPY | p-value |",
        "|------|--------|-------------|----------|------------|--------|---------|",
    ]

    for r in results:
        emoji = _tier_emoji(r["tier"])
        hit = f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—"
        ret = f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—"
        spy = f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "—"
        pv  = f"{r['p_value']:.3f}" if r["p_value"] is not None else "—"
        lines.append(
            f"| {emoji} {r['tier']} | {r['ticker']} | {r['n_gate_fires']} "
            f"| {hit} | {ret} | {spy} | {pv} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Top 5 Tickers to LEAN INTO (TIER_S + TIER_A)",
        "",
    ]

    top5 = (tier_s + tier_a)[:5]
    for i, r in enumerate(top5, 1):
        emoji = _tier_emoji(r["tier"])
        hit = f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—"
        ret = f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—"
        spy = f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "—"
        lines.append(
            f"{i}. **{r['ticker']}** {emoji} — "
            f"hit rate {hit}, avg return {ret}, vs SPY {spy} "
            f"(n={r['n_gate_fires']})"
        )

    lines += [
        "",
        "---",
        "",
        "## Tickers to REMOVE from Active BUY Universe (TIER_C + TIER_D)",
        "",
        "These tickers drag down aggregate edge when inst_score > 0.03 fires.",
        "",
    ]

    remove = tier_c + tier_d
    if remove:
        for r in remove:
            emoji = _tier_emoji(r["tier"])
            hit = f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "—"
            ret = f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "—"
            lines.append(
                f"- **{r['ticker']}** {emoji} {r['tier']} — "
                f"hit rate {hit}, avg return {ret} (n={r['n_gate_fires']})"
            )
    else:
        lines.append("_No tickers meet removal criteria with n ≥ 5._")

    lines += [
        "",
        "---",
        "",
        "## Estimated Profit Impact of Removing TIER_D Tickers",
        "",
    ]

    if tier_d:
        lines.append(
            f"TIER_D tickers aggregate negative return impact: "
            f"**{tier_d_impact:+.1f} return-points** (sum of avg_return × n_gate_fires)."
        )
        lines.append("")
        lines.append("Per-ticker breakdown:")
        for r in tier_d:
            impact = r["avg_return"] * r["n_gate_fires"] if r["avg_return"] and r["n_gate_fires"] else 0
            lines.append(
                f"- **{r['ticker']}**: avg {r['avg_return']:+.1f}% × {r['n_gate_fires']} fires "
                f"= {impact:+.1f} cumulative drag"
            )
    else:
        lines.append("_No TIER_D tickers identified._")

    lines += [
        "",
        "---",
        "",
        "## Recommended universe.yaml Watchlist Modifications",
        "",
        "**PROPOSAL ONLY — Do NOT edit universe.yaml until the operator reviews.**",
        "",
    ]

    if tier_d:
        remove_list = ", ".join(f"`{r['ticker']}`" for r in tier_d)
        lines += [
            f"**Remove from active BUY consideration (TIER_D):** {remove_list}",
            "",
            "These tickers have demonstrated systematic negative edge (hit ≤ 40%, avg return < 0).",
            "They should remain in watchlist for SELL monitoring but not receive BUY signals.",
        ]
    if tier_c:
        deprioritize = ", ".join(f"`{r['ticker']}`" for r in tier_c)
        lines += [
            "",
            f"**Deprioritize (TIER_C — no edge):** {deprioritize}",
            "",
            "These tickers show no predictive edge from inst_score > 0.03. Consider raising",
            "inst_score threshold to > 0.06 for these tickers before BUY signal emission.",
        ]
    if tier_s:
        promote = ", ".join(f"`{r['ticker']}`" for r in tier_s)
        lines += [
            "",
            f"**Prioritize in deployment_plan.py allocation (TIER_S):** {promote}",
            "",
            "When the inst_score gate fires for these tickers, consider allocating at 1.25x",
            "the normal position size (capped at strategy position_caps).",
        ]

    lines += ["", "---", ""]

    EDGE_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Written report → %s", EDGE_REPORT_MD)


def write_json_output(results: list[dict]) -> None:
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "holdout_window": "2022-04-01 to 2025-04-01",
        "gate": "inst_score > 0.03",
        "horizon_days": HOLD_DAYS,
        "min_gate_fires": MIN_GATE_FIRES,
        "tier_counts": {
            t: sum(1 for r in results if r["tier"] == t)
            for t in ["TIER_S", "TIER_A", "TIER_B", "TIER_C", "TIER_D"]
        },
        "tickers": results,
    }
    EDGE_TIERS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Written JSON → %s", EDGE_TIERS_JSON)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_high_edge_analysis(universe: Optional[list[str]] = None) -> list[dict]:
    """
    Full pipeline: load filings → reconstruct scores → measure returns → classify.
    Returns list of per-ticker result dicts.
    """
    if universe is None:
        universe = load_full_universe()

    # Load 13F filings from exp69 cache (pre-built)
    if not FILINGS_CACHE.exists():
        raise FileNotFoundError(
            f"Filings cache not found: {FILINGS_CACHE}\n"
            "Run exp69_inst_score_edge.py first to build the cache."
        )

    with open(FILINGS_CACHE, encoding="utf-8") as f:
        all_data = json.load(f)

    period_scores = _compute_period_scores(all_data)
    records = _measure_returns(period_scores, universe)

    if not records:
        logger.warning("No records collected — check filings cache or universe tickers.")
        return []

    results = compute_per_ticker_edge(records)
    write_json_output(results)
    write_markdown_report(results)

    tier_s = [r for r in results if r["tier"] == "TIER_S"]
    tier_d = [r for r in results if r["tier"] == "TIER_D"]

    logger.info(
        "TIER_S (%d): %s",
        len(tier_s),
        ", ".join(r["ticker"] for r in tier_s),
    )
    logger.info(
        "TIER_D (%d): %s",
        len(tier_d),
        ", ".join(r["ticker"] for r in tier_d),
    )

    return results


if __name__ == "__main__":
    results = run_high_edge_analysis()
    print(f"\n=== HIGH-EDGE UNIVERSE RESULTS ===")
    print(f"{'Tier':<10} {'Ticker':<8} {'n':>4} {'HitRate':>8} {'AvgRet':>8} {'vsSPY':>8}")
    print("-" * 55)
    for r in results:
        hit = f"{r['hit_rate']*100:.1f}%" if r["hit_rate"] is not None else "  —  "
        ret = f"{r['avg_return']:+.1f}%" if r["avg_return"] is not None else "  —  "
        spy = f"{r['vs_spy']:+.1f}pp" if r["vs_spy"] is not None else "  —  "
        print(f"{r['tier']:<10} {r['ticker']:<8} {r['n_gate_fires']:>4} {hit:>8} {ret:>8} {spy:>8}")
