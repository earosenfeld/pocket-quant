"""
Exp69 — Validate the production inst_score > 0.03 BUY gate on W6 holdout.

We've spent 22 ML experiments measuring ml_prob > 0.55, which is NOT the
live production BUY gate since exp8/exp11 (2026-05-13). The actual gate is
inst_score > 0.03 — a ticker-level 13F institutional sentiment score.

This script reconstructs historical inst_scores from SEC EDGAR 13F filings
and tests whether inst_score > 0.03 predicts positive 5d/20d forward returns
on the W6 holdout period (2022-04-01 → 2025-04-01).
"""

import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILINGS_CACHE = OUTPUT_DIR / "exp69_filings_cache.json"
RESULTS_CACHE = OUTPUT_DIR / "exp69_results.json"

W6_START = datetime(2022, 4, 1)
W6_END   = datetime(2025, 4, 1)
INST_GATE     = 0.03
HOLD_SHORT    = 5
HOLD_LONG     = 20
CHANGE_THRESH = 0.05   # ≥5% value change counts as INCREASED/DECREASED

W6_TICKERS = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN",
    "META", "TSLA", "AMD", "NFLX", "JPM",
]

# Additional large-caps likely to appear in institutional 13Fs
EXTENDED_TICKERS = W6_TICKERS + [
    "BRK-B", "V", "MA", "UNH", "LLY", "XOM", "COST", "WMT",
    "HD", "BAC", "PG", "ABBV", "MRK", "AVGO", "ORCL",
    "CRM", "QCOM", "CVX", "JNJ", "GE",
]


# ---------------------------------------------------------------------------
# Phase 1 — Load config
# ---------------------------------------------------------------------------

def load_config() -> tuple[list[dict], list[dict]]:
    with open(Path(__file__).parent / "universe.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("institutional_monitors", [])


# ---------------------------------------------------------------------------
# Phase 2 — Fetch & cache 13F filings
# ---------------------------------------------------------------------------

def _fetch_all_filings(institutions: list[dict]) -> dict:
    """
    Fetch up to 40 quarters of 13F holdings for every institution.
    Caches to output/exp69_filings_cache.json to avoid repeated EDGAR calls.
    """
    if FILINGS_CACHE.exists():
        logger.info("Loading filings from cache %s", FILINGS_CACHE)
        with open(FILINGS_CACHE) as f:
            return json.load(f)

    from sec_monitor import get_latest_13f_filings, _fetch_holdings

    all_data: dict = {}
    for inst in institutions:
        name = inst["name"]
        cik  = str(inst["cik"])
        logger.info("Fetching 13F filings for %s (CIK %s)…", name, cik)
        filings = get_latest_13f_filings(cik, n=40)

        inst_filings = []
        for fi in filings:
            period = fi.get("period", "")
            if not period:
                continue
            holdings = _fetch_holdings(cik, fi)
            time.sleep(0.6)          # EDGAR rate limit
            if holdings:
                inst_filings.append({
                    "period":   period,
                    "date":     fi.get("date", ""),
                    "holdings": holdings,
                })
                logger.info("  %s %s: %d positions", name, period, len(holdings))

        all_data[name] = {"cik": cik, "filings": inst_filings}
        time.sleep(1.5)              # pause between institutions

    with open(FILINGS_CACHE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    logger.info("Saved filings cache → %s", FILINGS_CACHE)
    return all_data


# ---------------------------------------------------------------------------
# Phase 3 — Reconstruct inst_score per (visibility_date, ticker)
# ---------------------------------------------------------------------------

def _compute_period_scores(all_data: dict) -> dict[str, dict[str, float]]:
    """
    For each quarterly filing pair, compute ticker-level inst_scores at the
    visibility date (quarter-end + 45 d), using the same weight/direction
    logic as production get_institutional_ticker_sentiment().

    Returns: {visibility_date_str: {ticker: inst_score}}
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
            continue   # Third Point has 0 weight — skip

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

            # Evaluate every name that appears in either filing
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
                        continue  # noise

                ticker = _match_ticker(name_field)
                if not ticker:
                    continue

                d = _dir_score.get(direction, 0.0)
                period_scores[vis_str][ticker] = (
                    period_scores[vis_str].get(ticker, 0.0) + weight * d
                )

    # Clamp to [-1, 1]
    for vis_str in period_scores:
        for tk in period_scores[vis_str]:
            period_scores[vis_str][tk] = round(
                max(-1.0, min(1.0, period_scores[vis_str][tk])), 4
            )

    n_dates  = len(period_scores)
    n_tickers = sum(len(v) for v in period_scores.values())
    logger.info("Period scores: %d visibility dates, %d ticker-date pairs", n_dates, n_tickers)
    return period_scores


# ---------------------------------------------------------------------------
# Phase 4 — Measure forward returns
# ---------------------------------------------------------------------------

def _measure_returns(
    period_scores: dict[str, dict[str, float]],
    universe: list[str],
) -> list[dict]:
    """
    For each (visibility_date, ticker) pair in universe, measure 5d and 20d
    forward returns.  Returns a flat list of observation dicts.
    """
    from data_pipeline import fetch_ohlcv

    records = []

    # Pre-fetch SPY for each date (reuse across tickers)
    spy_cache: dict[str, Optional[pd.Series]] = {}

    sorted_dates = sorted(period_scores)
    logger.info("Measuring forward returns for %d dates × %d tickers…",
                len(sorted_dates), len(universe))

    for vis_str in sorted_dates:
        ticker_scores = period_scores[vis_str]

        # SPY
        if vis_str not in spy_cache:
            end_str = (datetime.strptime(vis_str, "%Y-%m-%d") + timedelta(days=60)).strftime("%Y-%m-%d")
            spy_df = fetch_ohlcv("SPY", vis_str, end_str)
            if spy_df is not None and not spy_df.empty and len(spy_df) >= HOLD_LONG + 1:
                spy_cache[vis_str] = spy_df["Close"].squeeze().reset_index(drop=True)
            else:
                spy_cache[vis_str] = None
                logger.warning("SPY data insufficient for %s", vis_str)

        spy_close = spy_cache[vis_str]
        if spy_close is None:
            continue

        spy_5d  = float(spy_close.iloc[HOLD_SHORT]) / float(spy_close.iloc[0]) - 1 if len(spy_close) > HOLD_SHORT  else None
        spy_20d = float(spy_close.iloc[HOLD_LONG])  / float(spy_close.iloc[0]) - 1 if len(spy_close) > HOLD_LONG   else None

        end_str = (datetime.strptime(vis_str, "%Y-%m-%d") + timedelta(days=60)).strftime("%Y-%m-%d")

        for ticker in universe:
            inst_score = ticker_scores.get(ticker, 0.0)
            try:
                df = fetch_ohlcv(ticker, vis_str, end_str)
                if df is None or df.empty or len(df) < HOLD_SHORT + 1:
                    continue
                close = df["Close"].squeeze().reset_index(drop=True)
                entry = float(close.iloc[0])

                ret_5d  = float(close.iloc[HOLD_SHORT]) / entry - 1 if len(close) > HOLD_SHORT  else None
                ret_20d = float(close.iloc[HOLD_LONG])  / entry - 1 if len(close) > HOLD_LONG   else None

                records.append({
                    "date":        vis_str,
                    "ticker":      ticker,
                    "inst_score":  inst_score,
                    "above_gate":  inst_score > INST_GATE,
                    "ret_5d":      ret_5d,
                    "ret_20d":     ret_20d,
                    "spy_5d":      spy_5d,
                    "spy_20d":     spy_20d,
                    "in_w6":       ticker in W6_TICKERS,
                })
            except Exception as e:
                logger.debug("Error fetching %s @ %s: %s", ticker, vis_str, e)

    logger.info("Records collected: %d", len(records))
    return records


# ---------------------------------------------------------------------------
# Phase 5 — Statistical analysis
# ---------------------------------------------------------------------------

def _analyze(records: list[dict]) -> dict:
    df = pd.DataFrame(records)
    if df.empty:
        return {"error": "no data"}

    results: dict = {}

    for label, mask in [("all", df["ticker"].notna()), ("w6_only", df["in_w6"])]:
        sub = df[mask]
        above = sub[sub["above_gate"] == True]
        below = sub[sub["above_gate"] == False]

        section = {}
        for horizon, ret_col, spy_col in [
            ("5d",  "ret_5d",  "spy_5d"),
            ("20d", "ret_20d", "spy_20d"),
        ]:
            a = above[ret_col].dropna()
            b = below[ret_col].dropna()

            if len(a) < 5:
                section[horizon] = {"error": f"n_above={len(a)} too small"}
                continue

            hit_above = float((a > 0).mean())
            hit_below = float((b > 0).mean()) if len(b) > 0 else None

            # excess vs SPY
            paired = above[[ret_col, spy_col]].dropna()
            excess = paired[ret_col] - paired[spy_col]

            # t-test vs 0 (one-sample: does inst_score>0.03 beat 50%?)
            t_vs_50, p_vs_50 = stats.ttest_1samp(a, 0.0)
            # two-sample: above vs below
            t_ab, p_ab = stats.ttest_ind(a, b) if len(b) >= 5 else (None, None)

            section[horizon] = {
                "n_above":           int(len(a)),
                "n_below":           int(len(b)),
                "hit_rate_above":    round(hit_above, 4),
                "hit_rate_below":    round(hit_below, 4) if hit_below is not None else None,
                "avg_ret_above":     round(float(a.mean()), 5),
                "avg_ret_below":     round(float(b.mean()), 5) if len(b) > 0 else None,
                "avg_excess_vs_spy": round(float(excess.mean()), 5),
                "t_vs_zero":         round(float(t_vs_50), 3),
                "p_vs_zero":         round(float(p_vs_50), 4),
                "t_above_vs_below":  round(float(t_ab), 3) if t_ab is not None else None,
                "p_above_vs_below":  round(float(p_ab), 4) if p_ab is not None else None,
                # Verdict thresholds
                "hit_green":  hit_above > 0.55 and (p_ab is not None and p_ab < 0.10),
                "hit_yellow": 0.50 < hit_above <= 0.55,
                "hit_red":    hit_above <= 0.50,
            }

        results[label] = section

    # Score distribution summary
    results["score_distribution"] = {
        "n_total":        int(len(df)),
        "n_dates":        int(df["date"].nunique()),
        "n_above_gate":   int(df["above_gate"].sum()),
        "n_below_gate":   int((~df["above_gate"]).sum()),
        "pct_above_gate": round(float(df["above_gate"].mean()), 3),
        "inst_score_p25": round(float(df["inst_score"].quantile(0.25)), 4),
        "inst_score_p50": round(float(df["inst_score"].quantile(0.50)), 4),
        "inst_score_p75": round(float(df["inst_score"].quantile(0.75)), 4),
        "inst_score_mean": round(float(df["inst_score"].mean()), 4),
    }

    return results


# ---------------------------------------------------------------------------
# Phase 6 — Write findings markdown
# ---------------------------------------------------------------------------

def _write_findings(results: dict, records: list[dict]) -> None:
    df = pd.DataFrame(records)

    lines = [
        "# Exp69 — Production inst_score > 0.03 Gate Validation (W6 Holdout)",
        "_Generated by exp69_inst_score_edge.py_",
        "",
        "## Setup",
        "",
        f"- **Holdout window**: W6 (2022-04-01 → 2025-04-01)",
        f"- **Production BUY gate**: inst_score > {INST_GATE}",
        f"- **Universe (primary)**: {len(W6_TICKERS)} W6 large-cap tickers",
        f"- **Universe (extended)**: {len(EXTENDED_TICKERS)} tickers",
        f"- **inst_score reconstruction**: 13F quarterly changes + INSTITUTION_WEIGHTS from sec_monitor.py",
        f"- **Visibility offset**: quarter-end + 45 days (standard 13F lag)",
        "",
        "## Data Summary",
        "",
    ]

    sd = results.get("score_distribution", {})
    lines += [
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total ticker-date observations | {sd.get('n_total', 'n/a')} |",
        f"| Visibility dates | {sd.get('n_dates', 'n/a')} |",
        f"| Observations with inst_score > 0.03 | {sd.get('n_above_gate', 'n/a')} ({sd.get('pct_above_gate', 0)*100:.1f}%) |",
        f"| Observations with inst_score ≤ 0.03 | {sd.get('n_below_gate', 'n/a')} |",
        f"| inst_score median | {sd.get('inst_score_p50', 'n/a')} |",
        f"| inst_score mean | {sd.get('inst_score_mean', 'n/a')} |",
        "",
    ]

    def _verdict_line(h: dict, horizon: str) -> str:
        if "error" in h:
            return f"⚠️ INSUFFICIENT DATA: {h['error']}"
        hr = h.get("hit_rate_above", 0)
        n  = h.get("n_above", 0)
        p  = h.get("p_above_vs_below")
        sig = f"(p={p:.3f})" if p is not None else "(p=n/a)"
        if h.get("hit_green"):
            return f"🟢 GREEN — {hr*100:.1f}% hit rate at {horizon} (n={n}), statistically distinguishable {sig}"
        elif h.get("hit_yellow"):
            return f"🟡 YELLOW — {hr*100:.1f}% hit rate at {horizon} (n={n}), marginal {sig}"
        else:
            return f"🔴 RED — {hr*100:.1f}% hit rate at {horizon} (n={n}), no edge {sig}"

    for label in ["w6_only", "all"]:
        if label not in results:
            continue
        title = "W6 Large-Cap Tickers (Primary)" if label == "w6_only" else "Extended Universe (All Tickers)"
        lines += ["", f"## Results — {title}", ""]

        for horizon in ["5d", "20d"]:
            h = results[label].get(horizon, {})
            if "error" in h:
                lines.append(f"### {horizon} Horizon — ⚠️ {h['error']}")
                continue
            n_a = h.get("n_above", 0)
            n_b = h.get("n_below", 0)
            lines += [
                f"### {horizon} Forward Return",
                "",
                f"| Group | n | Hit Rate | Avg Return | vs SPY |",
                f"|-------|---|----------|------------|--------|",
                f"| inst_score > 0.03 (GATE FIRES) | {n_a} | {h.get('hit_rate_above',0)*100:.1f}% | {h.get('avg_ret_above',0)*100:.2f}% | {h.get('avg_excess_vs_spy',0)*100:+.2f}% |",
                f"| inst_score ≤ 0.03 (null group) | {n_b} | {h.get('hit_rate_below',0)*100:.1f}% | {h.get('avg_ret_below',0)*100:.2f}% | n/a |",
                "",
                f"**Verdict**: {_verdict_line(h, horizon)}",
                "",
                f"- t-test above vs below: t={h.get('t_above_vs_below','n/a')}, p={h.get('p_above_vs_below','n/a')}",
                f"- t-test above vs zero return: t={h.get('t_vs_zero','n/a')}, p={h.get('p_vs_zero','n/a')}",
                "",
            ]

    # Per-ticker breakdown
    if not df.empty:
        lines += ["## Per-Ticker Breakdown (W6 Tickers, 20d)", ""]
        lines += ["| Ticker | n_above | Hit Rate | Avg Return | n_below | Below Hit |",
                  "|--------|---------|----------|------------|---------|-----------|"]
        for tk in W6_TICKERS:
            sub = df[df["ticker"] == tk]
            a = sub[sub["above_gate"] == True]["ret_20d"].dropna()
            b = sub[sub["above_gate"] == False]["ret_20d"].dropna()
            if len(a) == 0:
                lines.append(f"| {tk} | 0 | n/a | n/a | {len(b)} | n/a |")
            else:
                lines.append(
                    f"| {tk} | {len(a)} | {(a>0).mean()*100:.1f}% | {a.mean()*100:.2f}% "
                    f"| {len(b)} | {(b>0).mean()*100:.1f}% |"
                )
        lines.append("")

    # Overall verdict box
    lines += ["## Overall Verdict", ""]
    w6_20d = results.get("w6_only", {}).get("20d", {})
    all_20d = results.get("all", {}).get("20d", {})

    verdicts = []
    for h, lbl in [(w6_20d, "W6 20d"), (all_20d, "All 20d")]:
        if "error" not in h and h:
            verdicts.append(
                f"- **{lbl}**: {h.get('hit_rate_above',0)*100:.1f}% hit (n={h.get('n_above','?')})"
                + (f", p={h.get('p_above_vs_below','?')}" if h.get('p_above_vs_below') else "")
            )
    lines += verdicts

    lines += [
        "",
        "### Interpretation",
        "",
        "| Rating | Criteria |",
        "|--------|----------|",
        "| 🟢 GREEN | >55% hit rate AND p < 0.10 vs null group → production gate has real edge |",
        "| 🟡 YELLOW | 50–55% hit rate → marginal edge, proceed with caution |",
        "| 🔴 RED | ≤50% hit rate → gate has NO predictive value — CRITICAL issue |",
        "",
    ]

    if w6_20d.get("hit_green"):
        lines += [
            "### ✅ CONFIRMED EDGE",
            "The production inst_score > 0.03 gate shows statistically meaningful edge on W6 holdout.",
            "The 22 ML experiments were validating a different (and now retired) gate — this is the gate that matters.",
        ]
    elif w6_20d.get("hit_yellow"):
        lines += [
            "### ⚠️ MARGINAL EDGE",
            "The gate shows some forward return predictability but below the 55% significance bar.",
            "Consider tightening the threshold or requiring additional conditions.",
        ]
    elif "hit_red" in w6_20d and w6_20d["hit_red"]:
        lines += [
            "### 🚨 CRITICAL: NO EDGE DETECTED",
            "The production inst_score > 0.03 gate does NOT predict positive returns on W6 holdout.",
            "This means the primary BUY gate (since exp8/exp11) may be driven by 13F correlation noise,",
            "not genuine forward return predictability.",
            "",
            "**Recommended deep investigation:**",
            "1. Check whether inst_score > 0.03 tickers beat SPY in absolute terms (not just positive return)",
            "2. Examine whether the 13F lag means signals are stale by the time they're visible",
            "3. Verify that the universe tickers actually appear frequently in institutional 13Fs",
            "4. Consider whether the inst_score threshold needs to be raised significantly (e.g. > 0.10)",
        ]
    else:
        lines += [
            "### ⚠️ INCONCLUSIVE",
            "Insufficient data or mixed signals — further analysis required.",
        ]

    lines += [
        "",
        "## Files",
        "",
        "- `exp69_inst_score_edge.py` — this script",
        "- `output/exp69_results.json` — full numeric results",
        "- `output/exp69_findings.md` — this report",
        "- `output/exp69_filings_cache.json` — cached 13F holdings data",
    ]

    findings_path = OUTPUT_DIR / "exp69_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", findings_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("=== Exp69: inst_score > %.2f gate validation ===", INST_GATE)
    logger.info("W6 holdout: %s → %s", W6_START.date(), W6_END.date())

    institutions = load_config()
    logger.info("Loaded %d institutions from universe.yaml", len(institutions))

    # Phase 2: fetch filings
    all_data = _fetch_all_filings(institutions)
    n_inst_with_data = sum(1 for v in all_data.values() if v["filings"])
    logger.info("Fetched filings for %d/%d institutions", n_inst_with_data, len(institutions))

    # Phase 3: reconstruct inst_scores
    period_scores = _compute_period_scores(all_data)
    if not period_scores:
        logger.error("No visibility dates in W6 window — check filing data")
        sys.exit(1)

    logger.info("Visibility dates in W6: %s", sorted(period_scores.keys()))

    # Phase 4: measure returns (extended universe first, W6 tickers included)
    records = _measure_returns(period_scores, EXTENDED_TICKERS)
    if not records:
        logger.error("No return records — check data_pipeline or visibility dates")
        sys.exit(1)

    # Phase 5: analysis
    results = _analyze(records)

    # Save results
    with open(RESULTS_CACHE, "w", encoding="utf-8") as f:
        json.dump({"results": results, "record_count": len(records)}, f, indent=2)
    logger.info("Saved results → %s", RESULTS_CACHE)

    # Phase 6: write findings
    _write_findings(results, records)

    # Print summary to stdout
    print("\n" + "=" * 70)
    print("EXP69 SUMMARY")
    print("=" * 70)
    for label in ["w6_only", "all"]:
        if label not in results:
            continue
        print(f"\n{label.upper()}:")
        for hz in ["5d", "20d"]:
            h = results[label].get(hz, {})
            if "error" in h:
                print(f"  {hz}: INSUFFICIENT DATA ({h['error']})")
            else:
                flag = "GREEN" if h.get("hit_green") else "YELLOW" if h.get("hit_yellow") else "RED"
                print(
                    f"  {hz}: [{flag}] {h.get('hit_rate_above',0)*100:.1f}% hit "
                    f"(n={h.get('n_above','?')}) | null={h.get('hit_rate_below',0)*100:.1f}% "
                    f"| p={h.get('p_above_vs_below','n/a')}"
                )
    print("=" * 70)


if __name__ == "__main__":
    main()
