"""
Backtest whether following 13F institutions actually adds edge.

Question: Our crash risk model weights institutional 13F at 22% and uses
ticker-level sentiment as ±6% confidence nudge. Is this validated, or
folklore?

Approach: For each tracked institution, take the tickers they were
INCREASING / NEW BUY in their most recent 13F filing, and measure
forward returns from that filing's reported quarter-end vs SPY.

Limitations (acknowledged):
  - 13F has 45-day filing lag → returns measured FROM filing date, not
    quarter-end (so we trade what's actually visible to the public)
  - Only one quarter of forward data per institution (limited statistical
    power)
  - Doesn't account for sizing — assumes equal-weight buy

But still informative as a sanity check: do these institutions historically
pick winners over the next 90 days?
"""

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"
HOLD_DAYS = 90


@dataclass
class InstitutionEdge:
    name: str
    cik: str
    n_buy_tickers: int
    avg_90d_return: float       # avg return on their NEW/INCREASED positions
    spy_baseline: float          # SPY return same windows
    outperformance: float        # avg - spy_baseline
    hit_rate: float              # % of picks that beat SPY
    period: str                  # quarter analyzed


def _normalize_ticker_name(name: str) -> Optional[str]:
    """Map a 13F nameOfIssuer to a ticker we can fetch from yfinance."""
    try:
        from sec_monitor import _match_ticker
        return _match_ticker(name)
    except Exception:
        return None


def _filing_date_estimate(period: str) -> str:
    """
    13F is filed within 45 days of quarter end. Use period + 45 days as
    estimate of public visibility date.
    """
    try:
        d = datetime.strptime(period, "%Y-%m-%d")
        return (d + timedelta(days=45)).strftime("%Y-%m-%d")
    except Exception:
        return period


def backtest_institution(name: str, cik: str) -> Optional[InstitutionEdge]:
    """
    Backtest one institution's 13F forward 90 days.
    Uses the second-most-recent filing as 'current' (so forward window is complete)
    and the third-most-recent as 'prior' for the diff.
    """
    from sec_monitor import get_latest_13f_filings, _fetch_holdings, _match_ticker
    from data_pipeline import fetch_ohlcv

    filings = get_latest_13f_filings(cik, n=40)   # ~10yr of quarterly 13Fs — was 4 (1yr, statistically thin)
    if len(filings) < 2:
        return None

    # Iterate over ALL filing-pairs (curr, prev) where the 90d forward window
    # is complete. Each pair contributes its new-buys to the pooled return
    # sample. Previously this loop broke after the first valid pair → single
    # quarter sample size. With n=40 filings we now get up to ~38 quarter-pairs.
    today = datetime.today()
    all_ticker_returns: list[float] = []
    all_hits = 0
    all_n = 0
    all_spy_rets: list[float] = []
    earliest_period = None
    latest_period = None
    n_pairs_measured = 0

    for i, f in enumerate(filings[:-1]):
        try:
            period_d = datetime.strptime(f.get("period", ""), "%Y-%m-%d")
        except Exception:
            continue
        visible = period_d + timedelta(days=45)
        if visible + timedelta(days=HOLD_DAYS) > today:
            continue  # forward window not yet complete

        curr_meta = f
        prev_meta = filings[i + 1]
        curr_holdings = _fetch_holdings(cik, curr_meta)
        prev_holdings = _fetch_holdings(cik, prev_meta)
        if not curr_holdings or not prev_holdings:
            continue

        prev_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0)) for h in prev_holdings}
        curr_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0)) for h in curr_holdings}
        bought_tickers = []
        for name_field, curr_val in curr_map.items():
            prev_val = prev_map.get(name_field, 0)
            if curr_val > prev_val * 1.25 or (prev_val == 0 and curr_val > 0):
                ticker = _match_ticker(name_field)
                if ticker:
                    bought_tickers.append(ticker)
        bought_tickers = list(set(bought_tickers))
        if not bought_tickers:
            continue

        period = curr_meta.get("period", "")
        start_str = _filing_date_estimate(period)
        try:
            start_date = datetime.strptime(start_str, "%Y-%m-%d")
        except Exception:
            continue
        end_date = start_date + timedelta(days=HOLD_DAYS + 10)
        fetch_start = start_str
        fetch_end = end_date.strftime("%Y-%m-%d")

        spy_df = fetch_ohlcv("SPY", fetch_start, fetch_end)
        if spy_df is None or spy_df.empty or len(spy_df) < 40:
            continue
        spy_close = spy_df["Close"].squeeze()
        spy_entry = float(spy_close.iloc[0])
        spy_exit = float(spy_close.iloc[-1])
        spy_ret_q = (spy_exit - spy_entry) / spy_entry * 100
        all_spy_rets.append(spy_ret_q)

        for ticker in bought_tickers:
            try:
                df = fetch_ohlcv(ticker, fetch_start, fetch_end)
                if df is None or df.empty or len(df) < 30:
                    continue
                close = df["Close"].squeeze()
                entry = float(close.iloc[0])
                exit = float(close.iloc[-1])
                ret = (exit - entry) / entry * 100
                all_ticker_returns.append(ret)
                all_n += 1
                if ret > spy_ret_q:
                    all_hits += 1
            except Exception:
                continue

        n_pairs_measured += 1
        if earliest_period is None or period < earliest_period:
            earliest_period = period
        if latest_period is None or period > latest_period:
            latest_period = period

    if not all_ticker_returns:
        logger.info("%s: no measurable filings", name)
        return None

    avg = float(np.mean(all_ticker_returns))
    spy_avg = float(np.mean(all_spy_rets)) if all_spy_rets else 0.0
    period_label = f"{earliest_period}..{latest_period} ({n_pairs_measured}q)"
    return InstitutionEdge(
        name=name,
        cik=cik,
        n_buy_tickers=all_n,
        avg_90d_return=round(avg, 2),
        spy_baseline=round(spy_avg, 2),
        outperformance=round(avg - spy_avg, 2),
        hit_rate=round(all_hits / all_n * 100, 1),
        period=period_label,
    )


def run_backtest(institutions: list[dict]) -> dict:
    results = []
    for inst in institutions:
        logger.info("Backtesting %s...", inst["name"])
        try:
            r = backtest_institution(inst["name"], inst["cik"])
            if r:
                results.append(r)
                logger.info("  %s: %d buys, %+.1fpp vs SPY (%.0f%% hit)",
                            inst["name"], r.n_buy_tickers, r.outperformance, r.hit_rate)
        except Exception as e:
            logger.warning("Backtest failed for %s: %s", inst["name"], e)
            continue

    if not results:
        return {"results": [], "verdict": "No data — could not complete any backtests"}

    avg_outperf = float(np.mean([r.outperformance for r in results]))
    avg_hit = float(np.mean([r.hit_rate for r in results]))

    if avg_outperf > 2.0 and avg_hit > 55:
        verdict = "✓ Strong evidence: tracked institutions show real predictive edge."
    elif avg_outperf > 0.5:
        verdict = "✓ Modest edge: institutions outperform SPY on average — current 22% weight justified."
    elif abs(avg_outperf) < 0.5:
        verdict = "⚠️ No clear edge: institutional signal is roughly random vs SPY. Consider reducing weight."
    else:
        verdict = "❌ Negative edge: tracked institutions underperformed. Reconsider methodology."

    output = {
        "generated":  datetime.now().isoformat(timespec="seconds"),
        "results":    [asdict(r) for r in results],
        "avg_outperformance": round(avg_outperf, 2),
        "avg_hit_rate":       round(avg_hit, 1),
        "verdict":            verdict,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "institutional_backtest.json", "w") as f:
        json.dump(output, f, indent=2)
    return output


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)
    institutions = u.get("institutional_monitors", [])

    print(f"Backtesting {len(institutions)} institutions (forward 90d from filing date)...")
    print()
    out = run_backtest(institutions)

    print()
    print("=" * 70)
    print("INSTITUTIONAL FOLLOW-EDGE BACKTEST")
    print("=" * 70)
    print(f"{'Institution':<40}{'Period':<12}{'Buys':<6}{'Avg':<8}{'SPY':<8}{'Outperf':<8}{'Hit%'}")
    for r in out["results"]:
        print(f"{r['name'][:38]:<40}{r['period']:<12}{r['n_buy_tickers']:<6}"
              f"{r['avg_90d_return']:+5.1f}%  {r['spy_baseline']:+5.1f}%  "
              f"{r['outperformance']:+5.1f}pp  {r['hit_rate']:.0f}%")
    print()
    print(f"Average outperformance: {out.get('avg_outperformance', 0):+.2f}pp")
    print(f"Average hit rate:       {out.get('avg_hit_rate', 0):.1f}%")
    print()
    print(f"VERDICT: {out['verdict']}")
