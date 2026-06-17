"""
exp166 — Bearish 8-K as a BUY SUPPRESSOR (filter), not a BUY signal.

Hypothesis: don't trade ON bearish 8-Ks (-1.67pp persistent negative on W3 per
exp152), but USE THEM to suppress BUY candidates that occur within N days of a
bearish filing.

We don't have historical inst_score>0.03 signals for W3 (exp12 lookup only
covers W6). As a proxy for "BUY candidate fired" we use BULLISH 8-K events
from the W3 cache (the canonical positive-news event population, n=577 from
exp152). The test asks: does filtering out bullish candidates that had a
recent bearish 8-K in the prior 30/90 days improve the hit rate?

This is a SUPPRESSION test. Bar:
  SURVIVES: hit rate improves >=1.5pp OR suppressed signals had <40% hit rate
  INCONCLUSIVE: minor improvement
  NOISE: hit rate worse OR suppressed signals had >55% hit rate
"""

from __future__ import annotations

import json
import logging
import statistics as st
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp166")

ROOT = Path(__file__).parent
OUT = ROOT / "output"

BULLISH_ITEMS = {"1.01", "2.01", "7.01", "8.01"}
BEARISH_SUPPRESSOR_ITEMS = {"1.03", "4.02", "5.02"}  # bankruptcy, restatement, exec departure


def _is_bearish(items_str: str) -> bool:
    items = {i.strip() for i in items_str.split(",") if i.strip()}
    return bool(items & BEARISH_SUPPRESSOR_ITEMS)


def _is_bullish(items_str: str) -> bool:
    items = {i.strip() for i in items_str.split(",") if i.strip()}
    has_bull = bool(items & BULLISH_ITEMS)
    has_bear = bool(items & BEARISH_SUPPRESSOR_ITEMS)
    return has_bull and not has_bear


def _yfinance_hist(ticker: str, start: str, end: str):
    import yfinance as yf
    last_err = None
    for attempt, wait in enumerate([0, 5, 15]):
        if wait:
            time.sleep(wait)
        try:
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            last_err = e
    log.warning("yfinance failed %s: %s", ticker, last_err)
    return None


def _forward_returns(prices, event_date, horizons=(5, 20)):
    try:
        ev = pd.to_datetime(event_date)
        if prices.index.tz is not None:
            ev = ev.tz_localize(prices.index.tz)
    except Exception:
        return None
    idx = prices.index.searchsorted(ev)
    if idx >= len(prices):
        return None
    out = {}
    p0 = float(prices["Close"].iloc[idx])
    for h in horizons:
        j = idx + h
        if j >= len(prices):
            out[f"ret_{h}d"] = None
        else:
            pn = float(prices["Close"].iloc[j])
            out[f"ret_{h}d"] = (pn / p0) - 1.0
    return out


def has_bearish_in_window(ticker_filings: list[dict], event_date: str, lookback_days: int) -> bool:
    """Return True if ticker had a BEARISH 8-K in the lookback_days BEFORE event_date."""
    ev = datetime.strptime(event_date, "%Y-%m-%d").date()
    cutoff = ev - timedelta(days=lookback_days)
    for r in ticker_filings:
        try:
            fd = datetime.strptime(r["filing_date"], "%Y-%m-%d").date()
        except Exception:
            continue
        if cutoff <= fd < ev and _is_bearish(r["items"]):
            return True
    return False


def summarize(events: list[dict], horizon: int, label: str) -> dict:
    rets = [e[f"ret_{horizon}d"] for e in events if e.get(f"ret_{horizon}d") is not None]
    alphas = [e[f"alpha_{horizon}d"] for e in events if e.get(f"alpha_{horizon}d") is not None]
    spys = [e[f"spy_{horizon}d"] for e in events if e.get(f"spy_{horizon}d") is not None]
    if not rets:
        return {"label": label, "horizon": horizon, "n": 0}
    hit_pos = sum(1 for r in rets if r > 0) / len(rets)
    hit_spy = sum(
        1 for e in events
        if e.get(f"ret_{horizon}d") is not None
        and e.get(f"spy_{horizon}d") is not None
        and e[f"ret_{horizon}d"] > e[f"spy_{horizon}d"]
    ) / len(rets)
    mean_alpha = st.mean(alphas) if alphas else None
    t_stat = None
    if alphas and len(alphas) > 1:
        sd = st.stdev(alphas)
        if sd > 0:
            t_stat = mean_alpha / (sd / (len(alphas) ** 0.5))
    return {
        "label": label,
        "horizon": horizon,
        "n": len(rets),
        "hit_rate_pos": round(hit_pos, 4),
        "hit_rate_vs_spy": round(hit_spy, 4),
        "mean_alpha": round(mean_alpha, 5) if mean_alpha is not None else None,
        "mean_return": round(st.mean(rets), 5),
        "mean_spy": round(st.mean(spys), 5) if spys else None,
        "alpha_t": round(t_stat, 3) if t_stat is not None else None,
    }


def enrich_with_returns(candidates: list[dict], price_cache: dict, spy_prices) -> list[dict]:
    out = []
    for c in candidates:
        px = price_cache.get(c["ticker"])
        if px is None or len(px) == 0:
            continue
        t_ret = _forward_returns(px, c["filing_date"])
        s_ret = _forward_returns(spy_prices, c["filing_date"])
        if t_ret is None or s_ret is None:
            continue
        ev = {**c}
        for h in (5, 20):
            tr = t_ret.get(f"ret_{h}d")
            sr = s_ret.get(f"ret_{h}d")
            ev[f"ret_{h}d"] = tr
            ev[f"spy_{h}d"] = sr
            ev[f"alpha_{h}d"] = (tr - sr) if (tr is not None and sr is not None) else None
        out.append(ev)
    return out


def run_window(cache_path: Path, label: str, fetch_start: str, fetch_end: str) -> dict:
    log.info("=== Running window: %s (cache=%s) ===", label, cache_path.name)
    cache = json.loads(cache_path.read_text())
    filings_by_ticker: dict[str, list[dict]] = cache.get("filings", {})

    # Build BUY-candidate set = BULLISH 8-Ks (proxy for inst_score>0.03 signal)
    candidates: list[dict] = []
    all_filings_count = 0
    for ticker, rows in filings_by_ticker.items():
        all_filings_count += len(rows)
        for r in rows:
            if _is_bullish(r["items"]):
                candidates.append({"ticker": ticker, "filing_date": r["filing_date"], "items": r["items"]})

    log.info("%s: %d total filings, %d BULLISH candidates across %d tickers",
             label, all_filings_count, len(candidates), len(filings_by_ticker))

    # Tag each candidate with BEARISH_RECENT_30D and BEARISH_RECENT_90D
    for c in candidates:
        tfilings = filings_by_ticker.get(c["ticker"], [])
        c["bearish_recent_30d"] = has_bearish_in_window(tfilings, c["filing_date"], 30)
        c["bearish_recent_90d"] = has_bearish_in_window(tfilings, c["filing_date"], 90)

    # Fetch prices for all candidate tickers + SPY
    tickers = sorted({c["ticker"] for c in candidates})
    log.info("%s: fetching prices for %d tickers", label, len(tickers))
    spy = _yfinance_hist("SPY", fetch_start, fetch_end)
    if spy is None or spy.empty:
        log.error("No SPY data for %s", label)
        return {"label": label, "error": "no_spy"}
    price_cache: dict = {}
    for i, t in enumerate(tickers, 1):
        price_cache[t] = _yfinance_hist(t, fetch_start, fetch_end)
        if i % 10 == 0:
            log.info("%s: fetched %d/%d", label, i, len(tickers))

    enriched = enrich_with_returns(candidates, price_cache, spy)
    log.info("%s: %d candidates with valid forward returns", label, len(enriched))

    # Build variants
    baseline = enriched
    suppress_30 = [e for e in enriched if not e["bearish_recent_30d"]]
    suppress_90 = [e for e in enriched if not e["bearish_recent_90d"]]
    suppressed_30 = [e for e in enriched if e["bearish_recent_30d"]]
    suppressed_90 = [e for e in enriched if e["bearish_recent_90d"]]

    summaries = {}
    for h in (5, 20):
        summaries[f"{h}d"] = {
            "V_BASELINE": summarize(baseline, h, "V_BASELINE"),
            "V_SUPPRESS_30D": summarize(suppress_30, h, "V_SUPPRESS_30D"),
            "V_SUPPRESS_90D": summarize(suppress_90, h, "V_SUPPRESS_90D"),
            "SUPPRESSED_30D": summarize(suppressed_30, h, "SUPPRESSED_30D"),
            "SUPPRESSED_90D": summarize(suppressed_90, h, "SUPPRESSED_90D"),
        }

    return {
        "label": label,
        "n_total_filings": all_filings_count,
        "n_candidates": len(candidates),
        "n_candidates_with_returns": len(enriched),
        "n_suppressed_30d": len(suppressed_30),
        "n_suppressed_90d": len(suppressed_90),
        "n_kept_30d": len(suppress_30),
        "n_kept_90d": len(suppress_90),
        "summaries": summaries,
        "events_sample": enriched[:10],
    }


def main():
    OUT.mkdir(exist_ok=True)
    results = {}

    # Primary: W3 holdout (2019-04 → 2022-04)
    results["W3"] = run_window(
        OUT / "sec_8k_w3_cache.json",
        label="W3",
        fetch_start="2019-01-01",
        fetch_end="2022-08-01",  # buffer for 20d forward
    )

    # Secondary: exp150 cache (1y recent, ~2025-05 to 2026-05) as cross-window check
    if (OUT / "sec_8k_cache.json").exists():
        results["RECENT_1Y"] = run_window(
            OUT / "sec_8k_cache.json",
            label="RECENT_1Y",
            fetch_start="2025-05-01",
            fetch_end="2026-06-15",
        )

    out_path = OUT / "exp166_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    log.info("Wrote %s", out_path)

    # Quick console summary
    for win, r in results.items():
        if "error" in r:
            print(f"{win}: ERROR {r['error']}")
            continue
        print(f"\n=== {win}: n_cand={r['n_candidates']} kept30={r['n_kept_30d']} sup30={r['n_suppressed_30d']} sup90={r['n_suppressed_90d']} ===")
        for h in ("5d", "20d"):
            print(f"  -- horizon {h} --")
            for label, s in r["summaries"][h].items():
                if s.get("n", 0) == 0:
                    continue
                print(f"    {label:18s} n={s['n']:4d} hit_spy={s['hit_rate_vs_spy']:.3f} mean_alpha={s['mean_alpha']:.4f} t={s['alpha_t']}")


if __name__ == "__main__":
    main()
