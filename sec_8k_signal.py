"""
exp150 — SEC EDGAR 8-K corporate event signal (FREE data).

8-K filings disclose material corporate events. Item codes carry directional info:
  BULLISH:  1.01 Material Agreement, 2.01 Acquisition,
            7.01 Reg FD (positive guidance), 8.01 Other (positive)
  BEARISH:  1.03 Bankruptcy, 4.02 Non-reliance/restatement,
            5.02 Exec departure
  NEUTRAL:  2.02 Results of Ops (mixed), 9.01 Exhibits, etc.

Signal: BUY_8K = at least one BULLISH 8-K in last 5 trading days.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_PATH = OUTPUT_DIR / "sec_8k_cache.json"
CACHE_TTL_SEC = 24 * 3600

HEADERS = {"User-Agent": "pocket-quant research you@example.com"}
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
TICKERS_MAP = "https://www.sec.gov/files/company_tickers.json"

BULLISH_ITEMS = {"1.01", "2.01", "7.01", "8.01"}
BEARISH_ITEMS = {"1.03", "4.02", "5.02"}

_MIN_INTERVAL = 0.12  # ≤10 req/s
_last_call = [0.0]


def _throttle():
    elapsed = time.time() - _last_call[0]
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)
    _last_call[0] = time.time()


def _get_json(url: str, retries: int = 3) -> Optional[dict]:
    for attempt in range(retries):
        _throttle()
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 429:
                time.sleep(30)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.warning("SEC fetch failed %s: %s", url, e)
    return None


def _load_ticker_cik_map() -> dict[str, str]:
    data = _get_json(TICKERS_MAP)
    if not data:
        return {}
    out = {}
    for row in data.values():
        out[row["ticker"].upper()] = str(row["cik_str"]).zfill(10)
    return out


def _load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


def _classify(items_str: str) -> str:
    items = {i.strip() for i in items_str.split(",") if i.strip()}
    has_bull = bool(items & BULLISH_ITEMS)
    has_bear = bool(items & BEARISH_ITEMS)
    if has_bear and not has_bull:
        return "BEARISH"
    if has_bull and not has_bear:
        return "BULLISH"
    if has_bull and has_bear:
        return "MIXED"
    return "NEUTRAL"


def fetch_8k_for_ticker(ticker: str, cik: str, lookback_days: int = 90) -> list[dict]:
    data = _get_json(SUBMISSIONS.format(cik=cik))
    if not data:
        return []
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    items_list = recent.get("items", [])
    accessions = recent.get("accessionNumber", [])
    cutoff = (datetime.utcnow() - timedelta(days=lookback_days)).date()
    out = []
    for i, form in enumerate(forms):
        if form != "8-K":
            continue
        try:
            fd = datetime.strptime(dates[i], "%Y-%m-%d").date()
        except Exception:
            continue
        if fd < cutoff:
            continue
        items = items_list[i] if i < len(items_list) else ""
        out.append({
            "ticker": ticker,
            "filing_date": dates[i],
            "items": items,
            "classification": _classify(items),
            "accession": accessions[i] if i < len(accessions) else "",
        })
    return out


def build_8k_dataset(tickers: list[str], lookback_days: int = 90, force: bool = False) -> dict:
    cache = _load_cache()
    now = time.time()
    fresh = cache.get("_fetched_at", 0)
    if not force and (now - fresh) < CACHE_TTL_SEC and cache.get("filings"):
        logger.info("Using cached 8-K dataset (age %.1fh)", (now - fresh) / 3600)
        return cache

    cik_map = _load_ticker_cik_map()
    if not cik_map:
        logger.error("Failed to load ticker→CIK map")
        return {"_fetched_at": now, "filings": {}}

    filings = {}
    missed = []
    for t in tickers:
        cik = cik_map.get(t.upper())
        if not cik:
            missed.append(t)
            continue
        rows = fetch_8k_for_ticker(t, cik, lookback_days=lookback_days)
        filings[t] = rows
        logger.info("%s: %d 8-K filings in last %dd", t, len(rows), lookback_days)

    out = {
        "_fetched_at": now,
        "lookback_days": lookback_days,
        "filings": filings,
        "no_cik": missed,
    }
    _save_cache(out)
    return out


# ── BACKTEST ──────────────────────────────────────────────────────────────────

def _yfinance_history(ticker: str, period: str = "1y"):
    import yfinance as yf
    last_err = None
    for attempt, wait in enumerate([0, 30, 60]):
        if wait:
            time.sleep(wait)
        try:
            df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            last_err = e
    logger.warning("yfinance failed for %s: %s", ticker, last_err)
    return None


def _forward_returns(prices, event_date, horizons=(5, 20)):
    # prices: DataFrame indexed by tz-aware date; event_date: date-string
    import pandas as pd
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


def backtest_8k_signal(dataset: dict, horizons=(5, 20)) -> dict:
    """For each BULLISH 8-K event, compute forward 5d/20d return and alpha vs SPY."""
    import pandas as pd

    spy = _yfinance_history("SPY", period="1y")
    if spy is None or spy.empty:
        return {"error": "no SPY data"}

    events = []
    price_cache: dict = {}
    for ticker, rows in dataset.get("filings", {}).items():
        for r in rows:
            if r["classification"] != "BULLISH":
                continue
            if ticker not in price_cache:
                price_cache[ticker] = _yfinance_history(ticker, period="1y")
            px = price_cache[ticker]
            if px is None or px.empty:
                continue
            t_ret = _forward_returns(px, r["filing_date"], horizons)
            s_ret = _forward_returns(spy, r["filing_date"], horizons)
            if t_ret is None or s_ret is None:
                continue
            ev = {"ticker": ticker, "filing_date": r["filing_date"], "items": r["items"]}
            for h in horizons:
                tr = t_ret.get(f"ret_{h}d")
                sr = s_ret.get(f"ret_{h}d")
                ev[f"ret_{h}d"] = tr
                ev[f"spy_{h}d"] = sr
                ev[f"alpha_{h}d"] = (tr - sr) if (tr is not None and sr is not None) else None
            events.append(ev)

    # Aggregate
    import statistics as st
    summary = {"n_events": len(events), "horizons": {}}
    for h in horizons:
        rets = [e[f"ret_{h}d"] for e in events if e.get(f"ret_{h}d") is not None]
        alphas = [e[f"alpha_{h}d"] for e in events if e.get(f"alpha_{h}d") is not None]
        spys = [e[f"spy_{h}d"] for e in events if e.get(f"spy_{h}d") is not None]
        if not rets:
            summary["horizons"][f"{h}d"] = {"n": 0}
            continue
        hit_pos = sum(1 for r in rets if r > 0) / len(rets)
        hit_spy = sum(1 for e in events if (e.get(f"ret_{h}d") is not None and
                                            e.get(f"spy_{h}d") is not None and
                                            e[f"ret_{h}d"] > e[f"spy_{h}d"])) / len(rets)
        mean_ret = st.mean(rets)
        mean_alpha = st.mean(alphas) if alphas else None
        mean_spy = st.mean(spys) if spys else None
        # alpha t-stat (mean / (stdev / sqrt(n)))
        t_stat = None
        if alphas and len(alphas) > 1:
            sd = st.stdev(alphas)
            if sd > 0:
                t_stat = mean_alpha / (sd / (len(alphas) ** 0.5))
        summary["horizons"][f"{h}d"] = {
            "n": len(rets),
            "hit_rate_pos": round(hit_pos, 4),
            "hit_rate_vs_spy": round(hit_spy, 4),
            "mean_return": round(mean_ret, 5),
            "mean_spy": round(mean_spy, 5) if mean_spy is not None else None,
            "mean_alpha": round(mean_alpha, 5) if mean_alpha is not None else None,
            "alpha_t": round(t_stat, 3) if t_stat is not None else None,
        }
    return {"summary": summary, "events": events}


def main():
    import yaml
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path("universe.yaml").read_text())
    tickers = set()
    for a in cfg["accounts"].values():
        for t in (a.get("tickers") or []) + (a.get("current_holdings") or []):
            tickers.add(t)
    # filter non-tradeable (CVR, etc.)
    tickers = sorted(t for t in tickers if t.isalpha() and len(t) <= 5)
    logger.info("Universe: %d tickers", len(tickers))

    dataset = build_8k_dataset(tickers, lookback_days=365)  # 1y for backtest
    bull_n = sum(1 for rs in dataset["filings"].values() for r in rs if r["classification"] == "BULLISH")
    bear_n = sum(1 for rs in dataset["filings"].values() for r in rs if r["classification"] == "BEARISH")
    total = sum(len(rs) for rs in dataset["filings"].values())
    logger.info("Filings: %d total | bullish %d | bearish %d | no_cik %s",
                total, bull_n, bear_n, dataset.get("no_cik"))

    results = backtest_8k_signal(dataset)
    results["universe"] = tickers
    results["bullish_count"] = bull_n
    results["bearish_count"] = bear_n
    results["total_filings"] = total
    results["no_cik"] = dataset.get("no_cik", [])

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "exp150_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote %s", out_path)
    print(json.dumps(results.get("summary", {}), indent=2))


if __name__ == "__main__":
    main()
