"""exp152 — OOS validation of exp150 SEC 8-K signal on W3 holdout (2019-04-01 → 2022-04-01).

Reuses sec_8k_signal classification logic; pulls historical 8-Ks via SEC submissions API
'files' (older paginated chunks) in addition to 'recent'.
"""
from __future__ import annotations
import json, time, logging, statistics as st
from datetime import datetime, date
from pathlib import Path

import requests
import yaml

from sec_8k_signal import (
    _classify, _get_json, _load_ticker_cik_map, _yfinance_history,
    BULLISH_ITEMS, BEARISH_ITEMS, OUTPUT_DIR,
)

W3_START = date(2019, 4, 1)
W3_END = date(2022, 4, 1)

CACHE_PATH = OUTPUT_DIR / "sec_8k_w3_cache.json"

logger = logging.getLogger(__name__)


def fetch_8k_window(ticker: str, cik: str, start: date, end: date) -> list[dict]:
    """Fetch 8-K filings for a ticker between start..end, including older paginated chunks."""
    base = _get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    if not base:
        return []

    chunks = []
    recent = base.get("filings", {}).get("recent", {})
    if recent:
        chunks.append(recent)

    files = base.get("filings", {}).get("files", []) or []
    for f in files:
        name = f.get("name")
        if not name:
            continue
        # filterFrom/filterTo bound dates for older chunk - fetch if overlaps window
        from_d = f.get("filingFrom") or ""
        to_d = f.get("filingTo") or ""
        try:
            fd = datetime.strptime(from_d, "%Y-%m-%d").date() if from_d else date.min
            td = datetime.strptime(to_d, "%Y-%m-%d").date() if to_d else date.max
        except Exception:
            fd, td = date.min, date.max
        # skip chunk if entirely outside our window
        if td < start or fd > end:
            continue
        d = _get_json(f"https://data.sec.gov/submissions/{name}")
        if d:
            chunks.append(d)

    out = []
    for chunk in chunks:
        forms = chunk.get("form", [])
        dates = chunk.get("filingDate", [])
        items_list = chunk.get("items", [])
        accessions = chunk.get("accessionNumber", [])
        for i, form in enumerate(forms):
            if form != "8-K":
                continue
            try:
                fd = datetime.strptime(dates[i], "%Y-%m-%d").date()
            except Exception:
                continue
            if fd < start or fd > end:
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


def build_dataset(tickers: list[str], force: bool = False) -> dict:
    if not force and CACHE_PATH.exists():
        try:
            c = json.loads(CACHE_PATH.read_text())
            if c.get("filings"):
                logger.info("Using cached W3 dataset")
                return c
        except Exception:
            pass

    cik_map = _load_ticker_cik_map()
    filings = {}
    missed = []
    for t in tickers:
        cik = cik_map.get(t.upper())
        if not cik:
            missed.append(t)
            continue
        rows = fetch_8k_window(t, cik, W3_START, W3_END)
        filings[t] = rows
        logger.info("%s: %d 8-Ks in W3 window", t, len(rows))

    out = {
        "window": [str(W3_START), str(W3_END)],
        "filings": filings,
        "no_cik": missed,
        "_fetched_at": time.time(),
    }
    CACHE_PATH.write_text(json.dumps(out, indent=2))
    return out


def _yf_history_window(ticker: str, start: date, end: date):
    """Pull historical prices covering window + 30d buffer for 20d forward returns."""
    import yfinance as yf
    last_err = None
    for attempt, wait in enumerate([0, 30, 60]):
        if wait:
            time.sleep(wait)
        try:
            # buffer end by 45d to ensure 20d forward window present
            end_buf = date.fromordinal(end.toordinal() + 45)
            df = yf.Ticker(ticker).history(start=str(start), end=str(end_buf), auto_adjust=True)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            last_err = e
    logger.warning("yfinance failed for %s: %s", ticker, last_err)
    return None


def _forward_returns(prices, event_date, horizons=(5, 20)):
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


def backtest(dataset: dict, horizons=(5, 20)) -> dict:
    spy = _yf_history_window("SPY", W3_START, W3_END)
    if spy is None or spy.empty:
        return {"error": "no SPY"}

    events_bull = []
    events_bear = []
    price_cache: dict = {}

    for ticker, rows in dataset.get("filings", {}).items():
        for r in rows:
            cls = r["classification"]
            if cls not in ("BULLISH", "BEARISH"):
                continue
            if ticker not in price_cache:
                price_cache[ticker] = _yf_history_window(ticker, W3_START, W3_END)
            px = price_cache[ticker]
            if px is None or px.empty:
                continue
            t_ret = _forward_returns(px, r["filing_date"], horizons)
            s_ret = _forward_returns(spy, r["filing_date"], horizons)
            if t_ret is None or s_ret is None:
                continue
            ev = {"ticker": ticker, "filing_date": r["filing_date"], "items": r["items"], "classification": cls}
            for h in horizons:
                tr = t_ret.get(f"ret_{h}d")
                sr = s_ret.get(f"ret_{h}d")
                ev[f"ret_{h}d"] = tr
                ev[f"spy_{h}d"] = sr
                ev[f"alpha_{h}d"] = (tr - sr) if (tr is not None and sr is not None) else None
            (events_bull if cls == "BULLISH" else events_bear).append(ev)

    def summarize(events, label):
        out = {"label": label, "n_events": len(events), "horizons": {}}
        for h in horizons:
            rets = [e[f"ret_{h}d"] for e in events if e.get(f"ret_{h}d") is not None]
            alphas = [e[f"alpha_{h}d"] for e in events if e.get(f"alpha_{h}d") is not None]
            spys = [e[f"spy_{h}d"] for e in events if e.get(f"spy_{h}d") is not None]
            if not rets:
                out["horizons"][f"{h}d"] = {"n": 0}
                continue
            hit_pos = sum(1 for r in rets if r > 0) / len(rets)
            hit_spy = sum(1 for e in events if (e.get(f"ret_{h}d") is not None and
                                                e.get(f"spy_{h}d") is not None and
                                                e[f"ret_{h}d"] > e[f"spy_{h}d"])) / len(rets)
            mean_ret = st.mean(rets)
            mean_alpha = st.mean(alphas) if alphas else None
            mean_spy = st.mean(spys) if spys else None
            t_stat = None
            if alphas and len(alphas) > 1:
                sd = st.stdev(alphas)
                if sd > 0:
                    t_stat = mean_alpha / (sd / (len(alphas) ** 0.5))
            out["horizons"][f"{h}d"] = {
                "n": len(rets),
                "hit_rate_pos": round(hit_pos, 4),
                "hit_rate_vs_spy": round(hit_spy, 4),
                "mean_return": round(mean_ret, 5),
                "mean_spy": round(mean_spy, 5) if mean_spy is not None else None,
                "mean_alpha": round(mean_alpha, 5) if mean_alpha is not None else None,
                "alpha_t": round(t_stat, 3) if t_stat is not None else None,
            }
        return out

    # Item 8.01 subgroup (the exp150 driver)
    events_801 = [e for e in events_bull if "8.01" in {i.strip() for i in e["items"].split(",")}]

    return {
        "bullish": summarize(events_bull, "BULLISH"),
        "item_801": summarize(events_801, "ITEM_8.01"),
        "bearish": summarize(events_bear, "BEARISH"),
        "events_bullish": events_bull,
        "events_bearish": events_bear,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Use same tradeable universe as exp150 — load from exp150_results.json
    r = json.loads(Path("output/exp150_results.json").read_text())
    universe = sorted(set(r["universe"]) - set(r.get("no_cik", [])))
    logger.info("W3 universe: %d tickers", len(universe))

    ds = build_dataset(universe)
    total = sum(len(rs) for rs in ds["filings"].values())
    bn = sum(1 for rs in ds["filings"].values() for x in rs if x["classification"] == "BULLISH")
    brn = sum(1 for rs in ds["filings"].values() for x in rs if x["classification"] == "BEARISH")
    logger.info("Filings in W3: %d total | bullish %d | bearish %d", total, bn, brn)

    results = backtest(ds)
    results["window"] = ["2019-04-01", "2022-04-01"]
    results["universe"] = universe
    results["total_filings"] = total
    results["bullish_count"] = bn
    results["bearish_count"] = brn

    out_path = OUTPUT_DIR / "exp152_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote %s", out_path)
    print(json.dumps({"bullish": results["bullish"], "item_801": results["item_801"], "bearish": results["bearish"]}, indent=2))


if __name__ == "__main__":
    main()
