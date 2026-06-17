"""exp149 — Wikipedia pageviews attention signal (FREE data via Wikimedia REST API).

Tests whether spikes in Wikipedia page attention (z-score > +2) predict 5d / 20d
forward returns for tickers in pocket-quant's universe. Per Moat et al. 2013, retail
attention proxies (Wikipedia views, Google Trends) can lead price moves on some
universes — exp147 found Google Trends NEGATIVE on this universe; Wikipedia uses
a different attention population (researchers / investigators, not searchers).

Free data only. No paid APIs. Rate-limited politely (1 req/sec, 60s backoff on 429).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import yaml

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CACHE_PATH = OUTPUT_DIR / "wikipedia_pageviews_cache.json"
RESULTS_PATH = OUTPUT_DIR / "exp149_results.json"
FINDINGS_PATH = OUTPUT_DIR / "exp149_findings.md"
CACHE_TTL_HOURS = 24

USER_AGENT = "pocket-quant/1.0 (research) contact@example.com"
WIKI_API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/all-agents/{title}/daily/{start}/{end}"
)

# Mapping: pocket-quant tickers -> Wikipedia article titles (en.wikipedia.org).
# Only single-name stocks; ETFs/funds excluded ("Vanguard_Total_Stock_Market_Index_Fund"
# pageviews track index-fund news, not constituent price). Match exp147's
# single-name universe (32 tickers) for direct comparability.
TICKER_TO_WIKI: Dict[str, str] = {
    "AAPL": "Apple_Inc.",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet_Inc.",
    "AMZN": "Amazon_(company)",
    "META": "Meta_Platforms",
    "NVDA": "Nvidia",
    "TSLA": "Tesla,_Inc.",
    "AMD": "AMD",
    "INTC": "Intel",
    "PLTR": "Palantir_Technologies",
    "BABA": "Alibaba_Group",
    "BA": "Boeing",
    "BAC": "Bank_of_America",
    "BAYRY": "Bayer",
    "CVS": "CVS_Health",
    "DG": "Dollar_General",
    "DIS": "The_Walt_Disney_Company",
    "EDIT": "Editas_Medicine",
    "ILMN": "Illumina,_Inc.",
    "INO": "Inovio_Pharmaceuticals",
    "JD": "JD.com",
    "JNJ": "Johnson_%26_Johnson",
    "MMM": "3M",
    "NIO": "Nio_(company)",
    "PATH": "UiPath",
    "PINS": "Pinterest",
    "POET": "POET_Technologies",
    "PTON": "Peloton_(company)",
    "PYPL": "PayPal",
    "SHOP": "Shopify",
    "SMTC": "Semtech",
    "SYRE": "Spyre_Therapeutics",
    "T": "AT%26T",
    "TDOC": "Teladoc_Health",
    "TSN": "Tyson_Foods",
    "USB": "U.S._Bancorp",
    "WBD": "Warner_Bros._Discovery",
    "XYZ": "Block,_Inc.",
    "ZM": "Zoom_Communications",
}


def _load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2, default=str))


def _cache_fresh(entry: dict) -> bool:
    fetched = entry.get("fetched_at")
    if not fetched:
        return False
    try:
        ts = datetime.fromisoformat(fetched)
    except Exception:
        return False
    return (datetime.utcnow() - ts) < timedelta(hours=CACHE_TTL_HOURS)


def fetch_pageviews(article_title: str, days_back: int = 365) -> Optional[pd.Series]:
    """Fetch daily Wikipedia pageviews for one article. Returns Series indexed by date.

    Politeness: 1 req/sec throttle, 60s backoff on 429, 3 retries on transient errors.
    """
    end = datetime.utcnow().date()
    start = end - timedelta(days=days_back)
    url = WIKI_API.format(
        title=article_title,
        start=start.strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"),
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 429:
                time.sleep(60)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            items = r.json().get("items", [])
            if not items:
                return None
            data = [
                (datetime.strptime(it["timestamp"][:8], "%Y%m%d").date(), it["views"])
                for it in items
            ]
            df = pd.DataFrame(data, columns=["date", "views"]).set_index("date")
            df.index = pd.to_datetime(df.index)
            return df["views"]
        except requests.RequestException as e:
            if attempt == 2:
                print(f"  [fail] {article_title}: {e}")
                return None
            time.sleep(5 * (attempt + 1))
    return None


def collect_pageviews(tickers: List[str], days_back: int = 365) -> Dict[str, pd.Series]:
    """Fetch pageviews for all mapped tickers; cache results 24h."""
    cache = _load_cache()
    result: Dict[str, pd.Series] = {}
    for i, tic in enumerate(tickers):
        title = TICKER_TO_WIKI.get(tic)
        if not title:
            continue
        if tic in cache and _cache_fresh(cache[tic]):
            s = pd.Series(cache[tic]["views"])
            s.index = pd.to_datetime(s.index)
            result[tic] = s.sort_index()
            continue
        print(f"  [{i+1}/{len(tickers)}] fetching {tic} -> {title}")
        series = fetch_pageviews(title, days_back=days_back)
        time.sleep(1.05)  # 1 req/sec politeness
        if series is None or len(series) < 60:
            continue
        cache[tic] = {
            "title": title,
            "fetched_at": datetime.utcnow().isoformat(),
            "views": {d.strftime("%Y-%m-%d"): int(v) for d, v in series.items()},
        }
        result[tic] = series
    _save_cache(cache)
    return result


def attention_z(views: pd.Series, window: int = 30) -> pd.Series:
    """Rolling z-score of daily pageviews over `window` days."""
    log_v = np.log1p(views.astype(float))
    mu = log_v.rolling(window, min_periods=window).mean()
    sd = log_v.rolling(window, min_periods=window).std()
    return (log_v - mu) / sd.replace(0, np.nan)


def _fetch_prices(ticker: str, start: str, end: str, retries: int = 3) -> Optional[pd.Series]:
    waits = [30, 60, 120]
    for attempt in range(retries):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if df is not None and len(df) > 0:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                return close.dropna()
        except Exception as e:
            print(f"  [yf-retry {attempt+1}] {ticker}: {e}")
        if attempt < retries - 1:
            time.sleep(waits[attempt])
    return None


def backtest_signal(
    pageviews: Dict[str, pd.Series],
    z_threshold: float = 2.0,
    horizons: tuple = (5, 20),
    days_back: int = 365,
) -> dict:
    """For each ticker with attention_z>threshold event, compute fwd returns vs SPY."""
    end = datetime.utcnow().date()
    start = end - timedelta(days=days_back + 40)
    spy = _fetch_prices("SPY", start.isoformat(), end.isoformat())
    if spy is None:
        raise RuntimeError("Failed to fetch SPY prices")

    events: List[dict] = []
    for tic, views in pageviews.items():
        if len(views) < 60:
            continue
        z = attention_z(views, window=30)
        triggers = z.index[z > z_threshold]
        if len(triggers) == 0:
            continue
        px = _fetch_prices(tic, start.isoformat(), end.isoformat())
        if px is None or len(px) < 40:
            continue
        # Align to trading days
        for ts in triggers:
            ts = pd.Timestamp(ts)
            # find next trading day >= ts
            future_px = px[px.index >= ts]
            future_spy = spy[spy.index >= ts]
            if len(future_px) == 0 or len(future_spy) == 0:
                continue
            entry_date = future_px.index[0]
            entry_px = float(future_px.iloc[0])
            entry_spy = float(future_spy.iloc[0])
            ev = {
                "ticker": tic,
                "trigger_date": ts.strftime("%Y-%m-%d"),
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "z": float(z.loc[ts]),
                "entry_px": entry_px,
            }
            for h in horizons:
                # find row >= entry_date + h trading days
                later_px = future_px.iloc[h:]
                later_spy = future_spy.iloc[h:]
                if len(later_px) == 0 or len(later_spy) == 0:
                    ev[f"ret_{h}d"] = None
                    ev[f"spy_ret_{h}d"] = None
                    ev[f"alpha_{h}d"] = None
                    continue
                exit_px = float(later_px.iloc[0])
                exit_spy = float(later_spy.iloc[0])
                r = (exit_px / entry_px) - 1.0
                rs = (exit_spy / entry_spy) - 1.0
                ev[f"ret_{h}d"] = r
                ev[f"spy_ret_{h}d"] = rs
                ev[f"alpha_{h}d"] = r - rs
            events.append(ev)

    # Aggregate
    df = pd.DataFrame(events)
    summary = {"n_events": len(df), "z_threshold": z_threshold, "horizons": list(horizons)}
    if len(df) == 0:
        return {"summary": summary, "events": []}

    for h in horizons:
        col = f"ret_{h}d"
        ac = f"alpha_{h}d"
        sub = df.dropna(subset=[col, ac])
        if len(sub) == 0:
            continue
        r = sub[col].astype(float)
        a = sub[ac].astype(float)
        # t-stat for alpha
        t = float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))) if len(a) > 1 and a.std(ddof=1) > 0 else None
        summary[f"h{h}"] = {
            "n": int(len(sub)),
            "hit_rate_pos": float((r > 0).mean()),
            "mean_return": float(r.mean()),
            "median_return": float(r.median()),
            "hit_rate_vs_spy": float((a > 0).mean()),
            "mean_alpha": float(a.mean()),
            "alpha_t": t,
        }
    return {"summary": summary, "events": df.to_dict(orient="records")}


def load_tickers() -> List[str]:
    repo = Path(__file__).resolve().parent
    cfg = yaml.safe_load((repo / "universe.yaml").read_text())
    tickers: set = set()
    for acct in cfg.get("accounts", {}).values():
        tickers.update(acct.get("tickers", []) or [])
        tickers.update(acct.get("current_holdings", []) or [])
    if "tickers" in cfg:
        tickers.update(cfg["tickers"])
    if "watchlist" in cfg:
        tickers.update(cfg["watchlist"])
    return sorted(t for t in tickers if t in TICKER_TO_WIKI)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    tickers = load_tickers()
    print(f"Tickers with Wikipedia mapping: {len(tickers)} -> {tickers}")
    pv = collect_pageviews(tickers, days_back=365)
    print(f"Got pageviews for {len(pv)} tickers")
    out = backtest_signal(pv, z_threshold=2.0, horizons=(5, 20), days_back=365)
    RESULTS_PATH.write_text(json.dumps(out, indent=2, default=str))
    print(f"Wrote {RESULTS_PATH}")
    s = out["summary"]
    print(f"\n=== exp149 Wikipedia attention signal ===")
    print(f"n_events: {s['n_events']}, z_threshold: {s['z_threshold']}")
    for h in s["horizons"]:
        k = f"h{h}"
        if k not in s:
            continue
        d = s[k]
        print(
            f"  {h}d: n={d['n']:3d}  hit_pos={d['hit_rate_pos']:.1%}  "
            f"mean_ret={d['mean_return']:+.2%}  hit_vs_SPY={d['hit_rate_vs_spy']:.1%}  "
            f"alpha={d['mean_alpha']:+.2%}  t={d['alpha_t']}"
        )


if __name__ == "__main__":
    main()
