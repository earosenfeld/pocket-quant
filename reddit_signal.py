"""
exp146: Free Reddit signal — daily ticker mention counts + bullish/bearish
ratio from r/wallstreetbets, r/stocks, r/investing.

NO PAID DATA. Reddit JSON API only (no auth required for read-only). Pushshift
historical archive is dead; we are limited to whatever the public listing
endpoints expose (top/year ~100 posts per subreddit + month/week).

Per the reliability-first directive (CLAUDE.md): any positive finding must be
OOS-validated in a follow-up before applying.

Public API:
    fetch_top_posts(subreddit, t, limit)   -> list[dict]
    build_mention_panel(tickers, subreddits) -> DataFrame[date, ticker, mentions, bull, bear]
    backtest_reddit_signal(panel, tickers, fwd_days, z_thresh, bull_thresh)
        -> dict with hit_rate, n_signals, ...
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
CACHE = OUT / "reddit_mention_cache.json"
CACHE_TTL_SEC = 24 * 3600

USER_AGENT = "pocket-quant/1.0 (research; +exp146)"
SLEEP_BETWEEN = 1.05  # >1 req/sec to be polite

BULL_KEYWORDS = re.compile(
    r"\b(call|calls|buy|long|bull|bullish|moon|rocket|yolo|tendies|pump|breakout|rally|squeeze|going up|hold|hodl|diamond hands|to the moon)\b",
    re.I,
)
BEAR_KEYWORDS = re.compile(
    r"\b(put|puts|sell|short|bear|bearish|dump|crash|drilling|bag|bagholder|paper hands|tanking|going down|drop|drops|dip)\b",
    re.I,
)

log = logging.getLogger("reddit_signal")
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                                     "%H:%M:%S"))
    log.addHandler(h)
    log.setLevel(logging.INFO)


# ───────────────────────── HTTP ─────────────────────────

def _get(url: str, params: dict | None = None) -> dict | None:
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=15)
            if r.status_code == 429:
                wait = 60 * (attempt + 1)
                log.warning("429 rate limited, sleeping %ds", wait)
                time.sleep(wait)
                continue
            if r.status_code in (403, 404):
                log.warning("%s -> %d", url, r.status_code)
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, json.JSONDecodeError) as e:
            log.warning("attempt %d failed for %s: %s", attempt + 1, url, e)
            time.sleep(5)
    return None


def fetch_top_posts(subreddit: str, t: str = "year", limit: int = 100) -> list[dict]:
    """Top posts via Reddit JSON. Returns list of {created_utc, title, selftext, score, num_comments}."""
    time.sleep(SLEEP_BETWEEN)
    url = f"https://www.reddit.com/r/{subreddit}/top.json"
    data = _get(url, params={"t": t, "limit": limit})
    if not data:
        return []
    posts = []
    for child in data.get("data", {}).get("children", []):
        d = child.get("data", {})
        posts.append({
            "created_utc": d.get("created_utc"),
            "title": d.get("title", "") or "",
            "selftext": d.get("selftext", "") or "",
            "score": d.get("score", 0),
            "num_comments": d.get("num_comments", 0),
            "subreddit": subreddit,
            "id": d.get("id"),
        })
    return posts


def fetch_search(subreddit: str, query: str, t: str = "year", limit: int = 100) -> list[dict]:
    """Search-within-subreddit for a ticker."""
    time.sleep(SLEEP_BETWEEN)
    url = f"https://www.reddit.com/r/{subreddit}/search.json"
    params = {"q": query, "restrict_sr": "true", "t": t, "limit": limit, "sort": "new"}
    data = _get(url, params=params)
    if not data:
        return []
    posts = []
    for child in data.get("data", {}).get("children", []):
        d = child.get("data", {})
        posts.append({
            "created_utc": d.get("created_utc"),
            "title": d.get("title", "") or "",
            "selftext": d.get("selftext", "") or "",
            "score": d.get("score", 0),
            "num_comments": d.get("num_comments", 0),
            "subreddit": subreddit,
            "id": d.get("id"),
            "ticker_searched": query,
        })
    return posts


# ───────────────────────── mention extraction ─────────────────────────

# Common false-positive tickers (words that match uppercase pattern but aren't tickers in WSB context)
_TICKER_NOISE = {
    "I", "A", "II", "III", "IV", "USA", "US", "CEO", "EPS", "IPO", "ETF", "FED",
    "FOMC", "ATH", "DD", "YOLO", "OK", "TLDR", "EDIT", "PR", "AI", "GDP", "CPI",
    "WSB", "FOMO", "FUD", "ROI", "PE", "PT", "EV", "FY", "Q1", "Q2", "Q3", "Q4",
    "AM", "PM", "ET", "PT", "UTC", "PST", "EST", "USD", "EUR", "OP", "DM", "TLT",
    "NYC", "NY", "LA", "SF", "UK", "EU", "CA", "FL", "TX", "NJ", "OG",
}


def _build_ticker_pattern(tickers: list[str]) -> re.Pattern:
    # Match $TICKER OR bare TICKER as a word (case-sensitive uppercase)
    esc = sorted({t for t in tickers if t and t.isalpha()}, key=len, reverse=True)
    if not esc:
        return re.compile(r"^$")
    pattern = r"(?:\$(" + "|".join(esc) + r")\b)|(?:\b(" + "|".join(esc) + r")\b)"
    return re.compile(pattern)


def extract_mentions(posts: list[dict], tickers: list[str]) -> pd.DataFrame:
    """Returns DataFrame: date, ticker, mentions, bull_hits, bear_hits, score_sum."""
    pat = _build_ticker_pattern(tickers)
    rows = []
    for p in posts:
        ts = p.get("created_utc")
        if not ts:
            continue
        date = datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
        text = (p.get("title", "") + " \n " + p.get("selftext", ""))
        if not text:
            continue
        # tickers mentioned in this post
        found = set()
        for m in pat.finditer(text):
            tk = m.group(1) or m.group(2)
            if tk and tk not in _TICKER_NOISE:
                found.add(tk)
        # forced search-ticker hit
        if p.get("ticker_searched"):
            ts = p["ticker_searched"].lstrip("$").upper()
            if ts and ts.isalpha():
                found.add(ts)
        if not found:
            continue
        bull_hits = len(BULL_KEYWORDS.findall(text))
        bear_hits = len(BEAR_KEYWORDS.findall(text))
        score = max(0, p.get("score", 0))
        for tk in found:
            rows.append({
                "date": date,
                "ticker": tk,
                "mentions": 1,
                "weighted_mentions": 1 + np.log1p(score),
                "bull_hits": bull_hits,
                "bear_hits": bear_hits,
                "score_sum": score,
            })
    if not rows:
        return pd.DataFrame(columns=["date", "ticker", "mentions", "weighted_mentions",
                                     "bull_hits", "bear_hits", "score_sum"])
    df = pd.DataFrame(rows)
    df = df.groupby(["date", "ticker"], as_index=False).sum(numeric_only=True)
    return df


# ───────────────────────── cache layer ─────────────────────────

def _load_cache() -> dict:
    if not CACHE.exists():
        return {"fetched_at": 0, "posts": []}
    try:
        return json.loads(CACHE.read_text())
    except (json.JSONDecodeError, OSError):
        return {"fetched_at": 0, "posts": []}


def _save_cache(payload: dict) -> None:
    CACHE.write_text(json.dumps(payload, indent=2))


def build_mention_panel(
    tickers: list[str],
    subreddits: tuple = ("wallstreetbets", "stocks", "investing"),
    use_cache: bool = True,
    search_extras: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Build (date,ticker) mention panel. Returns (panel_df, metadata)."""
    cache = _load_cache() if use_cache else {"fetched_at": 0, "posts": []}
    age = time.time() - cache.get("fetched_at", 0)
    if use_cache and age < CACHE_TTL_SEC and cache.get("posts"):
        log.info("using cache (%d posts, %.1fh old)", len(cache["posts"]), age / 3600)
        posts = cache["posts"]
    else:
        log.info("fetching from Reddit (subs=%s)", subreddits)
        posts = []
        for sub in subreddits:
            for t in ("year", "month", "week"):
                got = fetch_top_posts(sub, t=t, limit=100)
                log.info("  %s/top?t=%s -> %d posts", sub, t, len(got))
                posts.extend(got)
        # per-ticker search to densify
        if search_extras:
            for tk in search_extras[:15]:  # rate-limit guard
                for sub in subreddits[:2]:
                    got = fetch_search(sub, f"${tk}", t="year", limit=50)
                    log.info("  %s search $%s -> %d posts", sub, tk, len(got))
                    posts.extend(got)
        # dedupe by id
        seen = set()
        unique = []
        for p in posts:
            pid = p.get("id")
            if pid and pid not in seen:
                seen.add(pid)
                unique.append(p)
        posts = unique
        _save_cache({"fetched_at": time.time(), "posts": posts})
        log.info("cached %d unique posts", len(posts))

    panel = extract_mentions(posts, tickers)
    if not panel.empty:
        panel["date"] = pd.to_datetime(panel["date"])
    meta = {
        "n_posts": len(posts),
        "n_subreddits": len(subreddits),
        "date_min": min((p["created_utc"] for p in posts if p.get("created_utc")), default=None),
        "date_max": max((p["created_utc"] for p in posts if p.get("created_utc")), default=None),
        "n_panel_rows": len(panel),
        "n_tickers_with_mentions": panel["ticker"].nunique() if not panel.empty else 0,
    }
    if meta["date_min"]:
        meta["date_min"] = datetime.fromtimestamp(meta["date_min"], tz=timezone.utc).date().isoformat()
    if meta["date_max"]:
        meta["date_max"] = datetime.fromtimestamp(meta["date_max"], tz=timezone.utc).date().isoformat()
    return panel, meta


# ───────────────────────── signal + backtest ─────────────────────────

def compute_zscore_and_ratio(panel: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Per-ticker rolling z-score of mentions + bullish ratio."""
    if panel.empty:
        return panel.assign(z=np.nan, bull_ratio=np.nan)
    rows = []
    for tk, grp in panel.groupby("ticker"):
        grp = grp.sort_values("date").copy()
        # reindex daily so quiet days are zeros
        if len(grp) < 2:
            continue
        full_idx = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        numcols = ["mentions", "weighted_mentions", "bull_hits", "bear_hits", "score_sum"]
        g = grp.set_index("date")[numcols].reindex(full_idx, fill_value=0)
        g["ticker"] = tk
        g["date"] = g.index
        m = g["weighted_mentions"].rolling(window, min_periods=5).mean()
        s = g["weighted_mentions"].rolling(window, min_periods=5).std(ddof=0)
        g["z"] = (g["weighted_mentions"] - m) / s.replace(0, np.nan)
        tot = g["bull_hits"] + g["bear_hits"]
        g["bull_ratio"] = np.where(tot > 0, g["bull_hits"] / tot, np.nan)
        rows.append(g.reset_index(drop=True))
    if not rows:
        return panel.assign(z=np.nan, bull_ratio=np.nan)
    return pd.concat(rows, ignore_index=True)


def _fwd_returns(ticker: str, dates: list[pd.Timestamp], horizons=(5, 20)) -> pd.DataFrame:
    """Fetch yfinance and compute forward returns at each requested date."""
    if not dates:
        return pd.DataFrame()
    start = min(dates) - pd.Timedelta(days=10)
    end = max(dates) + pd.Timedelta(days=40)
    try:
        df = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                         end=end.strftime("%Y-%m-%d"), progress=False,
                         auto_adjust=True)
    except Exception as e:
        log.warning("yf %s failed: %s", ticker, e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = []
    closes = df["Close"]
    for d in dates:
        # next trading day's open-as-entry approximation: use that day's close
        idx = closes.index.searchsorted(d)
        if idx >= len(closes):
            continue
        entry_date = closes.index[idx]
        entry = closes.iloc[idx]
        if pd.isna(entry):
            continue
        row = {"ticker": ticker, "signal_date": d, "entry_date": entry_date,
               "entry_px": float(entry)}
        for h in horizons:
            j = idx + h
            if j < len(closes):
                px = closes.iloc[j]
                if not pd.isna(px) and entry != 0:
                    row[f"fwd_{h}d"] = float(px / entry - 1.0)
        out.append(row)
    return pd.DataFrame(out)


def backtest_reddit_signal(
    panel_with_z: pd.DataFrame,
    z_thresh: float = 2.0,
    bull_thresh: float = 0.6,
    horizons=(5, 20),
) -> dict:
    """For each (ticker,date) where z>z_thresh and bull_ratio>bull_thresh, fetch fwd return."""
    triggers = panel_with_z[
        (panel_with_z["z"] > z_thresh)
        & (panel_with_z["bull_ratio"] > bull_thresh)
    ].copy()
    log.info("triggers: %d signals across %d tickers", len(triggers), triggers["ticker"].nunique())
    if triggers.empty:
        return {"n_signals": 0}

    # SPY baseline returns over same window
    spy_dates = sorted(triggers["date"].unique())
    spy_df = _fwd_returns("SPY", [pd.Timestamp(d) for d in spy_dates], horizons=horizons)
    spy_df = spy_df.rename(columns={f"fwd_{h}d": f"spy_fwd_{h}d" for h in horizons})

    all_fwd = []
    for tk, grp in triggers.groupby("ticker"):
        dates = [pd.Timestamp(d) for d in grp["date"].tolist()]
        fwd = _fwd_returns(tk, dates, horizons=horizons)
        if not fwd.empty:
            all_fwd.append(fwd)
    if not all_fwd:
        return {"n_signals": len(triggers), "n_with_returns": 0}
    fwd_df = pd.concat(all_fwd, ignore_index=True)

    # Merge SPY baseline
    spy_lookup = spy_df.set_index("signal_date")
    for h in horizons:
        fwd_df[f"spy_fwd_{h}d"] = fwd_df["signal_date"].map(
            lambda d, h=h: spy_lookup.loc[d, f"spy_fwd_{h}d"] if d in spy_lookup.index else np.nan
        )

    results = {
        "n_signals": int(len(triggers)),
        "n_with_returns": int(len(fwd_df)),
        "z_thresh": z_thresh,
        "bull_thresh": bull_thresh,
        "tickers": sorted(triggers["ticker"].unique().tolist()),
    }
    for h in horizons:
        col = f"fwd_{h}d"
        spy_col = f"spy_fwd_{h}d"
        sub = fwd_df.dropna(subset=[col])
        if len(sub) == 0:
            continue
        hit = (sub[col] > 0).mean()
        mean_ret = sub[col].mean()
        median_ret = sub[col].median()
        # excess vs SPY (per-trade)
        joined = sub.dropna(subset=[spy_col])
        if len(joined) > 0:
            excess = (joined[col] - joined[spy_col])
            spy_hit = (joined[spy_col] > 0).mean()
            beat_spy = (joined[col] > joined[spy_col]).mean()
            mean_excess = excess.mean()
        else:
            spy_hit = beat_spy = mean_excess = float("nan")
        results[f"h{h}"] = {
            "n": int(len(sub)),
            "hit_rate": float(hit),
            "mean_return": float(mean_ret),
            "median_return": float(median_ret),
            "spy_hit_rate": float(spy_hit) if not np.isnan(spy_hit) else None,
            "beat_spy_rate": float(beat_spy) if not np.isnan(beat_spy) else None,
            "mean_excess_vs_spy": float(mean_excess) if not np.isnan(mean_excess) else None,
        }
    results["_fwd_df_csv"] = fwd_df.to_csv(index=False)
    return results
