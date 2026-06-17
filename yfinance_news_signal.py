"""yfinance.Ticker.news headline-sentiment signal (free data; exp148).

Limit: yfinance returns only ~10 most-recent headlines per ticker, no archive.
This is a forward-only signal — the cache will accumulate over time.
The historical "backtest" run on first-fetch data is necessarily small.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import yfinance as yf
import yaml
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

CACHE = Path("output/yfinance_news_cache.json")
CACHE_TTL_HOURS = 6
_VADER = SentimentIntensityAnalyzer()


@dataclass
class Headline:
    ticker: str
    pub_date: str  # ISO date (UTC) YYYY-MM-DD
    pub_ts: str  # full ISO datetime
    title: str
    summary: str
    compound: float  # VADER compound score [-1,+1]


def _load_cache() -> dict:
    if not CACHE.exists():
        return {"fetched_at": {}, "headlines": {}}
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {"fetched_at": {}, "headlines": {}}


def _save_cache(cache: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=2, default=str))


def _cache_fresh(cache: dict, ticker: str) -> bool:
    ts = cache["fetched_at"].get(ticker)
    if not ts:
        return False
    try:
        fetched = datetime.fromisoformat(ts)
    except Exception:
        return False
    return (datetime.now(timezone.utc) - fetched) < timedelta(hours=CACHE_TTL_HOURS)


def score_sentiment(text: str) -> float:
    if not text:
        return 0.0
    return float(_VADER.polarity_scores(text)["compound"])


def fetch_news(ticker: str, *, retries: int = 3) -> list[Headline]:
    """Yahoo Finance recent headlines via yfinance. 3 retries 30/60/120s."""
    backoffs = [30, 60, 120]
    last_exc = None
    for attempt in range(retries):
        try:
            t = yf.Ticker(ticker)
            news = t.news or []
            out: list[Headline] = []
            for n in news:
                content = n.get("content") or n
                title = (content.get("title") or "").strip()
                summary = (content.get("summary") or content.get("description") or "").strip()
                pub = content.get("pubDate") or content.get("providerPublishTime")
                if not (title and pub):
                    continue
                # Normalize pub to ISO UTC
                if isinstance(pub, (int, float)):
                    pub_dt = datetime.fromtimestamp(int(pub), tz=timezone.utc)
                else:
                    try:
                        pub_dt = datetime.fromisoformat(str(pub).replace("Z", "+00:00"))
                    except Exception:
                        continue
                text = f"{title}. {summary}"
                out.append(
                    Headline(
                        ticker=ticker,
                        pub_date=pub_dt.date().isoformat(),
                        pub_ts=pub_dt.isoformat(),
                        title=title,
                        summary=summary,
                        compound=score_sentiment(text),
                    )
                )
            return out
        except Exception as e:
            last_exc = e
            if attempt < retries - 1:
                time.sleep(backoffs[attempt])
    print(f"  {ticker}: fetch failed after {retries} tries ({last_exc})")
    return []


def fetch_universe_news(tickers: Iterable[str]) -> dict[str, list[Headline]]:
    cache = _load_cache()
    out: dict[str, list[Headline]] = {}
    for t in tickers:
        if _cache_fresh(cache, t):
            try:
                out[t] = [Headline(**h) for h in cache["headlines"].get(t, [])]
                continue
            except Exception:
                pass
        hs = fetch_news(t)
        out[t] = hs
        cache["fetched_at"][t] = datetime.now(timezone.utc).isoformat()
        cache["headlines"][t] = [asdict(h) for h in hs]
        _save_cache(cache)
        time.sleep(0.3)
    return out


def per_day_sentiment(headlines: list[Headline]) -> pd.DataFrame:
    """Aggregate to daily: mean compound, count, positive count (compound>0.2)."""
    if not headlines:
        return pd.DataFrame(columns=["date", "mean_compound", "n", "n_pos"])
    rows = [
        {"date": h.pub_date, "compound": h.compound, "pos": 1 if h.compound > 0.2 else 0}
        for h in headlines
    ]
    df = pd.DataFrame(rows)
    g = df.groupby("date").agg(
        mean_compound=("compound", "mean"),
        n=("compound", "size"),
        n_pos=("pos", "sum"),
    ).reset_index()
    return g.sort_values("date").reset_index(drop=True)


def rolling_z(series: pd.Series, window: int = 30) -> pd.Series:
    """30d rolling z-score; falls back to expanding mean/std when window underfilled."""
    mu = series.rolling(window, min_periods=3).mean()
    sd = series.rolling(window, min_periods=3).std(ddof=0)
    return (series - mu) / sd.replace(0, pd.NA)


def build_signals(ticker: str, headlines: list[Headline], *, z_thresh: float = 1.5,
                  pos_lookback_days: int = 7, min_pos: int = 5) -> list[dict]:
    """Emit triggers: sentiment_z>z_thresh AND >=min_pos positive headlines in last 7d."""
    daily = per_day_sentiment(headlines)
    if daily.empty:
        return []
    daily["sent_z"] = rolling_z(daily["mean_compound"])
    daily["date_dt"] = pd.to_datetime(daily["date"])
    triggers: list[dict] = []
    for i, row in daily.iterrows():
        if pd.isna(row.sent_z) or row.sent_z < z_thresh:
            continue
        cutoff = row.date_dt - pd.Timedelta(days=pos_lookback_days)
        recent = daily[(daily.date_dt > cutoff) & (daily.date_dt <= row.date_dt)]
        if int(recent.n_pos.sum()) < min_pos:
            continue
        triggers.append({
            "ticker": ticker,
            "date": row.date,
            "sent_z": float(row.sent_z),
            "mean_compound": float(row.mean_compound),
            "n_pos_7d": int(recent.n_pos.sum()),
            "n_headlines_7d": int(recent.n.sum()),
        })
    return triggers


def fetch_forward_returns(ticker: str, trigger_date: str, *, horizons=(5, 20)) -> dict:
    """5d/20d forward returns from yfinance daily bars."""
    try:
        td = pd.Timestamp(trigger_date)
        # buffer for weekends + holidays
        end = (td + pd.Timedelta(days=max(horizons) + 14)).date().isoformat()
        start = (td - pd.Timedelta(days=2)).date().isoformat()
        bars = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
        if bars.empty:
            return {}
        bars.index = bars.index.tz_localize(None)
        bars = bars.reset_index()
        # entry = first session >= trigger date
        entry = bars[bars["Date"] >= td]
        if entry.empty:
            return {}
        entry_close = float(entry.iloc[0]["Close"])
        out: dict = {"entry_close": entry_close, "entry_date": entry.iloc[0]["Date"].date().isoformat()}
        for h in horizons:
            if len(entry) > h:
                out[f"ret_{h}d"] = float(entry.iloc[h]["Close"] / entry_close - 1)
        return out
    except Exception as e:
        print(f"  forward-returns {ticker} {trigger_date}: {e}")
        return {}


def backtest(triggers: list[dict], horizons=(5, 20)) -> dict:
    if not triggers:
        return {"n": 0, "results": []}
    spy_cache: dict[str, dict] = {}
    enriched = []
    for t in triggers:
        fwd = fetch_forward_returns(t["ticker"], t["date"], horizons=horizons)
        if not fwd or f"ret_{horizons[0]}d" not in fwd:
            continue
        # SPY same-window baseline
        key = t["date"]
        if key not in spy_cache:
            spy_cache[key] = fetch_forward_returns("SPY", t["date"], horizons=horizons)
        spy = spy_cache[key]
        rec = {**t, **fwd}
        for h in horizons:
            rec[f"spy_ret_{h}d"] = spy.get(f"ret_{h}d")
        enriched.append(rec)
    # Aggregate
    agg = {}
    for h in horizons:
        rets = [r[f"ret_{h}d"] for r in enriched if f"ret_{h}d" in r]
        spy_rets = [r[f"spy_ret_{h}d"] for r in enriched if r.get(f"spy_ret_{h}d") is not None]
        beats = [r[f"ret_{h}d"] - r[f"spy_ret_{h}d"] for r in enriched
                 if f"ret_{h}d" in r and r.get(f"spy_ret_{h}d") is not None]
        agg[f"h{h}"] = {
            "n": len(rets),
            "hit_pos": sum(1 for x in rets if x > 0) / len(rets) if rets else None,
            "mean_ret": sum(rets) / len(rets) if rets else None,
            "n_spy": len(spy_rets),
            "spy_hit_pos": sum(1 for x in spy_rets if x > 0) / len(spy_rets) if spy_rets else None,
            "spy_mean_ret": sum(spy_rets) / len(spy_rets) if spy_rets else None,
            "n_beat": len(beats),
            "beat_spy_rate": sum(1 for x in beats if x > 0) / len(beats) if beats else None,
            "mean_excess": sum(beats) / len(beats) if beats else None,
        }
    return {"n_triggers": len(triggers), "n_with_returns": len(enriched), "results": enriched, "agg": agg}


def collect_universe_tickers() -> list[str]:
    u = yaml.safe_load(Path("universe.yaml").read_text())
    tickers: set[str] = set()
    accounts = u.get("accounts", {}) or {}
    for acc in accounts.values():
        for t in (acc.get("tickers") or []):
            tickers.add(t)
        for t in (acc.get("current_holdings") or []):
            tickers.add(t)
    # Filter obvious non-tradeables (CUSIPs)
    def ok(t: str) -> bool:
        return t.isalpha() or (len(t) <= 5 and "." not in t and "CVR" not in t)
    return sorted([t for t in tickers if ok(t)])


def main():
    tickers = collect_universe_tickers()
    print(f"universe: {len(tickers)} tickers")
    news = fetch_universe_news(tickers)
    total_headlines = sum(len(v) for v in news.values())
    print(f"fetched {total_headlines} headlines across {sum(1 for v in news.values() if v)} tickers with data")

    # Sweep across thresholds — yfinance.news caps each ticker at ~10 headlines so
    # tight thresholds (z>1.5, n_pos>=5) yield few triggers. Also report relaxed combos.
    sweeps = [
        {"z_thresh": 1.5, "min_pos": 5, "label": "z>1.5_pos>=5_(spec)"},
        {"z_thresh": 1.5, "min_pos": 3, "label": "z>1.5_pos>=3"},
        {"z_thresh": 1.0, "min_pos": 3, "label": "z>1.0_pos>=3"},
        {"z_thresh": 1.0, "min_pos": 2, "label": "z>1.0_pos>=2_(loose)"},
    ]
    all_sweeps = []
    for params in sweeps:
        trigs: list[dict] = []
        for t, hs in news.items():
            trigs.extend(build_signals(t, hs, z_thresh=params["z_thresh"], min_pos=params["min_pos"]))
        print(f"\n[{params['label']}] triggers={len(trigs)}")
        result = backtest(trigs)
        result["params"] = params
        print(f"  n_with_returns={result.get('n_with_returns', 0)}")
        for h, a in result.get("agg", {}).items():
            print(f"  {h}: n={a['n']} hit_pos={a['hit_pos']} spy_hit_pos={a['spy_hit_pos']} "
                  f"beat_spy={a['beat_spy_rate']} mean_excess={a['mean_excess']}")
        all_sweeps.append(result)

    # ──────────────────────────────────────────────────────────────────────
    # Supplementary: per-headline-day sentiment vs forward 5d/20d return.
    # Looser test that doesn't require the rolling-z window to be filled.
    # ──────────────────────────────────────────────────────────────────────
    today = pd.Timestamp.now(tz=timezone.utc).tz_localize(None)
    per_day_rows: list[dict] = []
    for t, hs in news.items():
        daily = per_day_sentiment(hs)
        if daily.empty:
            continue
        for _, row in daily.iterrows():
            d = pd.Timestamp(row.date)
            # Only include if 5d forward returns are possible (>=5 trading days back)
            if (today - d).days < 7:
                continue
            fwd = fetch_forward_returns(t, row.date, horizons=(5, 20))
            if "ret_5d" not in fwd:
                continue
            spy = fetch_forward_returns("SPY", row.date, horizons=(5, 20))
            rec = {
                "ticker": t,
                "date": row.date,
                "mean_compound": float(row.mean_compound),
                "n": int(row.n),
                "ret_5d": fwd.get("ret_5d"),
                "ret_20d": fwd.get("ret_20d"),
                "spy_5d": spy.get("ret_5d"),
                "spy_20d": spy.get("ret_20d"),
            }
            per_day_rows.append(rec)
    print(f"\nper-day events with returns: n={len(per_day_rows)}")
    bullish = [r for r in per_day_rows if r["mean_compound"] > 0.3]
    bearish = [r for r in per_day_rows if r["mean_compound"] < -0.1]
    neutral = [r for r in per_day_rows if -0.1 <= r["mean_compound"] <= 0.3]

    def _summ(rows, h):
        rets = [r[f"ret_{h}d"] for r in rows if r.get(f"ret_{h}d") is not None]
        beats = [r[f"ret_{h}d"] - r[f"spy_{h}d"] for r in rows
                 if r.get(f"ret_{h}d") is not None and r.get(f"spy_{h}d") is not None]
        if not rets:
            return None
        return {
            "n": len(rets),
            "hit_pos": sum(1 for x in rets if x > 0) / len(rets),
            "mean": sum(rets) / len(rets),
            "n_beat": len(beats),
            "beat_spy_rate": sum(1 for x in beats if x > 0) / len(beats) if beats else None,
            "mean_excess": sum(beats) / len(beats) if beats else None,
        }

    cohorts = {
        f"bullish_>0.3 (n={len(bullish)})": {"h5": _summ(bullish, 5), "h20": _summ(bullish, 20)},
        f"neutral (n={len(neutral)})": {"h5": _summ(neutral, 5), "h20": _summ(neutral, 20)},
        f"bearish_<-0.1 (n={len(bearish)})": {"h5": _summ(bearish, 5), "h20": _summ(bearish, 20)},
    }
    print("\nPer-day sentiment cohort vs forward returns:")
    for lab, d in cohorts.items():
        print(f"  {lab}: h5={d['h5']}  h20={d['h20']}")

    out_payload = {
        "universe_size": len(tickers),
        "total_headlines": total_headlines,
        "tickers_with_data": sum(1 for v in news.values() if v),
        "sweeps": all_sweeps,
        "per_day_rows": per_day_rows,
        "cohort_summary": cohorts,
    }
    out = Path("output/exp148_results.json")
    out.write_text(json.dumps(out_payload, indent=2, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
