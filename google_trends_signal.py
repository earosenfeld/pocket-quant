"""Free Google Trends attention signal via pytrends.

Tests whether attention surges (search volume z-score) lead price moves.
Da-Engelberg-Gao style "attention-driven returns": BUY when attention_z>+2 AND
today's return >1%, hold N days.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from pytrends.request import TrendReq

CACHE_PATH = Path("output/google_trends_cache.json")
CACHE_TTL_HOURS = 24
THROTTLE_SEC = 2.0
MAX_RETRIES = 3


def _load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def _save_cache(c: dict) -> None:
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(c, indent=2, default=str))


def fetch_trend(ticker: str, days_back: int = 180, cache: Optional[dict] = None) -> Optional[pd.Series]:
    """Daily Google Trends interest score (0-100) for `ticker` over last `days_back` days.

    Uses 'TICKER stock' query (less ambiguous than bare ticker). US geo, 12-month tf.
    Returns None on hard failure after retries.
    """
    cache = cache if cache is not None else _load_cache()
    key = f"{ticker}_180d"
    now = datetime.utcnow()
    entry = cache.get(key)
    if entry:
        ts = datetime.fromisoformat(entry["fetched_at"])
        if (now - ts).total_seconds() < CACHE_TTL_HOURS * 3600:
            idx = pd.to_datetime(entry["index"])
            return pd.Series(entry["values"], index=idx, name=ticker)

    query = f"{ticker} stock"
    pytrends = TrendReq(hl="en-US", tz=360, retries=2, backoff_factor=0.5, timeout=(10, 30))
    timeframe = "today 12-m"
    for attempt in range(MAX_RETRIES):
        try:
            pytrends.build_payload([query], cat=0, timeframe=timeframe, geo="US", gprop="")
            df = pytrends.interest_over_time()
            if df is None or df.empty or query not in df.columns:
                return None
            s = df[query].astype(float)
            s = s.iloc[-days_back:] if len(s) > days_back else s
            cache[key] = {
                "fetched_at": now.isoformat(),
                "index": [d.isoformat() for d in s.index],
                "values": s.tolist(),
            }
            time.sleep(THROTTLE_SEC)
            return s
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate" in msg.lower():
                wait = 60 * (attempt + 1)
                print(f"  [{ticker}] 429 rate-limited, sleeping {wait}s (attempt {attempt+1})")
                time.sleep(wait)
                continue
            print(f"  [{ticker}] error: {msg[:120]}")
            time.sleep(THROTTLE_SEC)
            return None
    return None


def attention_z(trend: pd.Series, window: int = 30) -> pd.Series:
    """Rolling z-score of trends; positive z = unusual attention spike."""
    min_p = max(4, min(10, window - 1))
    mean = trend.rolling(window=window, min_periods=min_p).mean()
    std = trend.rolling(window=window, min_periods=min_p).std()
    return (trend - mean) / std.replace(0, np.nan)


def backtest_signal(
    tickers: list[str],
    lookback_months: int = 12,
    fwd_days: tuple[int, ...] = (5, 20),
    z_threshold: float = 2.0,
    return_threshold: float = 0.01,
) -> dict:
    """For each ticker: detect BUY_TRENDS events, compute fwd returns vs SPY.

    Returns aggregate hit rates / IC vs SPY baseline.
    """
    cache = _load_cache()
    spy = yf.download("SPY", period=f"{lookback_months+2}mo", progress=False, auto_adjust=True)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"].squeeze()
    spy_returns = {d: spy_close.pct_change(d).shift(-d) for d in fwd_days}

    events = []
    skipped = []
    for i, t in enumerate(tickers):
        print(f"[{i+1}/{len(tickers)}] {t}")
        trend = fetch_trend(t, days_back=400, cache=cache)
        if trend is None or len(trend) < 50:
            skipped.append(t)
            continue
        _save_cache(cache)

        try:
            px = yf.download(t, period=f"{lookback_months+2}mo", progress=False, auto_adjust=True)
            if isinstance(px.columns, pd.MultiIndex):
                px.columns = px.columns.get_level_values(0)
            if px.empty or "Close" not in px.columns:
                skipped.append(t)
                continue
            close = px["Close"].squeeze()
            ret_1d = close.pct_change()
        except Exception as e:
            print(f"  yf err: {e}")
            skipped.append(t)
            continue

        # Google Trends is weekly when timeframe='today 12-m'.
        # Compute z-score at weekly granularity (window=8 weeks ≈ 2 months baseline).
        z = attention_z(trend, window=8)

        for date, zv in z.items():
            if pd.isna(zv) or zv <= z_threshold:
                continue
            date_d = pd.Timestamp(date).normalize()
            if date_d not in close.index:
                # try nearest forward trading day
                future_idx = close.index[close.index >= date_d]
                if len(future_idx) == 0:
                    continue
                date_d = future_idx[0]
            try:
                day_ret = ret_1d.loc[date_d]
                if pd.isna(day_ret) or day_ret < return_threshold:
                    continue
            except KeyError:
                continue

            ev = {"ticker": t, "date": date_d.isoformat(), "z": float(zv), "day_ret": float(day_ret)}
            for d in fwd_days:
                try:
                    fwd = close.pct_change(d).shift(-d).loc[date_d]
                    spy_fwd = spy_returns[d].loc[date_d] if date_d in spy_returns[d].index else np.nan
                    ev[f"fwd_{d}d"] = float(fwd) if pd.notna(fwd) else None
                    ev[f"spy_fwd_{d}d"] = float(spy_fwd) if pd.notna(spy_fwd) else None
                    ev[f"alpha_{d}d"] = (float(fwd) - float(spy_fwd)) if (pd.notna(fwd) and pd.notna(spy_fwd)) else None
                except KeyError:
                    ev[f"fwd_{d}d"] = None
                    ev[f"spy_fwd_{d}d"] = None
                    ev[f"alpha_{d}d"] = None
            events.append(ev)

    _save_cache(cache)

    # Aggregate
    results = {"n_events": len(events), "n_tickers_used": len(tickers) - len(skipped),
               "skipped": skipped, "z_threshold": z_threshold,
               "return_threshold": return_threshold, "events_sample": events[:50]}
    for d in fwd_days:
        fwds = [e[f"fwd_{d}d"] for e in events if e.get(f"fwd_{d}d") is not None]
        alphas = [e[f"alpha_{d}d"] for e in events if e.get(f"alpha_{d}d") is not None]
        if fwds:
            results[f"{d}d"] = {
                "n": len(fwds),
                "hit_rate_pos": float(np.mean([1 if f > 0 else 0 for f in fwds])),
                "mean_return": float(np.mean(fwds)),
                "median_return": float(np.median(fwds)),
                "hit_rate_vs_spy": float(np.mean([1 if a > 0 else 0 for a in alphas])) if alphas else None,
                "mean_alpha": float(np.mean(alphas)) if alphas else None,
                "alpha_t": float(np.mean(alphas) / (np.std(alphas) / np.sqrt(len(alphas)))) if alphas and np.std(alphas) > 0 else None,
            }
    return results


if __name__ == "__main__":
    u = yaml.safe_load(open("universe.yaml"))
    tickers = set()
    for acc, dd in u.get("accounts", {}).items():
        for t in (dd.get("tickers") or []) + (dd.get("current_holdings") or []):
            if isinstance(t, str) and t.isalpha() and 1 <= len(t) <= 5:
                tickers.add(t)
    # Drop ETF/fund symbols where "TICKER stock" is meaningless
    drop = {"BND", "EDV", "EEM", "QQQ", "SCHD", "SCHG", "VGT", "VOO", "VTI", "ARKK", "PRVMF"}
    tickers = sorted(tickers - drop)
    # Restrict to already-cached tickers to avoid 429s; sufficient sample (32 tickers).
    cache = _load_cache()
    cached_set = {k.replace("_180d", "") for k in cache}
    tickers = [t for t in tickers if t in cached_set]
    print(f"Universe: {len(tickers)} tickers (cached subset)")

    res = backtest_signal(tickers, lookback_months=12)
    Path("output/exp147_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "events_sample"}, indent=2, default=str))
