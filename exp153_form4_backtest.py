"""
exp153 — Form 4 insider buying cluster signal backtest.

Methodology mirrors exp146-152 (so verdicts are comparable):
- BUY signal = cluster fires (≥2 distinct insiders, combined $50k, in 14d window)
- Horizons: 5d, 20d forward returns vs SPY same-window return
- alpha = signal_return - spy_return (per-signal); aggregate mean + t-stat
- beat_spy_rate = % of signals where alpha > 0
- Compare W6 (2022-04-01..2025-04-01) and W3 (2019-04-01..2022-04-01)

Per reliability-first decision rules (from CLAUDE.md / exp152):
- PASS if 20d alpha ≥ 1.5pp AND |t| ≥ 1.5 AND beat-SPY ≥ 52%
- Otherwise NOISE / NEEDS OOS
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from form4_insider_signal import (load_all_transactions, find_cluster_buys,
                                  CACHE_DIR)

ROOT = Path(__file__).parent
OUT = ROOT / "output"

WINDOWS = {
    "W6": (datetime(2022, 4, 1), datetime(2025, 4, 1)),
    "W3": (datetime(2019, 4, 1), datetime(2022, 4, 1)),
}

PRICE_CACHE = OUT / "exp153_price_cache.parquet"


def fetch_prices(tickers: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch close prices with yfinance retries."""
    if PRICE_CACHE.exists():
        try:
            cached = pd.read_parquet(PRICE_CACHE)
            need = [t for t in tickers if t not in cached.columns]
            cstart = cached.index.min()
            cend = cached.index.max()
            if not need and cstart <= pd.Timestamp(start) and cend >= pd.Timestamp(end):
                return cached
        except Exception:
            cached = None
    else:
        cached = None
    print(f"  Downloading {len(tickers)} tickers...")
    for attempt in range(3):
        try:
            df = yf.download(tickers + ["SPY"], start=start - timedelta(days=5),
                             end=end + timedelta(days=40), progress=False,
                             auto_adjust=True, threads=True)["Close"]
            if isinstance(df, pd.Series):
                df = df.to_frame()
            break
        except Exception as e:
            wait = 30 * (attempt + 1)
            print(f"  yfinance failed ({e}); retry in {wait}s")
            time.sleep(wait)
    else:
        return cached if cached is not None else pd.DataFrame()
    if cached is not None:
        df = pd.concat([cached, df]).groupby(level=0).first()
    try:
        df.to_parquet(PRICE_CACHE)
    except Exception:
        pass
    return df


def forward_return(prices: pd.Series, entry_date: datetime, hold_days: int) -> float | None:
    """Return next-open→hold_days-later close return."""
    s = prices.dropna()
    if s.empty:
        return None
    i = s.index.searchsorted(pd.Timestamp(entry_date))
    if i >= len(s):
        return None
    # Entry on next available trading day's close (proxy for next-day open)
    entry_p = float(s.iloc[i])
    target = s.index[i] + pd.Timedelta(days=hold_days * 1.45)  # cal days ~1.45×trading
    j = s.index.searchsorted(target)
    if j <= i:
        return None
    j = min(j, len(s) - 1)
    exit_p = float(s.iloc[j])
    if entry_p <= 0 or exit_p <= 0:
        return None
    return exit_p / entry_p - 1.0


def evaluate_window(signals: list[dict], prices: pd.DataFrame,
                    win_start: datetime, win_end: datetime, label: str) -> dict:
    """Per-window stats. Returns dict matching exp152 format."""
    in_window = [s for s in signals if win_start <= s["date"] <= win_end]
    if not in_window:
        return {"label": label, "n_signals": 0, "skipped": True}

    if "SPY" not in prices.columns:
        return {"label": label, "n_signals": 0, "skipped": "no_spy"}
    spy = prices["SPY"]

    rows_5d, rows_20d = [], []
    for s in in_window:
        t = s["ticker"]
        if t not in prices.columns:
            continue
        sig_ret_5 = forward_return(prices[t], s["date"], 5)
        spy_ret_5 = forward_return(spy, s["date"], 5)
        sig_ret_20 = forward_return(prices[t], s["date"], 20)
        spy_ret_20 = forward_return(spy, s["date"], 20)
        if sig_ret_5 is not None and spy_ret_5 is not None:
            rows_5d.append({"ticker": t, "sig": sig_ret_5, "spy": spy_ret_5,
                            "alpha": sig_ret_5 - spy_ret_5, "n_insiders": s["n_insiders"],
                            "total_dollar": s["total_dollar"]})
        if sig_ret_20 is not None and spy_ret_20 is not None:
            rows_20d.append({"ticker": t, "sig": sig_ret_20, "spy": spy_ret_20,
                             "alpha": sig_ret_20 - spy_ret_20, "n_insiders": s["n_insiders"],
                             "total_dollar": s["total_dollar"]})

    def stats(rows, h):
        if not rows:
            return {"horizon": f"{h}d", "n": 0, "skipped": True}
        a = np.array([r["alpha"] for r in rows])
        sig = np.array([r["sig"] for r in rows])
        spy = np.array([r["spy"] for r in rows])
        n = len(a)
        mean_alpha = float(a.mean())
        sem = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        t_stat = mean_alpha / sem if sem > 0 else 0.0
        beat = float((a > 0).mean())
        return {
            "horizon": f"{h}d",
            "n": n,
            "mean_signal_ret_pct": round(float(sig.mean()) * 100, 3),
            "mean_spy_ret_pct": round(float(spy.mean()) * 100, 3),
            "mean_alpha_pct": round(mean_alpha * 100, 3),
            "t_stat": round(t_stat, 3),
            "beat_spy_rate": round(beat, 3),
            "median_alpha_pct": round(float(np.median(a)) * 100, 3),
        }

    return {
        "label": label,
        "n_signals_in_window": len(in_window),
        "n_evaluable": len(rows_20d),
        "5d": stats(rows_5d, 5),
        "20d": stats(rows_20d, 20),
        "top5_alpha_20d": sorted(rows_20d, key=lambda r: r["alpha"], reverse=True)[:5],
        "bot5_alpha_20d": sorted(rows_20d, key=lambda r: r["alpha"])[:5],
    }


def verdict_from_w6(w6: dict) -> str:
    if w6.get("skipped") or w6["20d"].get("skipped"):
        return "INSUFFICIENT_DATA"
    s20 = w6["20d"]
    alpha = s20["mean_alpha_pct"]
    t = abs(s20["t_stat"])
    beat = s20["beat_spy_rate"]
    if alpha >= 1.5 and t >= 1.5 and beat >= 0.52:
        return "POSITIVE"
    if alpha <= -1.0 and t >= 1.5:
        return "NEGATIVE_USABLE"
    return "NEUTRAL"


def main():
    print("=== exp153: Form 4 cluster signal backtest ===")
    print("Loading cached Form 4 transactions...")
    txs = load_all_transactions()
    print(f"  {len(txs)} total transactions across {len({t['ticker'] for t in txs})} tickers")

    # Run multiple cluster variants. Headline = V1 (CMP 2012-style).
    variants = {
        "V1_baseline_2i_50k_14d": dict(min_insiders=2, min_dollar=50_000, window_days=14,
                                        require_csuite=False),
        "V2_strict_2i_100k_csuite": dict(min_insiders=2, min_dollar=100_000, window_days=14,
                                          require_csuite=True),
        "V3_3i_100k_14d": dict(min_insiders=3, min_dollar=100_000, window_days=14,
                                require_csuite=False),
    }

    all_clusters = {}
    for name, kw in variants.items():
        c = find_cluster_buys(txs, **kw)
        all_clusters[name] = c
        print(f"  {name}: {len(c)} cluster signals "
              f"({len({x['ticker'] for x in c})} unique tickers)")

    # Universe = all tickers that appear in any cluster
    universe = sorted({c["ticker"] for v in all_clusters.values() for c in v})
    print(f"  Universe for price fetch: {len(universe)} tickers")

    all_start = min(w[0] for w in WINDOWS.values())
    all_end = max(w[1] for w in WINDOWS.values())
    prices = fetch_prices(universe, all_start, all_end)

    results = {
        "experiment": "exp153_form4_insider_cluster",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "n_transactions_in_cache": len(txs),
        "n_unique_tickers_in_cache": len({t["ticker"] for t in txs}),
        "windows": {},
    }
    for vname, clusters in all_clusters.items():
        print(f"\n--- Variant {vname} ---")
        results["windows"][vname] = {}
        for wname, (ws, we) in WINDOWS.items():
            r = evaluate_window(clusters, prices, ws, we, f"{vname}/{wname}")
            results["windows"][vname][wname] = r
            if r.get("skipped"):
                print(f"  {wname}: SKIPPED")
            else:
                s20 = r["20d"]
                print(f"  {wname}: n={r['n_evaluable']} "
                      f"alpha20d={s20.get('mean_alpha_pct',0):.2f}pp "
                      f"t={s20.get('t_stat',0):.2f} "
                      f"beat={s20.get('beat_spy_rate',0):.2%}")

    # Headline verdict from V1 / W6
    w6 = results["windows"].get("V1_baseline_2i_50k_14d", {}).get("W6", {})
    w3 = results["windows"].get("V1_baseline_2i_50k_14d", {}).get("W3", {})
    results["headline_verdict"] = verdict_from_w6(w6) if w6 else "INSUFFICIENT_DATA"

    out_path = OUT / "exp153_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {out_path}")
    print(f"VERDICT (V1/W6): {results['headline_verdict']}")
    return results


if __name__ == "__main__":
    main()
