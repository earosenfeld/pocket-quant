"""Standalone analyze: compute V1 cluster signals on current cache and produce
W3 + EXTRA window verdicts. Designed to be run independently of backfill in
case the backfill is interrupted.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from form4_insider_signal import load_all_transactions, find_cluster_buys

ROOT = Path(__file__).parent
OUT = ROOT / "output"

WINDOWS = {
    "W6": (datetime(2022, 4, 1), datetime(2025, 4, 1)),
    "W3": (datetime(2019, 4, 1), datetime(2022, 4, 1)),
    "EXTRA_2017_2019": (datetime(2017, 1, 1), datetime(2019, 4, 1)),
}

PRICE_CACHE = OUT / "exp153a_price_cache.parquet"


def fetch_prices(tickers, start, end):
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
    print(f"  Downloading {len(tickers)} tickers prices...", flush=True)
    for attempt in range(3):
        try:
            df = yf.download(tickers + ["SPY"], start=start - timedelta(days=5),
                             end=end + timedelta(days=40), progress=False,
                             auto_adjust=True, threads=True)["Close"]
            if isinstance(df, pd.Series):
                df = df.to_frame()
            break
        except Exception as e:
            wait = 20 * (attempt + 1)
            print(f"  yfinance failed ({e}); retry in {wait}s", flush=True)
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


def forward_return(prices, entry_date, hold_days):
    s = prices.dropna()
    if s.empty:
        return None
    i = s.index.searchsorted(pd.Timestamp(entry_date))
    if i >= len(s):
        return None
    entry_p = float(s.iloc[i])
    target = s.index[i] + pd.Timedelta(days=hold_days * 1.45)
    j = s.index.searchsorted(target)
    if j <= i:
        return None
    j = min(j, len(s) - 1)
    exit_p = float(s.iloc[j])
    if entry_p <= 0 or exit_p <= 0:
        return None
    return exit_p / entry_p - 1.0


def evaluate_window(signals, prices, ws, we, label):
    in_window = [s for s in signals if ws <= s["date"] <= we]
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
        sig5 = forward_return(prices[t], s["date"], 5)
        spy5 = forward_return(spy, s["date"], 5)
        sig20 = forward_return(prices[t], s["date"], 20)
        spy20 = forward_return(spy, s["date"], 20)
        if sig5 is not None and spy5 is not None:
            rows_5d.append({"ticker": t, "sig": sig5, "spy": spy5,
                            "alpha": sig5 - spy5})
        if sig20 is not None and spy20 is not None:
            rows_20d.append({"ticker": t, "sig": sig20, "spy": spy20,
                             "alpha": sig20 - spy20,
                             "n_insiders": s["n_insiders"],
                             "total_dollar": s["total_dollar"]})

    def stats(rows, h):
        if not rows:
            return {"horizon": f"{h}d", "n": 0, "skipped": True}
        a = np.array([r["alpha"] for r in rows])
        sig = np.array([r["sig"] for r in rows])
        spy = np.array([r["spy"] for r in rows])
        n = len(a)
        ma = float(a.mean())
        sem = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        t = ma / sem if sem > 0 else 0.0
        beat = float((a > 0).mean())
        return {
            "horizon": f"{h}d", "n": n,
            "mean_signal_ret_pct": round(float(sig.mean())*100, 3),
            "mean_spy_ret_pct": round(float(spy.mean())*100, 3),
            "mean_alpha_pct": round(ma*100, 3),
            "t_stat": round(t, 3),
            "beat_spy_rate": round(beat, 3),
            "median_alpha_pct": round(float(np.median(a))*100, 3),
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


def w3_verdict(w3_20d, n_threshold=30):
    if not w3_20d or w3_20d.get("skipped"):
        return "INSUFFICIENT_DATA"
    alpha = w3_20d["mean_alpha_pct"]
    t = abs(w3_20d["t_stat"])
    beat = w3_20d["beat_spy_rate"]
    n = w3_20d["n"]
    if n < n_threshold:
        return f"UNDERPOWERED_n{n}"
    if alpha >= 2.0 and t >= 1.5 and beat >= 0.55:
        return "SURVIVES"
    if alpha <= 0 or beat <= 0.50:
        return "NOISE"
    return "INCONCLUSIVE"


def main():
    print("=== exp153a analyze (V1 cluster on current cache) ===", flush=True)
    txs = load_all_transactions()
    print(f"  total tx: {len(txs)} across {len({t['ticker'] for t in txs})} tickers", flush=True)
    pre = sum(1 for t in txs if t["filing_date"] < "2022-04-01")
    pre_2019 = sum(1 for t in txs if t["filing_date"] < "2019-04-01")
    w3_tx = sum(1 for t in txs if "2019-04-01" <= t["filing_date"] < "2022-04-01")
    print(f"  pre-W6 (<2022-04): {pre} | pre-2019-04: {pre_2019} | W3 era: {w3_tx}", flush=True)

    # V1 cluster (CMP 2012-style)
    clusters = find_cluster_buys(txs, min_insiders=2, min_dollar=50_000, window_days=14)
    print(f"  V1 cluster signals: {len(clusters)} ({len({c['ticker'] for c in clusters})} unique tickers)", flush=True)
    for wname, (ws, we) in WINDOWS.items():
        n = sum(1 for c in clusters if ws <= c["date"] <= we)
        print(f"    {wname}: {n} signals", flush=True)

    price_uni = sorted({c["ticker"] for c in clusters})
    all_start = min(w[0] for w in WINDOWS.values())
    all_end = max(w[1] for w in WINDOWS.values())
    prices = fetch_prices(price_uni, all_start, all_end)

    results = {
        "experiment": "exp153a_form4_deep_oos",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "n_transactions_in_cache": len(txs),
        "n_unique_tickers_in_cache": len({t["ticker"] for t in txs}),
        "n_w3_tx": w3_tx,
        "n_v1_clusters": len(clusters),
        "windows": {},
    }
    for wname, (ws, we) in WINDOWS.items():
        r = evaluate_window(clusters, prices, ws, we, f"V1/{wname}")
        results["windows"][wname] = r
        if r.get("skipped"):
            print(f"  {wname}: SKIPPED", flush=True)
        else:
            s20 = r["20d"]
            print(f"  {wname}: n={r['n_evaluable']} alpha20d={s20.get('mean_alpha_pct',0):.2f}pp "
                  f"t={s20.get('t_stat',0):.2f} beat={s20.get('beat_spy_rate',0):.2%}", flush=True)

    w3 = results["windows"].get("W3", {}).get("20d", {})
    extra = results["windows"].get("EXTRA_2017_2019", {}).get("20d", {})
    results["w3_verdict"] = w3_verdict(w3)
    results["extra_verdict"] = w3_verdict(extra, n_threshold=10)
    print(f"\nW3 verdict: {results['w3_verdict']}", flush=True)
    print(f"EXTRA_2017_2019 verdict: {results['extra_verdict']}", flush=True)

    out_path = OUT / "exp153a_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Wrote {out_path}", flush=True)
    return results


if __name__ == "__main__":
    main()
