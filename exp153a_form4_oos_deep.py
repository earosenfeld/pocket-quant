"""
exp153a — Deep OOS validation of the Form 4 insider cluster signal.

Goal: get the W3 (2019-04 → 2022-04) sample to n ≥ 30 cluster signals by
backfilling deeper Form 4 history across a wider universe, then re-running
the IDENTICAL signal logic from exp153.

Also run a 2017-01 → 2019-04 extra window as independent confirmation.

Decision (same as other OOS tests):
- SURVIVES: W3 alpha20d ≥ +2pp AND |t| ≥ 1.5 AND beat-SPY ≥ 55%
- INCONCLUSIVE: in between
- NOISE: alpha ≤ 0 OR beat-SPY ≤ 50%
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from form4_insider_signal import (
    CACHE_DIR,
    _get,
    _list_form4_filings,
    _fetch_form4_txs,
    get_ticker_cik_map,
    load_all_transactions,
    find_cluster_buys,
    parse_form4_xml,
    REQ_DELAY,
)
from discovery import BROAD_UNIVERSE

ROOT = Path(__file__).parent
OUT = ROOT / "output"

WINDOWS = {
    "W6": (datetime(2022, 4, 1), datetime(2025, 4, 1)),
    "W3": (datetime(2019, 4, 1), datetime(2022, 4, 1)),
    "EXTRA_2017_2019": (datetime(2017, 1, 1), datetime(2019, 4, 1)),
}

PRICE_CACHE = OUT / "exp153a_price_cache.parquet"

# ETFs / non-Form-4 instruments to skip
ETFS = {
    "SPY","QQQ","IWM","DIA","VTI","VOO","IVV","RSP","VEA","VWO","VXUS","EFA",
    "EEM","IEMG","XLK","XLF","XLE","XLV","XLI","XLP","XLU","XLY","XLB","XLC",
    "VGT","SCHG","SCHD","VYM","MGK","IWY","SMH","SOXX","ARKK","ARKW","ARKG",
    "BOTZ","AIQ","BND","AGG","TLT","BIL","IEI","HYG","GLD","GLDM","SLV","VNQ",
    "SCHH","VEU","EDV","PRVMF","BRK-B","ARM",
    # CVR/CUSIP and non-tradeable
    "000CVR000","111CVR111","INTL","PATH",
}


def merged_backfill(tickers: list[str], target_start: str = "2017-01-01",
                     end: str | None = None,
                     max_filings: int = 600, verbose: bool = True) -> dict:
    """Pull Form 4 history with merge into existing cache (no destructive replace).

    For each ticker:
      - If cache already reaches back to target_start, skip.
      - Otherwise pull filings in [target_start, end], merge transactions,
        dedupe by (insider_name, filing_date, shares, price).
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    tmap = get_ticker_cik_map()
    summary: dict[str, dict] = {}
    n = len(tickers)
    for i, ticker in enumerate(tickers):
        if ticker in ETFS:
            summary[ticker] = {"status": "etf_skip"}
            continue
        cik = tmap.get(ticker.upper())
        if not cik:
            if verbose:
                print(f"[{i+1}/{n}] {ticker}: no CIK")
            summary[ticker] = {"status": "no_cik"}
            continue
        cache_path = CACHE_DIR / f"CIK{int(cik):010d}.json"
        existing_txs = []
        existing_min = None
        if cache_path.exists():
            try:
                d = json.loads(cache_path.read_text())
                existing_txs = d.get("transactions", [])
                if existing_txs:
                    existing_min = min(t["filing_date"] for t in existing_txs
                                        if "filing_date" in t)
            except Exception:
                pass
        if existing_min is not None and existing_min <= target_start:
            if verbose:
                print(f"[{i+1}/{n}] {ticker}: cache reaches {existing_min} ({len(existing_txs)} tx) — skip")
            summary[ticker] = {"status": "cached_deep", "n_tx": len(existing_txs)}
            continue

        if verbose:
            print(f"[{i+1}/{n}] {ticker} (CIK {cik}): pulling {target_start}..{end} (existing min={existing_min}, n={len(existing_txs)})")
        filings = _list_form4_filings(cik, target_start, end)
        filings = filings[:max_filings]
        if verbose:
            print(f"    {len(filings)} Form 4 filings; fetching XML...")

        new_txs: list[dict] = []
        for f in filings:
            try:
                new_txs.extend(_fetch_form4_txs(cik, f, ticker))
            except Exception:
                continue

        # Merge with existing — dedupe by (insider, date, shares, price)
        def _key(t):
            return (t.get("insider_name",""), t.get("filing_date",""),
                    round(t.get("shares",0),2), round(t.get("price",0),4))
        merged_map = { _key(t): t for t in existing_txs }
        for t in new_txs:
            merged_map.setdefault(_key(t), t)
        merged = list(merged_map.values())
        cache_path.write_text(json.dumps({
            "cached_at": time.time(),
            "ticker": ticker,
            "cik": cik,
            "transactions": merged,
        }))
        if verbose:
            print(f"    parsed {len(new_txs)} new; total merged = {len(merged)}")
        summary[ticker] = {
            "status": "fetched",
            "n_filings": len(filings),
            "n_new_tx": len(new_txs),
            "n_total_tx": len(merged),
        }
    return summary


# ── Backtest functions (copied identically from exp153) ───────────────────────

def fetch_prices(tickers: list[str], start: datetime, end: datetime) -> pd.DataFrame:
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
    print(f"  Downloading {len(tickers)} tickers prices {start.date()}..{end.date()}...")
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


def evaluate_window(signals, prices, win_start, win_end, label) -> dict:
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
                            "alpha": sig_ret_5 - spy_ret_5})
        if sig_ret_20 is not None and spy_ret_20 is not None:
            rows_20d.append({"ticker": t, "sig": sig_ret_20, "spy": spy_ret_20,
                             "alpha": sig_ret_20 - spy_ret_20,
                             "n_insiders": s["n_insiders"],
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
            "horizon": f"{h}d", "n": n,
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


def w3_verdict(w3_20d) -> str:
    if not w3_20d or w3_20d.get("skipped"):
        return "INSUFFICIENT_DATA"
    alpha = w3_20d["mean_alpha_pct"]
    t = abs(w3_20d["t_stat"])
    beat = w3_20d["beat_spy_rate"]
    n = w3_20d["n"]
    if n < 30:
        return "UNDERPOWERED"
    if alpha >= 2.0 and t >= 1.5 and beat >= 0.55:
        return "SURVIVES"
    if alpha <= 0 or beat <= 0.50:
        return "NOISE"
    return "INCONCLUSIVE"


# ── Build universe ────────────────────────────────────────────────────────────

def build_universe() -> list[str]:
    """Focused universe — only tickers likely to have P-code cluster activity.

    Skip BROAD_UNIVERSE mega-caps where insiders almost never open-market buy.
    Focus on:
      - Confirmed W6 cluster tickers from exp153 (highest yield)
      - Watchlist
      - Curated small/mid caps with active insider buying patterns
    """
    u = yaml.safe_load(open(ROOT / "universe.yaml"))
    watch = set()
    for acct in u.get("accounts", {}).values():
        for t in acct.get("tickers", []):
            watch.add(t)
        for t in acct.get("current_holdings", []):
            watch.add(t)
    # Confirmed W6 cluster tickers from exp153 — highest yield for W3 too
    W6_CONFIRMED = {
        "AVGO","BMY","BOOT","BRO","CHCO","CMI","COTY","DKL","DVN","EMR",
        "GBCI","INTC","MGPI","MIDD","MPC","MRK","NEE","NGL","RLI","SAIC","SFNC",
    }
    # Tier-2: small/mid-caps known for active insider buying (incl. 2019-2022)
    HIGH_DENSITY = {
        # Regional banks
        "BANR","FFBC","HOMB","NBHC","WAFD","CFR","ZION","HBAN","FITB",
        "BPOP","COLB","CATY","CVBF","FFIN","UCBI","INDB",
        # Energy E&P (heavy insider buying during 2020 oil crash)
        "ARLP","CEIX","HCC","NOG","SM","CIVI","CHK","AR","RRC",
        "MUR","CPE","KOS","MTDR","PR","CRC","SWN",
        # Mid-cap REITs/insurers (frequent insider buys 2020 covid)
        "TWO","MFA","NYMT","ARI","NSA",
    }
    universe = (watch | W6_CONFIRMED | HIGH_DENSITY) - ETFS
    universe = {t for t in universe if t and (t.isalpha() or "-" in t or "." in t)}
    return sorted(universe)


def main():
    print("=== exp153a: Deep OOS Form 4 cluster signal ===")
    do_backfill = "--no-backfill" not in sys.argv

    universe = build_universe()
    print(f"Universe size (watchlist + BROAD_UNIVERSE, ETFs excluded): {len(universe)}")

    if do_backfill:
        print("\n--- Backfill phase (W3 + extra window) ---", flush=True)
        # First pull deep (2018-01-01 covers W3 fully) for tickers where cache
        # doesn't reach back; cap at 150 to keep per-ticker cost ~20s
        summary = merged_backfill(universe, target_start="2018-01-01",
                                   max_filings=150, verbose=True)
        # Counts
        statuses = defaultdict(int)
        for v in summary.values():
            statuses[v["status"]] += 1
        print(f"Backfill summary: {dict(statuses)}")
        (OUT / "exp153a_backfill_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n--- Signal computation ---")
    txs = load_all_transactions()
    print(f"  Total tx in cache: {len(txs)} across {len({t['ticker'] for t in txs})} tickers")
    pre_2022_tx = sum(1 for t in txs if t["filing_date"] < "2022-04-01")
    print(f"  Pre-W6 tx (< 2022-04-01): {pre_2022_tx}")

    # V1 cluster (identical to exp153)
    clusters = find_cluster_buys(txs, min_insiders=2, min_dollar=50_000, window_days=14)
    print(f"  V1 cluster signals: {len(clusters)} ({len({c['ticker'] for c in clusters})} tickers)")

    # By window count
    for wname, (ws, we) in WINDOWS.items():
        n = sum(1 for c in clusters if ws <= c["date"] <= we)
        print(f"    {wname}: {n} signals")

    # Universe for price fetch = all tickers in clusters
    price_uni = sorted({c["ticker"] for c in clusters})
    all_start = min(w[0] for w in WINDOWS.values())
    all_end = max(w[1] for w in WINDOWS.values())
    prices = fetch_prices(price_uni, all_start, all_end)

    results = {
        "experiment": "exp153a_form4_deep_oos",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "n_transactions_in_cache": len(txs),
        "n_unique_tickers_in_cache": len({t["ticker"] for t in txs}),
        "n_universe_attempted": len(universe),
        "n_v1_clusters": len(clusters),
        "windows": {},
    }
    for wname, (ws, we) in WINDOWS.items():
        r = evaluate_window(clusters, prices, ws, we, f"V1/{wname}")
        results["windows"][wname] = r
        if r.get("skipped"):
            print(f"  {wname}: SKIPPED")
        else:
            s20 = r["20d"]
            print(f"  {wname}: n={r['n_evaluable']} alpha20d={s20.get('mean_alpha_pct',0):.2f}pp "
                  f"t={s20.get('t_stat',0):.2f} beat={s20.get('beat_spy_rate',0):.2%}")

    w3 = results["windows"].get("W3", {}).get("20d", {})
    verdict = w3_verdict(w3)
    results["w3_verdict"] = verdict
    print(f"\nW3 VERDICT: {verdict}")

    out_path = OUT / "exp153a_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Wrote {out_path}")
    return results


if __name__ == "__main__":
    main()
