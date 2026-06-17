"""
exp88: Form 4 insider buying CLUSTER signal.

Tests whether 2+ insider purchases of own stock within 7 days (combined >$100k,
1+ C-suite) outperform standalone insider buys or SPY.

Window: 2022-04-01 to 2025-04-01 (W6 holdout).
Hold: 90 calendar days (Cohen/Malloy/Pomorski 2012 window).
Position: equal-weight, max 10 concurrent.

Variants:
  V0  any purchase (sanity baseline, no cluster req)
  V1  >=2 insiders, >=$100k combined, 1+ C-suite
  V2  >=3 insiders, >=$250k combined, 1+ C-suite (stricter)
  V3  >=2 insiders, >=$100k combined, 1+ CEO specifically (strongest)
  V4  V1 + cross-check against inst_score top quintile (overlay) -- skipped if no inst data
"""
from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / "output" / "form4_cache"
OUT_DIR = ROOT / "output"

WINDOW_START = datetime(2022, 4, 1)
WINDOW_END = datetime(2025, 4, 1)
HOLD_DAYS = 90
MAX_CONCURRENT = 10
SLIPPAGE_BPS = 3.0

CSUITE = {"CEO", "CHIEF_EXECUTIVE", "CFO", "CHIEF_FINANCIAL",
          "COO", "CHIEF_OPERATING", "PRESIDENT", "CHAIRMAN"}
CEO_ROLES = {"CEO", "CHIEF_EXECUTIVE"}


def load_all_transactions() -> list[dict]:
    txs: list[dict] = []
    for f in glob.glob(str(CACHE_DIR / "*.json")):
        try:
            data = json.load(open(f))
        except Exception:
            continue
        for t in data.get("transactions", []):
            try:
                t["_date"] = datetime.strptime(t["filing_date"], "%Y-%m-%d")
            except Exception:
                continue
            txs.append(t)
    txs.sort(key=lambda x: x["_date"])
    return txs


def find_clusters(txs_by_ticker, *, min_insiders, min_dollar,
                  require_csuite, require_ceo=False, window_days=7):
    """Greedy cluster builder per ticker; non-overlapping windows."""
    out = []
    for ticker, txs in txs_by_ticker.items():
        i = 0
        while i < len(txs):
            t = txs[i]
            window = [t]
            j = i + 1
            while j < len(txs) and (txs[j]["_date"] - t["_date"]).days <= window_days:
                window.append(txs[j])
                j += 1
            insiders = {x["insider_name"] for x in window}
            total = sum(x.get("dollar_value", 0) or 0 for x in window)
            roles = {x.get("role_label", "") for x in window}
            ok = (len(insiders) >= min_insiders
                  and total >= min_dollar
                  and (not require_csuite or (roles & CSUITE))
                  and (not require_ceo or (roles & CEO_ROLES)))
            if ok:
                out.append({
                    "date": t["_date"],
                    "ticker": ticker,
                    "n_insiders": len(insiders),
                    "total_dollar": float(total),
                    "roles": sorted(roles),
                })
                i = j  # skip consumed
            else:
                i += 1
    return out


def fetch_forward_returns(signals: list[dict]) -> list[dict]:
    """Attach 90d forward return per signal using yfinance Adj Close."""
    tickers = sorted({s["ticker"] for s in signals})
    if not tickers:
        return []
    start = min(s["date"] for s in signals) - timedelta(days=5)
    end = max(s["date"] for s in signals) + timedelta(days=HOLD_DAYS + 30)
    print(f"  Fetching prices for {len(tickers)} tickers {start.date()}..{end.date()}")
    px = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.sort_index()
    enriched = []
    for s in signals:
        t = s["ticker"]
        if t not in px.columns:
            continue
        ser = px[t].dropna()
        if ser.empty:
            continue
        # Entry: next trading day at/after signal date
        entry_idx = ser.index.searchsorted(pd.Timestamp(s["date"]))
        if entry_idx >= len(ser):
            continue
        entry_price = float(ser.iloc[entry_idx])
        exit_target = ser.index[entry_idx] + timedelta(days=HOLD_DAYS)
        exit_idx = min(ser.index.searchsorted(exit_target), len(ser) - 1)
        if exit_idx <= entry_idx:
            continue
        exit_price = float(ser.iloc[exit_idx])
        gross_ret = exit_price / entry_price - 1.0
        # 3bps each side = 6bps round-trip
        net_ret = gross_ret - 2 * SLIPPAGE_BPS / 10000.0
        s2 = dict(s)
        s2["entry_date"] = ser.index[entry_idx].to_pydatetime()
        s2["exit_date"] = ser.index[exit_idx].to_pydatetime()
        s2["gross_ret"] = gross_ret
        s2["net_ret"] = net_ret
        enriched.append(s2)
    return enriched


def fetch_spy_benchmark(start: datetime, end: datetime) -> pd.Series:
    spy = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]
    return spy.dropna()


def simulate_portfolio(signals: list[dict], spy: pd.Series) -> dict:
    """Equal-weight, max-10 concurrent, 90d hold. Returns metrics."""
    if not signals:
        return {"n_trades": 0, "sharpe_gross": None, "sharpe_net": None,
                "cagr_gross": None, "cagr_net": None, "max_dd": None,
                "win_rate": None, "avg_hold_days": None}
    signals = sorted(signals, key=lambda s: s["entry_date"])
    # Build daily portfolio of open trades
    dates = spy.loc[WINDOW_START:WINDOW_END].index
    open_trades = []
    daily_ret_gross = []
    daily_ret_net = []
    accepted = []
    sig_idx = 0
    for d in dates:
        # Open new trades
        while sig_idx < len(signals) and signals[sig_idx]["entry_date"] <= d.to_pydatetime():
            if len(open_trades) < MAX_CONCURRENT:
                accepted.append(signals[sig_idx])
                open_trades.append(signals[sig_idx])
            sig_idx += 1
        # Close trades whose exit_date passed
        open_trades = [t for t in open_trades if t["exit_date"] > d.to_pydatetime()]
        # Daily return is average of open trades' per-period return spread evenly
        # Approximation: amortize each trade's total return across its holding days
        g_sum = n_sum = 0.0
        for t in open_trades:
            hold = max((t["exit_date"] - t["entry_date"]).days, 1)
            g_sum += t["gross_ret"] / hold
            n_sum += t["net_ret"] / hold
        if open_trades:
            daily_ret_gross.append(g_sum / len(open_trades))
            daily_ret_net.append(n_sum / len(open_trades))
        else:
            daily_ret_gross.append(0.0)
            daily_ret_net.append(0.0)

    if not accepted:
        return {"n_trades": 0, "sharpe_gross": None}

    g = np.array(daily_ret_gross)
    n = np.array(daily_ret_net)
    eq_g = np.cumprod(1 + g)
    eq_n = np.cumprod(1 + n)
    years = len(g) / 252.0
    cagr_g = eq_g[-1] ** (1 / years) - 1 if years > 0 else 0
    cagr_n = eq_n[-1] ** (1 / years) - 1 if years > 0 else 0
    sharpe_g = (g.mean() * 252) / (g.std() * math.sqrt(252)) if g.std() > 0 else 0
    sharpe_n = (n.mean() * 252) / (n.std() * math.sqrt(252)) if n.std() > 0 else 0
    peak = np.maximum.accumulate(eq_n)
    max_dd = float(((eq_n - peak) / peak).min())
    wins = sum(1 for t in accepted if t["net_ret"] > 0)
    avg_hold = float(np.mean([(t["exit_date"] - t["entry_date"]).days for t in accepted]))

    top5 = sorted(accepted, key=lambda t: t["net_ret"], reverse=True)[:5]
    return {
        "n_trades": len(accepted),
        "n_signals_seen": len(signals),
        "sharpe_gross": round(float(sharpe_g), 3),
        "sharpe_net": round(float(sharpe_n), 3),
        "cagr_gross": round(float(cagr_g), 4),
        "cagr_net": round(float(cagr_n), 4),
        "max_dd": round(max_dd, 4),
        "win_rate": round(wins / len(accepted), 3),
        "avg_hold_days": round(avg_hold, 1),
        "top5": [
            {"ticker": t["ticker"], "entry": t["entry_date"].strftime("%Y-%m-%d"),
             "net_ret": round(t["net_ret"], 4), "n_insiders": t.get("n_insiders", 1),
             "total_dollar": t.get("total_dollar", 0)}
            for t in top5
        ],
    }


def spy_buy_hold(spy: pd.Series) -> dict:
    s = spy.loc[WINDOW_START:WINDOW_END]
    rets = s.pct_change().dropna().values
    years = len(rets) / 252.0
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1
    sharpe = (rets.mean() * 252) / (rets.std() * math.sqrt(252))
    eq = (1 + pd.Series(rets)).cumprod()
    peak = eq.cummax()
    dd = float(((eq - peak) / peak).min())
    return {"sharpe": round(float(sharpe), 3), "cagr": round(float(cagr), 4), "max_dd": round(dd, 4)}


def main():
    print("Loading Form 4 cache...")
    txs = load_all_transactions()
    print(f"  Total transactions parsed: {len(txs)}")
    txs_in_window = [t for t in txs if WINDOW_START <= t["_date"] <= WINDOW_END]
    print(f"  In window {WINDOW_START.date()}..{WINDOW_END.date()}: {len(txs_in_window)}")
    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for t in txs_in_window:
        by_ticker[t["ticker"]].append(t)
    for k in by_ticker:
        by_ticker[k].sort(key=lambda x: x["_date"])
    print(f"  Unique tickers in window: {len(by_ticker)}")

    variants = {
        "V0_any_purchase": dict(min_insiders=1, min_dollar=0, require_csuite=False),
        "V1_2plus_100k_csuite": dict(min_insiders=2, min_dollar=100_000, require_csuite=True),
        "V2_3plus_250k_csuite": dict(min_insiders=3, min_dollar=250_000, require_csuite=True),
        "V3_2plus_100k_ceo": dict(min_insiders=2, min_dollar=100_000, require_csuite=True, require_ceo=True),
    }

    print("\nFinding clusters...")
    clusters_by_variant = {}
    for name, kw in variants.items():
        c = find_clusters(by_ticker, **kw)
        clusters_by_variant[name] = c
        print(f"  {name}: {len(c)} clusters, {len({x['ticker'] for x in c})} unique tickers")

    print("\nFetching SPY benchmark...")
    spy = fetch_spy_benchmark(WINDOW_START - timedelta(days=5),
                              WINDOW_END + timedelta(days=HOLD_DAYS + 30))
    spy_metrics = spy_buy_hold(spy)
    print(f"  SPY buy-hold: {spy_metrics}")

    print("\nSimulating each variant...")
    results = {"window": [WINDOW_START.strftime("%Y-%m-%d"), WINDOW_END.strftime("%Y-%m-%d")],
               "spy_buy_hold": spy_metrics, "variants": {}}
    for name, clusters in clusters_by_variant.items():
        if not clusters:
            results["variants"][name] = {"n_clusters": 0, "skipped": True}
            continue
        enriched = fetch_forward_returns(clusters)
        metrics = simulate_portfolio(enriched, spy)
        metrics["n_clusters_found"] = len(clusters)
        metrics["unique_tickers"] = len({c["ticker"] for c in clusters})
        metrics["fire_rate_per_year"] = round(len(clusters) / 3.0, 1)
        results["variants"][name] = metrics
        print(f"  {name}: {metrics}")

    # Inst_score baseline (from CLAUDE.md): Sharpe 1.67 / CAGR 23.6% (gross W6)
    results["inst_score_baseline_w6"] = {
        "sharpe_gross": 1.67, "cagr_gross": 0.236, "max_dd": -0.137,
        "source": "exp8/exp11, CLAUDE.md Strategy V2"
    }

    out_path = OUT_DIR / "exp88_results.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {out_path}")
    return results


if __name__ == "__main__":
    main()
