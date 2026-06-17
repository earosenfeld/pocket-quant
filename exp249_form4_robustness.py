"""
exp249 — Form 4 insider-cluster signal ROBUSTNESS characterization.

The Form 4 cluster-buy signal is the ONLY free-data signal in the sprint with a
real pulse (exp153 W6 +4.97pp t=3.55 beat 73.7%; exp248 Form4-alone +3.36pp
t=2.70 beat 69.6%). Before trusting/pursuing it, characterize rigorously:

1. Pool ALL V1 cluster signals; bootstrap a CI on the 20d alpha.
2. Decompose by insider ROLE, cluster SIZE, dollar-volume bucket; concentration.
3. Decay curve: alpha at day 1 / 5 / 10 / 20 — optimal hold.
4. Forward-collection status (exp172) — when is n>=30 OOS reachable?
5. VERDICT: PROMISING-PURSUE | NOISE.

Reuses form4_insider_signal.find_cluster_buys + the exp153 forward-return logic.
yfinance: cached parquet + 3-retry.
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

from form4_insider_signal import load_all_transactions, find_cluster_buys

ROOT = Path(__file__).parent
OUT = ROOT / "output"
PRICE_CACHE = OUT / "exp249_price_cache.parquet"
FALLBACK_CACHE = OUT / "exp153a_price_cache.parquet"

WINDOWS = {
    "W6": (datetime(2022, 4, 1), datetime(2025, 4, 1)),
    "W3": (datetime(2019, 4, 1), datetime(2022, 4, 1)),
}
HORIZONS = [1, 5, 10, 20]
RNG = np.random.default_rng(20260528)  # deterministic bootstrap


# ── prices ──────────────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    need = sorted(set(tickers) | {"SPY"})
    if PRICE_CACHE.exists():
        try:
            cached = pd.read_parquet(PRICE_CACHE)
            if (not [t for t in need if t not in cached.columns]
                    and cached.index.min() <= pd.Timestamp(start)
                    and cached.index.max() >= pd.Timestamp(end)):
                return cached
        except Exception:
            pass
    # seed from exp153a cache if present
    seed = None
    if FALLBACK_CACHE.exists():
        try:
            seed = pd.read_parquet(FALLBACK_CACHE)
        except Exception:
            seed = None
    print(f"  Downloading {len(need)} tickers (yfinance, 3-retry)...")
    df = None
    for attempt in range(3):
        try:
            df = yf.download(need, start=start - timedelta(days=5),
                             end=end + timedelta(days=40), progress=False,
                             auto_adjust=True, threads=True)["Close"]
            if isinstance(df, pd.Series):
                df = df.to_frame()
            break
        except Exception as e:
            wait = 20 * (attempt + 1)
            print(f"  yfinance failed ({e}); retry in {wait}s")
            time.sleep(wait)
    if df is None:
        if seed is not None:
            return seed
        return pd.DataFrame()
    if seed is not None:
        df = pd.concat([seed, df]).groupby(level=0).first()
    # normalize index to tz-naive ns so Timedelta arithmetic is lossless
    df.index = pd.to_datetime(df.index).tz_localize(None).as_unit("ns")
    df = df.sort_index()
    try:
        df.to_parquet(PRICE_CACHE)
    except Exception:
        pass
    return df


def forward_return(prices: pd.Series, entry_date: datetime, hold_days: int) -> float | None:
    """next-trading-day close -> hold_days-later close return (mirrors exp153)."""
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


# ── stats helpers ─────────────────────────────────────────────────────────────

def _agg(alphas: list[float]) -> dict:
    a = np.asarray(alphas, dtype=float)
    n = len(a)
    if n == 0:
        return {"n": 0}
    mean = float(a.mean())
    sem = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t = mean / sem if sem > 0 else 0.0
    return {
        "n": n,
        "mean_alpha_pct": round(mean * 100, 3),
        "median_alpha_pct": round(float(np.median(a)) * 100, 3),
        "t_stat": round(t, 3),
        "beat_spy_rate": round(float((a > 0).mean()), 3),
    }


def _bootstrap_ci(alphas: list[float], n_boot: int = 10000) -> dict:
    a = np.asarray(alphas, dtype=float)
    n = len(a)
    if n < 2:
        return {"n": n, "ci_low_pct": None, "ci_high_pct": None, "p_alpha_gt_0": None}
    idx = RNG.integers(0, n, size=(n_boot, n))
    boot_means = a[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean_alpha_pct": round(float(a.mean()) * 100, 3),
        "ci_low_pct": round(float(lo) * 100, 3),
        "ci_high_pct": round(float(hi) * 100, 3),
        "p_alpha_gt_0": round(float((boot_means > 0).mean()), 4),
        "n_boot": n_boot,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== exp249: Form 4 cluster robustness ===")
    txs = load_all_transactions()
    print(f"  {len(txs)} tx across {len({t['ticker'] for t in txs})} tickers; "
          f"{min(t['_date'] for t in txs).date()}..{max(t['_date'] for t in txs).date()}")

    clusters = find_cluster_buys(txs, min_insiders=2, min_dollar=50_000, window_days=14)
    print(f"  V1 clusters (>=2 insiders, >=$50k, 14d): {len(clusters)} "
          f"on {len({c['ticker'] for c in clusters})} tickers")

    universe = sorted({c["ticker"] for c in clusters})
    start = min(c["date"] for c in clusters)
    end = max(c["date"] for c in clusters)
    prices = fetch_prices(universe, start, end)
    have = set(prices.columns)
    spy = prices["SPY"] if "SPY" in have else None

    # Enrich each cluster with multi-horizon alpha + window label
    rows = []
    for c in clusters:
        t = c["ticker"]
        if t not in have or spy is None:
            continue
        d = c["date"]
        wlabel = None
        for wn, (ws, we) in WINDOWS.items():
            if ws <= d <= we:
                wlabel = wn
        rec = {"ticker": t, "date": d, "window": wlabel,
               "n_insiders": int(c["n_insiders"]),
               "total_dollar": float(c["total_dollar"]),
               "roles": list(c.get("roles", []))}
        ok20 = False
        for h in HORIZONS:
            sr = forward_return(prices[t], d, h)
            pr = forward_return(spy, d, h)
            rec[f"alpha_{h}d"] = (sr - pr) if (sr is not None and pr is not None) else None
            if h == 20 and rec[f"alpha_{h}d"] is not None:
                ok20 = True
        rec["evaluable_20d"] = ok20
        rows.append(rec)

    eval20 = [r for r in rows if r.get("alpha_20d") is not None]
    print(f"  {len(eval20)}/{len(rows)} clusters have measurable 20d alpha")

    results = {"experiment": "exp249_form4_robustness",
               "date": datetime.now().strftime("%Y-%m-%d"),
               "n_clusters_total": len(clusters),
               "n_clusters_evaluable_20d": len(eval20)}

    # ── 1. Pooled CI ─────────────────────────────────────────────────────────
    pooled = [r["alpha_20d"] for r in eval20]
    results["pooled_20d"] = {**_agg(pooled), **_bootstrap_ci(pooled)}
    results["by_window_20d"] = {}
    for wn in WINDOWS:
        wa = [r["alpha_20d"] for r in eval20 if r["window"] == wn]
        results["by_window_20d"][wn] = {**_agg(wa), **_bootstrap_ci(wa)}
    # clusters outside both windows (recent, 2025-04+)
    recent = [r["alpha_20d"] for r in eval20 if r["window"] is None]
    results["by_window_20d"]["OTHER_recent"] = _agg(recent)

    # ── 2a. Decompose by ROLE ────────────────────────────────────────────────
    def has(rec, role):  # role present in cluster
        return role in rec["roles"]
    role_groups = {
        "has_CEO": lambda r: has(r, "CEO"),
        "has_CFO": lambda r: has(r, "CFO"),
        "has_CEO_or_CFO": lambda r: has(r, "CEO") or has(r, "CFO"),
        "has_PRESIDENT": lambda r: has(r, "PRESIDENT"),
        "has_CHAIRMAN": lambda r: has(r, "CHAIRMAN"),
        "has_DIRECTOR": lambda r: has(r, "DIRECTOR"),
        "has_10PCT": lambda r: has(r, "10PCT"),
        "director_or_10pct_only": lambda r: not (has(r, "CEO") or has(r, "CFO")
                                                 or has(r, "PRESIDENT") or has(r, "COO")
                                                 or has(r, "CHAIRMAN")),
    }
    results["by_role_20d"] = {
        g: _agg([r["alpha_20d"] for r in eval20 if fn(r)])
        for g, fn in role_groups.items()
    }

    # ── 2b. Decompose by CLUSTER SIZE ────────────────────────────────────────
    results["by_size_20d"] = {
        "size_2": _agg([r["alpha_20d"] for r in eval20 if r["n_insiders"] == 2]),
        "size_3plus": _agg([r["alpha_20d"] for r in eval20 if r["n_insiders"] >= 3]),
    }

    # ── 2c. Decompose by DOLLAR VOLUME ───────────────────────────────────────
    dollar_buckets = [("50k_250k", 50_000, 250_000), ("250k_1m", 250_000, 1_000_000),
                      ("1m_plus", 1_000_000, float("inf"))]
    results["by_dollar_20d"] = {
        name: _agg([r["alpha_20d"] for r in eval20 if lo <= r["total_dollar"] < hi])
        for name, lo, hi in dollar_buckets
    }

    # ── 2d. CONCENTRATION ────────────────────────────────────────────────────
    by_tkr = defaultdict(list)
    for r in eval20:
        by_tkr[r["ticker"]].append(r["alpha_20d"])
    tkr_contrib = sorted(((t, len(v), round(float(np.mean(v)) * 100, 2),
                           round(float(np.sum(v)) * 100, 2))
                          for t, v in by_tkr.items()),
                         key=lambda x: x[3], reverse=True)
    # leave-one-ticker-out: drop the single biggest-sum-alpha ticker, recompute mean
    pooled_arr = np.asarray(pooled)
    full_mean = float(pooled_arr.mean())
    loo = {}
    for t in [tkr_contrib[0][0]] if tkr_contrib else []:
        rest = [r["alpha_20d"] for r in eval20 if r["ticker"] != t]
        loo[t] = {"n_dropped": len(eval20) - len(rest),
                  "mean_alpha_pct_without": round(float(np.mean(rest)) * 100, 3),
                  **{k: v for k, v in _agg(rest).items() if k in ("t_stat", "beat_spy_rate")}}
    # top-3 tickers' share of total positive alpha
    total_sum = sum(c[3] for c in tkr_contrib)
    top3_sum = sum(c[3] for c in tkr_contrib[:3])
    results["concentration"] = {
        "n_unique_tickers": len(by_tkr),
        "top10_tickers_by_total_alpha": [
            {"ticker": t, "n": n, "mean_alpha_pct": m, "sum_alpha_pct": s}
            for t, n, m, s in tkr_contrib[:10]],
        "top3_share_of_total_alpha_pct": round(top3_sum / total_sum * 100, 1) if total_sum else None,
        "leave_top_ticker_out": loo,
        "full_mean_alpha_pct": round(full_mean * 100, 3),
    }

    # ── 3. DECAY curve ───────────────────────────────────────────────────────
    decay = {}
    for h in HORIZONS:
        col = [r[f"alpha_{h}d"] for r in rows if r.get(f"alpha_{h}d") is not None]
        st = _agg(col)
        # per-day alpha efficiency (mean alpha / trading days)
        st["alpha_per_day_pct"] = round(st["mean_alpha_pct"] / h, 4) if st.get("n") else None
        decay[f"{h}d"] = st
    results["decay"] = decay

    # ── 4. Forward-collection status ─────────────────────────────────────────
    try:
        fwd = json.load(open(OUT / "form4_forward_signals.json"))
    except Exception:
        fwd = []
    n_fwd = len(fwd)
    n_fwd_20 = sum(1 for s in fwd if s.get("outcome_20d") is not None)
    # historical cluster firing rate -> ETA to n>=30 forward signals
    span_days = (max(c["date"] for c in clusters) - min(c["date"] for c in clusters)).days
    clusters_per_year = len(clusters) / (span_days / 365.25) if span_days else 0
    # but forward collection only counts NEW clusters from collection start; use
    # recent-3yr rate as the honest forward expectation
    recent_clusters = [c for c in clusters if c["date"] >= datetime(2022, 4, 1)]
    recent_span = (max(c["date"] for c in recent_clusters) - datetime(2022, 4, 1)).days
    recent_rate_yr = len(recent_clusters) / (recent_span / 365.25) if recent_span else 0
    months_to_30 = round(30 / (recent_rate_yr / 12), 1) if recent_rate_yr else None
    results["forward_collection"] = {
        "n_forward_signals_logged": n_fwd,
        "n_with_20d_outcome": n_fwd_20,
        "historical_clusters_per_year_full": round(clusters_per_year, 1),
        "recent_clusters_per_year_2022plus": round(recent_rate_yr, 1),
        "est_months_to_n30_forward": months_to_30,
        "note": ("forward log is empty; collect_forward_signals() must be wired "
                 "into the daily runner to begin accumulating OOS samples"),
    }

    OUT.joinpath("exp249_results.json").write_text(json.dumps(results, indent=2, default=str))
    print("\nWrote output/exp249_results.json")

    # console summary
    p = results["pooled_20d"]
    print(f"\nPOOLED 20d: n={p['n']} alpha={p['mean_alpha_pct']}pp "
          f"CI[{p['ci_low_pct']},{p['ci_high_pct']}] t={p['t_stat']} "
          f"beat={p['beat_spy_rate']:.0%} P(a>0)={p['p_alpha_gt_0']}")
    for wn in ("W6", "W3"):
        w = results["by_window_20d"][wn]
        print(f"  {wn}: n={w['n']} alpha={w.get('mean_alpha_pct')}pp "
              f"CI[{w.get('ci_low_pct')},{w.get('ci_high_pct')}] t={w.get('t_stat')}")
    print("Decay:", {h: decay[h]["mean_alpha_pct"] for h in decay})
    return results


if __name__ == "__main__":
    main()
