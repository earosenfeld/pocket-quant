"""exp248 — SEC 8-K × Form 4 CONJUNCTION signal.

Hypothesis: individually, bullish 8-K events (exp150/152) failed OOS and Form 4
insider clusters (exp153) were underpowered. Their CONJUNCTION — a bullish 8-K
corporate event AND a concurrent insider cluster-buy on the SAME ticker — may
carry edge where neither alone did (two independent confirmations of one thesis).

BUY_CONJUNCTION = bullish 8-K (Item 1.01 / 2.01 / 8.01) within ±5 trading days
of a Form 4 cluster-buy (≥2 insiders, ≥$50k combined) for the same ticker.

Reuses:
  - output/form4_cache/        (exp153 — Form 4 P-code transactions, rich on W6)
  - output/sec_8k_w3_cache.json (exp152 — W3 8-K filings, 2019-04→2022-04)
  - W6 8-K (2022-04→2025-04) is NOT cached, so we pull it once here via the
    exp152 shard fetcher and cache it (output/sec_8k_w6_cache.json). The
    expensive Form 4 backfill is reused untouched.

Windows:
  - W6 (2022-04-01 → 2025-04-01) — primary; where Form 4 clusters are dense.
  - W3 (2019-04-01 → 2022-04-01) — OOS; Form 4 is thin here (exp153 found 7).
"""
from __future__ import annotations

import json
import logging
import statistics as st
from datetime import date, datetime, timedelta
from pathlib import Path

from sec_8k_signal import OUTPUT_DIR, _classify, _load_ticker_cik_map
from exp152_oos_w3 import fetch_8k_window, _yf_history_window, _forward_returns
from form4_insider_signal import find_cluster_buys, load_all_transactions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("exp248")

# Task spec: bullish 8-K item set (note: 7.01 excluded per task — it's Reg FD,
# the most heterogeneous; we keep the conjunction tighter than exp150's set).
BULL_8K_ITEMS = {"1.01", "2.01", "8.01"}

CONJUNCTION_WINDOW_TRADING_DAYS = 5
# ±5 trading days ≈ ±7 calendar days. We match on calendar days for simplicity.
CONJ_CAL_DAYS = 7

WINDOWS = {
    "W6": (date(2022, 4, 1), date(2025, 4, 1)),
    "W3": (date(2019, 4, 1), date(2022, 4, 1)),
}

W6_CACHE = OUTPUT_DIR / "sec_8k_w6_cache.json"
W3_CACHE = OUTPUT_DIR / "sec_8k_w3_cache.json"


# ── 8-K data ────────────────────────────────────────────────────────────────

def load_8k_window(window: str) -> dict:
    """Return {ticker: [filing rows]} of 8-Ks within the window. Cache-first."""
    start, end = WINDOWS[window]
    cache = W6_CACHE if window == "W6" else W3_CACHE
    if cache.exists():
        try:
            c = json.loads(cache.read_text())
            if c.get("filings"):
                logger.info("Using cached %s 8-K dataset (%d tickers)",
                            window, len(c["filings"]))
                return c["filings"]
        except Exception:
            pass

    # Scrape (only happens for W6 the first time).
    logger.info("Scraping %s 8-K filings %s..%s", window, start, end)
    universe = _universe()
    cik_map = _load_ticker_cik_map()
    filings: dict = {}
    missed = []
    for i, t in enumerate(universe):
        cik = cik_map.get(t.upper())
        if not cik:
            missed.append(t)
            continue
        rows = fetch_8k_window(t, cik, start, end)
        filings[t] = rows
        logger.info("[%d/%d] %s: %d 8-Ks", i + 1, len(universe), t, len(rows))
    cache.write_text(json.dumps({
        "window": [str(start), str(end)],
        "filings": filings,
        "no_cik": missed,
        "_fetched_at": datetime.utcnow().timestamp(),
    }, indent=2))
    return filings


def _universe() -> list[str]:
    """Same tradeable universe as exp150/152."""
    r = json.loads((OUTPUT_DIR / "exp150_results.json").read_text())
    return sorted(set(r["universe"]) - set(r.get("no_cik", [])))


def bullish_8k_dates(filings: dict) -> dict[str, list[date]]:
    """Map ticker -> sorted list of dates with a bullish 8-K (1.01/2.01/8.01,
    no bearish item)."""
    out: dict[str, list[date]] = {}
    for ticker, rows in filings.items():
        ds = []
        for r in rows:
            items = {i.strip() for i in (r.get("items") or "").split(",") if i.strip()}
            if (items & BULL_8K_ITEMS) and _classify(r["items"]) != "BEARISH":
                try:
                    ds.append(datetime.strptime(r["filing_date"], "%Y-%m-%d").date())
                except Exception:
                    continue
        out[ticker] = sorted(set(ds))
    return out


# ── conjunction detection ─────────────────────────────────────────────────────

def find_conjunctions(clusters: list[dict], bull8k: dict[str, list[date]],
                      window: str) -> list[dict]:
    """For each Form 4 cluster in `window`, attach the nearest bullish 8-K within
    ±CONJ_CAL_DAYS. Entry date = later of the two events (both confirmations are
    only public once both have filed)."""
    start, end = WINDOWS[window]
    events = []
    for c in clusters:
        cd: date = c["date"].date() if hasattr(c["date"], "date") else c["date"]
        if not (start <= cd <= end):
            continue
        cand = bull8k.get(c["ticker"], [])
        near = [d for d in cand if abs((d - cd).days) <= CONJ_CAL_DAYS]
        if not near:
            continue
        # nearest 8-K to the cluster
        k8 = min(near, key=lambda d: abs((d - cd).days))
        entry = max(cd, k8)  # act only once both confirmations are public
        events.append({
            "ticker": c["ticker"],
            "cluster_date": cd.isoformat(),
            "k8_date": k8.isoformat(),
            "entry_date": entry.isoformat(),
            "n_insiders": int(c["n_insiders"]),
            "total_dollar": float(c["total_dollar"]),
            "gap_days": abs((k8 - cd).days),
        })
    # collapse duplicate entry dates per ticker (rare) keeping the first
    seen = set()
    uniq = []
    for e in sorted(events, key=lambda e: (e["ticker"], e["entry_date"])):
        key = (e["ticker"], e["entry_date"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    return uniq


# ── returns ────────────────────────────────────────────────────────────────

def attach_returns(events: list[dict], date_key: str, window: str,
                   price_cache: dict, spy) -> list[dict]:
    out = []
    for e in events:
        t = e["ticker"]
        if t not in price_cache:
            s, en = WINDOWS[window]
            price_cache[t] = _yf_history_window(t, s, en)
        px = price_cache[t]
        if px is None or px.empty:
            continue
        tr = _forward_returns(px, e[date_key], (5, 20))
        sr = _forward_returns(spy, e[date_key], (5, 20))
        if tr is None or sr is None:
            continue
        rec = dict(e)
        for h in (5, 20):
            a = tr.get(f"ret_{h}d")
            b = sr.get(f"ret_{h}d")
            rec[f"ret_{h}d"] = a
            rec[f"spy_{h}d"] = b
            rec[f"alpha_{h}d"] = (a - b) if (a is not None and b is not None) else None
        out.append(rec)
    return out


def summarize(events: list[dict], label: str) -> dict:
    out = {"label": label, "n_events": len(events), "horizons": {}}
    for h in (5, 20):
        rets = [e[f"ret_{h}d"] for e in events if e.get(f"ret_{h}d") is not None]
        alphas = [e[f"alpha_{h}d"] for e in events if e.get(f"alpha_{h}d") is not None]
        spys = [e[f"spy_{h}d"] for e in events if e.get(f"spy_{h}d") is not None]
        if not rets:
            out["horizons"][f"{h}d"] = {"n": 0}
            continue
        hit_spy = sum(1 for e in events
                      if e.get(f"ret_{h}d") is not None and e.get(f"spy_{h}d") is not None
                      and e[f"ret_{h}d"] > e[f"spy_{h}d"]) / len(rets)
        mean_alpha = st.mean(alphas) if alphas else None
        t_stat = None
        if alphas and len(alphas) > 1:
            sd = st.stdev(alphas)
            if sd > 0:
                t_stat = mean_alpha / (sd / len(alphas) ** 0.5)
        out["horizons"][f"{h}d"] = {
            "n": len(rets),
            "hit_rate_pos": round(sum(1 for r in rets if r > 0) / len(rets), 4),
            "hit_rate_vs_spy": round(hit_spy, 4),
            "mean_return": round(st.mean(rets), 5),
            "mean_spy": round(st.mean(spys), 5) if spys else None,
            "mean_alpha": round(mean_alpha, 5) if mean_alpha is not None else None,
            "alpha_t": round(t_stat, 3) if t_stat is not None else None,
        }
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def run_window(window: str, clusters_all: list[dict], spy) -> dict:
    start, end = WINDOWS[window]
    filings = load_8k_window(window)
    bull8k = bullish_8k_dates(filings)

    # component sets restricted to this window
    clusters_w = [c for c in clusters_all
                  if start <= (c["date"].date() if hasattr(c["date"], "date") else c["date"]) <= end]
    conj = find_conjunctions(clusters_all, bull8k, window)

    # 8-K-alone events (one per bullish-8K date)
    k8_events = []
    for t, ds in bull8k.items():
        for d in ds:
            k8_events.append({"ticker": t, "entry_date": d.isoformat()})

    # Form4-alone events
    f4_events = [{"ticker": c["ticker"],
                  "entry_date": (c["date"].date() if hasattr(c["date"], "date") else c["date"]).isoformat(),
                  "n_insiders": int(c["n_insiders"]), "total_dollar": float(c["total_dollar"])}
                 for c in clusters_w]

    price_cache: dict = {}
    conj_r = attach_returns(conj, "entry_date", window, price_cache, spy)
    f4_r = attach_returns(f4_events, "entry_date", window, price_cache, spy)
    k8_r = attach_returns(k8_events, "entry_date", window, price_cache, spy)

    return {
        "window": [str(start), str(end)],
        "n_form4_clusters": len(clusters_w),
        "n_bullish_8k": sum(len(v) for v in bull8k.values()),
        "conjunction": summarize(conj_r, "CONJUNCTION"),
        "form4_alone": summarize(f4_r, "FORM4_ALONE"),
        "k8_alone": summarize(k8_r, "8K_ALONE"),
        "conjunction_events": conj_r,
    }


def main():
    spy_w6 = _yf_history_window("SPY", *WINDOWS["W6"])
    spy_w3 = _yf_history_window("SPY", *WINDOWS["W3"])

    clusters_all = find_cluster_buys(load_all_transactions(),
                                     window_days=14, min_insiders=2, min_dollar=50_000)
    logger.info("Total Form 4 clusters (all history): %d", len(clusters_all))

    results = {
        "experiment": "exp248_8k_x_form4_conjunction",
        "spec": {
            "bull_8k_items": sorted(BULL_8K_ITEMS),
            "conjunction_window_trading_days": CONJUNCTION_WINDOW_TRADING_DAYS,
            "form4_min_insiders": 2, "form4_min_dollar": 50_000,
        },
        "W6": run_window("W6", clusters_all, spy_w6),
        "W3": run_window("W3", clusters_all, spy_w3),
    }

    out = OUTPUT_DIR / "exp248_results.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    logger.info("Wrote %s", out)

    for w in ("W6", "W3"):
        r = results[w]
        print(f"\n=== {w} {r['window']} ===")
        print(f"  Form4 clusters: {r['n_form4_clusters']} | bullish 8-Ks: {r['n_bullish_8k']}")
        for k in ("conjunction", "form4_alone", "k8_alone"):
            h = r[k]["horizons"]
            n = r[k]["n_events"]
            d20 = h.get("20d", {})
            print(f"  {k:14s} n={n:4d}  20d: alpha={d20.get('mean_alpha')} "
                  f"t={d20.get('alpha_t')} beatSPY={d20.get('hit_rate_vs_spy')}")


if __name__ == "__main__":
    main()
