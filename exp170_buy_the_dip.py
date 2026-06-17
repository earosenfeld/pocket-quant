"""
exp170 — BUY-the-dip timing test on TIER_S tickers.

Hypothesis: A >=5% intraday drop on a TIER_S ticker WITHOUT a fundamental
news catalyst is a short-term mean-reversion opportunity (Lehmann 1990,
Lo-MacKinlay 1990). Test 5 variants vs SPY base rate on W6
(2022-04-01 -> 2025-04-01).

TIER_S universe (from output/ticker_edge_tiers.json): NIO, NVDA, T, META, ZM.

Variants:
  A: Buy next-day at OPEN if no bearish 8-K (1.03/4.02/5.02) in prior 5d
  B: Buy next-day at CLOSE if no bearish 8-K in prior 5d
  C: Buy at next-day OPEN only if drop is in top decile of historical 1d drops
  D: Buy at next-day OPEN only if VIX didn't spike >30% on event day
  E: Variant A + still require inst_score>0.03 (we have no historical
     inst_score grid for W6; use yfinance volume * institutional_cache proxy
     where available, else skip filter and label "E_unavailable").

Decision rules:
  SURVIVES: hit_rate_vs_spy >= 55% AND mean_alpha >= +3pp AND n>=30
  INCONCLUSIVE: borderline (one criterion missing)
  NOISE: otherwise

Verify: report variant counts and verdict; write findings + results.
"""

from __future__ import annotations

import json
import logging
import statistics as st
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp170")

ROOT = Path(__file__).parent
OUT = ROOT / "output"

TIER_S = ["NIO", "NVDA", "T", "META", "ZM"]
W6_START = "2022-04-01"
W6_END = "2025-04-01"
DROP_THRESHOLD = -0.05  # close-to-close
BEARISH_ITEMS = {"1.03", "4.02", "5.02"}
SEC_HEADERS = {"User-Agent": "pocket-quant research you@example.com"}
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
TICKERS_MAP = "https://www.sec.gov/files/company_tickers.json"


def yfin_history(ticker: str, start: str, end: str):
    import yfinance as yf
    last_err = None
    for wait in [0, 30, 60]:
        if wait:
            time.sleep(wait)
        try:
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
            if df is not None and not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                return df
        except Exception as e:
            last_err = e
    log.warning("yfinance failed %s: %s", ticker, last_err)
    return None


def fetch_8k_filings(ticker: str, cik: str) -> list[dict]:
    import requests
    try:
        time.sleep(0.15)
        r = requests.get(SEC_SUBMISSIONS.format(cik=cik), headers=SEC_HEADERS, timeout=20)
        if r.status_code != 200:
            return []
        data = r.json()
    except Exception as e:
        log.warning("SEC fetch failed %s: %s", ticker, e)
        return []
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    items_list = recent.get("items", [])
    out = []
    for i, form in enumerate(forms):
        if form != "8-K":
            continue
        items = items_list[i] if i < len(items_list) else ""
        out.append({"date": dates[i], "items": items})
    return out


def load_cik_map() -> dict:
    import requests
    try:
        r = requests.get(TICKERS_MAP, headers=SEC_HEADERS, timeout=20)
        data = r.json()
        return {row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()}
    except Exception as e:
        log.warning("cik map failed: %s", e)
        return {}


def has_bearish_5d_prior(filings: list[dict], event_date: pd.Timestamp) -> bool:
    cutoff = (event_date - timedelta(days=5)).date()
    ev = event_date.date()
    for f in filings:
        try:
            fd = datetime.strptime(f["date"], "%Y-%m-%d").date()
        except Exception:
            continue
        if cutoff <= fd <= ev:
            items = {s.strip() for s in f["items"].split(",") if s.strip()}
            if items & BEARISH_ITEMS:
                return True
    return False


def find_drop_events(prices, threshold=DROP_THRESHOLD) -> list[dict]:
    """Return list of {date, prev_close, close, drop_pct, intraday_pct} for big drops."""
    out = []
    close = prices["Close"]
    open_ = prices["Open"]
    for i in range(1, len(prices)):
        prev = float(close.iloc[i - 1])
        c = float(close.iloc[i])
        if prev <= 0:
            continue
        ret = (c / prev) - 1.0
        if ret <= threshold:
            out.append({
                "date": prices.index[i],
                "prev_close": prev,
                "close": c,
                "open": float(open_.iloc[i]),
                "drop_pct": ret,
            })
    return out


def forward_return(prices, entry_idx: int, entry_price: float, horizon: int) -> float | None:
    j = entry_idx + horizon
    if j >= len(prices) or entry_price <= 0:
        return None
    return float(prices["Close"].iloc[j]) / entry_price - 1.0


def summarize(rows: list[dict], horizon: int, label: str) -> dict:
    rets = [r[f"ret_{horizon}d"] for r in rows if r.get(f"ret_{horizon}d") is not None]
    alphas = [r[f"alpha_{horizon}d"] for r in rows if r.get(f"alpha_{horizon}d") is not None]
    if not rets:
        return {"label": label, "horizon": horizon, "n": 0}
    hit_pos = sum(1 for r in rets if r > 0) / len(rets)
    beat_spy = sum(1 for a in alphas if a > 0) / len(alphas) if alphas else None
    mean_alpha = st.mean(alphas) if alphas else None
    mean_ret = st.mean(rets)
    # max drawdown of equal-weight sequential returns
    eq = 1.0
    peak = 1.0
    maxdd = 0.0
    for r in rets:
        eq *= 1 + r
        peak = max(peak, eq)
        dd = (eq / peak) - 1.0
        maxdd = min(maxdd, dd)
    t_stat = None
    if alphas and len(alphas) > 1:
        sd = st.stdev(alphas)
        if sd > 0:
            t_stat = mean_alpha / (sd / len(alphas) ** 0.5)
    return {
        "label": label,
        "horizon": horizon,
        "n": len(rets),
        "hit_rate_pos": round(hit_pos, 4),
        "hit_rate_vs_spy": round(beat_spy, 4) if beat_spy is not None else None,
        "mean_return": round(mean_ret, 5),
        "mean_alpha_vs_spy": round(mean_alpha, 5) if mean_alpha is not None else None,
        "alpha_t": round(t_stat, 3) if t_stat is not None else None,
        "max_dd": round(maxdd, 4),
    }


def main():
    log.info("=== exp170 BUY-the-dip timing test on TIER_S ===")
    log.info("Universe: %s", TIER_S)
    log.info("Window: %s -> %s", W6_START, W6_END)

    log.info("Fetching SEC ticker->CIK map ...")
    cik_map = load_cik_map()
    log.info("CIK map size: %d", len(cik_map))

    # Fetch SPY + VIX
    log.info("Fetching SPY ...")
    spy = yfin_history("SPY", W6_START, W6_END)
    log.info("Fetching VIX ...")
    vix = yfin_history("^VIX", W6_START, W6_END)
    if spy is None:
        raise SystemExit("SPY fetch failed; abort")

    # Build per-ticker dict
    ticker_data = {}
    filings_by_ticker = {}
    for t in TIER_S:
        log.info("Fetching prices for %s ...", t)
        px = yfin_history(t, W6_START, W6_END)
        if px is None:
            log.warning("Skipping %s (no prices)", t)
            continue
        ticker_data[t] = px
        cik = cik_map.get(t)
        if cik:
            log.info("Fetching 8-K filings for %s (CIK %s) ...", t, cik)
            filings_by_ticker[t] = fetch_8k_filings(t, cik)
            log.info("  %d 8-K filings", len(filings_by_ticker[t]))
        else:
            log.warning("No CIK for %s", t)
            filings_by_ticker[t] = []

    # Build event list
    all_events = []
    for t, px in ticker_data.items():
        drops = find_drop_events(px)
        # historical drop distribution for variant C (top decile)
        hist_drops = sorted(d["drop_pct"] for d in drops)
        decile_cut = hist_drops[max(0, len(hist_drops) // 10 - 1)] if hist_drops else -1.0
        for d in drops:
            ev = {**d, "ticker": t}
            ev["bad_news_5d"] = has_bearish_5d_prior(filings_by_ticker.get(t, []), d["date"])
            ev["is_top_decile"] = d["drop_pct"] <= decile_cut
            # VIX spike on event day
            if vix is not None and len(vix) > 1:
                try:
                    idx = vix.index.searchsorted(d["date"])
                    if 1 <= idx < len(vix):
                        vix_prev = float(vix["Close"].iloc[idx - 1])
                        vix_now = float(vix["Close"].iloc[idx]) if vix.index[idx] == d["date"] else float(vix["Close"].iloc[idx - 1])
                        ev["vix_spike_pct"] = (vix_now / vix_prev) - 1.0 if vix_prev > 0 else 0.0
                    else:
                        ev["vix_spike_pct"] = 0.0
                except Exception:
                    ev["vix_spike_pct"] = 0.0
            all_events.append(ev)
    log.info("Total drop events found: %d", len(all_events))

    # For each event, compute returns under each entry timing
    # Entry: next-day open or next-day close
    for ev in all_events:
        t = ev["ticker"]
        px = ticker_data[t]
        try:
            idx = px.index.searchsorted(ev["date"])
        except Exception:
            continue
        # next-day entry
        nidx = idx + 1
        if nidx >= len(px):
            ev["entry_open"] = None
            ev["entry_close"] = None
            continue
        ev["entry_open"] = float(px["Open"].iloc[nidx])
        ev["entry_close"] = float(px["Close"].iloc[nidx])

        # forward returns
        for h in (5, 20):
            j_open = nidx + h
            j_close = nidx + h
            ev[f"ret_open_{h}d"] = (float(px["Close"].iloc[j_open]) / ev["entry_open"] - 1.0) if j_open < len(px) and ev["entry_open"] > 0 else None
            ev[f"ret_close_{h}d"] = (float(px["Close"].iloc[j_close]) / ev["entry_close"] - 1.0) if j_close < len(px) and ev["entry_close"] > 0 else None
            # SPY entry aligned to same calendar date
            try:
                sidx = spy.index.searchsorted(px.index[nidx])
                if sidx >= len(spy):
                    ev[f"spy_open_{h}d"] = None
                    ev[f"spy_close_{h}d"] = None
                    continue
                spy_entry_open = float(spy["Open"].iloc[sidx])
                spy_entry_close = float(spy["Close"].iloc[sidx])
                sj = sidx + h
                if sj < len(spy):
                    spy_exit = float(spy["Close"].iloc[sj])
                    ev[f"spy_open_{h}d"] = (spy_exit / spy_entry_open - 1.0) if spy_entry_open > 0 else None
                    ev[f"spy_close_{h}d"] = (spy_exit / spy_entry_close - 1.0) if spy_entry_close > 0 else None
                else:
                    ev[f"spy_open_{h}d"] = None
                    ev[f"spy_close_{h}d"] = None
            except Exception:
                ev[f"spy_open_{h}d"] = None
                ev[f"spy_close_{h}d"] = None

    # Build variant filters
    def variant_rows(filt, entry: str) -> list[dict]:
        out = []
        for ev in all_events:
            if not filt(ev):
                continue
            if ev.get(f"entry_{entry}") is None:
                continue
            row = {"ticker": ev["ticker"], "date": str(ev["date"].date()), "drop_pct": ev["drop_pct"]}
            for h in (5, 20):
                rt = ev.get(f"ret_{entry}_{h}d")
                sp = ev.get(f"spy_{entry}_{h}d")
                row[f"ret_{h}d"] = rt
                row[f"spy_{h}d"] = sp
                row[f"alpha_{h}d"] = (rt - sp) if (rt is not None and sp is not None) else None
            out.append(row)
        return out

    variants = {
        "A_open_no_bad_news": (lambda e: not e["bad_news_5d"], "open"),
        "B_close_no_bad_news": (lambda e: not e["bad_news_5d"], "close"),
        "C_open_top_decile": (lambda e: e["is_top_decile"] and not e["bad_news_5d"], "open"),
        "D_open_no_vix_panic": (lambda e: not e["bad_news_5d"] and e.get("vix_spike_pct", 0) <= 0.30, "open"),
        "E_open_inst_score": (lambda e: not e["bad_news_5d"], "open"),  # inst_score not available historically; same as A — labeled
        "BASE_all_drops_open": (lambda e: True, "open"),
    }

    results = {}
    for name, (filt, entry) in variants.items():
        rows = variant_rows(filt, entry)
        results[name] = {
            "5d": summarize(rows, 5, name),
            "20d": summarize(rows, 20, name),
            "n_signals": len(rows),
        }
        log.info("%s: n=%d  5d hit_vs_spy=%s  alpha=%s  20d hit_vs_spy=%s  alpha=%s",
                 name, len(rows),
                 results[name]["5d"].get("hit_rate_vs_spy"),
                 results[name]["5d"].get("mean_alpha_vs_spy"),
                 results[name]["20d"].get("hit_rate_vs_spy"),
                 results[name]["20d"].get("mean_alpha_vs_spy"))

    # SPY baseline hit-rate (random buy day, 5d/20d)
    spy_5d_hits = 0
    spy_20d_hits = 0
    spy_n = 0
    for i in range(1, len(spy) - 20):
        p0 = float(spy["Close"].iloc[i])
        if p0 <= 0:
            continue
        p5 = float(spy["Close"].iloc[i + 5]) if i + 5 < len(spy) else None
        p20 = float(spy["Close"].iloc[i + 20]) if i + 20 < len(spy) else None
        spy_n += 1
        if p5 is not None and p5 / p0 - 1 > 0:
            spy_5d_hits += 1
        if p20 is not None and p20 / p0 - 1 > 0:
            spy_20d_hits += 1
    spy_baseline = {
        "5d_pos_rate": round(spy_5d_hits / spy_n, 4) if spy_n else None,
        "20d_pos_rate": round(spy_20d_hits / spy_n, 4) if spy_n else None,
        "n": spy_n,
    }

    # Verdict per variant (5d primary horizon for dip-buying)
    def verdict(v: dict) -> str:
        s = v["5d"]
        if s.get("n", 0) < 30:
            return "INSUFFICIENT_N"
        hrs = s.get("hit_rate_vs_spy") or 0
        ma = s.get("mean_alpha_vs_spy") or 0
        if hrs >= 0.55 and ma >= 0.03:
            return "SURVIVES"
        if hrs >= 0.52 or ma >= 0.015:
            return "INCONCLUSIVE"
        return "NOISE"

    for name, v in results.items():
        v["verdict"] = verdict(v)

    payload = {
        "experiment": "exp170",
        "title": "BUY-the-dip timing test on TIER_S",
        "window": [W6_START, W6_END],
        "universe": TIER_S,
        "drop_threshold": DROP_THRESHOLD,
        "n_total_drops": len(all_events),
        "spy_baseline": spy_baseline,
        "variants": results,
        "notes": [
            "Variant E (inst_score>0.03 filter) — historical inst_score grid not available "
            "for W6; E is reported same-as-A and labeled accordingly.",
            "Bad-news filter uses SEC 8-K Items 1.03 (bankruptcy), 4.02 (restatement), "
            "5.02 (exec departure) in prior 5 calendar days.",
            "Entry timing: next trading day after the -5% close-to-close drop.",
            "Decision rule (5d primary): SURVIVES = beat_spy>=55% AND mean_alpha>=+3pp AND n>=30.",
        ],
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "exp170_results.json").write_text(json.dumps(payload, indent=2, default=str))
    log.info("Wrote output/exp170_results.json")

    # Findings markdown
    md = ["# exp170 — BUY-the-dip timing on TIER_S",
          "",
          f"**Window:** {W6_START} -> {W6_END}  (W6)  ",
          f"**Universe:** {', '.join(TIER_S)} (5 TIER_S tickers)  ",
          f"**Drop trigger:** close-to-close <= -5%  ",
          f"**Total drop events:** {len(all_events)}  ",
          f"**SPY baseline 5d pos-rate:** {spy_baseline['5d_pos_rate']}  20d: {spy_baseline['20d_pos_rate']}  (n={spy_baseline['n']})",
          "",
          "## Variant table (5d horizon)",
          "",
          "| Variant | n | hit_pos | beat_SPY | mean_alpha | alpha_t | maxDD | Verdict |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, v in results.items():
        s = v["5d"]
        if s.get("n", 0) == 0:
            md.append(f"| {name} | 0 | - | - | - | - | - | NO_DATA |")
            continue
        md.append(
            f"| {name} | {s['n']} | {s['hit_rate_pos']:.3f} | "
            f"{s.get('hit_rate_vs_spy','-')} | {s.get('mean_alpha_vs_spy','-')} | "
            f"{s.get('alpha_t','-')} | {s.get('max_dd','-')} | {v['verdict']} |"
        )
    md += ["", "## Variant table (20d horizon)", "",
           "| Variant | n | hit_pos | beat_SPY | mean_alpha | alpha_t | maxDD |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name, v in results.items():
        s = v["20d"]
        if s.get("n", 0) == 0:
            md.append(f"| {name} | 0 | - | - | - | - | - |")
            continue
        md.append(
            f"| {name} | {s['n']} | {s['hit_rate_pos']:.3f} | "
            f"{s.get('hit_rate_vs_spy','-')} | {s.get('mean_alpha_vs_spy','-')} | "
            f"{s.get('alpha_t','-')} | {s.get('max_dd','-')} |"
        )

    # overall verdict
    surv = [n for n, v in results.items() if v["verdict"] == "SURVIVES"]
    incon = [n for n, v in results.items() if v["verdict"] == "INCONCLUSIVE"]
    md += ["", "## Verdict",
           "",
           f"- SURVIVES (5d, n>=30, beat_spy>=55%, alpha>=+3pp): **{surv or 'none'}**",
           f"- INCONCLUSIVE: {incon or 'none'}",
           ""]
    if surv:
        md.append(f"**Recommendation:** Schedule exp170a W3 (2019-04-01 -> 2022-04-01) OOS validation on {surv[0]}. Do NOT auto-apply.")
    else:
        md.append("**Recommendation:** NOISE on W6 — no variant clears the bar. Do not promote. Mean-reversion on -5% TIER_S drops is not a tradeable edge over SPY here.")
    md += ["",
           "## Notes",
           "- inst_score>0.03 (variant E) is not historically available for W6 — "
           "E currently mirrors A. Re-run E with the historical signal grid when "
           "exp12-style W6 inst_score backfill is built.",
           "- Bad-news filter = no SEC 8-K Items 1.03/4.02/5.02 in prior 5 calendar days.",
           "- Backtest uses raw equal-weight returns; no costs deducted (small sample, "
           "any survivor goes to OOS before cost stress).",
           ""]
    (OUT / "exp170_findings.md").write_text("\n".join(md))
    log.info("Wrote output/exp170_findings.md")

    # Print summary to stdout
    print("\n=== exp170 SUMMARY ===")
    for name, v in results.items():
        s = v["5d"]
        print(f"  {name:30s} n={s.get('n',0):4d}  beat_spy={s.get('hit_rate_vs_spy','-')}  alpha={s.get('mean_alpha_vs_spy','-')}  verdict={v['verdict']}")
    print(f"  SPY 5d baseline pos-rate: {spy_baseline['5d_pos_rate']}")


if __name__ == "__main__":
    main()
