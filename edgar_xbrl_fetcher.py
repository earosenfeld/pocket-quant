#!/usr/bin/env python3
"""
SEC EDGAR XBRL point-in-time fundamentals fetcher (exp17).

Public API:
    fetch_companyfacts(ticker_or_cik) -> dict       # cached per-CIK companyfacts JSON
    ticker_to_cik(ticker) -> str|None               # 10-digit zero-padded CIK
    extract_fact_series(facts, tag) -> DataFrame    # tidy [end, filed, val, fp, form, accn]
    build_pit_panel(tickers, weekly_grid) -> DataFrame  # PIT panel of derived metrics
    compute_pit_composite(panel, prices) -> DataFrame   # adds composite/Q/V/E/M scores per row

SEC rules:
- User-Agent identifying app + contact required.
- Rate limit: 10 req/sec; we cap at 8/sec.
- Data is free, no API key.
"""
from __future__ import annotations

import json
import time
import os
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests


CWD = Path(__file__).parent
OUTPUT = CWD / "output"
CACHE_DIR = OUTPUT / "xbrl_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "MlStockTradingEngine research/1.0 you@example.com"
HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}

CACHE_TTL_SECONDS = 30 * 24 * 3600
RATE_LIMIT_SLEEP = 0.13  # ~7.7 req/sec, safely under 10/sec cap

_last_request_at = 0.0
_ticker_map_cache: Optional[dict] = None


# ─────────────────────────────────────────────────────────────────────────────
# Networking primitives
# ─────────────────────────────────────────────────────────────────────────────

def _throttle():
    global _last_request_at
    elapsed = time.time() - _last_request_at
    if elapsed < RATE_LIMIT_SLEEP:
        time.sleep(RATE_LIMIT_SLEEP - elapsed)
    _last_request_at = time.time()


def _get_json(url: str, max_retries: int = 3) -> Optional[dict]:
    last_err = None
    for attempt in range(max_retries):
        _throttle()
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    print(f"  [edgar] failed after {max_retries} retries: {url} ({last_err})")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Ticker → CIK
# ─────────────────────────────────────────────────────────────────────────────

def _load_ticker_map() -> dict:
    """Map ticker → 10-digit zero-padded CIK string. Cached."""
    global _ticker_map_cache
    if _ticker_map_cache is not None:
        return _ticker_map_cache

    cache_path = CACHE_DIR / "company_tickers.json"
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SECONDS:
        raw = json.loads(cache_path.read_text())
    else:
        raw = _get_json("https://www.sec.gov/files/company_tickers.json") or {}
        if raw:
            cache_path.write_text(json.dumps(raw))

    out = {}
    for _, entry in raw.items():
        ticker = str(entry.get("ticker", "")).upper()
        cik = str(entry.get("cik_str", "")).zfill(10)
        if ticker and cik != "0000000000":
            out[ticker] = cik
    _ticker_map_cache = out
    return out


def ticker_to_cik(ticker: str) -> Optional[str]:
    return _load_ticker_map().get(ticker.upper())


# ─────────────────────────────────────────────────────────────────────────────
# companyfacts JSON (cached per CIK)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_companyfacts(ticker_or_cik: str) -> Optional[dict]:
    """Fetch companyfacts JSON, caching to disk with 30d TTL."""
    if ticker_or_cik.isdigit():
        cik = ticker_or_cik.zfill(10)
    else:
        cik = ticker_to_cik(ticker_or_cik)
        if cik is None:
            return None

    cache_path = CACHE_DIR / f"CIK{cik}.json"
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SECONDS:
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            pass

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    data = _get_json(url)
    if data:
        cache_path.write_text(json.dumps(data))
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Fact extraction
# ─────────────────────────────────────────────────────────────────────────────

# Revenue tag has two common variants under us-gaap: legacy and ASC 606.
REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
]


def extract_fact_series(facts: dict, tag: str, units_pref=("USD", "USD/shares", "shares")) -> pd.DataFrame:
    """Pull a single us-gaap fact into a tidy DataFrame.

    Columns: end (date), filed (date), val (float), fp (Q1..Q4/FY), form (10-K/10-Q/...), accn.
    Returns empty DataFrame if not present.
    """
    if not facts or "facts" not in facts:
        return pd.DataFrame()

    taxonomies = ("us-gaap", "ifrs-full", "dei")
    for tax in taxonomies:
        node = facts["facts"].get(tax, {}).get(tag)
        if not node:
            continue
        units = node.get("units", {})
        for u in units_pref:
            if u in units:
                rows = units[u]
                if not rows:
                    continue
                df = pd.DataFrame(rows)
                # required columns
                keep = ["end", "filed", "val", "fp", "form", "accn"]
                for c in keep:
                    if c not in df.columns:
                        df[c] = None
                df = df[keep + (["start"] if "start" in df.columns else [])].copy()
                df["end"] = pd.to_datetime(df["end"], errors="coerce")
                df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
                df = df.dropna(subset=["end", "filed", "val"])
                df["val"] = pd.to_numeric(df["val"], errors="coerce")
                df = df.dropna(subset=["val"])
                df = df.sort_values("filed").reset_index(drop=True)
                return df
    return pd.DataFrame()


def extract_revenue_series(facts: dict) -> pd.DataFrame:
    """Try all revenue tag variants and pick the one with the most recent filed record.
    Companies switched from 'Revenues' to 'RevenueFromContractWith…' under ASC 606 in 2018."""
    best, best_latest = pd.DataFrame(), pd.Timestamp.min
    for tag in REVENUE_TAGS:
        s = extract_fact_series(facts, tag)
        if not s.empty:
            latest = s["filed"].max()
            if latest > best_latest:
                best, best_latest = s, latest
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Point-in-time lookups
# ─────────────────────────────────────────────────────────────────────────────

def latest_pit(series: pd.DataFrame, as_of: pd.Timestamp,
               form_filter: Optional[tuple] = None,
               quarterly_only: bool = False) -> Optional[dict]:
    """Return the most recent record where filed ≤ as_of."""
    if series.empty:
        return None
    df = series[series["filed"] <= as_of]
    if form_filter is not None:
        df = df[df["form"].isin(form_filter)]
    if quarterly_only:
        df = df[df["fp"].isin(["Q1", "Q2", "Q3", "Q4"])]
    if df.empty:
        return None
    row = df.sort_values("filed").iloc[-1]
    return row.to_dict()


def ttm_pit(series: pd.DataFrame, as_of: pd.Timestamp) -> Optional[float]:
    """Trailing-twelve-month flow value known at as_of.

    XBRL flow facts have a `start` field; duration = end - start tells you the period:
    - ~90d  → quarterly (Q1/Q2/Q3 alone)
    - ~180d → 6-month YTD (e.g., Q1+Q2 cumulative reported in Q2 10-Q)
    - ~270d → 9-month YTD (reported in Q3 10-Q)
    - ~365d → fiscal year (reported in 10-K)

    Algorithm (proper TTM):
      latest_fy = most recent FY (365d) annual filed≤as_of
      latest_ytd = most recent YTD (180/270d) filed≤as_of with end > latest_fy.end
      if latest_ytd:
          prior_ytd = same-duration YTD ending ~365d before latest_ytd.end
          TTM = latest_fy + latest_ytd − prior_ytd
      else:
          TTM = latest_fy
      If no FY yet (young company), fall back to annualizing the latest record.
    """
    if series.empty or "start" not in series.columns:
        return None
    df = series[series["filed"] <= as_of].copy()
    if df.empty:
        return None
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df = df.dropna(subset=["start"])
    if df.empty:
        return None
    df["dur"] = (df["end"] - df["start"]).dt.days
    # Annual FY records (~365d) — prefer 10-K but accept any
    fy = df[df["dur"].between(350, 380)].sort_values("filed")
    fy = fy.drop_duplicates(subset=["end"], keep="last")
    fy_latest = fy.iloc[-1] if not fy.empty else None

    if fy_latest is not None:
        # Look for a more recent YTD covering [start_of_year .. q-end] beyond fy.end.
        # YTD records start near January 1 (fiscal year start) and have dur ~90/180/270d.
        cand = df[
            (df["end"] > fy_latest["end"])
            & (df["dur"].between(80, 285))
            & (df["start"].dt.month <= 2)  # start in Jan/Feb → fiscal-year YTD
        ].copy()
        if not cand.empty:
            # Latest end first, then longest duration (prefer 9M over 3M when same end)
            cand = cand.sort_values(["end", "dur", "filed"], ascending=[False, False, False])
            cand = cand.drop_duplicates(subset=["end", "dur"], keep="first")
            ytd = cand.iloc[0]
            # Same-duration YTD ~365 days earlier
            target_end = ytd["end"] - pd.Timedelta(days=365)
            target_dur = ytd["dur"]
            prior = df[
                (abs((df["end"] - target_end).dt.days) <= 20)
                & (abs(df["dur"] - target_dur) <= 20)
                & (df["start"].dt.month <= 2)
            ].sort_values("filed")
            prior = prior.drop_duplicates(subset=["end"], keep="last")
            if not prior.empty:
                return float(fy_latest["val"] + ytd["val"] - prior.iloc[-1]["val"])
        return float(fy_latest["val"])

    # No FY yet — annualize latest record
    latest = df.sort_values("filed").iloc[-1]
    dur = float(latest["dur"])
    if dur < 30:
        return None
    return float(latest["val"]) * (365.0 / dur)


# ─────────────────────────────────────────────────────────────────────────────
# Per-ticker fact bundle (extract once, reuse for all weeks)
# ─────────────────────────────────────────────────────────────────────────────

FACT_TAGS_FLOW = ["NetIncomeLoss", "OperatingIncomeLoss",
                  "NetCashProvidedByUsedInOperatingActivities",
                  "PaymentsToAcquirePropertyPlantAndEquipment",
                  "ResearchAndDevelopmentExpense"]
FACT_TAGS_STOCK = ["StockholdersEquity", "Liabilities", "LiabilitiesCurrent",
                   "AssetsCurrent", "Assets", "CommonStockSharesOutstanding"]
FACT_TAGS_EPS = ["EarningsPerShareBasic", "EarningsPerShareDiluted"]


def extract_all_facts(facts: dict) -> dict:
    out = {}
    if not facts:
        return out
    out["Revenues"] = extract_revenue_series(facts)
    for tag in FACT_TAGS_FLOW + FACT_TAGS_STOCK + FACT_TAGS_EPS:
        out[tag] = extract_fact_series(facts, tag)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Composite recipes
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v):
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def derive_metrics_pit(facts_bundle: dict, as_of: pd.Timestamp, price_now: Optional[float]) -> dict:
    """Return derived metrics dict (ROE, debt_equity, op_margin, P/E, P/B, growth, …) at as_of."""
    out = {
        "roe": None, "debt_equity": None, "op_margin": None, "fcf_margin": None,
        "current_ratio": None, "pe": None, "pb": None, "ev_rev": None,
        "rev_growth_yoy": None, "eps_growth_yoy": None, "rd_intensity": None,
        "rev_ttm": None, "ni_ttm": None,
    }

    rev_ttm = ttm_pit(facts_bundle.get("Revenues", pd.DataFrame()), as_of)
    ni_ttm = ttm_pit(facts_bundle.get("NetIncomeLoss", pd.DataFrame()), as_of)
    opi_ttm = ttm_pit(facts_bundle.get("OperatingIncomeLoss", pd.DataFrame()), as_of)
    ocf_ttm = ttm_pit(facts_bundle.get("NetCashProvidedByUsedInOperatingActivities", pd.DataFrame()), as_of)
    capex_ttm = ttm_pit(facts_bundle.get("PaymentsToAcquirePropertyPlantAndEquipment", pd.DataFrame()), as_of)
    rd_ttm = ttm_pit(facts_bundle.get("ResearchAndDevelopmentExpense", pd.DataFrame()), as_of)

    equity = latest_pit(facts_bundle.get("StockholdersEquity", pd.DataFrame()), as_of)
    liab = latest_pit(facts_bundle.get("Liabilities", pd.DataFrame()), as_of)
    liab_curr = latest_pit(facts_bundle.get("LiabilitiesCurrent", pd.DataFrame()), as_of)
    assets_curr = latest_pit(facts_bundle.get("AssetsCurrent", pd.DataFrame()), as_of)
    shares = latest_pit(facts_bundle.get("CommonStockSharesOutstanding", pd.DataFrame()), as_of)
    eps_b = latest_pit(facts_bundle.get("EarningsPerShareBasic", pd.DataFrame()), as_of,
                        quarterly_only=False)
    eps_d = latest_pit(facts_bundle.get("EarningsPerShareDiluted", pd.DataFrame()), as_of,
                        quarterly_only=False)

    eq_val = _safe(equity["val"]) if equity else None
    liab_val = _safe(liab["val"]) if liab else None
    liab_curr_val = _safe(liab_curr["val"]) if liab_curr else None
    assets_curr_val = _safe(assets_curr["val"]) if assets_curr else None
    shares_val = _safe(shares["val"]) if shares else None

    # ROE = TTM NI / equity (use positive equity only)
    if ni_ttm is not None and eq_val and eq_val > 0:
        out["roe"] = ni_ttm / eq_val

    # Debt / equity
    if liab_val is not None and eq_val and eq_val > 0:
        out["debt_equity"] = liab_val / eq_val

    # Operating margin
    if opi_ttm is not None and rev_ttm and rev_ttm > 0:
        out["op_margin"] = opi_ttm / rev_ttm

    # FCF margin = (OCF - capex) / revenue
    if ocf_ttm is not None and rev_ttm and rev_ttm > 0:
        capex = capex_ttm if capex_ttm is not None else 0.0
        out["fcf_margin"] = (ocf_ttm - capex) / rev_ttm

    # Current ratio
    if assets_curr_val is not None and liab_curr_val and liab_curr_val > 0:
        out["current_ratio"] = assets_curr_val / liab_curr_val

    # R&D intensity
    if rd_ttm is not None and rev_ttm and rev_ttm > 0:
        out["rd_intensity"] = rd_ttm / rev_ttm

    # YoY revenue + EPS growth (TTM now vs TTM 365d earlier)
    rev_yoy = ttm_pit(facts_bundle.get("Revenues", pd.DataFrame()), as_of - pd.Timedelta(days=365))
    if rev_ttm is not None and rev_yoy and rev_yoy > 0:
        out["rev_growth_yoy"] = rev_ttm / rev_yoy - 1.0

    ni_yoy = ttm_pit(facts_bundle.get("NetIncomeLoss", pd.DataFrame()), as_of - pd.Timedelta(days=365))
    if ni_ttm is not None and ni_yoy and ni_yoy > 0:
        out["eps_growth_yoy"] = ni_ttm / ni_yoy - 1.0  # using NI as eps proxy

    # P/E via price * shares / NI (avoids per-share noise from EPS rounding)
    if price_now is not None and ni_ttm and ni_ttm > 0 and shares_val and shares_val > 0:
        mcap = price_now * shares_val
        out["pe"] = mcap / ni_ttm

    # P/B
    if price_now is not None and shares_val and eq_val and eq_val > 0:
        out["pb"] = (price_now * shares_val) / eq_val

    out["rev_ttm"] = rev_ttm
    out["ni_ttm"] = ni_ttm
    return out


# Normalize helpers reused from exp7 idiom
def _normalize(val, low, high, invert=False):
    if val is None:
        return 50.0
    try:
        val = float(val)
    except (TypeError, ValueError):
        return 50.0
    if np.isnan(val) or np.isinf(val):
        return 50.0
    if high == low:
        return 50.0
    pct = (val - low) / (high - low) * 100.0
    pct = max(0.0, min(100.0, pct))
    return 100.0 - pct if invert else pct


def score_quality_pit(m: dict) -> float:
    roe = m.get("roe")
    de = m.get("debt_equity")
    margin = m.get("op_margin")
    cr = m.get("current_ratio")
    roe_s = _normalize(roe * 100 if roe is not None else None, 0, 30)
    de_s = _normalize(de * 100 if de is not None else None, 0, 200, invert=True)
    mar_s = _normalize(margin * 100 if margin is not None else None, 0, 25)
    cr_s = _normalize(cr, 0.5, 3)
    return roe_s * 0.40 + de_s * 0.25 + mar_s * 0.25 + cr_s * 0.10


def score_value_pit(m: dict) -> float:
    pe = m.get("pe")
    pb = m.get("pb")
    fcf = m.get("fcf_margin")
    pe_s = _normalize(pe, 5, 60, invert=True)
    pb_s = _normalize(pb, 0.5, 15, invert=True)
    fcf_s = _normalize(fcf * 100 if fcf is not None else None, -10, 30)
    return pe_s * 0.50 + pb_s * 0.20 + fcf_s * 0.30


def score_earnings_pit(m: dict) -> float:
    rg = m.get("rev_growth_yoy")
    eg = m.get("eps_growth_yoy")
    rg_s = _normalize(rg * 100 if rg is not None else None, -5, 25)
    eg_s = _normalize(eg * 100 if eg is not None else None, -10, 40)
    return rg_s * 0.50 + eg_s * 0.50


# ─────────────────────────────────────────────────────────────────────────────
# Panel builder
# ─────────────────────────────────────────────────────────────────────────────

def build_pit_panel(tickers, weekly_grid, prices_dict=None, verbose=True) -> pd.DataFrame:
    """Build PIT fundamentals panel.

    For each (ticker, week) computes derived metrics + PIT score components.
    prices_dict: optional {ticker: DataFrame[Close]} for P/E and P/B.
    """
    records = []
    for i, ticker in enumerate(tickers):
        cik = ticker_to_cik(ticker)
        if not cik:
            if verbose:
                print(f"  [{i+1}/{len(tickers)}] {ticker}: no CIK")
            continue
        facts = fetch_companyfacts(cik)
        if not facts:
            if verbose:
                print(f"  [{i+1}/{len(tickers)}] {ticker}: no companyfacts")
            continue
        bundle = extract_all_facts(facts)
        n_nonempty = sum(1 for s in bundle.values() if not s.empty)
        if verbose:
            print(f"  [{i+1}/{len(tickers)}] {ticker} (CIK {cik}): {n_nonempty}/{len(bundle)} fact series")

        # Price series for this ticker
        price_s = None
        if prices_dict is not None and ticker in prices_dict:
            price_s = prices_dict[ticker]["Close"]

        for wk in weekly_grid:
            wk_ts = pd.Timestamp(wk)
            price_now = None
            if price_s is not None:
                hist = price_s.loc[:wk_ts.strftime("%Y-%m-%d")]
                if not hist.empty:
                    price_now = float(hist.iloc[-1])
            m = derive_metrics_pit(bundle, wk_ts, price_now)
            row = {"week": wk_ts.strftime("%Y-%m-%d"), "ticker": ticker}
            row.update(m)
            row["quality_pit"] = score_quality_pit(m)
            row["value_pit"] = score_value_pit(m)
            row["earnings_pit"] = score_earnings_pit(m)
            records.append(row)
    return pd.DataFrame(records)


if __name__ == "__main__":
    # Smoke test: META Q3 2024 10-Q (filed 2024-10-31)
    print("Loading ticker map...")
    cik = ticker_to_cik("META")
    print(f"  META CIK: {cik}")
    facts = fetch_companyfacts("META")
    print(f"  companyfacts: {bool(facts)}")
    if facts:
        bundle = extract_all_facts(facts)
        print(f"  series with data: {[k for k,v in bundle.items() if not v.empty]}")
        ni = bundle["NetIncomeLoss"]
        if not ni.empty:
            recent = ni.tail(5)[["end", "filed", "val", "fp", "form"]]
            print("  Recent NetIncomeLoss:")
            print(recent.to_string(index=False))

        # PIT at 2024-11-08 should reflect Q3 2024 numbers
        m_post = derive_metrics_pit(bundle, pd.Timestamp("2024-11-08"), price_now=550.0)
        m_pre = derive_metrics_pit(bundle, pd.Timestamp("2024-10-15"), price_now=580.0)
        print(f"\n  META PIT at 2024-11-08 (post Q3 filing):")
        for k, v in m_post.items():
            print(f"    {k}: {v}")
        print(f"\n  META PIT at 2024-10-15 (pre Q3 filing):")
        for k in ("rev_ttm", "ni_ttm", "roe", "op_margin"):
            print(f"    {k}: {m_pre[k]}")
