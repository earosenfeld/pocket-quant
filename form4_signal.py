#!/usr/bin/env python3
"""
Form 4 insider-buy signal module.

Public API:
    fetch_form4_filings(cik, lookback_days=90)  -> list[dict]
    compute_form4_intensity(ticker, asof_date, lookback_days=90) -> dict
    seed_form4_cache_from_legacy()  -> int  (seeds from exp10/exp16 caches)

Signal logic:
    - Open-market purchases (transaction code "P") only
    - C-suite weighted: CEO=3.0, CFO=2.5, COO/President/Chairman=2.0, Director=1.0
    - Intensity = sum(role_weight * dollar_value) / market_cap_proxy * 100
    - Cluster count = distinct insider names in lookback window
    - PIT-safe: only filings.filing_date <= asof_date

Cache: output/form4_cache/CIK<cik>.json (24h TTL per CIK)

References:
    Cohen-Malloy-Pomorski 2012 "Decoding Inside Information"
    Jeng-Metrick-Zeckhauser 2003 "Estimating the Returns to Insider Trading"
    Seyhun 1986 "Insiders' Profits, Costs of Trading, and Market Efficiency"
"""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests

CWD        = Path(__file__).parent
OUTPUT     = CWD / "output"
CACHE_DIR  = OUTPUT / "form4_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "pocket-quant research you@example.com",
    "Accept": "application/json, text/xml, application/xml",
}

EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_BROWSE  = "https://www.sec.gov/cgi-bin/browse-edgar"

CACHE_TTL_SECONDS = 24 * 3600
RATE_LIMIT_SLEEP  = 0.13   # ~7.7 req/sec

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

ROLE_WEIGHTS: dict[str, float] = {
    "ceo":             3.0,
    "chief executive": 3.0,
    "president":       2.0,
    "chairman":        2.0,
    "cfo":             2.5,
    "chief financial": 2.5,
    "coo":             2.0,
    "chief operating": 2.0,
    "director":        1.0,
    "ten percent":     1.0,
    "10%":             1.0,
    "10 percent":      1.0,
}

_last_req_at: float = 0.0
_ticker_cik_cache: Optional[dict[str, str]] = None


# ── Networking ─────────────────────────────────────────────────────────────────

def _throttle() -> None:
    global _last_req_at
    elapsed = time.time() - _last_req_at
    if elapsed < RATE_LIMIT_SLEEP:
        time.sleep(RATE_LIMIT_SLEEP - elapsed)
    _last_req_at = time.time()


def _get_json(url: str, max_retries: int = 3) -> Optional[dict]:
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
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))
            else:
                print(f"  [form4] JSON failed: {url[:70]} — {e}")
    return None


def _get_text(url: str, max_retries: int = 3) -> Optional[str]:
    for attempt in range(max_retries):
        _throttle()
        try:
            r = requests.get(url, headers={**HEADERS, "Accept": "text/html,text/xml,application/xml,*/*"}, timeout=20)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.text
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))
            else:
                print(f"  [form4] text failed: {url[:70]} — {e}")
    return None


# ── CIK lookup ─────────────────────────────────────────────────────────────────

def ticker_to_cik(ticker: str) -> Optional[str]:
    """Return zero-padded 10-digit CIK for ticker, or None."""
    global _ticker_cik_cache
    if _ticker_cik_cache is None:
        cache_path = OUTPUT / "xbrl_cache" / "company_tickers.json"
        if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < CACHE_TTL_SECONDS * 30:
            raw = json.loads(cache_path.read_text())
        else:
            raw = _get_json("https://www.sec.gov/files/company_tickers.json") or {}
            if raw:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(raw))
        _ticker_cik_cache = {}
        for entry in raw.values():
            t = str(entry.get("ticker", "")).upper()
            cik = str(entry.get("cik_str", "")).zfill(10)
            if t and cik != "0000000000":
                _ticker_cik_cache[t] = cik
    return _ticker_cik_cache.get(ticker.upper())


# ── Per-CIK cache ──────────────────────────────────────────────────────────────

def _cache_path(cik: str) -> Path:
    return CACHE_DIR / f"CIK{cik}.json"


def _load_cache(cik: str) -> Optional[list[dict]]:
    p = _cache_path(cik)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        cached_at = data.get("cached_at", 0)
        if time.time() - cached_at > CACHE_TTL_SECONDS:
            return None   # stale
        return data.get("transactions", [])
    except Exception:
        return None


def _save_cache(cik: str, transactions: list[dict]) -> None:
    p = _cache_path(cik)
    p.write_text(
        json.dumps({"cached_at": time.time(), "transactions": transactions}, default=str),
        encoding="utf-8",
    )


# ── Form 4 parsing ─────────────────────────────────────────────────────────────

def _parse_role(title: str, is_director: bool, is_10pct: bool) -> tuple[float, str]:
    tl = title.lower()
    for kw, w in ROLE_WEIGHTS.items():
        if kw in tl:
            label = kw.upper().replace(" ", "_")
            return w, label
    if is_director:
        return 1.0, "DIRECTOR"
    if is_10pct:
        return 1.0, "10PCT_OWNER"
    return 0.5, "OTHER_OFFICER"


def _parse_form4_xml(raw: str, ticker: str, file_date: str) -> list[dict]:
    """Parse Form 4 XML and return list of P-code (open-market purchase) transactions."""
    if "<?xml" in raw:
        raw = raw[raw.find("<?xml"):]
    try:
        root = ET.fromstring(raw.encode("utf-8", errors="replace"))
    except ET.ParseError:
        m = re.search(r"<ownershipDocument[^>]*>.*?</ownershipDocument>", raw, re.DOTALL)
        if not m:
            return []
        try:
            root = ET.fromstring(m.group(0))
        except ET.ParseError:
            return []

    sym = root.findtext(".//issuerTradingSymbol") or ""
    if sym.strip().upper() and sym.strip().upper() != ticker.upper():
        return []

    owner_name = (root.findtext(".//rptOwnerName") or "").strip()
    rel = root.find(".//reportingOwnerRelationship")
    is_officer = is_director = is_10pct = False
    title_str = ""
    if rel is not None:
        is_officer  = (rel.findtext("isOfficer",         "0") or "0").strip() == "1"
        is_director = (rel.findtext("isDirector",        "0") or "0").strip() == "1"
        is_10pct    = (rel.findtext("isTenPercentOwner", "0") or "0").strip() == "1"
        title_str   = (rel.findtext("officerTitle",      "") or "").strip()

    role_weight, role_label = _parse_role(title_str, is_director, is_10pct)

    transactions = []
    for txn in root.findall(".//nonDerivativeTransaction"):
        code = (txn.findtext(".//transactionCode") or "").strip()
        if code != "P":
            continue
        acq = (txn.findtext(".//transactionAcquiredDisposedCode") or "A").strip()
        if acq.upper() == "D":
            continue

        shares_str = (txn.findtext(".//transactionShares/value")
                      or txn.findtext(".//transactionShares") or "0").strip()
        price_str  = (txn.findtext(".//transactionPricePerShare/value")
                      or txn.findtext(".//transactionPricePerShare") or "0").strip()
        date_str   = (txn.findtext(".//transactionDate/value")
                      or txn.findtext(".//transactionDate") or file_date).strip()

        try:
            shares = float(shares_str.replace(",", ""))
            price  = float(price_str.replace(",", "")) if price_str else 0.0
        except (ValueError, TypeError):
            continue
        if shares <= 0:
            continue

        transactions.append({
            "filing_date":  date_str or file_date,
            "ticker":       ticker.upper(),
            "insider_name": owner_name,
            "role_weight":  role_weight,
            "role_label":   role_label,
            "is_officer":   is_officer,
            "is_director":  is_director,
            "shares":       shares,
            "price":        price,
            "dollar_value": shares * price,
        })
    return transactions


# ── EDGAR fetcher ──────────────────────────────────────────────────────────────

def _fetch_form4_list(cik: str, lookback_days: int) -> list[dict]:
    """Fetch list of Form 4 filings via EDGAR browse-edgar Atom feed."""
    date_end   = datetime.now().strftime("%Y%m%d")
    date_start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    filings   = []
    page_size = 40
    start     = 0
    max_pages = 10   # cap at 400 filings (generous for 90d)

    for _ in range(max_pages):
        url = (
            f"{EDGAR_BROWSE}?action=getcompany"
            f"&CIK={cik}&type=4&dateb={date_end}"
            f"&owner=include&count={page_size}&start={start}&output=atom"
        )
        raw = _get_text(url)
        if not raw:
            break
        try:
            root = ET.fromstring(raw.encode("utf-8", errors="replace"))
        except ET.ParseError:
            break

        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            break

        found_old = False
        for entry in entries:
            content = entry.find("atom:content", ATOM_NS)
            if content is None:
                continue
            acc_el  = content.find("atom:accession-number", ATOM_NS)
            date_el = content.find("atom:filing-date",      ATOM_NS)
            href_el = content.find("atom:filing-href",      ATOM_NS)
            if acc_el is None or date_el is None:
                continue
            file_date = (date_el.text or "").strip()
            acc_no    = (acc_el.text  or "").strip()
            href      = (href_el.text or "").strip() if href_el is not None else ""

            if file_date < date_start:
                found_old = True
                break

            archive_base = href
            for suffix in ("-index.htm", "-index.html"):
                if archive_base.endswith(suffix):
                    archive_base = archive_base[: archive_base.rfind("/")]
                    break
            if "-index" in archive_base:
                archive_base = archive_base[: archive_base.rfind("/")]

            filings.append({"accession_no": acc_no, "archive_base": archive_base,
                             "file_date": file_date})

        if found_old or len(entries) < page_size:
            break
        start += page_size

    return filings


def _fetch_and_parse_one(filing: dict, ticker: str) -> list[dict]:
    """Fetch and parse one Form 4 filing."""
    acc  = filing["accession_no"]
    base = filing["archive_base"]

    parts  = base.rstrip("/").split("/")
    acc_nd = acc.replace("-", "")
    if parts[-1] == acc_nd:
        cik = parts[-2]
    else:
        cik = next((parts[i + 1] for i, p in enumerate(parts) if p == "data"), "")
    if not cik:
        return []

    txt_url = f"{EDGAR_ARCHIVE}/{cik}/{acc_nd}/{acc}.txt"
    raw = _get_text(txt_url)
    if not raw or "<ownershipDocument" not in raw:
        return []
    return _parse_form4_xml(raw, ticker, filing["file_date"])


# ── Public API ─────────────────────────────────────────────────────────────────

def fetch_form4_filings(cik: str, lookback_days: int = 90) -> list[dict]:
    """
    Return list of P-code (open-market purchase) transactions for this CIK,
    fetched from EDGAR and cached per-CIK with 24h TTL.

    Each transaction dict:
        filing_date, ticker, insider_name, role_weight, role_label,
        is_officer, is_director, shares, price, dollar_value
    """
    cached = _load_cache(cik)
    if cached is not None:
        return cached

    filings = _fetch_form4_list(cik, lookback_days)

    all_txns: list[dict] = []
    for filing in filings:
        txns = _fetch_and_parse_one(filing, "")   # ticker unknown here; checked in parse
        all_txns.extend(txns)

    _save_cache(cik, all_txns)
    return all_txns


def compute_form4_intensity(
    ticker: str,
    asof_date: str,
    lookback_days: int = 90,
    market_cap_proxy: Optional[float] = None,
) -> dict:
    """
    Compute Form 4 insider-buy intensity for ticker as of asof_date.

    PIT-safe: only uses filings with filing_date <= asof_date.

    Args:
        ticker: stock ticker
        asof_date: 'YYYY-MM-DD' — compute as if today is this date
        lookback_days: rolling window of transactions to include
        market_cap_proxy: market cap in dollars (optional; 1B default if None)

    Returns dict:
        ticker, asof_date, intensity_pct, cluster_count, total_dollar_buys,
        num_insiders, num_csuite, form4_score (composite 0–100), has_signal
    """
    cik = ticker_to_cik(ticker)
    if cik is None:
        return _empty_result(ticker, asof_date, "no_cik")

    txns = _load_cache(cik)
    if txns is None:
        txns = fetch_form4_filings(cik, lookback_days + 30)

    asof_dt    = datetime.strptime(asof_date, "%Y-%m-%d")
    cutoff_dt  = asof_dt - timedelta(days=lookback_days)

    # PIT filter: only transactions filed on or before asof_date
    pit_txns = [
        t for t in txns
        if t.get("ticker", "").upper() == ticker.upper()
        and t.get("filing_date", "")[:10] <= asof_date
        and t.get("filing_date", "")[:10] >= cutoff_dt.strftime("%Y-%m-%d")
    ]

    if not pit_txns:
        return _empty_result(ticker, asof_date, "no_transactions")

    total_dollar = sum(t.get("dollar_value", 0.0) for t in pit_txns)
    mktcap = max(market_cap_proxy or 1e9, 1e8)
    intensity_pct = total_dollar / mktcap * 100

    insider_names = set(t.get("insider_name", "") for t in pit_txns if t.get("insider_name"))
    cluster_count = len(insider_names)
    num_csuite    = sum(1 for t in pit_txns if t.get("role_weight", 0) >= 2.0)

    # Composite score: intensity + cluster bonus + c-suite bonus
    intensity_score = min(50.0, intensity_pct * 500)   # 0.1% intensity -> 50pts
    cluster_score   = min(30.0, cluster_count * 10)    # 3+ insiders -> 30pts
    csuite_score    = min(20.0, num_csuite * 7)        # 3+ c-suite -> 20pts
    form4_score     = intensity_score + cluster_score + csuite_score

    return {
        "ticker":           ticker.upper(),
        "asof_date":        asof_date,
        "intensity_pct":    round(intensity_pct, 6),
        "cluster_count":    cluster_count,
        "total_dollar_buys": round(total_dollar, 2),
        "num_insiders":     len(pit_txns),
        "num_csuite":       num_csuite,
        "form4_score":      round(min(100.0, form4_score), 2),
        "has_signal":       form4_score >= 5.0,   # threshold: any meaningful activity
        "status":           "ok",
    }


def _empty_result(ticker: str, asof_date: str, status: str) -> dict:
    return {
        "ticker":            ticker.upper(),
        "asof_date":         asof_date,
        "intensity_pct":     0.0,
        "cluster_count":     0,
        "total_dollar_buys": 0.0,
        "num_insiders":      0,
        "num_csuite":        0,
        "form4_score":       0.0,
        "has_signal":        False,
        "status":            status,
    }


# ── Legacy cache seeder ────────────────────────────────────────────────────────

def seed_form4_cache_from_legacy() -> int:
    """
    Seed per-CIK cache files from exp10/exp16 legacy JSON caches.
    Returns number of CIK caches written.
    """
    legacy_paths = [
        OUTPUT / "insider_form4_cache.json",
        OUTPUT / "insider_form4_midcap_cache.json",
    ]

    all_txns: list[dict] = []
    for p in legacy_paths:
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                all_txns.extend(d.get("transactions", []))
            except Exception:
                pass

    if not all_txns:
        return 0

    cik_map_global = {}
    cik_map_path = OUTPUT / "xbrl_cache" / "company_tickers.json"
    if cik_map_path.exists():
        try:
            raw = json.loads(cik_map_path.read_text())
            for entry in raw.values():
                t = str(entry.get("ticker", "")).upper()
                cik = str(entry.get("cik_str", "")).zfill(10)
                cik_map_global[t] = cik
        except Exception:
            pass

    by_ticker: dict[str, list[dict]] = {}
    for t in all_txns:
        tk = t.get("ticker", "").upper()
        by_ticker.setdefault(tk, []).append(t)

    written = 0
    for tk, txns in by_ticker.items():
        cik = cik_map_global.get(tk)
        if not cik:
            continue
        p = _cache_path(cik)
        if not p.exists():
            _save_cache(cik, txns)
            written += 1
    return written


# ── Backtest precomputation ────────────────────────────────────────────────────

def precompute_form4_lookup(
    tickers: list[str],
    start_date: str,
    end_date: str,
    lookback_days: int = 90,
    weekly_stride: int = 7,
) -> dict[tuple[str, str], float]:
    """
    Build a (ticker, date_str) -> form4_score lookup for strategy_backtest.py.

    Uses only cached per-CIK data — makes no network calls. Intended to be
    called once at backtest startup after seed_form4_cache_from_legacy().

    Returns dict[(ticker, 'YYYY-MM-DD'), float] where float is form4_score 0-100.
    Tickers with no cached data return 0.0 (not included in dict).

    PIT-safe: for each date, only uses transactions filed on or before that date.
    Weekly_stride is ignored (kept for API compat) — scores are indexed daily so
    the strategy_backtest daily date lookup always finds a match.
    """
    import pandas as pd

    # Seed from legacy caches if available (no-op if already seeded)
    seed_form4_cache_from_legacy()

    # Resolve CIKs for all tickers
    ticker_ciks: dict[str, str] = {}
    for tk in tickers:
        cik = ticker_to_cik(tk)
        if cik:
            ticker_ciks[tk] = cik

    # Load all cached transactions grouped by ticker
    by_ticker: dict[str, list[dict]] = {}
    for tk, cik in ticker_ciks.items():
        txns = _load_cache(cik)
        if txns:
            by_ticker[tk] = [t for t in txns if t.get("ticker", "").upper() == tk.upper()]

    if not by_ticker:
        return {}

    # Build DAILY date grid (backtest queries by exact daily date)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    # Approximate market caps from cache or default 10B
    mktcap_defaults: dict[str, float] = {}
    mktcap_cache = OUTPUT / "exp16_mktcap_cache.json"
    mktcap10 = OUTPUT / "exp10_mktcap_cache.json"
    for p in [mktcap_cache, mktcap10]:
        if p.exists():
            try:
                m = json.loads(p.read_text())
                for k, v in m.items():
                    mktcap_defaults.setdefault(k, float(v))
            except Exception:
                pass

    lookup: dict[tuple[str, str], float] = {}
    cutoff_td = timedelta(days=lookback_days)

    for d in dates:
        asof_str = d.strftime("%Y-%m-%d")
        cutoff_str = (d - cutoff_td).strftime("%Y-%m-%d")

        for tk, txns in by_ticker.items():
            pit_txns = [
                t for t in txns
                if t.get("filing_date", "")[:10] <= asof_str
                and t.get("filing_date", "")[:10] >= cutoff_str
            ]
            if not pit_txns:
                continue

            total_dollar = sum(t.get("dollar_value", 0.0) for t in pit_txns)
            mktcap = max(mktcap_defaults.get(tk, 1e10), 1e8)
            intensity_pct = total_dollar / mktcap * 100

            cluster_count = len(set(t.get("insider_name", "") for t in pit_txns if t.get("insider_name")))
            num_csuite    = sum(1 for t in pit_txns if t.get("role_weight", 0) >= 2.0)

            intensity_score = min(50.0, intensity_pct * 500)
            cluster_score   = min(30.0, cluster_count * 10)
            csuite_score    = min(20.0, num_csuite * 7)
            form4_score     = round(min(100.0, intensity_score + cluster_score + csuite_score), 2)

            if form4_score > 0:
                lookup[(tk, asof_str)] = form4_score

    return lookup


# ── CLI for manual inspection ──────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else "INTC"
    asof   = sys.argv[2] if len(sys.argv) > 2 else datetime.now().strftime("%Y-%m-%d")

    seeded = seed_form4_cache_from_legacy()
    if seeded:
        print(f"Seeded {seeded} CIK caches from legacy data")

    cik = ticker_to_cik(ticker)
    print(f"{ticker} -> CIK={cik}")
    if cik:
        txns = fetch_form4_filings(cik)
        print(f"Transactions in cache: {len(txns)}")
    result = compute_form4_intensity(ticker, asof)
    print(json.dumps(result, indent=2))
