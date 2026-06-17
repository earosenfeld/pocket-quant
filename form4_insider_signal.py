"""
Form 4 Insider Buying CLUSTER Signal (exp153)
==============================================
Free SEC EDGAR Form 4 (insider transactions) — replicates Cohen-Malloy-Pomorski
(2012): when ≥2 insiders at the same company make open-market buys (transaction
code 'P') within a short window, the stock tends to outperform.

Public entry points
-------------------
- backfill_form4(tickers, start, end)         # extends output/form4_cache/
- load_all_transactions()                     # all parsed P-code txs
- find_cluster_buys(txs, window_days, ...)    # list of cluster signals
- compute_signal_for_ticker(ticker, asof)     # 0/1 — is ticker firing today
"""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / "output" / "form4_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "pocket-quant research you@example.com"}
REQ_DELAY = 0.12  # ~8 req/sec, under SEC's 10/sec cap

CSUITE_KEYWORDS = ("ceo", "chief executive", "cfo", "chief financial",
                   "coo", "chief operating", "president", "chairman")
CEO_KEYWORDS = ("ceo", "chief executive")


# ── HTTP ──────────────────────────────────────────────────────────────────────

def _get(url: str, want_json: bool = False, retries: int = 4):
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code == 429:
                time.sleep(30 + 30 * attempt)
                continue
            r.raise_for_status()
            return r.json() if want_json else r.text
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None


# ── Ticker → CIK ──────────────────────────────────────────────────────────────

_TICKER_MAP_CACHE = ROOT / "output" / "ticker_cik_map.json"

def get_ticker_cik_map() -> dict[str, str]:
    if _TICKER_MAP_CACHE.exists():
        try:
            return json.loads(_TICKER_MAP_CACHE.read_text())
        except Exception:
            pass
    data = _get("https://www.sec.gov/files/company_tickers.json", want_json=True)
    if not data:
        return {}
    m: dict[str, str] = {}
    for e in data.values():
        t = e.get("ticker", "").upper()
        if t:
            m[t] = str(e["cik_str"])
    _TICKER_MAP_CACHE.write_text(json.dumps(m))
    return m


# ── Form 4 XML parse ──────────────────────────────────────────────────────────

def _role_label(title: str, is_director: bool, is_10pct: bool) -> str:
    t = (title or "").lower()
    for kw in CEO_KEYWORDS:
        if kw in t:
            return "CEO"
    for kw in ("cfo", "chief financial"):
        if kw in t:
            return "CFO"
    for kw in ("coo", "chief operating"):
        if kw in t:
            return "COO"
    if "president" in t:
        return "PRESIDENT"
    if "chairman" in t:
        return "CHAIRMAN"
    if "director" in t.lower():
        return "DIRECTOR"
    if is_director:
        return "DIRECTOR"
    if is_10pct:
        return "10PCT"
    return "OFFICER"


def _role_weight_from_label(label: str) -> float:
    return {"CEO": 3.0, "CFO": 2.5, "COO": 2.0, "PRESIDENT": 2.0,
            "CHAIRMAN": 2.0, "DIRECTOR": 1.0, "10PCT": 1.0,
            "OFFICER": 0.5}.get(label, 0.5)


def parse_form4_xml(raw: str, ticker: str, file_date: str) -> list[dict]:
    """Return list of P-code purchase transactions in this filing."""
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

    sym_node = root.find(".//issuerTradingSymbol")
    if sym_node is not None and sym_node.text:
        sym = sym_node.text.strip().upper()
        if sym and ticker.upper() != sym:
            return []

    owner_name = (root.findtext(".//rptOwnerName") or "").strip()
    rel = root.find(".//reportingOwnerRelationship")
    is_director = is_10pct = False
    title_str = ""
    if rel is not None:
        is_director = (rel.findtext("isDirector", "0") or "0").strip() == "1"
        is_10pct = (rel.findtext("isTenPercentOwner", "0") or "0").strip() == "1"
        title_str = (rel.findtext("officerTitle", "") or "").strip()
    label = _role_label(title_str, is_director, is_10pct)
    weight = _role_weight_from_label(label)

    out = []
    for txn in root.findall(".//nonDerivativeTransaction"):
        code = (txn.findtext(".//transactionCode") or "").strip()
        if code != "P":
            continue
        acq = (txn.findtext(".//transactionAcquiredDisposedCode") or "A").strip()
        if acq.upper() == "D":
            continue
        shares_text = (txn.findtext(".//transactionShares/value") or
                       txn.findtext(".//transactionShares") or "0").strip()
        price_text = (txn.findtext(".//transactionPricePerShare/value") or
                      txn.findtext(".//transactionPricePerShare") or "0").strip()
        date_text = (txn.findtext(".//transactionDate/value") or
                     txn.findtext(".//transactionDate") or file_date).strip()
        try:
            shares = float(shares_text.replace(",", ""))
            price = float(price_text.replace(",", "")) if price_text else 0.0
        except (ValueError, TypeError):
            continue
        if shares <= 0:
            continue
        out.append({
            "filing_date": date_text or file_date,
            "ticker": ticker,
            "insider_name": owner_name,
            "role_label": label,
            "role_weight": weight,
            "shares": shares,
            "price": price,
            "dollar_value": shares * price,
        })
    return out


# ── Per-ticker EDGAR backfill via submissions API ─────────────────────────────

def _list_form4_filings(cik: str, start: str, end: str) -> list[dict]:
    """Return [{accession_no, file_date}] for Form 4s in date range.

    Uses data.sec.gov/submissions/CIK{padded}.json — returns recent index
    plus pointers to older 'files' shards. We fetch all needed shards.
    """
    padded = f"{int(cik):010d}"
    url = f"https://data.sec.gov/submissions/CIK{padded}.json"
    sub = _get(url, want_json=True)
    time.sleep(REQ_DELAY)
    if not sub:
        return []

    filings: list[dict] = []

    def _harvest(idx: dict):
        forms = idx.get("form", [])
        accs = idx.get("accessionNumber", [])
        dates = idx.get("filingDate", [])
        for f, a, d in zip(forms, accs, dates):
            if f != "4":
                continue
            if d < start or d > end:
                continue
            filings.append({"accession_no": a, "file_date": d})

    recent = sub.get("filings", {}).get("recent", {})
    _harvest(recent)

    # Older shards
    for f in sub.get("filings", {}).get("files", []):
        # Skip shard if its date range doesn't overlap
        f_from = f.get("filingFrom", "")
        f_to = f.get("filingTo", "")
        if f_to and f_to < start:
            continue
        if f_from and f_from > end:
            continue
        shard = _get(f"https://data.sec.gov/submissions/{f['name']}", want_json=True)
        time.sleep(REQ_DELAY)
        if shard:
            _harvest(shard)

    return filings


def _fetch_form4_txs(cik: str, filing: dict, ticker: str) -> list[dict]:
    """Fetch one Form 4's .txt and parse P-code transactions."""
    acc = filing["accession_no"]
    acc_nd = acc.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nd}/{acc}.txt"
    raw = _get(url)
    time.sleep(REQ_DELAY)
    if not raw or "<ownershipDocument" not in raw:
        return []
    return parse_form4_xml(raw, ticker, filing["file_date"])


def backfill_form4(tickers: list[str], start: str = "2018-01-01",
                   end: str | None = None, max_filings_per_ticker: int = 400,
                   verbose: bool = True) -> dict:
    """Fetch + parse Form 4 P-code buys for each ticker; cache to disk.

    Returns summary stats per ticker.
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    tmap = get_ticker_cik_map()
    summary: dict[str, dict] = {}
    for i, ticker in enumerate(tickers):
        cik = tmap.get(ticker.upper())
        if not cik:
            if verbose:
                print(f"[{i+1}/{len(tickers)}] {ticker}: no CIK")
            summary[ticker] = {"status": "no_cik"}
            continue
        cache_path = CACHE_DIR / f"CIK{int(cik):010d}.json"

        # Skip if cache is recent (within 24h) AND has historical depth
        # For backfill mode, always re-pull when cache only has post-2024 data
        try:
            existing = json.loads(cache_path.read_text())
            existing_txs = existing.get("transactions", [])
            existing_dates = [t["filing_date"] for t in existing_txs if "filing_date" in t]
            if existing_dates and min(existing_dates) <= start:
                if verbose:
                    print(f"[{i+1}/{len(tickers)}] {ticker}: cached ({len(existing_txs)} tx)")
                summary[ticker] = {"status": "cached", "n_tx": len(existing_txs)}
                continue
        except Exception:
            pass

        if verbose:
            print(f"[{i+1}/{len(tickers)}] {ticker} (CIK {cik}): listing Form 4 filings...")
        filings = _list_form4_filings(cik, start, end)
        filings = filings[:max_filings_per_ticker]
        if verbose:
            print(f"    {len(filings)} Form 4 filings; fetching XML...")

        txs: list[dict] = []
        for f in filings:
            try:
                txs.extend(_fetch_form4_txs(cik, f, ticker))
            except Exception:
                continue
        cache_path.write_text(json.dumps({
            "cached_at": time.time(),
            "ticker": ticker,
            "cik": cik,
            "transactions": txs,
        }))
        if verbose:
            print(f"    parsed {len(txs)} P-code transactions; cached")
        summary[ticker] = {"status": "fetched", "n_filings": len(filings), "n_tx": len(txs)}
    return summary


# ── Signal layer ──────────────────────────────────────────────────────────────

def load_all_transactions() -> list[dict]:
    txs: list[dict] = []
    for f in CACHE_DIR.glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        for t in d.get("transactions", []):
            try:
                t["_date"] = datetime.strptime(t["filing_date"], "%Y-%m-%d")
            except Exception:
                continue
            # Back-fill role_label if missing (older cache entries)
            if "role_label" not in t:
                w = t.get("role_weight", 0.5)
                t["role_label"] = {3.0: "CEO", 2.5: "CFO", 2.0: "PRESIDENT",
                                   1.0: "DIRECTOR"}.get(w, "OFFICER")
            txs.append(t)
    txs.sort(key=lambda x: x["_date"])
    return txs


def find_cluster_buys(txs: list[dict] | None = None,
                      window_days: int = 14,
                      min_insiders: int = 2,
                      min_dollar: float = 50_000,
                      require_csuite: bool = False,
                      require_ceo: bool = False) -> list[dict]:
    """Cohen-Malloy-Pomorski cluster: ≥N distinct insiders buying within
    `window_days`, combined dollar value ≥ min_dollar.

    Non-overlapping (greedy): once a cluster fires, the consumed transactions
    are skipped before the next scan window.
    """
    if txs is None:
        txs = load_all_transactions()
    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for t in txs:
        by_ticker[t["ticker"]].append(t)
    out: list[dict] = []
    csuite = {"CEO", "CFO", "COO", "PRESIDENT", "CHAIRMAN"}
    for ticker, lst in by_ticker.items():
        lst.sort(key=lambda x: x["_date"])
        i = 0
        while i < len(lst):
            t0 = lst[i]
            window = [t0]
            j = i + 1
            while j < len(lst) and (lst[j]["_date"] - t0["_date"]).days <= window_days:
                window.append(lst[j])
                j += 1
            insiders = {x["insider_name"] for x in window}
            total = sum(x.get("dollar_value", 0) or 0 for x in window)
            roles = {x.get("role_label", "") for x in window}
            ok = (len(insiders) >= min_insiders
                  and total >= min_dollar
                  and (not require_csuite or (roles & csuite))
                  and (not require_ceo or ("CEO" in roles)))
            if ok:
                # signal date = filing date of LAST tx in window (info available
                # to a trader only after the 2nd insider's filing is published)
                out.append({
                    "date": lst[j - 1]["_date"],
                    "ticker": ticker,
                    "n_insiders": len(insiders),
                    "total_dollar": float(total),
                    "roles": sorted(roles),
                })
                i = j
            else:
                i += 1
    out.sort(key=lambda x: x["date"])
    return out


def compute_signal_for_ticker(ticker: str, asof: datetime | None = None,
                              lookback_days: int = 5,
                              window_days: int = 14,
                              min_insiders: int = 2,
                              min_dollar: float = 50_000) -> bool:
    """True if ticker has a cluster-buy signal firing in last `lookback_days`
    trading days as of `asof`. For runtime signal use, not backtest."""
    asof = asof or datetime.now()
    txs = [t for t in load_all_transactions() if t["ticker"] == ticker]
    clusters = find_cluster_buys(txs, window_days=window_days,
                                 min_insiders=min_insiders, min_dollar=min_dollar)
    cutoff = asof - timedelta(days=lookback_days * 2)  # rough trading→calendar
    return any(c["date"] >= cutoff and c["date"] <= asof for c in clusters)


# ── Forward signal collection (exp172) ────────────────────────────────────────
# Paper-trade Form 4 cluster signals from today onward to accumulate an honest
# OOS sample. The historical OOS attempt (exp153a) was underpowered (W3 n=12)
# because pre-2019 EDGAR submission index coverage is too thin. Going forward
# every cluster firing is logged with its realized 5d / 20d return so we'll
# have n≥100 in 3–6 months. NOT wired as a BUY trigger — collection only.

FORWARD_SIGNALS_PATH = ROOT / "output" / "form4_forward_signals.json"
FORWARD_RECENT_CACHE_DAYS = 14   # cluster window — refresh ≥ this to detect today's clusters
FORWARD_DEFAULT_HORIZON_5D_GUARD = 7    # calendar days before 5d return is measurable
FORWARD_DEFAULT_HORIZON_20D_GUARD = 28


def _load_forward_signals() -> list[dict]:
    if not FORWARD_SIGNALS_PATH.exists():
        return []
    try:
        return json.loads(FORWARD_SIGNALS_PATH.read_text())
    except Exception:
        return []


def _save_forward_signals(signals: list[dict]) -> None:
    FORWARD_SIGNALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FORWARD_SIGNALS_PATH.write_text(json.dumps(signals, indent=2, default=str))


def refresh_recent_form4(tickers: list[str], days: int = 30,
                         verbose: bool = False) -> int:
    """Append new Form 4 P-code transactions filed in the last `days` calendar days
    for each ticker to its CIK cache. Idempotent — dedupes by (filing_date, insider,
    shares, price). Returns count of newly appended transactions across all tickers.
    """
    tmap = get_ticker_cik_map()
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    added_total = 0
    for ticker in tickers:
        cik = tmap.get(ticker.upper())
        if not cik:
            continue
        cache_path = CACHE_DIR / f"CIK{int(cik):010d}.json"
        try:
            existing = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        except Exception:
            existing = {}
        existing_txs = existing.get("transactions", [])
        seen = {(t.get("filing_date"), t.get("insider_name"),
                 t.get("shares"), t.get("price")) for t in existing_txs}

        try:
            filings = _list_form4_filings(cik, start, end)
        except Exception:
            continue
        new_txs: list[dict] = []
        for f in filings:
            try:
                for tx in _fetch_form4_txs(cik, f, ticker):
                    key = (tx.get("filing_date"), tx.get("insider_name"),
                           tx.get("shares"), tx.get("price"))
                    if key not in seen:
                        new_txs.append(tx)
                        seen.add(key)
            except Exception:
                continue
        if new_txs:
            cache_path.write_text(json.dumps({
                "cached_at": time.time(),
                "ticker": ticker,
                "cik": cik,
                "transactions": existing_txs + new_txs,
            }))
            added_total += len(new_txs)
            if verbose:
                print(f"  {ticker}: +{len(new_txs)} new tx")
    return added_total


def collect_forward_signals(asof: datetime | None = None,
                            tickers: list[str] | None = None,
                            lookback_days: int = 3,
                            refresh: bool = True,
                            window_days: int = 14,
                            min_insiders: int = 2,
                            min_dollar: float = 50_000) -> int:
    """Detect Form 4 cluster signals firing on (or just before) `asof` and append
    them to output/form4_forward_signals.json. Idempotent — dedupes by
    (signal_date, ticker). Returns count of newly appended signals.

    `lookback_days` covers a small slack window so we don't miss clusters that
    just crossed the threshold between runs (e.g. weekend gaps).
    """
    asof = asof or datetime.now()
    if tickers is None:
        try:
            import yaml
            u = yaml.safe_load(open(ROOT / "universe.yaml"))
            tickers = u.get("watchlist", []) or []
        except Exception:
            tickers = []

    if refresh and tickers:
        try:
            refresh_recent_form4(tickers, days=max(window_days * 2, 30))
        except Exception:
            pass  # collection is best-effort; never block runner.py

    clusters = find_cluster_buys(window_days=window_days,
                                 min_insiders=min_insiders,
                                 min_dollar=min_dollar)
    cutoff = asof - timedelta(days=lookback_days)
    fresh = [c for c in clusters
             if cutoff.date() <= c["date"].date() <= asof.date()]

    existing = _load_forward_signals()
    seen = {(s.get("signal_date"), s.get("ticker")) for s in existing}
    added = 0
    for c in fresh:
        sd = c["date"].strftime("%Y-%m-%d")
        key = (sd, c["ticker"])
        if key in seen:
            continue
        existing.append({
            "signal_date": sd,
            "ticker": c["ticker"],
            "cluster_size": int(c["n_insiders"]),
            "dollar_volume": float(c["total_dollar"]),
            "insider_roles": list(c.get("roles", [])),
            "outcome_5d": None,
            "outcome_20d": None,
            "logged_at": datetime.utcnow().isoformat() + "Z",
        })
        seen.add(key)
        added += 1
    if added:
        existing.sort(key=lambda s: s.get("signal_date", ""))
        _save_forward_signals(existing)
    return added


def _fetch_forward_return(ticker: str, signal_date: str, horizon_days: int,
                          _yf_download=None) -> float | None:
    """5d / 20d forward return helper. Mirrors live_signal_tracker pattern so
    we stay consistent with how the rest of the dashboard measures outcomes."""
    try:
        start = datetime.strptime(signal_date, "%Y-%m-%d").date()
    except ValueError:
        return None
    end = start + timedelta(days=horizon_days + 14)
    if _yf_download is None:
        import yfinance as yf
        _yf_download = yf.download
    try:
        df = _yf_download(ticker, start=start.isoformat(), end=end.isoformat(),
                          auto_adjust=True, progress=False)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    closes = df["Close"]
    if hasattr(closes, "squeeze"):
        closes = closes.squeeze()
    closes = closes.dropna()
    if len(closes) < 2:
        return None
    entry = float(closes.iloc[0])
    if entry == 0:
        return None
    target = start + timedelta(days=horizon_days)
    valid = closes[closes.index.date <= target + timedelta(days=7)]
    if valid.empty or len(valid) < 2:
        return None
    exit_p = float(valid.iloc[-1])
    return (exit_p - entry) / entry


def record_signal_outcomes(asof: datetime | None = None,
                           _yf_download=None) -> dict:
    """Backfill outcome_5d / outcome_20d for any logged forward signal whose
    measurement horizon has elapsed. Returns counts. Idempotent."""
    asof = asof or datetime.now()
    signals = _load_forward_signals()
    if not signals:
        return {"checked": 0, "filled_5d": 0, "filled_20d": 0}
    filled5 = filled20 = 0
    for s in signals:
        sd = s.get("signal_date")
        if not sd:
            continue
        try:
            d = datetime.strptime(sd, "%Y-%m-%d")
        except ValueError:
            continue
        age_days = (asof - d).days
        if s.get("outcome_5d") is None and age_days >= FORWARD_DEFAULT_HORIZON_5D_GUARD:
            r5 = _fetch_forward_return(s["ticker"], sd, 5, _yf_download)
            if r5 is not None:
                s["outcome_5d"] = r5
                filled5 += 1
        if s.get("outcome_20d") is None and age_days >= FORWARD_DEFAULT_HORIZON_20D_GUARD:
            r20 = _fetch_forward_return(s["ticker"], sd, 20, _yf_download)
            if r20 is not None:
                s["outcome_20d"] = r20
                filled20 += 1
    if filled5 or filled20:
        _save_forward_signals(signals)
    return {"checked": len(signals), "filled_5d": filled5, "filled_20d": filled20}


def forward_collection_status() -> dict:
    """Summary used by the dashboard 'Form 4 paper trading' widget."""
    signals = _load_forward_signals()
    n = len(signals)
    n5 = sum(1 for s in signals if s.get("outcome_5d") is not None)
    n20 = sum(1 for s in signals if s.get("outcome_20d") is not None)
    hit5 = None
    hit20 = None
    if n5:
        hit5 = sum(1 for s in signals if (s.get("outcome_5d") or 0) > 0) / n5 * 100
    if n20:
        hit20 = sum(1 for s in signals if (s.get("outcome_20d") or 0) > 0) / n20 * 100
    return {
        "n_signals": n,
        "n_with_5d": n5,
        "n_with_20d": n20,
        "hit_rate_5d_pct": round(hit5, 1) if hit5 is not None else None,
        "hit_rate_20d_pct": round(hit20, 1) if hit20 is not None else None,
        "target_n": 100,
        "progress_pct": round(min(n, 100), 1),
    }


if __name__ == "__main__":
    import sys
    import yaml
    u = yaml.safe_load(open(ROOT / "universe.yaml"))
    tickers = u.get("watchlist", [])
    print(f"Watchlist: {len(tickers)} tickers")
    if "--backfill" in sys.argv:
        backfill_form4(tickers, start="2018-01-01")
    txs = load_all_transactions()
    print(f"Total P-code transactions cached: {len(txs)}")
    clusters = find_cluster_buys(min_insiders=2, min_dollar=50_000, window_days=14)
    print(f"Cluster signals (≥2 insiders, ≥$50k, 14d): {len(clusters)}")
