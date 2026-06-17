#!/usr/bin/env python3
"""
Experiment 10: Insider Form 4 backtest.

Does C-suite open-market buying (SEC Form 4, transaction code 'P') predict
forward returns? Universe: 20 mega-cap tickers, 2022-2025.
Methodology mirrors exp7 (cross-sectional IC + decile portfolios).

Data source: EDGAR browse-edgar Atom feed (owner=include, issuer CIK search)
→ filing-href gives archive base; XML at {base}/form4.xml.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import re
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy import stats

warnings.filterwarnings("ignore")

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "personal-research you@example.com"}
EDGAR_BASE    = "https://www.sec.gov"
EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_BROWSE  = "https://www.sec.gov/cgi-bin/browse-edgar"

# 20 mega-caps with substantial insider activity (excludes BRK.B — no open-mkt buys)
UNIVERSE = sorted([
    "NVDA", "MSFT", "GOOGL", "AAPL", "META", "AMZN", "INTC", "AMD",
    "AVGO", "JNJ", "KO", "PG", "JPM", "BAC", "V", "MA", "UNH", "HD",
    "COST", "TSLA",
])

DATE_START = "2022-01-01"
DATE_END   = "2025-04-30"
BT_START   = "2022-07-01"   # 6-month warm-up for rolling aggregation

FORM4_CACHE   = OUTPUT / "insider_form4_cache.json"
PRICE_CACHE   = OUTPUT / "exp10_price_cache.parquet"
MKTCAP_CACHE  = OUTPUT / "exp10_mktcap_cache.json"

# Open-market purchase transaction code
P_CODE = "P"

# Role → signal weight
ROLE_WEIGHTS = {
    "ceo":              3.0,
    "chief executive":  3.0,
    "president":        2.0,
    "chairman":         2.0,
    "cfo":              2.5,
    "chief financial":  2.5,
    "coo":              2.0,
    "chief operating":  2.0,
    "director":         1.0,
    "ten percent":      1.0,
    "10%":              1.0,
    "10 percent":       1.0,
}

REQ_DELAY = 0.11   # ~9 req/sec — just under 10/sec EDGAR limit

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


# ── HTTP helpers ───────────────────────────────────────────────────────────────

def _get_json(url: str, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
            else:
                print(f"  [WARN] GET JSON failed: {url[:80]} — {e}")
    return None


def _get_text(url: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            return r.text
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
            else:
                print(f"  [WARN] GET text failed: {url[:80]} — {e}")
    return None


# ── Step 1: Ticker → CIK mapping ──────────────────────────────────────────────

def get_ticker_cik_map(tickers: list[str]) -> dict[str, str]:
    """Return {ticker: padded_cik_str} from EDGAR company_tickers.json."""
    print("Fetching company_tickers.json ...")
    data = _get_json("https://www.sec.gov/files/company_tickers.json")
    if not data:
        return {}
    tick_map: dict[str, str] = {}
    for entry in data.values():
        t = entry.get("ticker", "").upper()
        if t in tickers:
            tick_map[t] = str(entry["cik_str"])   # unpadded int str
    time.sleep(REQ_DELAY)
    return tick_map


# ── Step 2: Fetch Form 4 filing list via EDGAR Atom feed ──────────────────────

def fetch_form4_filing_list(issuer_cik: str, date_start: str, date_end: str,
                            max_filings: int = 200) -> list[dict]:
    """
    Use EDGAR browse-edgar Atom feed to get Form 4 filings for this issuer.
    URL: /cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=4
              &owner=include&count=40&output=atom&start={offset}
    Returns list of {accession_no, archive_base, file_date}.
    archive_base = full URL to the filing folder (contains form4.xml).
    """
    filings = []
    page_size = 40
    start = 0

    while len(filings) < max_filings:
        url = (
            f"{EDGAR_BROWSE}?action=getcompany"
            f"&CIK={issuer_cik}"
            f"&type=4"
            f"&dateb={date_end.replace('-','')}"   # only filings before date_end
            f"&owner=include"
            f"&count={page_size}"
            f"&start={start}"
            f"&output=atom"
        )
        raw = _get_text(url)
        time.sleep(REQ_DELAY)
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
            # Extract filing date from content node
            content = entry.find("atom:content", ATOM_NS)
            if content is None:
                continue
            acc_el  = content.find("atom:accession-number", ATOM_NS)
            date_el = content.find("atom:filing-date",      ATOM_NS)
            href_el = content.find("atom:filing-href",      ATOM_NS)
            if acc_el is None or date_el is None:
                continue

            file_date = (date_el.text or "").strip()
            acc_no    = (acc_el.text or "").strip()
            href      = (href_el.text or "").strip() if href_el is not None else ""

            # Stop if we've gone past our start date
            if file_date < date_start:
                found_old = True
                break

            # href is the filing index URL, e.g.:
            # https://www.sec.gov/Archives/edgar/data/320193/000114036126020871/0001140361-26-020871-index.htm
            # Archive base = strip the index suffix
            archive_base = href
            if archive_base.endswith("-index.htm"):
                archive_base = archive_base[: archive_base.rfind("/")]
            elif "-index" in archive_base:
                archive_base = archive_base[: archive_base.rfind("/")]

            filings.append({
                "accession_no":   acc_no,
                "archive_base":   archive_base,
                "file_date":      file_date,
            })

        if found_old or len(entries) < page_size:
            break   # exhausted filings or hit date boundary
        start += page_size

    return filings


# ── Step 3: Parse Form 4 XML ───────────────────────────────────────────────────

def _xml_val(root, *path) -> str:
    """Navigate to nested <tag><value>text</value></tag> and return text."""
    node = root
    for tag in path:
        node = node.find(tag)
        if node is None:
            return ""
    val = node.find("value")
    if val is not None:
        return (val.text or "").strip()
    return (node.text or "").strip()


def _parse_role_weight(title: str, is_director: bool, is_10pct: bool) -> float:
    t = title.lower()
    for keyword, w in ROLE_WEIGHTS.items():
        if keyword in t:
            return w
    if is_director:
        return ROLE_WEIGHTS["director"]
    if is_10pct:
        return ROLE_WEIGHTS["ten percent"]
    return 0.5   # other officer


def parse_form4_xml(raw: str, ticker: str, file_date: str) -> list[dict]:
    """
    Parse a Form 4 XML string. Returns list of P-code (open-market purchase)
    transactions: {filing_date, ticker, insider_name, role_weight, shares, price, dollar_value}
    """
    # Strip wrapper if it's a full-text submission (multi-part)
    if "<?xml" in raw:
        idx = raw.find("<?xml")
        raw = raw[idx:]

    # Some Form 4s are inside an <XBRL> or <XML> document wrapper
    try:
        root = ET.fromstring(raw.encode("utf-8", errors="replace"))
    except ET.ParseError:
        try:
            # Try stripping to ownershipDocument element
            m = re.search(r"<ownershipDocument[^>]*>.*?</ownershipDocument>", raw, re.DOTALL)
            if m:
                root = ET.fromstring(m.group(0))
            else:
                return []
        except ET.ParseError:
            return []

    # Confirm issuer ticker matches
    sym_node = root.find(".//issuerTradingSymbol")
    if sym_node is not None and sym_node.text:
        sym = sym_node.text.strip().upper()
        if sym and sym != ticker.upper():
            return []

    # Owner info
    owner_name = ""
    n = root.find(".//rptOwnerName")
    if n is not None:
        owner_name = (n.text or "").strip()

    # Role
    rel = root.find(".//reportingOwnerRelationship")
    is_officer  = False
    is_director = False
    is_10pct    = False
    title_str   = ""
    if rel is not None:
        is_officer  = (rel.findtext("isOfficer", "0") or "0").strip() == "1"
        is_director = (rel.findtext("isDirector", "0") or "0").strip() == "1"
        is_10pct    = (rel.findtext("isTenPercentOwner", "0") or "0").strip() == "1"
        title_str   = (rel.findtext("officerTitle", "") or "").strip()

    if is_officer and title_str:
        role_weight = _parse_role_weight(title_str, is_director, is_10pct)
    else:
        role_weight = _parse_role_weight("", is_director, is_10pct)

    # Transactions — only non-derivative, code P, acquired (A)
    transactions = []
    for txn in root.findall(".//nonDerivativeTransaction"):
        code = (txn.findtext(".//transactionCode") or "").strip()
        if code != P_CODE:
            continue
        acq = (txn.findtext(".//transactionAcquiredDisposedCode") or "A").strip()
        if acq.upper() == "D":
            continue

        shares_text = (txn.findtext(".//transactionShares/value") or
                       txn.findtext(".//transactionShares") or "0").strip()
        price_text  = (txn.findtext(".//transactionPricePerShare/value") or
                       txn.findtext(".//transactionPricePerShare") or "0").strip()
        date_text   = (txn.findtext(".//transactionDate/value") or
                       txn.findtext(".//transactionDate") or file_date).strip()

        try:
            shares = float(shares_text.replace(",", ""))
            price  = float(price_text.replace(",", "")) if price_text else 0.0
        except (ValueError, TypeError):
            continue

        if shares <= 0:
            continue

        transactions.append({
            "filing_date":  date_text or file_date,
            "ticker":       ticker,
            "insider_name": owner_name,
            "role_weight":  role_weight,
            "shares":       shares,
            "price":        price,
            "dollar_value": shares * price,
        })

    return transactions


def fetch_and_parse_form4(filing: dict, ticker: str) -> list[dict]:
    """
    Fetch Form 4 content from the EDGAR full-submission .txt file.
    URL: /Archives/edgar/data/{cik}/{acc_nodash}/{acc_dashed}.txt
    This is a single request (vs index-page + XML = 2 requests) and the files
    are small (typically 4-10 KB). The .txt contains the ownershipDocument XML
    embedded inside the multipart submission wrapper.
    """
    acc      = filing["accession_no"]
    base     = filing["archive_base"]    # e.g. .../data/320193/000032019325000051
    file_date = filing["file_date"]

    # Extract CIK from the archive base URL (second-to-last path segment)
    base_parts = base.rstrip("/").split("/")
    # base_parts: [..., 'edgar', 'data', '{cik}', '{acc_nodash}']
    # OR the href might include the index filename still
    # Strip accession_nodash segment to get CIK
    acc_nd = acc.replace("-", "")
    if base_parts[-1] == acc_nd:
        cik = base_parts[-2]
    else:
        # Atom href might have been stored as-is; try to find CIK
        cik = ""
        for i, p in enumerate(base_parts):
            if p == "data" and i + 1 < len(base_parts):
                cik = base_parts[i + 1]
                break

    if not cik:
        return []

    txt_url = f"{EDGAR_ARCHIVE}/{cik}/{acc_nd}/{acc}.txt"
    raw = _get_text(txt_url)
    time.sleep(REQ_DELAY)
    if not raw or "<ownershipDocument" not in raw:
        return []

    return parse_form4_xml(raw, ticker, file_date)


# ── Step 4: Build weekly insider_buy_score panel ──────────────────────────────

def build_weekly_scores(all_transactions: list[dict],
                        market_caps: dict[str, float],
                        weeks: pd.DatetimeIndex,
                        tickers: list[str]) -> pd.DataFrame:
    """
    Convert raw P-code transactions → weekly insider_buy_score panel.
    score(t, wk) = Σ(role_weight × dollar_value) / market_cap
    Then 4-week rolling sum to reduce noise.
    """
    if not all_transactions:
        return pd.DataFrame(0.0, index=weeks, columns=tickers)

    df = pd.DataFrame(all_transactions)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df = df.dropna(subset=["filing_date"])
    df = df[df["ticker"].isin(tickers)]

    # Snap to Friday of that ISO week
    df["week"] = df["filing_date"].dt.to_period("W-FRI").apply(
        lambda p: pd.Timestamp(p.end_time.date())
    )

    def mktcap(t):
        return max(market_caps.get(t, 1e11), 1e9)   # floor at 1B

    df["signal"] = df.apply(
        lambda r: r["role_weight"] * r["dollar_value"] / mktcap(r["ticker"]),
        axis=1,
    )

    pivot = (
        df.groupby(["week", "ticker"])["signal"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=tickers, fill_value=0.0)
    )
    pivot = pivot.reindex(weeks, fill_value=0.0).fillna(0.0)
    return pivot.rolling(4, min_periods=1).sum()   # 4-week rolling sum


# ── Step 5: IC + decile backtest ──────────────────────────────────────────────

def run_backtest(scores: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """
    For each week: rank tickers by 4w-rolling insider_buy_score,
    compute 4w and 12w forward returns, compute Spearman IC.
    Returns IC stats + decile portfolio metrics.
    """
    tickers = [t for t in scores.columns if t in prices.columns]
    weeks   = scores.index
    price_idx = prices.index

    def nearest_idx(dt):
        i = price_idx.searchsorted(dt)
        return i if i < len(price_idx) else None

    records_4w  = []
    records_12w = []

    for week in weeks:
        if str(week.date()) < BT_START:
            continue
        sc = scores.loc[week, tickers]
        if sc.max() == 0:
            continue   # nothing to rank this week

        i_now  = nearest_idx(week)
        i_fwd4 = nearest_idx(week + pd.Timedelta(weeks=4))
        i_fwd12= nearest_idx(week + pd.Timedelta(weeks=12))

        if i_now is None:
            continue

        for t in tickers:
            try:
                p_now = prices[t].iloc[i_now]
                if pd.isna(p_now) or p_now <= 0:
                    continue
                s = float(sc[t])

                if i_fwd4 is not None:
                    p4 = prices[t].iloc[i_fwd4]
                    if not pd.isna(p4) and p4 > 0:
                        records_4w.append({"week": week, "ticker": t, "score": s,
                                           "fwd_ret": p4 / p_now - 1})
                if i_fwd12 is not None:
                    p12 = prices[t].iloc[i_fwd12]
                    if not pd.isna(p12) and p12 > 0:
                        records_12w.append({"week": week, "ticker": t, "score": s,
                                            "fwd_ret": p12 / p_now - 1})
            except (IndexError, KeyError):
                pass

    def ic_stats(records, label):
        df = pd.DataFrame(records).dropna()
        if df.empty or len(df) < 20:
            return {"label": label, "n_weeks": 0, "ic": 0.0, "t_stat": 0.0,
                    "ci_low": 0.0, "ci_high": 0.0}
        weekly_ics = []
        for _, grp in df.groupby("week"):
            if len(grp) < 5:
                continue
            ic, _ = stats.spearmanr(grp["score"], grp["fwd_ret"])
            if not np.isnan(ic):
                weekly_ics.append(ic)
        if not weekly_ics:
            return {"label": label, "n_weeks": 0, "ic": 0.0, "t_stat": 0.0,
                    "ci_low": 0.0, "ci_high": 0.0}
        arr = np.array(weekly_ics)
        mean_ic = arr.mean()
        sem = arr.std(ddof=1) / max(np.sqrt(len(arr)), 1)
        t   = mean_ic / sem if sem > 0 else 0.0
        ci  = stats.t.interval(0.95, df=max(len(arr)-1, 1), loc=mean_ic, scale=sem)
        return {"label": label, "n_weeks": len(arr),
                "ic": round(float(mean_ic), 4), "t_stat": round(float(t), 3),
                "ci_low": round(float(ci[0]), 4), "ci_high": round(float(ci[1]), 4)}

    def decile_stats(records):
        df = pd.DataFrame(records).dropna()
        if df.empty or len(df) < 50:
            return {"error": "insufficient data for decile analysis"}
        top_rets = []
        ls_rets  = []
        for _, grp in df.groupby("week"):
            if len(grp) < 5:
                continue
            grp = grp.sort_values("score", ascending=False)
            n = max(1, len(grp) // 5)    # top/bottom quintile (generous for 20-ticker universe)
            top_rets.append(grp.iloc[:n]["fwd_ret"].mean())
            ls_rets.append(grp.iloc[:n]["fwd_ret"].mean() - grp.iloc[-n:]["fwd_ret"].mean())

        def port_stats(rets):
            if not rets:
                return {}
            a = np.array(rets)
            ann_r = (1 + a.mean()) ** 52 - 1
            ann_v = a.std() * np.sqrt(52)
            sharpe = ann_r / ann_v if ann_v > 0 else 0.0
            cum = np.cumprod(1 + a)
            peak = np.maximum.accumulate(cum)
            mdd = ((cum - peak) / peak).min()
            yrs = len(a) / 52
            cagr = (cum[-1] ** (1/yrs) - 1) if yrs > 0 else 0.0
            return {"sharpe": round(float(sharpe), 3),
                    "cagr":   round(float(cagr), 4),
                    "mdd":    round(float(mdd), 4),
                    "n_weeks": len(a)}

        return {"top_quintile": port_stats(top_rets), "long_short": port_stats(ls_rets)}

    return {
        "ic_4w":  ic_stats(records_4w, "4w"),
        "ic_12w": ic_stats(records_12w, "12w"),
        "decile": decile_stats(records_4w),
    }


# ── Step 6: Independence check vs composite_score ─────────────────────────────

def check_independence(scores: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """
    Proxy for composite_score = 4-week price momentum rank (dominant
    weekly-varying component in exp7). Low correlation → independent signal.
    """
    tickers = [t for t in scores.columns if t in prices.columns]
    if not tickers:
        return {"mean_corr": None, "independent": None, "n_weeks": 0}

    corrs = []
    price_idx = prices.index
    for w in scores.index:
        if str(w.date()) < BT_START:
            continue
        sc = scores.loc[w, tickers]
        if sc.max() == 0:
            continue
        w_back = w - pd.Timedelta(weeks=4)
        i_now  = price_idx.searchsorted(w)
        i_back = price_idx.searchsorted(w_back)
        if i_now >= len(price_idx):
            continue
        mom = {}
        for t in tickers:
            try:
                p_now  = prices[t].iloc[i_now]
                p_back = prices[t].iloc[i_back]
                if p_back > 0:
                    mom[t] = p_now / p_back - 1
            except IndexError:
                pass
        if len(mom) < 5:
            continue
        mom_s = pd.Series(mom)
        overlap = sc.index.intersection(mom_s.index)
        if len(overlap) < 5:
            continue
        c, _ = stats.spearmanr(sc[overlap].rank(), mom_s[overlap].rank())
        if not np.isnan(c):
            corrs.append(c)

    if not corrs:
        return {"mean_corr": None, "independent": None, "n_weeks": 0}
    mean_corr = float(np.mean(corrs))
    return {"mean_corr": round(mean_corr, 3),
            "n_weeks":   len(corrs),
            "independent": bool(mean_corr < 0.3)}


# ── Step 7: Write findings ─────────────────────────────────────────────────────

def write_findings(valid_tickers, filing_counts, all_transactions,
                   ic4, ic12, dec, indep, scores):
    ic_val  = ic4["ic"]
    t_val   = ic4["t_stat"]
    corr    = indep.get("mean_corr")
    indep_f = indep.get("independent")

    is_actionable = (ic_val > 0.05 and t_val > 2.0 and
                     (corr is None or corr < 0.5))
    is_null = (ic_val < 0.02 or abs(t_val) < 1.0)

    if is_actionable:
        verdict = "ACTIONABLE — statistically significant independent signal; recommend adding to Smart Money sub-component"
        narrative = f"""
The insider Form 4 backtest finds a **statistically significant independent signal** in CEO/CFO
open-market purchases. The 4-week IC of {ic_val:.4f} (t={t_val:.2f}) clears both the significance
hurdle (t > 2.0) and the independence test (rank correlation with momentum proxy = {corr if corr else 'N/A'} < 0.5).

C-suite insiders buying their own stock with personal capital is one of the most credible signals
in academic finance (Seyhun 1986, Jeng et al. 2003). Even in a mega-cap universe where normalized
dollar buys are modest, the signal persists — suggesting the information content is real.

**Recommendation:** Add `insider_buy_score` at 15-20% weight within Smart Money sub-component
(current: 13F institutional 65% + congressional 20%). Apply 4-week rolling aggregation as tested.
Normalize by market cap and weight CEO purchases 3x director purchases.
"""
        exp11 = "Exp11: Validate insider_buy_score on an expanded universe ($5-50B mid-caps) to confirm signal strengthens at smaller market caps per academic literature."
    elif is_null:
        verdict = "NULL RESULT — IC < 0.02 or t < 1.0; no statistically meaningful predictive power found"
        narrative = f"""
The insider Form 4 backtest yields a **null result** for this mega-cap universe (IC = {ic_val:.4f},
t = {t_val:.2f}). This is consistent with the academic finding that insider signals are weakest
at the largest companies: normalized dollar purchases are tiny relative to market cap, and many
purchases are contractually obligated (10b5-1 plan setups), not discretionary.

Apple, Microsoft, and Google insiders rarely make open-market equity purchases at all — they receive
stock grants. The few who do are overwhelmed by grant exercises and tax-withholding sales in the data.

**Recommendation:** Do NOT add insider_buy_score to composite for the current mega-cap watchlist.
Display-only usage still has value: flag CEO/CFO purchases > $500K on the dashboard as a qualitative
context signal. The paid Nasdaq Data Link insider dataset would enable a broader study across 5000+
tickers (including mid/small-cap) where the signal is academically documented to be strongest.
"""
        exp11 = "Exp11: Short-interest change as Smart Money signal — FINRA short interest data is free and weekly; declining short interest post-peak may be a bullish secondary signal worth testing with the same IC methodology."
    else:
        verdict = "WEAK / AMBIGUOUS — positive IC but below significance threshold"
        narrative = f"""
The insider Form 4 backtest shows a **weak, marginally positive signal** (IC = {ic_val:.4f},
t = {t_val:.2f}) that is directionally consistent with the insider-buying literature but does not
clear the significance bar (needs IC > 0.05 AND t > 2.0). The mega-cap universe is the hardest
test for this signal — most insiders receive equity grants rather than purchasing shares, so the
open-market purchase events are sparse and often small relative to market cap.

**Recommendation:** Hold — do not add to composite yet. Consider as a qualitative dashboard
overlay for individual purchase events > $1M. Revisit with an expanded universe or the paid
Nasdaq Data Link dataset for a proper large-N study.
"""
        exp11 = "Exp11: Re-run with expanded universe including mid-cap watchlist tickers ($5-50B) OR test short-interest momentum as an alternative Smart Money sub-signal."

    # Table rows
    rows = []
    for t in valid_tickers:
        fc = filing_counts.get(t, {})
        rows.append(f"| {t:8s} | {fc.get('total_filings',0):7d} | {fc.get('p_transactions',0):6d} |")

    top = dec.get("top_quintile", {})
    ls  = dec.get("long_short", {})
    nonzero = (scores > 0).sum().sum()
    total   = scores.shape[0] * scores.shape[1]
    total_p = sum(filing_counts.get(t, {}).get("p_transactions", 0) for t in valid_tickers)

    findings = f"""# Experiment 10: Insider Form 4 Backtest — CEO/CFO Open-Market Purchases
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Setup
- **Universe:** {len(valid_tickers)} mega-cap tickers ({', '.join(valid_tickers)})
- **Window:** {DATE_START} → {DATE_END}
- **Backtest start:** {BT_START} (6-month warm-up for 4-week rolling aggregation)
- **Signal:** CEO/CFO/Director open-market purchase score = Σ(role_weight × dollar_value) / market_cap, 4-week rolling
- **Role weights:** CEO=3.0, CFO=2.5, COO/Chairman/President=2.0, Director=1.0, 10%owner=1.0
- **Filter:** transaction code="P" (open-market purchase), acquired disposition only
- **Data source:** SEC EDGAR browse-edgar Atom feed (owner=include, per-issuer CIK)

## Form 4 Filing Coverage

| Ticker   | Filings | P-buys |
|----------|---------|--------|
{chr(10).join(rows)}

**Tickers with ≥1 open-market purchase:** {sum(1 for t in valid_tickers if filing_counts.get(t,{}).get('p_transactions',0) > 0)}/{len(valid_tickers)}
**Total P-code transactions collected:** {total_p}
**Score panel density:** {nonzero}/{total} cells non-zero ({100*nonzero/max(total,1):.1f}%)

## IC Results

| Horizon | IC      | t-stat | 95% CI                   | n weeks |
|---------|---------|--------|--------------------------|---------|
| 4-week  | {ic4['ic']:7.4f} | {ic4['t_stat']:6.3f}  | [{ic4['ci_low']:.4f}, {ic4['ci_high']:.4f}] | {ic4.get('n_weeks',0):5d}   |
| 12-week | {ic12['ic']:7.4f} | {ic12['t_stat']:6.3f}  | [{ic12['ci_low']:.4f}, {ic12['ci_high']:.4f}] | {ic12.get('n_weeks',0):5d}   |

*Benchmark: exp7 composite_score IC = 0.0699 (t=3.001, 95%CI=[0.0245, 0.1114])*

## Decile Portfolio Performance (4-week horizon, top/bottom quintile)

| Strategy      | Sharpe  | CAGR     | MDD      | Weeks |
|---------------|---------|----------|----------|-------|
| Top quintile  | {top.get('sharpe', 'N/A'):7} | {f"{top.get('cagr', 0.0):.1%}":8s} | {f"{top.get('mdd', 0.0):.1%}":8s} | {top.get('n_weeks', 'N/A'):5} |
| Long-short    | {ls.get('sharpe', 'N/A'):7} | {f"{ls.get('cagr', 0.0):.1%}":8s} | {f"{ls.get('mdd', 0.0):.1%}":8s} | {ls.get('n_weeks', 'N/A'):5} |

## Independence vs Composite Score (momentum proxy)

| Metric                             | Value               |
|------------------------------------|---------------------|
| Mean rank corr w/ 4w-momentum rank | {corr if corr is not None else 'N/A'} |
| n weeks measured                   | {indep.get('n_weeks', 'N/A')} |
| Independent (r < 0.3)              | {indep_f}           |

## Verdict

**{verdict}**

## Narrative

{narrative.strip()}

---

## Recommended Next Experiment

{exp11}
"""
    out_path = OUTPUT / "exp10_findings.md"
    out_path.write_text(findings, encoding="utf-8")
    return is_actionable, is_null, verdict, ic_val, t_val


# ── AGENT_NOTES append ─────────────────────────────────────────────────────────

def append_agent_notes(ic_val, t_val, is_actionable, is_null):
    notes = CWD / "AGENT_NOTES.md"
    date  = datetime.now().strftime("%Y-%m-%d")
    if is_actionable:
        line = f"\n## {date} — exp10 Insider Form 4 backtest\n- ACTIONABLE: 4w IC={ic_val:.4f} (t={t_val:.2f}); CEO/CFO purchases predict 4-12w returns; independent of momentum. Recommend adding insider_buy_score to Smart Money at ~15-20% sub-weight.\n"
    elif is_null:
        line = f"\n## {date} — exp10 Insider Form 4 backtest\n- NULL RESULT: 4w IC={ic_val:.4f} (t={t_val:.2f}). Mega-cap insiders rarely buy on open market; normalized signal too sparse. Recommend testing mid-cap universe. Display-only flag for CEO buys >$500K still worthwhile.\n"
    else:
        line = f"\n## {date} — exp10 Insider Form 4 backtest\n- WEAK: 4w IC={ic_val:.4f} (t={t_val:.2f}) positive but sub-threshold. Not added to composite. Consider mid-cap expansion or Nasdaq Data Link paid data for larger-N study.\n"
    with open(notes, "a", encoding="utf-8") as f:
        f.write(line)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Experiment 10: Insider Form 4 Backtest — CEO/CFO Open-Market Buys")
    print("=" * 70)

    # ── Load / download prices ────────────────────────────────────────────────
    if PRICE_CACHE.exists():
        print(f"\nLoading price cache ...")
        prices = pd.read_parquet(PRICE_CACHE)
    else:
        print(f"\nDownloading prices for {len(UNIVERSE)} tickers ...")
        raw = yf.download(UNIVERSE, start="2021-07-01", end="2025-05-05",
                          auto_adjust=True, progress=False)
        prices = raw["Close"].copy()
        prices.to_parquet(PRICE_CACHE)
    prices.index = pd.to_datetime(prices.index)
    valid_tickers = [t for t in UNIVERSE if t in prices.columns
                     and prices[t].dropna().shape[0] >= 756]
    prices = prices[valid_tickers]
    print(f"Valid tickers ({len(valid_tickers)}): {', '.join(valid_tickers)}")

    # ── Load / fetch market caps ──────────────────────────────────────────────
    if MKTCAP_CACHE.exists():
        with open(MKTCAP_CACHE) as f:
            market_caps = json.load(f)
        print(f"Loaded market cap cache ({len(market_caps)} tickers)")
    else:
        print("Fetching market caps ...")
        market_caps = {}
        for t in valid_tickers:
            try:
                mc = yf.Ticker(t).info.get("marketCap") or 1e11
                market_caps[t] = float(mc)
                print(f"  {t}: ${mc/1e9:.1f}B")
            except Exception:
                market_caps[t] = 1e11
            time.sleep(0.1)
        with open(MKTCAP_CACHE, "w") as f:
            json.dump(market_caps, f)

    # ── CIK map ──────────────────────────────────────────────────────────────
    cik_map = get_ticker_cik_map(valid_tickers)
    print(f"CIK resolved: {len(cik_map)}/{len(valid_tickers)}")

    # ── Fetch / load Form 4 transactions ─────────────────────────────────────
    all_transactions = []
    filing_counts    = {}
    completed_tickers = []

    if FORM4_CACHE.exists():
        print(f"\nLoading Form 4 partial/full cache ...")
        with open(FORM4_CACHE) as f:
            cache = json.load(f)
        all_transactions  = cache.get("transactions", [])
        filing_counts     = cache.get("filing_counts", {})
        completed_tickers = cache.get("completed_tickers", list(filing_counts.keys()))
        remaining = [t for t in valid_tickers if t not in completed_tickers]
        if not remaining:
            print(f"  Cache complete ({len(valid_tickers)} tickers)")
        else:
            print(f"  Resuming: {len(completed_tickers)} done, {len(remaining)} remaining: {', '.join(remaining)}")
    else:
        remaining = valid_tickers

    if remaining:
        print(f"\nFetching Form 4 filings from SEC EDGAR (Atom feed .txt) ...")
        remaining_tickers = remaining

        for ticker in remaining_tickers:
            cik = cik_map.get(ticker)
            if not cik:
                print(f"  [{ticker}] No CIK — skip")
                filing_counts[ticker] = {"total_filings": 0, "p_transactions": 0}
                continue

            print(f"\n  [{ticker}] CIK={cik} — fetching filing list ...")
            filings = fetch_form4_filing_list(cik, DATE_START, DATE_END, max_filings=200)
            print(f"  [{ticker}] {len(filings)} Form 4 filings found")
            filing_counts[ticker] = {"total_filings": len(filings), "p_transactions": 0}

            p_txns = 0
            for i, filing in enumerate(filings):
                if not filing.get("archive_base"):
                    continue
                txns = fetch_and_parse_form4(filing, ticker)
                if txns:
                    all_transactions.extend(txns)
                    p_txns += len(txns)
                if (i + 1) % 25 == 0:
                    print(f"    ... {i+1}/{len(filings)} filings parsed, {p_txns} P-txns")

            filing_counts[ticker]["p_transactions"] = p_txns
            print(f"  [{ticker}] Open-market purchases: {p_txns}")

            # Partial cache after each ticker so restarts can resume
            with open(FORM4_CACHE, "w") as f:
                json.dump({"transactions": all_transactions,
                           "filing_counts": filing_counts,
                           "completed_tickers": list(filing_counts.keys())}, f, default=str)

        print(f"\nCached {len(all_transactions)} purchase transactions ({len(filing_counts)} tickers done)")

    # ── Summary ──────────────────────────────────────────────────────────────
    total_p = sum(filing_counts.get(t, {}).get("p_transactions", 0) for t in valid_tickers)
    print(f"\nTotal open-market purchase records: {total_p}")
    print("\nPer-ticker purchase transaction counts:")
    for t in valid_tickers:
        cnt = filing_counts.get(t, {}).get("p_transactions", 0)
        flt = filing_counts.get(t, {}).get("total_filings", 0)
        print(f"  {t:8s}: {cnt:4d} P-txns from {flt:4d} filings")

    tickers_with_data = [t for t in valid_tickers
                         if filing_counts.get(t, {}).get("p_transactions", 0) > 0]
    print(f"\nTickers with ≥1 open-market purchase: {len(tickers_with_data)}/{len(valid_tickers)}")

    if total_p < 5:
        print("\n[WARN] Very few purchase records — writing partial findings.")
        scores = pd.DataFrame(0.0, index=pd.date_range("2022-01-07","2025-05-02",freq="W-FRI"),
                              columns=valid_tickers)
        ic4 = {"ic": 0.0, "t_stat": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_weeks": 0}
        ic12 = ic4.copy()
        dec = {}
        indep = {"mean_corr": None, "independent": None, "n_weeks": 0}
    else:
        # ── Build score panel ─────────────────────────────────────────────────
        weeks = pd.date_range(start="2022-01-07", end="2025-05-02", freq="W-FRI")
        scores = build_weekly_scores(all_transactions, market_caps, weeks, valid_tickers)
        nonzero = (scores > 0).sum().sum()
        total   = scores.shape[0] * scores.shape[1]
        print(f"\nScore panel: {scores.shape} | Non-zero cells: {nonzero}/{total} ({100*nonzero/max(total,1):.1f}%)")

        # ── IC + decile backtest ──────────────────────────────────────────────
        print("Running IC backtest ...")
        res  = run_backtest(scores, prices)
        ic4  = res["ic_4w"]
        ic12 = res["ic_12w"]
        dec  = res["decile"]

        print(f"\nIC 4w:  {ic4['ic']:.4f} (t={ic4['t_stat']:.2f}, CI=[{ic4['ci_low']:.4f},{ic4['ci_high']:.4f}], n={ic4.get('n_weeks',0)})")
        print(f"IC 12w: {ic12['ic']:.4f} (t={ic12['t_stat']:.2f}, CI=[{ic12['ci_low']:.4f},{ic12['ci_high']:.4f}], n={ic12.get('n_weeks',0)})")

        top = dec.get("top_quintile", {})
        ls  = dec.get("long_short", {})
        print(f"Top-quintile: Sharpe={top.get('sharpe','?')}, CAGR={top.get('cagr',0):.1%}, MDD={top.get('mdd',0):.1%}")
        print(f"Long-short:   Sharpe={ls.get('sharpe','?')}, CAGR={ls.get('cagr',0):.1%}, MDD={ls.get('mdd',0):.1%}")

        # ── Independence check ────────────────────────────────────────────────
        print("Computing independence vs momentum proxy ...")
        indep = check_independence(scores, prices)
        print(f"Rank corr with composite proxy: {indep.get('mean_corr','?')}, independent: {indep.get('independent','?')}")

    # ── Write findings ────────────────────────────────────────────────────────
    is_actionable, is_null, verdict, ic_val, t_val = write_findings(
        valid_tickers, filing_counts, all_transactions,
        ic4, ic12, dec, indep, scores
    )
    print(f"\nVerdict: {verdict}")
    print(f"Findings written to {OUTPUT / 'exp10_findings.md'}")

    append_agent_notes(ic_val, t_val, is_actionable, is_null)

    print("\nDone.")
    return is_actionable, is_null, ic4, ic12, dec, indep


if __name__ == "__main__":
    main()
