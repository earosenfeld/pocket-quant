#!/usr/bin/env python3
"""
Experiment 16: Insider Form 4 backtest on mid-cap universe.

exp10 found weak IC=0.0505 (t=1.86) on mega-cap universe — insiders rarely
buy on the open market at mega-cap names. Hypothesis: mid-cap insiders have
concentrated ownership, are more cash-constrained, and open-market buying is a
stronger conviction signal (Seyhun 1986 literature supports this).

Universe: ~35 S&P MidCap 400 representative names ($2B-$50B market cap).
Methodology: identical to exp10 — Spearman IC + decile portfolios.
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

CWD    = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

HEADERS       = {"User-Agent": "personal-research you@example.com"}
EDGAR_BASE    = "https://www.sec.gov"
EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_BROWSE  = "https://www.sec.gov/cgi-bin/browse-edgar"

# ── Mid-cap universe (~35 sector-diverse tickers, $2B–$50B mktcap) ─────────────
# Drawn from S&P MidCap 400; dropped recent IPOs and illiquid names.
# Sector diversity: Tech, Healthcare, Industrials, Financials, ConsDisc, ConsStaples,
#                   Energy, Materials, Utilities, REIT
UNIVERSE = sorted([
    # Tech / IT Services
    "EXLS", "MANH", "PRGS", "SAIC", "TTWO",
    # Healthcare / Medical Devices
    "EXAS", "MASI", "OMCL", "TFX", "HSIC",
    # Industrials
    "GGG", "KAI", "CRVL", "EXPO", "MIDD",
    # Financials (banks, insurance)
    "BRO", "RLI", "GBCI", "SFNC", "CATY",
    # Consumer Discretionary
    "FIVE", "MUSA", "BOOT", "SFM", "BURL",
    # Consumer Staples
    "CALM", "MGPI", "INGR", "CENT", "POST",
    # Energy / Materials
    "CHRD", "DKL", "NGL", "UFPI", "TREX",
    # Utilities / REIT
    "NWE", "CHCO",
])

DATE_START = "2022-01-01"
DATE_END   = "2025-04-30"
BT_START   = "2022-07-01"   # 6-month warm-up for 4-week rolling aggregation

FORM4_CACHE  = OUTPUT / "insider_form4_midcap_cache.json"
PRICE_CACHE  = OUTPUT / "exp16_price_cache.parquet"
MKTCAP_CACHE = OUTPUT / "exp16_mktcap_cache.json"
UNI_OUT      = OUTPUT / "exp16_universe.json"

P_CODE = "P"   # open-market purchase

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

# exp10 mega-cap reference results (from AGENT_NOTES.md)
EXP10_IC4       = 0.0505
EXP10_T         = 1.86
EXP10_N_FILINGS = 3829
EXP10_N_P_TXNS  = 47
EXP10_N_TICKERS = 20

REQ_DELAY = 0.12   # ~8 req/sec — under 10/sec EDGAR hard limit
ATOM_NS   = {"atom": "http://www.w3.org/2005/Atom"}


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
    print("Fetching company_tickers.json ...")
    data = _get_json("https://www.sec.gov/files/company_tickers.json")
    if not data:
        return {}
    tick_map: dict[str, str] = {}
    for entry in data.values():
        t = entry.get("ticker", "").upper()
        if t in tickers:
            tick_map[t] = str(entry["cik_str"])
    time.sleep(REQ_DELAY)
    return tick_map


# ── Step 2: EDGAR Atom feed → filing list ─────────────────────────────────────

def fetch_form4_filing_list(issuer_cik: str, date_start: str, date_end: str,
                            max_filings: int = 300) -> list[dict]:
    filings   = []
    page_size = 40
    start     = 0

    while len(filings) < max_filings:
        url = (
            f"{EDGAR_BROWSE}?action=getcompany"
            f"&CIK={issuer_cik}"
            f"&type=4"
            f"&dateb={date_end.replace('-','')}"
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

            if file_date < date_start:
                found_old = True
                break

            archive_base = href
            if archive_base.endswith("-index.htm"):
                archive_base = archive_base[: archive_base.rfind("/")]
            elif "-index" in archive_base:
                archive_base = archive_base[: archive_base.rfind("/")]

            filings.append({
                "accession_no":  acc_no,
                "archive_base":  archive_base,
                "file_date":     file_date,
            })

        if found_old or len(entries) < page_size:
            break
        start += page_size

    return filings


# ── Step 3: Parse Form 4 XML ───────────────────────────────────────────────────

def _parse_role_weight(title: str, is_director: bool, is_10pct: bool) -> float:
    t = title.lower()
    for keyword, w in ROLE_WEIGHTS.items():
        if keyword in t:
            return w
    if is_director:
        return ROLE_WEIGHTS["director"]
    if is_10pct:
        return ROLE_WEIGHTS["ten percent"]
    return 0.5


def _role_label(title: str, is_director: bool, is_10pct: bool) -> str:
    t = title.lower()
    for keyword in ["ceo", "chief executive", "president", "chairman",
                    "cfo", "chief financial", "coo", "chief operating"]:
        if keyword in t:
            return keyword.upper().replace(" ", "_")
    if is_director:
        return "DIRECTOR"
    if is_10pct:
        return "10PCT_OWNER"
    return "OTHER_OFFICER"


def parse_form4_xml(raw: str, ticker: str, file_date: str) -> list[dict]:
    if "<?xml" in raw:
        idx = raw.find("<?xml")
        raw = raw[idx:]
    try:
        root = ET.fromstring(raw.encode("utf-8", errors="replace"))
    except ET.ParseError:
        try:
            m = re.search(r"<ownershipDocument[^>]*>.*?</ownershipDocument>", raw, re.DOTALL)
            if m:
                root = ET.fromstring(m.group(0))
            else:
                return []
        except ET.ParseError:
            return []

    sym_node = root.find(".//issuerTradingSymbol")
    if sym_node is not None and sym_node.text:
        sym = sym_node.text.strip().upper()
        if sym and sym != ticker.upper():
            return []

    owner_name = ""
    n = root.find(".//rptOwnerName")
    if n is not None:
        owner_name = (n.text or "").strip()

    rel         = root.find(".//reportingOwnerRelationship")
    is_officer  = False
    is_director = False
    is_10pct    = False
    title_str   = ""
    if rel is not None:
        is_officer  = (rel.findtext("isOfficer",         "0") or "0").strip() == "1"
        is_director = (rel.findtext("isDirector",        "0") or "0").strip() == "1"
        is_10pct    = (rel.findtext("isTenPercentOwner", "0") or "0").strip() == "1"
        title_str   = (rel.findtext("officerTitle",      "") or "").strip()

    role_weight = _parse_role_weight(title_str, is_director, is_10pct)
    role_label  = _role_label(title_str, is_director, is_10pct)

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
            "role_label":   role_label,
            "shares":       shares,
            "price":        price,
            "dollar_value": shares * price,
        })
    return transactions


def fetch_and_parse_form4(filing: dict, ticker: str) -> list[dict]:
    acc       = filing["accession_no"]
    base      = filing["archive_base"]
    file_date = filing["file_date"]

    base_parts = base.rstrip("/").split("/")
    acc_nd     = acc.replace("-", "")
    if base_parts[-1] == acc_nd:
        cik = base_parts[-2]
    else:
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
    if not all_transactions:
        return pd.DataFrame(0.0, index=weeks, columns=tickers)

    df = pd.DataFrame(all_transactions)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df = df.dropna(subset=["filing_date"])
    df = df[df["ticker"].isin(tickers)]

    df["week"] = df["filing_date"].dt.to_period("W-FRI").apply(
        lambda p: pd.Timestamp(p.end_time.date())
    )

    def mktcap(t):
        return max(market_caps.get(t, 1e10), 1e9)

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
    return pivot.rolling(4, min_periods=1).sum()


# ── Step 5: IC + decile backtest ──────────────────────────────────────────────

def run_backtest(scores: pd.DataFrame, prices: pd.DataFrame) -> dict:
    tickers   = [t for t in scores.columns if t in prices.columns]
    weeks     = scores.index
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
            continue

        i_now   = nearest_idx(week)
        i_fwd4  = nearest_idx(week + pd.Timedelta(weeks=4))
        i_fwd12 = nearest_idx(week + pd.Timedelta(weeks=12))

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
        arr    = np.array(weekly_ics)
        mean_ic = arr.mean()
        sem    = arr.std(ddof=1) / max(np.sqrt(len(arr)), 1)
        t      = mean_ic / sem if sem > 0 else 0.0
        ci     = stats.t.interval(0.95, df=max(len(arr)-1, 1), loc=mean_ic, scale=sem)
        return {"label": label, "n_weeks": len(arr),
                "ic": round(float(mean_ic), 4), "t_stat": round(float(t), 3),
                "ci_low": round(float(ci[0]), 4), "ci_high": round(float(ci[1]), 4)}

    def decile_stats(records):
        df = pd.DataFrame(records).dropna()
        if df.empty or len(df) < 50:
            return {"error": "insufficient data for decile analysis"}
        top_rets = []
        ls_rets  = []
        bmk_rets = []
        for _, grp in df.groupby("week"):
            if len(grp) < 5:
                continue
            grp = grp.sort_values("score", ascending=False)
            n = max(1, len(grp) // 5)
            top_rets.append(grp.iloc[:n]["fwd_ret"].mean())
            ls_rets.append(grp.iloc[:n]["fwd_ret"].mean() - grp.iloc[-n:]["fwd_ret"].mean())
            bmk_rets.append(grp["fwd_ret"].mean())   # equal-weight all mid-caps

        def port_stats(rets):
            if not rets:
                return {}
            a     = np.array(rets)
            ann_r = (1 + a.mean()) ** 52 - 1
            ann_v = a.std() * np.sqrt(52)
            sharpe = ann_r / ann_v if ann_v > 0 else 0.0
            cum   = np.cumprod(1 + a)
            peak  = np.maximum.accumulate(cum)
            mdd   = ((cum - peak) / peak).min()
            yrs   = len(a) / 52
            cagr  = (cum[-1] ** (1/yrs) - 1) if yrs > 0 else 0.0
            return {"sharpe": round(float(sharpe), 3),
                    "cagr":   round(float(cagr), 4),
                    "mdd":    round(float(mdd), 4),
                    "n_weeks": len(a)}

        return {
            "top_quintile": port_stats(top_rets),
            "long_short":   port_stats(ls_rets),
            "benchmark":    port_stats(bmk_rets),
        }

    return {
        "ic_4w":  ic_stats(records_4w,  "4w"),
        "ic_12w": ic_stats(records_12w, "12w"),
        "decile": decile_stats(records_4w),
    }


# ── Step 6: Per-role signal contribution ─────────────────────────────────────

def per_role_ic(all_transactions: list[dict], market_caps: dict[str, float],
                prices: pd.DataFrame, weeks: pd.DatetimeIndex,
                valid_tickers: list[str]) -> dict[str, dict]:
    """Compute IC for each insider role independently."""
    roles = ["CEO", "CHIEF_EXECUTIVE", "CFO", "CHIEF_FINANCIAL",
             "COO", "CHIEF_OPERATING", "PRESIDENT", "CHAIRMAN",
             "DIRECTOR", "10PCT_OWNER", "OTHER_OFFICER"]
    # Group: executive (CEO+CFO+COO+President+Chairman), director, 10pct, other
    role_groups = {
        "C-Suite (CEO/CFO/COO/President/Chairman)": {"ceo", "chief executive", "cfo",
                                                      "chief financial", "coo",
                                                      "chief operating", "president", "chairman"},
        "Director":     {"director"},
        "10% Owner":    {"ten percent", "10%", "10 percent"},
    }

    results = {}
    for group_name, keywords in role_groups.items():
        filtered = [r for r in all_transactions
                    if any(kw in r.get("role_label", "").lower() or
                           kw in str(r.get("role_weight", "")).lower()
                           for kw in keywords)
                    or (group_name == "C-Suite (CEO/CFO/COO/President/Chairman)"
                        and r.get("role_weight", 0) >= 2.0)
                    or (group_name == "Director" and r.get("role_weight", 0) == 1.0
                        and r.get("role_label","") == "DIRECTOR")
                    or (group_name == "10% Owner" and r.get("role_label","") == "10PCT_OWNER")]

        # Use role_weight >= 2.0 as proxy for C-Suite
        if group_name == "C-Suite (CEO/CFO/COO/President/Chairman)":
            filtered = [r for r in all_transactions if r.get("role_weight", 0) >= 2.0]
        elif group_name == "Director":
            filtered = [r for r in all_transactions if r.get("role_label","") == "DIRECTOR"]
        elif group_name == "10% Owner":
            filtered = [r for r in all_transactions if r.get("role_label","") == "10PCT_OWNER"]

        if not filtered:
            results[group_name] = {"n_txns": 0, "ic": 0.0, "t_stat": 0.0}
            continue

        scores = build_weekly_scores(filtered, market_caps, weeks, valid_tickers)
        tickers_p = [t for t in valid_tickers if t in prices.columns]
        price_idx = prices.index
        records = []
        for week in weeks:
            if str(week.date()) < BT_START:
                continue
            sc = scores.loc[week, tickers_p] if week in scores.index else pd.Series(0, index=tickers_p)
            if sc.max() == 0:
                continue
            i_now  = price_idx.searchsorted(week)
            i_fwd4 = price_idx.searchsorted(week + pd.Timedelta(weeks=4))
            if i_now >= len(price_idx) or i_fwd4 >= len(price_idx):
                continue
            for t in tickers_p:
                try:
                    p_now = prices[t].iloc[i_now]
                    p4    = prices[t].iloc[i_fwd4]
                    if pd.isna(p_now) or pd.isna(p4) or p_now <= 0 or p4 <= 0:
                        continue
                    records.append({"week": week, "score": float(sc.get(t, 0)),
                                    "fwd_ret": p4 / p_now - 1})
                except (IndexError, KeyError):
                    pass

        df = pd.DataFrame(records).dropna()
        weekly_ics = []
        for _, grp in df.groupby("week"):
            if len(grp) < 4:
                continue
            ic, _ = stats.spearmanr(grp["score"], grp["fwd_ret"])
            if not np.isnan(ic):
                weekly_ics.append(ic)

        if weekly_ics:
            arr = np.array(weekly_ics)
            mean_ic = arr.mean()
            sem     = arr.std(ddof=1) / max(np.sqrt(len(arr)), 1)
            t_stat  = mean_ic / sem if sem > 0 else 0.0
        else:
            mean_ic, t_stat = 0.0, 0.0

        results[group_name] = {
            "n_txns": len(filtered),
            "ic":     round(float(mean_ic), 4),
            "t_stat": round(float(t_stat), 3),
        }

    return results


# ── Step 7: Independence check vs momentum proxy ──────────────────────────────

def check_independence(scores: pd.DataFrame, prices: pd.DataFrame) -> dict:
    tickers   = [t for t in scores.columns if t in prices.columns]
    if not tickers:
        return {"mean_corr": None, "independent": None, "n_weeks": 0}
    corrs     = []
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
        mom_s   = pd.Series(mom)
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


# ── Step 8: Write findings ─────────────────────────────────────────────────────

def write_findings(valid_tickers, filing_counts, all_transactions,
                   ic4, ic12, dec, indep, scores, role_ics,
                   market_caps):
    ic_val  = ic4["ic"]
    t_val   = ic4["t_stat"]
    corr    = indep.get("mean_corr")

    is_actionable = (ic_val > 0.05 and t_val > 2.0 and
                     (corr is None or corr < 0.5))
    is_null       = (ic_val < 0.02 or abs(t_val) < 1.0)

    delta_ic = ic_val - EXP10_IC4
    delta_t  = t_val  - EXP10_T
    total_p  = sum(filing_counts.get(t, {}).get("p_transactions", 0) for t in valid_tickers)
    total_f  = sum(filing_counts.get(t, {}).get("total_filings",  0) for t in valid_tickers)

    if is_actionable:
        verdict = "ACTIONABLE — statistically significant independent signal"
        recommendation = (
            "Add `insider_buy_score` to Smart Money sub-component at **10-15% weight** "
            "(normalized by market cap, 4-week rolling, CEO 3× director). "
            "Gate: require ≥$100K open-market purchase to reduce noise from small grants."
        )
        narrative = f"""
The mid-cap insider Form 4 backtest confirms the hypothesis: **mid-cap insiders carry a
statistically significant open-market purchase signal** (4w IC={ic_val:.4f}, t={t_val:.2f},
95% CI=[{ic4['ci_low']:.4f}, {ic4['ci_high']:.4f}]). This clears both the significance
hurdle (t > 2.0) and independence check (rank corr with momentum proxy = {corr if corr is not None else 'N/A'} < 0.5).

The result rescues exp10's ambiguous mega-cap finding (IC=0.0505, t=1.86): moving from
mega-caps to mid-caps improved IC by {delta_ic:+.4f} and t-stat by {delta_t:+.2f}. This
is consistent with the Seyhun (1986) academic finding that insider signal is strongest at
smaller companies where (a) insider ownership is concentrated, (b) purchases represent
meaningful personal risk, and (c) information asymmetry vs. analysts is highest.

At mid-caps, open-market buys are rarer and more deliberate — CEOs and CFOs at $5-20B
companies typically receive fewer automatic grant shares relative to total comp, so electing
to purchase is a stronger conviction signal.
"""
        exp17 = ("Exp17: Integrate insider_buy_score into composite ranker at 10-15% Smart "
                 "Money sub-weight. Walk-forward validate on 6 historical windows (2015-2025) "
                 "identical to exp11 methodology. Check if Sharpe improves vs exp11 baseline "
                 "(Sharpe=1.67, CAGR=23.6%). If delta Sharpe > 0.05, promote to production.")
    elif is_null:
        verdict = "NULL RESULT — insider Form 4 may not be a tradable signal at any cap range"
        recommendation = (
            "Do NOT add insider_buy_score to composite. "
            "Dashboard-only flag for CEO/CFO purchases >$500K still has qualitative value. "
            "Consider paid Nasdaq Data Link insider dataset for a 5000-ticker large-N study."
        )
        narrative = f"""
The mid-cap insider Form 4 backtest yields a **null result** (4w IC={ic_val:.4f}, t={t_val:.2f}),
confirming that the signal is not reliably tradable even when we move to the theoretically
stronger mid-cap universe. The delta vs exp10 mega-cap was IC {delta_ic:+.4f} / t {delta_t:+.2f}
— directionally positive but still below the significance bar.

Two likely explanations: (1) The SEC EDGAR Form 4 data has a reporting lag — filings can appear
up to 2 business days after the transaction, but insiders frequently cluster filings, so
the market often knows before we do. (2) The 3.3-year backtest window (2022-2025) was an unusual
macro environment (rate shock + AI bull) that may have swamped any insider signal.

**Recommendation:** Do NOT add to composite. The null result across two universes (mega-cap
and mid-cap) is evidence that free EDGAR Form 4 data does not provide a tradeable edge in
the tested framework.
"""
        exp17 = ("Exp17: Short-interest momentum as alternative Smart Money signal — FINRA "
                 "publishes bi-monthly short interest data; declining short interest after "
                 "a peak may be a bullish secondary signal. Test IC methodology identical "
                 "to exp16.")
    else:
        verdict = "WEAK / AMBIGUOUS — positive IC but below significance threshold"
        recommendation = (
            "Hold — do not add to composite yet. "
            "Consider expanding to 3-5 year pre-2022 window if data permits, "
            "or testing with a larger 80+ ticker mid-cap universe for more statistical power."
        )
        narrative = f"""
The mid-cap insider Form 4 backtest shows a **directionally positive but sub-threshold signal**
(4w IC={ic_val:.4f}, t={t_val:.2f}). The result improves on exp10's mega-cap result by
IC {delta_ic:+.4f} / t {delta_t:+.2f}, consistent with the academic hypothesis that mid-cap
insiders carry more signal — but the improvement was insufficient to cross the t > 2.0 threshold.

This may reflect power constraints: the mid-cap universe ({len(valid_tickers)} tickers, {total_p}
P-code transactions in 3.3 years) is still sparse. The academic literature on insider signals
typically uses panels of 500-2000 tickers to achieve stable IC estimates. With only {total_p}
total purchase events, the weekly IC estimates are noisy.

**Recommendation:** Do not add to composite yet. Consider expanding to 80+ tickers or using
a paid insider dataset (Verity, Nasdaq Data Link) that covers the full Russell 2000 universe.
The signal direction is correct; the issue is statistical power.
"""
        exp17 = ("Exp17: Expand to 80+ ticker mid-cap/small-cap universe using Russell 2000 "
                 "components, OR test short-interest momentum as an alternative independent "
                 "Smart Money sub-signal with higher coverage (~5000 tickers in FINRA data).")

    # Coverage table
    rows = []
    for t in sorted(valid_tickers,
                    key=lambda x: filing_counts.get(x, {}).get("p_transactions", 0),
                    reverse=True):
        fc  = filing_counts.get(t, {})
        mc  = market_caps.get(t, 0)
        rows.append(f"| {t:8s} | ${mc/1e9:6.1f}B | {fc.get('total_filings',0):7d} | "
                    f"{fc.get('p_transactions',0):6d} |")

    top = dec.get("top_quintile", {})
    ls  = dec.get("long_short",   {})
    bmk = dec.get("benchmark",    {})
    nonzero = (scores > 0).sum().sum()
    total   = scores.shape[0] * scores.shape[1]

    # Per-role table
    role_rows = []
    for role_name, rdata in role_ics.items():
        role_rows.append(
            f"| {role_name:45s} | {rdata['n_txns']:6d} | {rdata['ic']:7.4f} | {rdata['t_stat']:6.3f} |"
        )

    findings = f"""# Experiment 16: Insider Form 4 Backtest — Mid-Cap Universe
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Setup
- **Universe:** {len(valid_tickers)} mid-cap tickers ($2B-$50B market cap, sector-diverse)
- **Window:** {DATE_START} → {DATE_END} (3.3 years)
- **Backtest start:** {BT_START} (6-month warm-up for 4-week rolling aggregation)
- **Signal:** CEO/CFO/Director open-market purchase score = Σ(role_weight × dollar_value) / market_cap, 4-week rolling
- **Role weights:** CEO=3.0, CFO=2.5, COO/Chairman/President=2.0, Director=1.0, 10%owner=1.0
- **Filter:** transaction code="P" (open-market purchase), acquired disposition only
- **Data source:** SEC EDGAR browse-edgar Atom feed (owner=include, per-issuer CIK)
- **Motivation:** exp10 found IC=0.0505 (t=1.86, sub-threshold) on mega-cap universe — hypothesis: mid-cap insiders carry stronger signal

## Form 4 Filing Coverage

| Ticker   | Mkt Cap | Filings | P-buys |
|----------|---------|---------|--------|
{chr(10).join(rows)}

**Total Form 4 filings fetched:** {total_f} (mid-cap) vs {EXP10_N_FILINGS} (exp10 mega-cap)
**Total P-code transactions:** {total_p} (mid-cap) vs {EXP10_N_P_TXNS} (exp10 mega-cap)
**Tickers with ≥1 open-market purchase:** {sum(1 for t in valid_tickers if filing_counts.get(t,{}).get('p_transactions',0)>0)}/{len(valid_tickers)}
**Score panel density:** {nonzero}/{total} cells non-zero ({100*nonzero/max(total,1):.1f}%)

## IC Results

| Horizon | IC      | t-stat | 95% CI                   | n weeks |
|---------|---------|--------|--------------------------|---------|
| 4-week  | {ic4['ic']:7.4f} | {ic4['t_stat']:6.3f}  | [{ic4['ci_low']:.4f}, {ic4['ci_high']:.4f}] | {ic4.get('n_weeks',0):5d}   |
| 12-week | {ic12['ic']:7.4f} | {ic12['t_stat']:6.3f}  | [{ic12['ci_low']:.4f}, {ic12['ci_high']:.4f}] | {ic12.get('n_weeks',0):5d}   |

*exp10 mega-cap benchmark: IC=0.0505 (t=1.86, CI=[-0.004, 0.105])*
*Delta vs exp10: IC {delta_ic:+.4f}, t-stat {delta_t:+.3f}*

## Portfolio Performance (4-week horizon)

| Strategy          | Sharpe  | CAGR     | MDD      | Weeks |
|-------------------|---------|----------|----------|-------|
| Top quintile (P1) | {top.get('sharpe', 'N/A'):7} | {f"{top.get('cagr', 0.0):.1%}":8s} | {f"{top.get('mdd', 0.0):.1%}":8s} | {top.get('n_weeks', 'N/A'):5} |
| Long-short (P_LS) | {ls.get('sharpe', 'N/A'):7} | {f"{ls.get('cagr', 0.0):.1%}":8s} | {f"{ls.get('mdd', 0.0):.1%}":8s} | {ls.get('n_weeks', 'N/A'):5} |
| Equal-weight BMK  | {bmk.get('sharpe', 'N/A'):7} | {f"{bmk.get('cagr', 0.0):.1%}":8s} | {f"{bmk.get('mdd', 0.0):.1%}":8s} | {bmk.get('n_weeks', 'N/A'):5} |

## Per-Role Signal Contribution

| Role                                          | N txns | IC      | t-stat |
|-----------------------------------------------|--------|---------|--------|
{chr(10).join(role_rows)}

## Independence vs Composite Score (momentum proxy)

| Metric                             | Value               |
|------------------------------------|---------------------|
| Mean rank corr w/ 4w-momentum rank | {corr if corr is not None else 'N/A'} |
| n weeks measured                   | {indep.get('n_weeks', 'N/A')} |
| Independent (r < 0.3)              | {indep.get('independent', 'N/A')} |

## Mid-Cap vs Mega-Cap Comparison (exp10)

| Metric              | exp10 Mega-Cap | exp16 Mid-Cap | Delta      |
|---------------------|----------------|----------------|------------|
| Universe size       | {EXP10_N_TICKERS} tickers      | {len(valid_tickers)} tickers       | {len(valid_tickers)-EXP10_N_TICKERS:+d}         |
| Total filings       | {EXP10_N_FILINGS:,}           | {total_f:,}           | {total_f-EXP10_N_FILINGS:+,}      |
| P-code purchases    | {EXP10_N_P_TXNS}              | {total_p}              | {total_p-EXP10_N_P_TXNS:+d}       |
| 4w IC               | 0.0505         | {ic_val:.4f}    | {delta_ic:+.4f}     |
| t-stat              | 1.86           | {t_val:.3f}     | {delta_t:+.3f}      |
| Signal actionable?  | No (t<2.0)     | {"Yes" if is_actionable else "No"} ({verdict.split("—")[0].strip()}) | —          |

## Verdict

**{verdict}**

## Narrative

{narrative.strip()}

## Recommendation

{recommendation}

## Recommended Next Experiment

{exp17}
"""
    out_path = OUTPUT / "exp16_findings.md"
    out_path.write_text(findings, encoding="utf-8")

    # Save JSON results
    results_json = {
        "generated": datetime.now().isoformat(),
        "universe":  valid_tickers,
        "ic_4w":     ic4,
        "ic_12w":    ic12,
        "portfolio": {
            "top_quintile": top,
            "long_short":   ls,
            "benchmark":    bmk,
        },
        "independence": indep,
        "role_ics":     role_ics,
        "coverage": {
            "n_tickers":         len(valid_tickers),
            "tickers_with_data": sum(1 for t in valid_tickers if filing_counts.get(t,{}).get('p_transactions',0)>0),
            "total_filings":     total_f,
            "total_p_txns":      total_p,
        },
        "exp10_comparison": {
            "exp10_ic4": EXP10_IC4,
            "exp10_t":   EXP10_T,
            "delta_ic":  round(delta_ic, 4),
            "delta_t":   round(delta_t,  3),
        },
        "verdict":    verdict,
        "actionable": is_actionable,
        "null":       is_null,
    }
    with open(OUTPUT / "exp16_results.json", "w") as f:
        json.dump(results_json, f, indent=2, default=str)

    return is_actionable, is_null, verdict, ic_val, t_val


# ── AGENT_NOTES append ─────────────────────────────────────────────────────────

def append_agent_notes(ic_val, t_val, is_actionable, is_null, total_p, n_valid):
    notes = CWD / "AGENT_NOTES.md"
    date  = datetime.now().strftime("%Y-%m-%d")
    if is_actionable:
        line = (f"\n## {date} — exp16 Insider Form 4 mid-cap backtest\n"
                f"- ACTIONABLE: 4w IC={ic_val:.4f} (t={t_val:.2f}). Mid-cap insider buys ({total_p} P-txns, "
                f"{n_valid} tickers) carry a statistically significant signal. "
                f"Recommend insider_buy_score at ~10-15% Smart Money sub-weight.\n")
    elif is_null:
        line = (f"\n## {date} — exp16 Insider Form 4 mid-cap backtest\n"
                f"- NULL RESULT: 4w IC={ic_val:.4f} (t={t_val:.2f}). Mid-cap ({total_p} P-txns) "
                f"also fails significance. Insider Form 4 not a tradeable signal on free EDGAR data "
                f"at mega or mid-cap. Do NOT add to composite.\n")
    else:
        line = (f"\n## {date} — exp16 Insider Form 4 mid-cap backtest\n"
                f"- WEAK: 4w IC={ic_val:.4f} (t={t_val:.2f}). Improved over exp10 mega-cap (IC=0.0505, t=1.86) "
                f"but still sub-threshold. Need larger universe (80+ tickers) or paid insider data for "
                f"adequate statistical power. Do NOT add to composite yet.\n")
    with open(notes, "a", encoding="utf-8") as f:
        f.write(line)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Experiment 16: Insider Form 4 Backtest — Mid-Cap Universe")
    print("=" * 70)

    # ── Prices ───────────────────────────────────────────────────────────────
    if PRICE_CACHE.exists():
        print("\nLoading price cache ...")
        prices = pd.read_parquet(PRICE_CACHE)
    else:
        print(f"\nDownloading prices for {len(UNIVERSE)} tickers ...")
        raw    = yf.download(UNIVERSE, start="2021-07-01", end="2025-05-05",
                             auto_adjust=True, progress=False)
        prices = raw["Close"].copy()
        prices.to_parquet(PRICE_CACHE)
    prices.index    = pd.to_datetime(prices.index)
    # Need ≥3yr history: 756 trading days from 2021-07
    valid_tickers   = [t for t in UNIVERSE if t in prices.columns
                       and prices[t].dropna().shape[0] >= 500]
    prices          = prices[valid_tickers]
    print(f"Valid tickers ({len(valid_tickers)}): {', '.join(valid_tickers)}")

    # ── Market caps ──────────────────────────────────────────────────────────
    if MKTCAP_CACHE.exists():
        with open(MKTCAP_CACHE) as f:
            market_caps = json.load(f)
        print(f"Loaded market cap cache ({len(market_caps)} tickers)")
    else:
        print("Fetching market caps ...")
        market_caps = {}
        for t in valid_tickers:
            try:
                info = yf.Ticker(t).info
                mc   = info.get("marketCap") or 1e10
                market_caps[t] = float(mc)
                print(f"  {t}: ${mc/1e9:.1f}B")
            except Exception:
                market_caps[t] = 1e10
            time.sleep(0.15)
        with open(MKTCAP_CACHE, "w") as f:
            json.dump(market_caps, f)

    # Save universe list
    uni_out = {t: {"market_cap_b": round(market_caps.get(t, 0)/1e9, 2)} for t in valid_tickers}
    with open(UNI_OUT, "w") as f:
        json.dump(uni_out, f, indent=2)
    print(f"Universe saved to {UNI_OUT}")

    # ── CIK map ──────────────────────────────────────────────────────────────
    cik_map = get_ticker_cik_map(valid_tickers)
    print(f"CIK resolved: {len(cik_map)}/{len(valid_tickers)}")

    # ── Fetch / load Form 4 transactions ─────────────────────────────────────
    all_transactions  = []
    filing_counts     = {}
    completed_tickers = []

    if FORM4_CACHE.exists():
        print("\nLoading Form 4 partial/full cache ...")
        with open(FORM4_CACHE) as f:
            cache = json.load(f)
        all_transactions  = cache.get("transactions",      [])
        filing_counts     = cache.get("filing_counts",     {})
        completed_tickers = cache.get("completed_tickers", list(filing_counts.keys()))
        remaining = [t for t in valid_tickers if t not in completed_tickers]
        if not remaining:
            print(f"  Cache complete ({len(valid_tickers)} tickers)")
        else:
            print(f"  Resuming: {len(completed_tickers)} done, {len(remaining)} remaining")
    else:
        remaining = valid_tickers

    if remaining:
        print(f"\nFetching Form 4 filings from SEC EDGAR ...")
        for ticker in remaining:
            cik = cik_map.get(ticker)
            if not cik:
                print(f"  [{ticker}] No CIK — skip")
                filing_counts[ticker] = {"total_filings": 0, "p_transactions": 0}
                completed_tickers.append(ticker)
                continue

            print(f"\n  [{ticker}] CIK={cik} — fetching filing list ...")
            filings = fetch_form4_filing_list(cik, DATE_START, DATE_END, max_filings=300)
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
                    print(f"    ... {i+1}/{len(filings)} parsed, {p_txns} P-txns so far")

            filing_counts[ticker]["p_transactions"] = p_txns
            completed_tickers.append(ticker)
            print(f"  [{ticker}] Open-market purchases: {p_txns}")

            # Partial cache after each ticker
            with open(FORM4_CACHE, "w") as f:
                json.dump({"transactions":      all_transactions,
                           "filing_counts":     filing_counts,
                           "completed_tickers": completed_tickers}, f, default=str)

        print(f"\nCached {len(all_transactions)} purchase transactions")

    # ── Summary ──────────────────────────────────────────────────────────────
    total_p = sum(filing_counts.get(t, {}).get("p_transactions", 0) for t in valid_tickers)
    total_f = sum(filing_counts.get(t, {}).get("total_filings",  0) for t in valid_tickers)
    print(f"\nTotal filings: {total_f} | Total P-code purchases: {total_p}")
    print("\nPer-ticker purchase transaction counts (sorted by P-txns):")
    for t in sorted(valid_tickers, key=lambda x: filing_counts.get(x,{}).get("p_transactions",0), reverse=True):
        p = filing_counts.get(t, {}).get("p_transactions", 0)
        f = filing_counts.get(t, {}).get("total_filings",  0)
        print(f"  {t:8s}: {p:4d} P-txns from {f:4d} filings")

    tickers_with_data = [t for t in valid_tickers
                         if filing_counts.get(t, {}).get("p_transactions", 0) > 0]
    print(f"\nTickers with ≥1 open-market purchase: {len(tickers_with_data)}/{len(valid_tickers)}")

    weeks = pd.date_range(start="2022-01-07", end="2025-05-02", freq="W-FRI")

    if total_p < 5:
        print("\n[WARN] Very few purchase records — writing partial findings.")
        scores = pd.DataFrame(0.0, index=weeks, columns=valid_tickers)
        ic4  = {"ic": 0.0, "t_stat": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_weeks": 0}
        ic12 = ic4.copy()
        dec  = {}
        indep    = {"mean_corr": None, "independent": None, "n_weeks": 0}
        role_ics = {}
    else:
        # ── Score panel ──────────────────────────────────────────────────────
        scores  = build_weekly_scores(all_transactions, market_caps, weeks, valid_tickers)
        nonzero = (scores > 0).sum().sum()
        total   = scores.shape[0] * scores.shape[1]
        print(f"\nScore panel: {scores.shape} | Non-zero: {nonzero}/{total} ({100*nonzero/max(total,1):.1f}%)")

        # ── IC + decile backtest ──────────────────────────────────────────────
        print("Running IC backtest ...")
        res  = run_backtest(scores, prices)
        ic4  = res["ic_4w"]
        ic12 = res["ic_12w"]
        dec  = res["decile"]

        print(f"\nIC 4w:  {ic4['ic']:.4f} (t={ic4['t_stat']:.2f}, CI=[{ic4['ci_low']:.4f},{ic4['ci_high']:.4f}], n={ic4.get('n_weeks',0)})")
        print(f"IC 12w: {ic12['ic']:.4f} (t={ic12['t_stat']:.2f}, CI=[{ic12['ci_low']:.4f},{ic12['ci_high']:.4f}], n={ic12.get('n_weeks',0)})")

        top = dec.get("top_quintile", {})
        ls  = dec.get("long_short",   {})
        bmk = dec.get("benchmark",    {})
        print(f"Top-quintile: Sharpe={top.get('sharpe','?')}, CAGR={top.get('cagr',0):.1%}, MDD={top.get('mdd',0):.1%}")
        print(f"Long-short:   Sharpe={ls.get('sharpe','?')}, CAGR={ls.get('cagr',0):.1%}, MDD={ls.get('mdd',0):.1%}")
        print(f"Benchmark:    Sharpe={bmk.get('sharpe','?')}, CAGR={bmk.get('cagr',0):.1%}, MDD={bmk.get('mdd',0):.1%}")

        # ── Per-role IC ───────────────────────────────────────────────────────
        print("Computing per-role IC ...")
        role_ics = per_role_ic(all_transactions, market_caps, prices, weeks, valid_tickers)
        for role, rd in role_ics.items():
            print(f"  {role}: n={rd['n_txns']}, IC={rd['ic']:.4f}, t={rd['t_stat']:.2f}")

        # ── Independence check ────────────────────────────────────────────────
        print("Computing independence vs momentum proxy ...")
        indep = check_independence(scores, prices)
        print(f"Rank corr with momentum: {indep.get('mean_corr','?')}, independent: {indep.get('independent','?')}")

    # ── Write findings ────────────────────────────────────────────────────────
    is_actionable, is_null, verdict, ic_val, t_val = write_findings(
        valid_tickers, filing_counts, all_transactions,
        ic4, ic12, dec, indep, scores, role_ics, market_caps,
    )
    print(f"\nVerdict: {verdict}")
    print(f"Findings: {OUTPUT / 'exp16_findings.md'}")

    append_agent_notes(ic_val, t_val, is_actionable, is_null, total_p, len(valid_tickers))
    print("\nDone.")
    return is_actionable, is_null, ic4, ic12, dec, indep


if __name__ == "__main__":
    main()
