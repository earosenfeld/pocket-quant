"""
SEC EDGAR 13F institutional holdings monitor.

Tracks quarterly 13F filings for major institutions to detect
tech-sector rotation. 13F filings are required from any institution
managing >$100M and are public via the SEC EDGAR API (free, no key needed).

Note: 13F filings are quarterly with up to 45-day lag. This provides
macro context, not daily signals. Run quarterly or on-demand.
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import requests

logger = logging.getLogger(__name__)

EDGAR_BASE = "https://data.sec.gov"
EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
HEADERS = {"User-Agent": "personal-research you@example.com"}

TECH_TICKERS = {
    "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "META", "AMZN",
    "AMD", "AVGO", "TSM", "TSLA", "CRM", "ORCL", "INTC", "QCOM",
    "NOW", "ADBE", "AMAT", "KLAC", "LRCX", "MU", "MRVL", "PANW",
    "SNPS", "CDNS", "FTNT", "ANSS", "KEYS", "MPWR",
}


@dataclass
class HoldingChange:
    ticker: str
    prev_shares: int
    curr_shares: int
    pct_change: float
    direction: str   # INCREASED / DECREASED / NEW / EXITED


@dataclass
class InstitutionReport:
    name: str
    cik: str
    filing_date: str
    period: str
    tech_pct_of_portfolio: float     # % of total value in tech names
    tech_change_vs_prev: float       # percentage point change vs prior quarter
    top_changes: list[HoldingChange]
    signal: str                      # BULLISH / NEUTRAL / BEARISH on tech
    summary: str


def _get(url: str, retries: int = 3) -> Optional[dict]:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.warning("EDGAR request failed: %s — %s", url, e)
    return None


def _pad_cik(cik: str) -> str:
    return cik.lstrip("0").zfill(10)


def get_latest_13f_filings(cik: str, n: int = 2) -> list[dict]:
    """Return metadata for the n most recent 13F-HR filings for a CIK."""
    padded = _pad_cik(cik)
    data = _get(f"{EDGAR_BASE}/submissions/CIK{padded}.json")
    if not data:
        return []

    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    periods = recent.get("reportDate", [])

    results = []
    for form, date, acc, period in zip(forms, dates, accessions, periods):
        if form == "13F-HR" and len(results) < n:
            # Store both forms: dashed for filename, no-dash for folder path
            acc_nodash = acc.replace("-", "")
            results.append({
                "form": form,
                "date": date,
                "accession": acc_nodash,        # folder path (no dashes)
                "accession_dashed": acc,         # filename prefix (with dashes)
                "period": period,
            })

    return results


def _fetch_holdings(cik: str, filing: dict) -> list[dict]:
    """Fetch 13F holdings by locating the infotable XML in the filing directory."""
    import re as _re
    from xml.etree import ElementTree as ET

    padded = _pad_cik(cik)
    cik_int = int(padded)
    accession = filing["accession"]           # no dashes — folder name
    accession_dashed = filing["accession_dashed"]  # with dashes — filename prefix

    # 1. Fetch the filing index HTML to find infotable document name
    index_url = f"{EDGAR_ARCHIVE}/{cik_int}/{accession}/{accession_dashed}-index.htm"
    try:
        r = requests.get(index_url, headers=HEADERS, timeout=15)
        r.raise_for_status()
    except Exception as e:
        logger.warning("Could not fetch 13F index for CIK %s: %s", cik, e)
        return []

    # Find all XML links, exclude xsl-rendered and primary_doc versions
    all_xml = _re.findall(r'href="(/Archives/edgar/data[^"]+\.xml)"', r.text, _re.IGNORECASE)
    infotable_links = [
        l for l in all_xml
        if "xsl" not in l and "primary_doc" not in l
    ]

    if not infotable_links:
        logger.warning("No infotable XML found for CIK %s accession %s", cik, accession)
        return []

    # 2. Fetch and parse the infotable XML
    xml_path = infotable_links[0]
    xml_url = f"https://www.sec.gov{xml_path}" if xml_path.startswith("/") else xml_path
    try:
        xr = requests.get(xml_url, headers=HEADERS, timeout=20)
        xr.raise_for_status()
    except Exception as e:
        logger.warning("Could not fetch infotable XML: %s", e)
        return []

    # 3. Parse 13F infotable XML — namespace-agnostic
    holdings = []
    try:
        root = ET.fromstring(xr.content)
        # Strip namespaces from tags for simpler matching
        for elem in root.iter():
            elem.tag = _re.sub(r"\{.*?\}", "", elem.tag)

        for info in root.iter("infoTable"):
            name = (info.findtext("nameOfIssuer") or "").strip()
            value_text = info.findtext("value") or "0"
            # sshPrnamt is nested inside shrsOrPrnAmt
            shr_elem = info.find("shrsOrPrnAmt")
            shares_text = (shr_elem.findtext("sshPrnamt") if shr_elem is not None else None) or "0"
            try:
                value = int(value_text.replace(",", ""))
                shares = int(shares_text.replace(",", ""))
            except ValueError:
                continue
            holdings.append({
                "nameOfIssuer": name,
                "value": value,
                "shares": shares,
            })
    except ET.ParseError as e:
        logger.warning("XML parse error for CIK %s: %s", cik, e)

    return holdings


def _compute_tech_pct(holdings: list[dict]) -> tuple[float, set[str]]:
    """Return (tech_pct_of_total_value, set_of_tech_tickers_held)."""
    total_value = 0
    tech_value = 0
    tech_held = set()

    for h in holdings:
        ticker = str(h.get("cusip", "")).upper()
        # Try name field too — not all entries have clean ticker
        name_field = str(h.get("nameOfIssuer", "")).upper()
        value = int(h.get("value", 0))  # value in thousands
        total_value += value

        matched = any(t in name_field for t in TECH_TICKERS) or ticker in TECH_TICKERS
        if matched:
            tech_value += value
            tech_held.add(name_field)

    if total_value == 0:
        return 0.0, tech_held
    return round(tech_value / total_value * 100, 2), tech_held


def analyze_institution(name: str, cik: str) -> Optional[InstitutionReport]:
    """Compare two most recent 13F filings and produce a change report."""
    filings = get_latest_13f_filings(cik, n=2)
    if not filings:
        logger.warning("No 13F filings found for %s (CIK %s)", name, cik)
        return None

    curr_meta = filings[0]
    prev_meta = filings[1] if len(filings) > 1 else None

    curr_holdings = _fetch_holdings(cik, curr_meta)
    if not curr_holdings:
        logger.warning("Could not fetch holdings for %s", name)
        return None

    curr_tech_pct, _ = _compute_tech_pct(curr_holdings)
    curr_total = sum(int(h.get("value", 0)) for h in curr_holdings)

    tech_change = 0.0
    prev_total = 0
    top_changes: list[HoldingChange] = []

    if prev_meta:
        prev_holdings = _fetch_holdings(cik, prev_meta)
        if prev_holdings:
            prev_tech_pct, _ = _compute_tech_pct(prev_holdings)
            prev_total = sum(int(h.get("value", 0)) for h in prev_holdings)
            tech_change = round(curr_tech_pct - prev_tech_pct, 2)

            # Build per-ticker change map (simplified — keyed by name)
            prev_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0))
                        for h in prev_holdings}
            curr_map = {h.get("nameOfIssuer", ""): int(h.get("value", 0))
                        for h in curr_holdings}

            all_names = set(prev_map) | set(curr_map)
            changes = []
            for n_name in all_names:
                prev_v = prev_map.get(n_name, 0)
                curr_v = curr_map.get(n_name, 0)
                if prev_v == 0 and curr_v == 0:
                    continue
                if prev_v == 0:
                    direction = "NEW"
                    pct = 100.0
                elif curr_v == 0:
                    direction = "EXITED"
                    pct = -100.0
                else:
                    pct = (curr_v - prev_v) / prev_v * 100
                    direction = "INCREASED" if pct > 0 else "DECREASED"

                if abs(pct) >= 10:
                    changes.append(HoldingChange(
                        ticker=n_name[:30],
                        prev_shares=prev_v,
                        curr_shares=curr_v,
                        pct_change=round(pct, 1),
                        direction=direction,
                    ))

            top_changes = sorted(changes, key=lambda x: abs(x.pct_change), reverse=True)[:10]

    # Signal — uses both absolute change AND relative change so that
    # institutions with small tech allocations still trigger correctly.
    # e.g. Buffett going 2% → 0% tech is a full exit (BEARISH), not NEUTRAL.
    prev_tech_pct = curr_tech_pct - tech_change  # reconstruct prior value
    relative_change = (tech_change / prev_tech_pct * 100) if prev_tech_pct > 0.5 else 0

    if tech_change <= -10 or relative_change <= -60:
        signal = "BEARISH"
    elif tech_change <= -3 or relative_change <= -30:
        signal = "CAUTIOUS"
    elif tech_change >= 5 or relative_change >= 30:
        signal = "BULLISH"
    else:
        signal = "NEUTRAL"

    # Also flag if total portfolio value dropped significantly quarter-over-quarter
    # (indicates moving to cash/bonds — invisible in 13F but detectable via total value)
    if curr_total > 0 and prev_total > 0:
        portfolio_change_pct = (curr_total - prev_total) / prev_total * 100
        if portfolio_change_pct <= -20 and signal == "NEUTRAL":
            signal = "CAUTIOUS"   # liquidating broadly even if tech % unchanged
        elif portfolio_change_pct <= -40:
            signal = "BEARISH"

    summary = (
        f"{name}: tech is {curr_tech_pct:.1f}% of portfolio "
        f"({tech_change:+.1f}pp vs prior quarter) — {signal}"
    )

    return InstitutionReport(
        name=name,
        cik=cik,
        filing_date=curr_meta["date"],
        period=curr_meta["period"],
        tech_pct_of_portfolio=curr_tech_pct,
        tech_change_vs_prev=tech_change,
        top_changes=top_changes,
        signal=signal,
        summary=summary,
    )


def run_institutional_monitor(institutions: list[dict]) -> list[InstitutionReport]:
    """Run analysis for all tracked institutions. Returns list of reports."""
    reports = []
    for inst in institutions:
        logger.info("Checking 13F for %s...", inst["name"])
        report = analyze_institution(inst["name"], inst["cik"])
        if report:
            reports.append(report)
        time.sleep(0.5)  # be polite to EDGAR servers
    return reports


def format_institutional_summary(reports: list[InstitutionReport]) -> str:
    """Format institutional flow reports for inclusion in alert email."""
    if not reports:
        return "No institutional data available."

    lines = ["INSTITUTIONAL 13F FLOW (Quarterly — SEC EDGAR)", ""]

    bearish_count = sum(1 for r in reports if r.signal in ("BEARISH", "CAUTIOUS"))
    bullish_count = sum(1 for r in reports if r.signal == "BULLISH")

    if bearish_count >= len(reports) // 2:
        lines.append("⚠️  MAJORITY OF TRACKED INSTITUTIONS REDUCING TECH EXPOSURE")
    elif bullish_count >= len(reports) // 2:
        lines.append("✅  MAJORITY OF TRACKED INSTITUTIONS ADDING TECH EXPOSURE")
    lines.append("")

    for r in reports:
        icon = "📉" if r.signal in ("BEARISH", "CAUTIOUS") else "📈" if r.signal == "BULLISH" else "➡️"
        lines.append(
            f"{icon} {r.name:<30} tech {r.tech_pct_of_portfolio:.1f}% "
            f"({r.tech_change_vs_prev:+.1f}pp) — {r.signal}  [as of {r.period}]"
        )

    return "\n".join(lines)


# Institutional weights — REBALANCED 2026-05-10 from DEEP-HISTORY backtest
# (institutional_backtest.py refactored to iterate 40 filings × pooled returns,
# ~10yr of quarterly 13Fs instead of single-quarter samples). Prior 2026-05
# weights were calibrated against ONE quarter per institution — most "edges"
# were noise. Deep-history overturns several major calls:
#
#   VALIDATED edges (≥10 quarters AND ≥50 buys — statistically meaningful):
#     Renaissance:  +1.6pp over 23q/1635 buys   →  0.13 → 0.24  (CONFIRMED positive)
#     Scion (Burry): +2.2pp over 26q/75 buys    →  0.07 → 0.28  (REVERSED — was -7.7pp on 1q)
#     Bridgewater:  +0.7pp over 38q/1869 buys   →  0.22 → 0.20  (basically random; slight cut)
#     Berkshire:    -0.3pp over 22q/74 buys     →  0.28 → 0.09  (MASSIVE CUT — +11pp was 1q noise)
#     Soros:        -1.1pp over 38q/567 buys    →  0.05 → 0.03  (modest negative, large n)
#     Third Point:  -1.8pp over 37q/177 buys    →  0.01 → 0.00  (DROPPED — small persistent negative)
#   UNVALIDATED (n<50 OR q<10 — kept at small default 0.03):
#     Pershing (Ackman): +0.4pp/22q/28 buys     →  0.08 → 0.03
#     Icahn:        +5.7pp/14q/17 buys          →  0.05 → 0.03  (tempting but tiny sample)
#     BlackRock:    +2.1pp/2q/113 buys          →  0.03 → 0.03  (too few quarters)
#     Vanguard:     -0.2pp/2q/87 buys           →  0.02 → 0.03
#     ARK, Appaloosa: no usable data            →  0.05/0.02 → 0.03/0.01
#
# Big lesson: most published claims about famous-investor edges fall apart on
# proper sample size. Buffett's reputation as a 13F-following alpha source did
# NOT survive 22 quarters of validation. Burry's "bad calls" reputation is
# wrong on 26 quarters. Trust large-n results over folklore.
INSTITUTION_WEIGHTS = {
    "scion":        0.28,   # Burry — REVERSED to positive: +2.2pp / 26q / 75 buys (deep history)
    "renaissance":  0.24,   # Simons — VALIDATED +1.6pp / 23q / 1635 buys
    "bridgewater":  0.20,   # Dalio — +0.7pp / 38q / 1869 buys (largest sample; small but consistent)
    "berkshire":    0.09,   # Buffett — REDUCED: -0.3pp / 22q / 74 buys (no edge in deep history)
    "pershing":     0.03,   # Ackman — n=28 too small for validation
    "icahn":        0.03,   # Icahn — n=17 too small (tempting +5.7pp but tiny sample)
    "soros":        0.03,   # Soros — -1.1pp / 38q / 567 buys (small persistent negative)
    "ark":          0.03,   # Cathie Wood — no usable data
    "blackrock":    0.03,   # +2.1pp but only 2 quarters
    "vanguard":     0.03,   # -0.2pp but only 2 quarters
    "appaloosa":    0.01,   # Tepper — CIK 404 / no data
    "third point":  0.00,   # Loeb — DROPPED: -1.8pp / 37q / 177 buys (small persistent negative)
}

# Maps fragments of 13F nameOfIssuer strings → ticker symbol.
# Comprehensive enough to cover ~85%+ of typical institutional holdings.
_NAME_TO_TICKER: dict[str, str] = {
    # --- Mega-cap tech ---
    "NVIDIA":            "NVDA",
    "MICROSOFT":         "MSFT",
    "APPLE":             "AAPL",
    "ALPHABET":          "GOOGL",
    "GOOGLE":            "GOOGL",
    "META PLATFORMS":    "META",
    "AMAZON":            "AMZN",
    "ADVANCED MICRO":    "AMD",
    "BROADCOM":          "AVGO",
    "TAIWAN SEMICON":    "TSM",
    "TESLA":             "TSLA",
    "SALESFORCE":        "CRM",
    "ORACLE":            "ORCL",
    "INTEL":             "INTC",
    "QUALCOMM":          "QCOM",
    "SERVICENOW":        "NOW",
    "ADOBE":             "ADBE",
    "APPLIED MATERIALS": "AMAT",
    "MICRON":            "MU",
    "MARVELL":           "MRVL",
    "PALO ALTO":         "PANW",
    "SYNOPSYS":          "SNPS",
    "CADENCE":           "CDNS",
    "FORTINET":          "FTNT",
    "ASML":              "ASML",
    "ARM HOLDINGS":      "ARM",
    "ANSYS":             "ANSS",
    "INTUIT":            "INTU",
    "WORKDAY":           "WDAY",
    "AUTODESK":          "ADSK",
    "CISCO":             "CSCO",
    "TEXAS INSTRUMENTS": "TXN",
    "LAM RESEARCH":      "LRCX",
    "KLA":               "KLAC",
    "CROWDSTRIKE":       "CRWD",
    "ARISTA":            "ANET",
    "AUTOMATIC DATA":    "ADP",
    "INTERNATIONAL BUSINESS MACHINES": "IBM",
    # --- Comm / Media ---
    "NETFLIX":           "NFLX",
    "WALT DISNEY":       "DIS",
    "DISNEY":            "DIS",
    "COMCAST":           "CMCSA",
    "VERIZON":           "VZ",
    "AT&T":              "T",
    "T-MOBILE":          "TMUS",
    "WARNER BROS":       "WBD",
    "PARAMOUNT":         "PARA",
    # --- Consumer discretionary ---
    "HOME DEPOT":        "HD",
    "MCDONALD":          "MCD",
    "NIKE":              "NKE",
    "STARBUCKS":         "SBUX",
    "LOWE":              "LOW",
    "TJX":               "TJX",
    "BOOKING":           "BKNG",
    "AIRBNB":            "ABNB",
    "UBER":              "UBER",
    "LYFT":              "LYFT",
    "DOORDASH":          "DASH",
    "CHIPOTLE":          "CMG",
    "ROYAL CARIBBEAN":   "RCL",
    "CARNIVAL":          "CCL",
    "MARRIOTT":          "MAR",
    # --- Consumer staples ---
    "PROCTER":           "PG",
    "COCA":              "KO",
    "PEPSICO":           "PEP",
    "WALMART":           "WMT",
    "COSTCO":            "COST",
    "MONDELEZ":          "MDLZ",
    "ALTRIA":            "MO",
    "PHILIP MORRIS":     "PM",
    "COLGATE":           "CL",
    "KIMBERLY":          "KMB",
    # --- Healthcare ---
    "UNITEDHEALTH":      "UNH",
    "JOHNSON & JOHNSON": "JNJ",
    "JOHNSON":           "JNJ",
    "ELI LILLY":         "LLY",
    "PFIZER":            "PFE",
    "ABBVIE":            "ABBV",
    "THERMO FISHER":     "TMO",
    "DANAHER":           "DHR",
    "ABBOTT":            "ABT",
    "MERCK":             "MRK",
    "BRISTOL":           "BMY",
    "AMGEN":             "AMGN",
    "GILEAD":            "GILD",
    "REGENERON":         "REGN",
    "VERTEX":            "VRTX",
    "BIOGEN":            "BIIB",
    "MODERNA":           "MRNA",
    "ILLUMINA":          "ILMN",
    "INTUITIVE":         "ISRG",
    "EDWARDS":           "EW",
    "BOSTON SCIENTIFIC": "BSX",
    "CIGNA":             "CI",
    "CVS":               "CVS",
    "ELEVANCE":          "ELV",
    # --- Financials ---
    "JPMORGAN":          "JPM",
    "BANK OF AMERICA":   "BAC",
    "WELLS FARGO":       "WFC",
    "GOLDMAN":           "GS",
    "MORGAN STANLEY":    "MS",
    "CITIGROUP":         "C",
    "U S BANCORP":       "USB",
    "US BANCORP":        "USB",
    "TRUIST":            "TFC",
    "PNC":               "PNC",
    "BLACKROCK":         "BLK",
    "SCHWAB":            "SCHW",
    "AMERICAN EXPRESS":  "AXP",
    "VISA":              "V",
    "MASTERCARD":        "MA",
    "PAYPAL":            "PYPL",
    "BLOCK INC":         "SQ",
    "CAPITAL ONE":       "COF",
    "AMERICAN INTL":     "AIG",
    "METLIFE":           "MET",
    "PRUDENTIAL":        "PRU",
    "BERKSHIRE HATHAWAY": "BRK-B",
    "S&P GLOBAL":        "SPGI",
    "CME GROUP":         "CME",
    "INTERCONTINENTAL EXCHANGE": "ICE",
    "MOODY":             "MCO",
    # --- Energy ---
    "EXXON":             "XOM",
    "CHEVRON":           "CVX",
    "CONOCO":            "COP",
    "SCHLUMBERGER":      "SLB",
    "EOG":               "EOG",
    "MARATHON PETROLEUM": "MPC",
    "PHILLIPS 66":       "PSX",
    "OCCIDENTAL":        "OXY",
    # --- Industrials ---
    "CATERPILLAR":       "CAT",
    "BOEING":            "BA",
    "HONEYWELL":         "HON",
    "RTX":               "RTX",
    "RAYTHEON":          "RTX",
    "LOCKHEED":          "LMT",
    "GENERAL DYNAMICS":  "GD",
    "DEERE":             "DE",
    "UNITED PARCEL":     "UPS",
    "FEDEX":             "FDX",
    "3M CO":             "MMM",
    "GENERAL ELECTRIC":  "GE",
    "EMERSON":           "EMR",
    "EATON":             "ETN",
    "PARKER":            "PH",
    "ILLINOIS TOOL":     "ITW",
    # --- Materials ---
    "LINDE":             "LIN",
    "AIR PRODUCTS":      "APD",
    "FREEPORT":          "FCX",
    "NEWMONT":           "NEM",
    "DOW INC":           "DOW",
    # --- REIT ---
    "PROLOGIS":          "PLD",
    "AMERICAN TOWER":    "AMT",
    "EQUINIX":           "EQIX",
    "PUBLIC STORAGE":    "PSA",
    "REALTY INCOME":     "O",
    "SIMON PROPERTY":    "SPG",
    "WELLTOWER":         "WELL",
    # --- Utilities ---
    "NEXTERA":           "NEE",
    "DUKE ENERGY":       "DUK",
    "SOUTHERN":          "SO",
    "AMERICAN ELECTRIC": "AEP",
    "DOMINION":          "D",
    # --- Speculative growth ---
    "PALANTIR":          "PLTR",
    "SHOPIFY":           "SHOP",
    "ALIBABA":           "BABA",
    "JD COM":            "JD",
    "PINDUODUO":         "PDD",
    "NIO INC":           "NIO",
    "LI AUTO":           "LI",
    "XPENG":             "XPEV",
    "BAIDU":             "BIDU",
    "COINBASE":          "COIN",
    "ROBINHOOD":         "HOOD",
    "ROBLOX":            "RBLX",
    "UNITY":             "U",
    "ROCKET":            "RKLB",
    "DRAFTKINGS":        "DKNG",
    "ROKU":              "ROKU",
    "PINTEREST":         "PINS",
    "SNAP":              "SNAP",
    "SPOTIFY":           "SPOT",
    "ZOOM":              "ZM",
    "DOCUSIGN":          "DOCU",
    "TWILIO":            "TWLO",
    "CLOUDFLARE":        "NET",
    "OKTA":              "OKTA",
    "DATADOG":           "DDOG",
    "MONGODB":           "MDB",
    "SNOWFLAKE":         "SNOW",
    "C3.AI":             "AI",
    "SUPER MICRO":       "SMCI",
    # --- Other portfolio holdings ---
    "DOLLAR GENERAL":    "DG",
    "PELOTON":           "PTON",
    "TYSON":             "TSN",
    # --- Broad market ETFs ---
    "S&P 500":           "SPY",
    "NASDAQ":            "QQQ",
    "VANGUARD TOTAL STOCK": "VTI",
    "ISHARES":           "EEM",   # generic — many EEM holdings
}


def _match_ticker(name: str) -> Optional[str]:
    """Try to match a 13F nameOfIssuer string to a known ticker symbol."""
    name_upper = name.upper()
    for fragment, ticker in _NAME_TO_TICKER.items():
        if fragment in name_upper:
            return ticker
    return None


def get_institutional_ticker_sentiment(reports: list[InstitutionReport]) -> dict[str, dict]:
    """
    Build per-ticker institutional sentiment from 13F top_changes.

    Returns {ticker: {"score": float[-1,1], "buying": [names], "selling": [names]}}
    Positive score = net buying by weighted institutions, negative = selling.
    Applied in runner.py as a ±6% confidence nudge on ML signals.
    """
    _direction_score = {"NEW": 1.0, "INCREASED": 0.5, "DECREASED": -0.5, "EXITED": -1.0}
    result: dict[str, dict] = {}

    for r in reports:
        name_lower = r.name.lower()
        weight = next(
            (w for key, w in INSTITUTION_WEIGHTS.items() if key in name_lower),
            0.02,
        )

        for change in r.top_changes:
            ticker = _match_ticker(change.ticker)
            if not ticker:
                continue

            if ticker not in result:
                result[ticker] = {"score": 0.0, "buying": [], "selling": []}

            d = _direction_score.get(change.direction, 0.0)
            result[ticker]["score"] += weight * d

            short_name = r.name.split("(")[0].strip()
            if d > 0:
                result[ticker]["buying"].append(short_name)
            elif d < 0:
                result[ticker]["selling"].append(short_name)

    # Clamp to [-1, 1]
    for t in result:
        result[t]["score"] = round(max(-1.0, min(1.0, result[t]["score"])), 3)

    return result

# Per-signal crash risk contribution (0 = no risk, 100 = maximum risk)
_SIGNAL_SCORES = {
    "BEARISH":  90,
    "CAUTIOUS": 60,
    "NEUTRAL":  25,
    "BULLISH":   5,
}


def score_institutional_signal(reports: list[InstitutionReport]) -> tuple[float, list[dict]]:
    """
    Return (weighted_crash_score 0-100, breakdown list) based on what
    large institutions are doing. Higher score = more crash risk.

    Weighting: institutions known for calling market tops (Buffett, Burry,
    Dalio, Soros) carry far more weight than passive giants like Vanguard.
    """
    if not reports:
        return 50.0, []   # neutral if no data

    breakdown = []
    total_weight = 0.0
    weighted_score = 0.0

    for r in reports:
        # Match institution to its weight by checking if any key appears in name
        name_lower = r.name.lower()
        weight = next(
            (w for key, w in INSTITUTION_WEIGHTS.items() if key in name_lower),
            0.02,   # default small weight for unknown institutions
        )

        signal_score = _SIGNAL_SCORES.get(r.signal, 25)
        weighted_score += weight * signal_score
        total_weight   += weight

        breakdown.append({
            "name":         r.name,
            "signal":       r.signal,
            "tech_pct":     r.tech_pct_of_portfolio,
            "tech_change":  r.tech_change_vs_prev,
            "period":       r.period,
            "weight":       weight,
            "score":        signal_score,
            "contribution": round(weight * signal_score, 2),
        })

    # Normalize to 0-100 in case weights don't sum to exactly 1
    final_score = (weighted_score / total_weight) if total_weight > 0 else 50.0

    # Sort by contribution descending for display
    breakdown.sort(key=lambda x: x["weight"], reverse=True)

    return round(final_score, 1), breakdown


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("universe.yaml") as f:
        config = yaml.safe_load(f)

    institutions = config.get("institutional_monitors", [])
    reports = run_institutional_monitor(institutions)

    for r in reports:
        print(r.summary)
        for ch in r.top_changes[:3]:
            print(f"  {ch.direction:10} {ch.ticker}: {ch.pct_change:+.1f}%")
