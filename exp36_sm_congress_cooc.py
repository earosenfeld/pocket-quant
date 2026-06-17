"""
Experiment 36: Smart-money + Congress co-occurrence signal test.

Hypothesis: When BOTH a major 13F institution AND a member of Congress buy the same
ticker within a 60-day window, this dual-signal alignment carries stronger forward-
return edge than either signal alone.

Data sources:
- Institutional: exp12_inst_score_lookup.json (37-ticker universe, 2023-2025)
- Congressional: political_quiver.json cache + S3 house/senate historical fallback

Verdict taxonomy: ADD_AS_BOOST_FACTOR / NOT_DISTINCT / NULL
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import yfinance as yf
import requests
from pathlib import Path

# ---- Config ----------------------------------------------------------------
INST_LOOKUP_PATH  = "output/exp12_inst_score_lookup.json"
INST_FRESH_CACHE  = "output/exp36_inst_fresh.json"   # rebuilt for 2025-2026
POLITICAL_CACHE   = "output/political_quiver.json"
OUTPUT_DIR        = Path("output")
FINDINGS_PATH     = OUTPUT_DIR / "exp36_findings.md"
RESULTS_PATH      = OUTPUT_DIR / "exp36_results.json"

INST_THRESHOLD    = 0.03   # production threshold
COOC_WINDOW       = 60     # calendar days
FWD_TD_30         = 21     # ~30 calendar days in trading days
FWD_TD_60         = 42     # ~60 calendar days
N_BOOT            = 1000
SEED              = 42
MIN_COOC          = 10     # minimum BOTH events for reliable verdict

# Congressional data S3 sources (public, free)
HOUSE_S3   = ("https://house-stock-watcher-data.s3-us-east-2.amazonaws.com"
              "/data/all_transactions.json")
SENATE_S3  = ("https://senate-stock-watcher-data.s3-us-east-2.amazonaws.com"
              "/data/all_transactions.json")

np.random.seed(SEED)


# ============================================================================
# Data loading
# ============================================================================

def load_inst_panel() -> pd.DataFrame:
    """Load exp12 institutional score lookup into a DataFrame."""
    print("Loading institutional signal data ...")
    with open(INST_LOOKUP_PATH) as fh:
        raw = json.load(fh)

    records = []
    for key, score in raw.items():
        parts = key.split("|")
        if len(parts) != 2:
            continue
        ticker, date_str = parts
        try:
            date = pd.to_datetime(date_str).normalize()
            records.append({"ticker": ticker, "date": date, "inst_score": float(score)})
        except Exception:
            pass

    df = pd.DataFrame(records).sort_values(["ticker", "date"]).reset_index(drop=True)
    print(f"  {len(df):,} observations | {df['ticker'].nunique()} tickers | "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    return df


def build_fresh_inst_panel(tickers: list, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Build a fresh inst_score lookup for a given date range using compute_inst_score_history.
    Uses the existing raw 13F cache (no new EDGAR fetches if cache is current).
    """
    import logging
    logging.getLogger("inst_score_lookup").setLevel(logging.WARNING)
    from inst_score_lookup import compute_inst_score_history
    from pathlib import Path as _Path

    print(f"Building fresh inst panel for {start_date} -> {end_date} ...")

    # Check if we already built this
    if os.path.exists(INST_FRESH_CACHE):
        print("  Loading from exp36_inst_fresh.json cache ...")
        with open(INST_FRESH_CACHE) as fh:
            raw = json.load(fh)
    else:
        lookup = compute_inst_score_history(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
        )
        # Convert (ticker, date) tuple keys to "TICKER|DATE" strings for JSON
        raw = {f"{k[0]}|{k[1]}": v for k, v in lookup.items()}
        with open(INST_FRESH_CACHE, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=2)
        print(f"  Built {len(raw)} entries, saved to {INST_FRESH_CACHE}")

    records = []
    for key, score in raw.items():
        parts = key.split("|")
        if len(parts) != 2:
            continue
        ticker, date_str = parts
        try:
            date = pd.to_datetime(date_str).normalize()
            records.append({"ticker": ticker, "date": date, "inst_score": float(score)})
        except Exception:
            pass

    df = pd.DataFrame(records).sort_values(["ticker", "date"]).reset_index(drop=True) if records else pd.DataFrame(columns=["ticker", "date", "inst_score"])
    if not df.empty:
        print(f"  {len(df):,} fresh observations | {df['ticker'].nunique()} tickers | "
              f"{df['date'].min().date()} -> {df['date'].max().date()}")
    else:
        print("  WARNING: No fresh inst observations built.")
    return df


def _parse_amount(val) -> float:
    """Parse dollar amount string or number to float."""
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", "").replace("$", "").strip()
    if " - " in s:
        parts = s.split(" - ")
        try:
            return (float(parts[0]) + float(parts[1])) / 2.0
        except Exception:
            pass
    try:
        return float(s)
    except Exception:
        return 0.0


def _quiver_is_buy(txn: str) -> bool:
    t = txn.lower()
    return "purchase" in t or t == "buy"


def _parse_quiver_record(t: dict) -> dict | None:
    if not _quiver_is_buy(str(t.get("Transaction", ""))):
        return None
    ticker = str(t.get("Ticker", "")).strip().upper()
    if not ticker or ticker in ("--", "N/A", ""):
        return None
    date_str = t.get("TransactionDate") or t.get("ReportDate") or ""
    try:
        date = pd.to_datetime(date_str).normalize()
    except Exception:
        return None
    return {"ticker": ticker, "date": date,
            "member": str(t.get("Representative", "")),
            "chamber": str(t.get("House", "")),
            "amount": _parse_amount(t.get("Amount", 0)),
            "source": "quiver"}


def _parse_house_record(t: dict) -> dict | None:
    txn = str(t.get("type", t.get("transaction_type", ""))).lower()
    if "purchase" not in txn and "buy" not in txn:
        return None
    ticker = str(t.get("ticker", "")).strip().upper()
    if not ticker or ticker in ("--", "N/A", ""):
        return None
    date_str = t.get("transaction_date", t.get("date", ""))
    try:
        date = pd.to_datetime(date_str).normalize()
    except Exception:
        return None
    return {"ticker": ticker, "date": date,
            "member": str(t.get("representative", "")),
            "chamber": "House",
            "amount": _parse_amount(t.get("amount", 0)),
            "source": "house_s3"}


def _parse_senate_record(t: dict) -> dict | None:
    txn = str(t.get("type", t.get("transaction_type", ""))).lower()
    if "purchase" not in txn and "buy" not in txn:
        return None
    ticker = str(t.get("ticker", "")).strip().upper()
    if not ticker or ticker in ("--", "N/A", ""):
        return None
    date_str = t.get("transaction_date", t.get("date", ""))
    try:
        date = pd.to_datetime(date_str).normalize()
    except Exception:
        return None
    return {"ticker": ticker, "date": date,
            "member": str(t.get("senator", t.get("representative", ""))),
            "chamber": "Senate",
            "amount": _parse_amount(t.get("amount", 0)),
            "source": "senate_s3"}


def fetch_congress_buys(inst_tickers, start_date, end_date) -> pd.DataFrame:
    """Aggregate congressional BUY transactions from all available sources."""
    all_buys = []

    # Source 1: QuiverQuant cache
    if os.path.exists(POLITICAL_CACHE):
        with open(POLITICAL_CACHE) as fh:
            data = json.load(fh)
        for t in data:
            rec = _parse_quiver_record(t)
            if rec:
                all_buys.append(rec)
        print(f"  QuiverQuant cache: {len(all_buys)} BUY records")

    # Source 2+3: S3 historical (House / Senate stock watchers)
    for label, url, parser in [("House-S3", HOUSE_S3, _parse_house_record),
                                ("Senate-S3", SENATE_S3, _parse_senate_record)]:
        try:
            print(f"  Fetching {label} ...")
            resp = requests.get(url, timeout=45)
            if resp.status_code == 200:
                trades = resp.json()
                before = len(all_buys)
                for t in trades:
                    rec = parser(t)
                    if rec:
                        all_buys.append(rec)
                print(f"    {len(all_buys) - before} BUY records from {label}")
            else:
                print(f"    {label} HTTP {resp.status_code}")
        except Exception as e:
            print(f"    {label} failed: {e}")

    if not all_buys:
        print("WARNING: No congressional data loaded -- returning empty DataFrame")
        return pd.DataFrame(columns=["ticker", "date", "member", "chamber", "amount", "source"])

    df = pd.DataFrame(all_buys)
    df = df.drop_duplicates(subset=["ticker", "date", "member"])
    df = df[df["ticker"].isin(set(inst_tickers))]
    df = df[
        (df["date"] >= pd.Timestamp(start_date)) &
        (df["date"] <= pd.Timestamp(end_date))
    ]
    df = df.sort_values("date").reset_index(drop=True)
    print(f"  Congress BUYs in universe+window: {len(df)} "
          f"| tickers covered: {df['ticker'].nunique()}")
    return df


# ============================================================================
# Panel construction
# ============================================================================

def build_weekly_panel(inst_df: pd.DataFrame) -> pd.DataFrame:
    """Downsample to weekly frequency: last trading-day reading per (ticker, week)."""
    df = inst_df.copy()
    df["week"] = df["date"].dt.to_period("W").apply(lambda p: p.start_time)
    weekly = (
        df.sort_values("date")
          .groupby(["ticker", "week"])
          .last()
          .reset_index()
    )
    weekly["date"] = weekly["week"]   # use week-start as observation date
    return weekly[["ticker", "date", "inst_score"]].reset_index(drop=True)


def classify_signals(panel: pd.DataFrame, congress_buys: pd.DataFrame) -> pd.DataFrame:
    """Assign BOTH / INST_BUY / CONGRESS_BUY / NEITHER to each row."""
    print("Classifying signal states ...")

    # Build ticker -> sorted list of congress buy dates
    cbuy: dict[str, list] = {}
    for _, row in congress_buys.iterrows():
        cbuy.setdefault(row["ticker"], []).append(row["date"])
    for t in cbuy:
        cbuy[t].sort()

    def has_cong_buy(ticker, obs_date):
        dates = cbuy.get(ticker, [])
        if not dates:
            return False
        lo = obs_date - pd.Timedelta(days=COOC_WINDOW)
        # Binary-search style: any date in [lo, obs_date]
        for d in dates:
            if lo <= d <= obs_date:
                return True
        return False

    panel = panel.copy()
    panel["inst_signal"]      = panel["inst_score"] >= INST_THRESHOLD
    panel["congress_buy_60d"] = panel.apply(
        lambda r: has_cong_buy(r["ticker"], r["date"]), axis=1
    )

    def state(row):
        i, c = row["inst_signal"], row["congress_buy_60d"]
        if i and c:   return "BOTH"
        if i:         return "INST_BUY"
        if c:         return "CONGRESS_BUY"
        return "NEITHER"

    panel["state"] = panel.apply(state, axis=1)
    counts = panel["state"].value_counts().to_dict()
    for s in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER"]:
        print(f"  {s}: {counts.get(s, 0)}")
    return panel


# ============================================================================
# Price data + forward returns
# ============================================================================

def fetch_prices(tickers, start_date, end_date) -> pd.DataFrame:
    """Download adjusted close prices for all tickers + SPY."""
    all_t = sorted(set(tickers) | {"SPY"})
    fetch_start = (pd.Timestamp(start_date) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    fetch_end   = (pd.Timestamp(end_date) + pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    print(f"Fetching prices for {len(all_t)} tickers ({fetch_start} -> {fetch_end}) ...")
    try:
        raw = yf.download(all_t, start=fetch_start, end=fetch_end,
                          auto_adjust=True, progress=False)
        # yfinance returns MultiIndex (Metric, Ticker) or flat Series/DataFrame
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        elif isinstance(raw, pd.Series):
            prices = raw.to_frame(all_t[0])
        else:
            prices = raw  # flat single-ticker DataFrame
        prices.index = pd.to_datetime(prices.index).normalize()
        prices = prices.ffill().bfill()
        print(f"  Shape: {prices.shape[0]} days x {prices.shape[1]} tickers")
        return prices
    except Exception as e:
        print(f"  WARNING price fetch failed: {e}")
        return pd.DataFrame()


def add_fwd_returns(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Compute 30d / 60d forward returns for each panel observation."""
    print("Computing forward returns ...")
    if prices.empty:
        panel["fwd_30d"] = np.nan
        panel["fwd_60d"] = np.nan
        return panel

    # Build per-ticker price arrays for fast lookup
    tk_price = {}
    for col in prices.columns:
        s = prices[col].dropna()
        tk_price[col] = s

    fwd30, fwd60 = [], []
    for _, row in panel.iterrows():
        t, date = row["ticker"], row["date"]
        if t not in tk_price:
            fwd30.append(np.nan); fwd60.append(np.nan)
            continue
        s = tk_price[t]
        idx = s.index
        pos = idx.searchsorted(date)
        if pos >= len(idx):
            fwd30.append(np.nan); fwd60.append(np.nan)
            continue
        p0 = s.iloc[pos]
        pos30 = pos + FWD_TD_30
        pos60 = pos + FWD_TD_60
        p30 = s.iloc[pos30] if pos30 < len(idx) else np.nan
        p60 = s.iloc[pos60] if pos60 < len(idx) else np.nan
        fwd30.append((p30 / p0 - 1) if (pd.notna(p30) and p0 > 0) else np.nan)
        fwd60.append((p60 / p0 - 1) if (pd.notna(p60) and p0 > 0) else np.nan)

    panel = panel.copy()
    panel["fwd_30d"] = fwd30
    panel["fwd_60d"] = fwd60
    valid = panel["fwd_30d"].notna().sum()
    print(f"  Valid observations: {valid} / {len(panel)}")
    return panel[panel["fwd_30d"].notna()].reset_index(drop=True)


# ============================================================================
# Statistics
# ============================================================================

def bootstrap_ci(arr: np.ndarray, n: int = N_BOOT) -> dict:
    a = arr[~np.isnan(arr)]
    if len(a) == 0:
        return {"mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n": 0}
    means = np.array([
        np.mean(np.random.choice(a, size=len(a), replace=True)) for _ in range(n)
    ])
    return {
        "mean": float(np.mean(a)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n": len(a),
    }


def analyze_fwd_returns(panel: pd.DataFrame) -> dict:
    print("\nForward return analysis:")
    results = {}
    for state in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER"]:
        sub = panel[panel["state"] == state]
        r30 = bootstrap_ci(sub["fwd_30d"].values)
        r60 = bootstrap_ci(sub["fwd_60d"].values)
        results[state] = {"fwd_30d": r30, "fwd_60d": r60, "n": len(sub)}
        print(f"  {state:15s} n={len(sub):4d} | "
              f"30d={r30['mean']:.3%} [{r30['ci_lo']:.3%},{r30['ci_hi']:.3%}] | "
              f"60d={r60['mean']:.3%} [{r60['ci_lo']:.3%},{r60['ci_hi']:.3%}]")
    return results


def portfolio_simulation(panel: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """Weekly equal-weight portfolio per state; returns Sharpe ratios."""
    print("\nPortfolio simulation ...")
    if prices.empty:
        return {}

    weeks = sorted(panel["date"].unique())
    spy_s = None
    if "SPY" in prices.columns:
        spy_s = prices["SPY"]

    def weekly_ret(series, w, w_next):
        """Single-ticker weekly return."""
        idx = series.index
        i0 = idx.searchsorted(w)
        i1 = idx.searchsorted(w_next)
        if i0 >= len(idx) or i1 >= len(idx):
            return np.nan
        p0, p1 = series.iloc[i0], series.iloc[i1]
        return (p1 / p0 - 1) if p0 > 0 else np.nan

    port_rets: dict[str, list] = {s: [] for s in
                                   ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER", "SPY"]}

    for i, w in enumerate(weeks[:-1]):
        w_next = weeks[i + 1]
        for state in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER"]:
            tickers = panel[panel["date"] == w][
                panel["state"] == state]["ticker"].unique()
            if len(tickers) == 0:
                port_rets[state].append(np.nan)
                continue
            rets = [weekly_ret(prices[t], w, w_next) for t in tickers if t in prices.columns]
            rets = [r for r in rets if pd.notna(r)]
            port_rets[state].append(np.mean(rets) if rets else np.nan)
        # SPY
        if spy_s is not None:
            port_rets["SPY"].append(weekly_ret(spy_s, w, w_next))
        else:
            port_rets["SPY"].append(np.nan)

    def sharpe(rets_list):
        a = np.array(rets_list, dtype=float)
        a = a[~np.isnan(a)]
        if len(a) < 5:
            return np.nan
        return float(np.mean(a) / np.std(a) * np.sqrt(52)) if np.std(a) > 0 else 0.0

    results = {}
    for state in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER", "SPY"]:
        sh = sharpe(port_rets[state])
        n_active = int(np.sum(~np.isnan(np.array(port_rets[state], dtype=float))))
        results[state] = {"sharpe": sh, "n_active_weeks": n_active}
        print(f"  {state:15s} Sharpe={sh:.3f}  active_weeks={n_active}")

    return results


def co_occurrence_by_year(panel: pd.DataFrame) -> dict:
    both = panel[panel["state"] == "BOTH"].copy()
    both["year"] = both["date"].dt.year
    return both.groupby("year").size().astype(int).to_dict()


# ============================================================================
# Verdict
# ============================================================================

def ci_overlap_fraction(ci_a: tuple, ci_b: tuple) -> float:
    """What fraction of ci_a's width overlaps with ci_b?"""
    lo_a, hi_a = ci_a
    lo_b, hi_b = ci_b
    if any(np.isnan(x) for x in [lo_a, hi_a, lo_b, hi_b]):
        return 1.0
    width_a = hi_a - lo_a
    if width_a <= 0:
        return 1.0
    overlap = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    return overlap / width_a


def determine_verdict(fwd_results: dict, n_both: int) -> tuple[str, str]:
    if n_both < MIN_COOC:
        return ("NULL",
                f"Insufficient co-occurrence events (n={n_both} < minimum {MIN_COOC}). "
                f"Congressional data too sparse for the N=37 universe in this window.")

    both_30  = fwd_results["BOTH"]["fwd_30d"]
    inst_30  = fwd_results["INST_BUY"]["fwd_30d"]
    cong_30  = fwd_results["CONGRESS_BUY"]["fwd_30d"]

    m_both = both_30["mean"]
    m_inst = inst_30["mean"]
    m_cong = cong_30["mean"]

    if np.isnan(m_both):
        return "NULL", "No valid forward returns for BOTH state."

    best_single = max(
        m_inst if not np.isnan(m_inst) else -999,
        m_cong if not np.isnan(m_cong) else -999,
    )
    delta = m_both - best_single

    # CI overlap check against better single signal
    if not np.isnan(m_inst) and m_inst >= (m_cong if not np.isnan(m_cong) else -999):
        comp_ci = (inst_30["ci_lo"], inst_30["ci_hi"])
    else:
        comp_ci = (cong_30["ci_lo"], cong_30["ci_hi"])
    both_ci = (both_30["ci_lo"], both_30["ci_hi"])
    overlap = ci_overlap_fraction(both_ci, comp_ci)

    if delta >= 0.005 and overlap < 0.50:
        return ("ADD_AS_BOOST_FACTOR",
                f"BOTH 30d delta +{delta:.2%} vs best-single, CI overlap {overlap:.1%} < 50%.")
    if delta >= 0.0:
        return ("NOT_DISTINCT",
                f"BOTH 30d delta +{delta:.2%} but CI overlap {overlap:.1%} >= 50% -- "
                f"not statistically separable from single-signal.")
    return ("NULL",
            f"BOTH underperforms best single signal (delta {delta:.2%}). "
            f"Co-occurrence adds no forward-return edge.")


# ============================================================================
# Output
# ============================================================================

def write_findings(panel, fwd_results, port_results, year_counts,
                   verdict, reason, n_congress_total, n_inst_obs):
    def pct(x): return f"{x:.2%}" if pd.notna(x) and not np.isnan(x) else "N/A"
    def f3(x):  return f"{x:.3f}"  if pd.notna(x) and not np.isnan(x) else "N/A"

    lines = [
        "# Experiment 36: Smart-Money + Congress Co-Occurrence Signal",
        "",
        f"**Date:** 2026-05-13",
        "",
        "## Setup",
        "",
        f"- Universe: {panel['ticker'].nunique()} tickers (exp12/exp17 N=37 base)",
        f"- Window: {panel['date'].min().date()} to {panel['date'].max().date()}",
        f"- Institutional score threshold: inst_score >= {INST_THRESHOLD}",
        f"- Congressional co-occurrence window: {COOC_WINDOW} calendar days",
        f"- Institutional weekly observations: {n_inst_obs:,}",
        f"- Congressional BUY transactions (universe tickers, in window): {n_congress_total}",
        "",
        "## Co-Occurrence Count by Year",
        "",
        "| Year | BOTH events |",
        "|------|-------------|",
    ]
    for yr, cnt in sorted(year_counts.items()):
        lines.append(f"| {yr} | {cnt} |")
    total_both = sum(year_counts.values())
    lines += [f"| **Total** | **{total_both}** |", ""]

    lines += [
        "## Forward Return Comparison (30d / 60d)",
        "",
        "| State | N | 30d Mean | 30d 95% CI | 60d Mean | 60d 95% CI |",
        "|-------|---|----------|------------|----------|------------|",
    ]
    for state in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER"]:
        r = fwd_results.get(state, {})
        n = r.get("n", 0)
        r30 = r.get("fwd_30d", {})
        r60 = r.get("fwd_60d", {})
        ci30 = f"[{pct(r30.get('ci_lo',float('nan')))},{pct(r30.get('ci_hi',float('nan')))}]"
        ci60 = f"[{pct(r60.get('ci_lo',float('nan')))},{pct(r60.get('ci_hi',float('nan')))}]"
        lines.append(
            f"| {state} | {n} | {pct(r30.get('mean',float('nan')))} | {ci30} "
            f"| {pct(r60.get('mean',float('nan')))} | {ci60} |"
        )
    lines.append("")

    lines += [
        "## Portfolio Simulation (Weekly Equal-Weight Rebalancing)",
        "",
        "| Portfolio | Sharpe | Active Weeks |",
        "|-----------|--------|--------------|",
    ]
    for name in ["BOTH", "INST_BUY", "CONGRESS_BUY", "NEITHER", "SPY"]:
        r = port_results.get(name, {})
        sh = r.get("sharpe", float("nan"))
        nw = r.get("n_active_weeks", 0)
        lines.append(f"| {name} | {f3(sh)} | {nw} |")
    lines.append("")

    lines += [
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        reason,
        "",
        "## Recommended Exp37",
        "",
    ]
    if verdict == "ADD_AS_BOOST_FACTOR":
        lines += [
            "- Wire BOTH signal as +0.1 inst_score boost in composite_score computation.",
            "- Walk-forward OOS validation on 2025-2026 window.",
            "- Test at N=200+ ticker universe to validate at scale.",
        ]
    elif verdict == "NOT_DISTINCT":
        lines += [
            "- Expand congressional data source (SEC EDGAR STOCK Act XML) for longer history.",
            "- Test at N=200+ ticker universe for more co-occurrence events.",
            "- Try sector-conditional co-occurrence (tech may show stronger dual-signal).",
        ]
    else:
        lines += [
            "- Fetch full STOCK Act XML from SEC EDGAR or House/Senate disclosure PDFs "
              "for 2019-2025 history.",
            "- Expand to N=200+ tickers to increase co-occurrence frequency.",
            "- Revisit after congressional data coverage improves.",
        ]

    lines += [
        "",
        "## Data Quality Notes",
        "",
        f"- Institutional signal from exp12 lookup (N=37, 2023-2025 weekly).",
        f"- Congressional BUY records in universe+window: {n_congress_total}.",
        f"- If n_congress_total is small (<50), co-occurrence events are data-limited.",
        f"- Sources tried: QuiverQuant cache, House S3, Senate S3.",
    ]

    with open(FINDINGS_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nFindings -> {FINDINGS_PATH}")


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 62)
    print("Exp 36: Smart-Money + Congress Co-Occurrence")
    print("=" * 62)

    # 1. Load base institutional panel (exp12 lookup, 2023-2025)
    inst_df = load_inst_panel()
    inst_tickers = inst_df["ticker"].unique().tolist()

    # 2. Congressional buy data (try all sources)
    # First pass with exp12 window to check overlap
    congress_buys_check = fetch_congress_buys(
        inst_tickers,
        inst_df["date"].min(),
        inst_df["date"].max(),
    )

    # Detect window mismatch: if no congress buys in exp12 window, extend inst panel
    if len(congress_buys_check) == 0:
        print("\n[WINDOW MISMATCH] No congress buys in exp12 window.")
        print("Rebuilding inst panel for 2025-2026 to match QuiverQuant coverage ...")
        # Congressional data is 2025-05-16 to 2026-04-30; fetch inst for same window
        fresh_start = "2025-05-01"
        fresh_end   = "2026-05-01"
        inst_df_fresh = build_fresh_inst_panel(inst_tickers, fresh_start, fresh_end)
        if not inst_df_fresh.empty:
            inst_df = inst_df_fresh
        else:
            print("  Fresh panel empty -- falling back to exp12 window (expect NULL result).")

    start_date = inst_df["date"].min()
    end_date   = inst_df["date"].max()

    # Final congressional data fetch for the resolved window
    congress_buys = fetch_congress_buys(inst_tickers, start_date, end_date)
    n_congress = len(congress_buys)

    # 3. Weekly panel
    panel_weekly = build_weekly_panel(inst_df)
    n_weekly = len(panel_weekly)
    print(f"\nWeekly panel: {n_weekly} rows ({panel_weekly['ticker'].nunique()} tickers x "
          f"{panel_weekly['date'].nunique()} weeks)")

    # 4. Classify signals
    panel_classified = classify_signals(panel_weekly, congress_buys)

    # 5. Prices + forward returns
    prices = fetch_prices(inst_tickers, start_date, end_date)
    panel_with_rets = add_fwd_returns(panel_classified, prices)

    # 6. Forward return analysis
    fwd_results = analyze_fwd_returns(panel_with_rets)

    # 7. Portfolio simulation
    port_results = portfolio_simulation(panel_with_rets, prices)

    # 8. Co-occurrence by year
    year_counts = co_occurrence_by_year(panel_classified)
    total_both = panel_classified[panel_classified["state"] == "BOTH"].shape[0]
    print(f"\nCo-occurrence by year: {year_counts} (total BOTH: {total_both})")

    # 9. Verdict
    verdict, reason = determine_verdict(fwd_results, total_both)
    print(f"\n*** VERDICT: {verdict} ***")
    print(f"    {reason}")

    # 10. Write findings
    write_findings(
        panel_with_rets, fwd_results, port_results, year_counts,
        verdict, reason, n_congress, n_weekly
    )

    # 11. Results JSON
    results = {
        "experiment": "exp36",
        "verdict": verdict,
        "verdict_reason": reason,
        "n_tickers": int(inst_df["ticker"].nunique()),
        "n_inst_weekly_obs": n_weekly,
        "n_congress_buys_in_universe": n_congress,
        "window_start": str(start_date.date()),
        "window_end":   str(end_date.date()),
        "state_counts": panel_classified["state"].value_counts().astype(int).to_dict(),
        "year_counts":  {str(k): int(v) for k, v in year_counts.items()},
        "forward_returns": {
            state: {
                "n": int(r["n"]),
                "fwd_30d_mean": float(r["fwd_30d"]["mean"]) if not np.isnan(r["fwd_30d"]["mean"]) else None,
                "fwd_30d_ci": [float(r["fwd_30d"]["ci_lo"]), float(r["fwd_30d"]["ci_hi"])]
                              if not np.isnan(r["fwd_30d"]["ci_lo"]) else None,
                "fwd_60d_mean": float(r["fwd_60d"]["mean"]) if not np.isnan(r["fwd_60d"]["mean"]) else None,
                "fwd_60d_ci": [float(r["fwd_60d"]["ci_lo"]), float(r["fwd_60d"]["ci_hi"])]
                              if not np.isnan(r["fwd_60d"]["ci_lo"]) else None,
            }
            for state, r in fwd_results.items()
        },
        "portfolio": {
            k: {"sharpe": (float(v["sharpe"]) if not np.isnan(v["sharpe"]) else None),
                "n_active_weeks": v["n_active_weeks"]}
            for k, v in port_results.items()
        },
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"Results  -> {RESULTS_PATH}")
    print("\nDone.")
    return results


if __name__ == "__main__":
    main()
