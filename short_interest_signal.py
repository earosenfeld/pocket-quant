"""FINRA bi-monthly short-interest signal (exp245).

Genuinely new data layer: institutional short positioning, absent from the
current OHLCV/13F pipeline.  exp84 was INSUFFICIENT_DATA because yfinance only
exposes a scalar snapshot.  FINRA's Consolidated Short Interest dataset is free
(no auth), bi-monthly, and goes back to 2017-12, which finally unlocks a true
walk-forward backtest.

Source: FINRA Query API
    POST https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest

Fields used per (symbol, settlementDate):
    currentShortPositionQuantity   -- shares short at settlement
    averageDailyVolumeQuantity     -- ADV used by FINRA for days-to-cover
    changePercent                  -- % change in SI vs prior settlement
    daysToCoverQuantity            -- FINRA's DTC (integer-truncated; we recompute)

Look-ahead discipline: short interest settled on date S is not DISSEMINATED by
FINRA until ~8 business days later.  We therefore make a signal observable only
on S + PUBLICATION_LAG_DAYS calendar days and enter at the next trading close.
Per-ticker thresholds use EXPANDING (trailing-only) statistics so no future
data leaks into the decision.

Run:
    .venv/Scripts/python.exe short_interest_signal.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from data_pipeline import fetch_ohlcv
from ticker_utils import is_tradeable_symbol

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

FINRA_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
HEADERS = {
    "User-Agent": "personal-research you@example.com",
    "Content-Type": "application/json",
    "Accept": "application/json",
}
CACHE_DIR = Path("output/finra_si_cache")
RATE_SLEEP = 0.4          # polite delay between FINRA queries
PUBLICATION_LAG_DAYS = 10  # ~8 business days from settlement to dissemination
HISTORY_START = "2017-01-01"
HISTORY_END = "2026-12-31"

# Backtest windows ---------------------------------------------------------- #
WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),   # primary (matches exp84/exp69 holdout)
    "OOS": ("2018-04-01", "2021-04-01"),  # second window incl. 2020 COVID
}

EXPANDING_MIN_PERIODS = 6   # need >=6 prior settlements before trusting z-scores
HIGH_SI_Z = 1.0             # "high short interest" = SI z-score above this
RISING_CHG_PCT = 10.0       # "rising SI" = +10%+ vs prior settlement
SQUEEZE_MOM_DAYS = 10        # price breakout look-back at entry


# --------------------------------------------------------------------------- #
# 1. Scraper (cached per ticker)
# --------------------------------------------------------------------------- #

def fetch_finra_short_interest(
    ticker: str,
    start: str = HISTORY_START,
    end: str = HISTORY_END,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download the bi-monthly short-interest time series for one symbol.

    Returns a DataFrame indexed by settlement date with columns:
    si, adv, chg_pct, dtc_finra.  Empty DataFrame if FINRA has no rows.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{ticker}.json"

    rows: Optional[list[dict]] = None
    if use_cache and not refresh and cache_file.exists():
        try:
            rows = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            rows = None

    if rows is None:
        body = {
            "compareFilters": [
                {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": ticker}
            ],
            "dateRangeFilters": [
                {"startDate": start, "endDate": end, "fieldName": "settlementDate"}
            ],
            "limit": 5000,
        }
        try:
            r = requests.post(FINRA_URL, json=body, headers=HEADERS, timeout=30)
            r.raise_for_status()
            rows = r.json()
        except Exception as e:  # noqa: BLE001
            print(f"  [{ticker}] FINRA fetch error: {e}")
            rows = []
        cache_file.write_text(json.dumps(rows), encoding="utf-8")
        time.sleep(RATE_SLEEP)

    if not rows:
        return pd.DataFrame()

    recs = []
    for x in rows:
        try:
            recs.append(
                {
                    "settle": pd.Timestamp(x["settlementDate"]),
                    "si": float(x["currentShortPositionQuantity"]),
                    "adv": float(x.get("averageDailyVolumeQuantity") or 0.0),
                    "chg_pct": float(x.get("changePercent") or 0.0),
                    "dtc_finra": float(x.get("daysToCoverQuantity") or 0.0),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not recs:
        return pd.DataFrame()

    df = pd.DataFrame(recs).drop_duplicates("settle").set_index("settle").sort_index()
    return df


# --------------------------------------------------------------------------- #
# 2. Feature engineering (trailing-only / no look-ahead)
# --------------------------------------------------------------------------- #

def build_si_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add short-interest features to a per-ticker settlement-date frame.

    All rolling stats are EXPANDING and shifted by one settlement so the value
    on row t uses only rows < t (no look-ahead).
    """
    if df.empty:
        return df
    out = df.copy()

    # Days-to-cover recomputed (FINRA's field is integer-truncated).
    out["dtc"] = np.where(out["adv"] > 0, out["si"] / out["adv"], np.nan)

    # Expanding per-ticker stats on the trailing window only.
    prior_si = out["si"].shift(1)
    mean_si = prior_si.expanding(min_periods=EXPANDING_MIN_PERIODS).mean()
    std_si = prior_si.expanding(min_periods=EXPANDING_MIN_PERIODS).std()
    out["si_z"] = (out["si"] - mean_si) / std_si

    # Trailing percentile rank of current DTC vs prior DTC history.
    ranks = []
    hist: list[float] = []
    for val in out["dtc"]:
        if len(hist) >= EXPANDING_MIN_PERIODS and not np.isnan(val):
            ranks.append(float(np.mean([h < val for h in hist])))
        else:
            ranks.append(np.nan)
        if not np.isnan(val):
            hist.append(val)
    out["dtc_pct_rank"] = ranks

    return out


# --------------------------------------------------------------------------- #
# 3. Price alignment + forward returns
# --------------------------------------------------------------------------- #

def _load_prices(ticker: str) -> Optional[pd.Series]:
    try:
        df = fetch_ohlcv(ticker, "2017-01-01", "2026-06-01")
        if df is None or df.empty:
            return None
        return df["Close"].copy()
    except Exception:
        return None


def _fwd_return(close: pd.Series, observable: pd.Timestamp, horizon: int) -> Optional[float]:
    """Forward return entering at first trading close >= observable date."""
    idx = close.index.searchsorted(observable)
    if idx >= len(close) - horizon:
        return None
    entry = close.iloc[idx]
    exit_ = close.iloc[idx + horizon]
    if entry <= 0:
        return None
    return float(exit_ / entry - 1.0)


def _mom(close: pd.Series, observable: pd.Timestamp, lookback: int) -> Optional[float]:
    idx = close.index.searchsorted(observable)
    if idx < lookback or idx >= len(close):
        return None
    return float(close.iloc[idx] / close.iloc[idx - lookback] - 1.0)


# --------------------------------------------------------------------------- #
# 4. Build the master observation table
# --------------------------------------------------------------------------- #

def build_observations(tickers: list[str]) -> pd.DataFrame:
    """One row per (ticker, settlement) with features, forward alpha, momentum."""
    spy_close = _load_prices("SPY")
    if spy_close is None:
        raise RuntimeError("Could not load SPY prices")

    recs = []
    for t in tickers:
        if not is_tradeable_symbol(t):
            continue
        si = fetch_finra_short_interest(t)
        if si.empty:
            continue
        si = build_si_features(si)
        close = _load_prices(t)
        if close is None:
            continue

        for settle, row in si.iterrows():
            observable = settle + pd.Timedelta(days=PUBLICATION_LAG_DAYS)
            f5 = _fwd_return(close, observable, 5)
            f20 = _fwd_return(close, observable, 20)
            s5 = _fwd_return(spy_close, observable, 5)
            s20 = _fwd_return(spy_close, observable, 20)
            if f5 is None or f20 is None or s5 is None or s20 is None:
                continue
            recs.append(
                {
                    "ticker": t,
                    "settle": settle,
                    "observable": observable,
                    "si": row["si"],
                    "dtc": row["dtc"],
                    "si_z": row["si_z"],
                    "dtc_pct_rank": row["dtc_pct_rank"],
                    "chg_pct": row["chg_pct"],
                    "mom10": _mom(close, observable, SQUEEZE_MOM_DAYS),
                    "alpha5": f5 - s5,
                    "alpha20": f20 - s20,
                    "ret5": f5,
                    "ret20": f20,
                }
            )
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# 5. Signal evaluation
# --------------------------------------------------------------------------- #

def _stats(sub: pd.DataFrame, col: str) -> dict:
    s = sub[col].dropna()
    if len(s) == 0:
        return {"n": 0, "hit_rate": None, "mean_alpha_pp": None, "median_alpha_pp": None}
    return {
        "n": int(len(s)),
        "hit_rate": round(float((s > 0).mean()), 4),
        "mean_alpha_pp": round(float(s.mean()) * 100, 3),
        "median_alpha_pp": round(float(s.median()) * 100, 3),
    }


def evaluate_window(obs: pd.DataFrame, start: str, end: str) -> dict:
    w = obs[(obs["observable"] >= pd.Timestamp(start)) & (obs["observable"] <= pd.Timestamp(end))].copy()
    res: dict = {"window": [start, end], "n_total_obs": int(len(w))}
    if w.empty:
        return res

    # Baseline: unconditional forward alpha across all SI observations.
    res["baseline"] = {"5d": _stats(w, "alpha5"), "20d": _stats(w, "alpha20")}

    # (a) High-SI contrarian BUY: si_z high  ->  bet on squeeze / mean-reversion.
    high = w[w["si_z"] >= HIGH_SI_Z]
    res["high_si_contrarian"] = {
        "rule": f"si_z >= {HIGH_SI_Z} (long)",
        "5d": _stats(high, "alpha5"),
        "20d": _stats(high, "alpha20"),
    }

    # (b) Rising-SI momentum-down: chg_pct big positive -> expect NEGATIVE alpha.
    #     Reported as a SHORT (sign-flipped) so positive hit_rate = profitable.
    rising = w[w["chg_pct"] >= RISING_CHG_PCT].copy()
    rising["short_alpha5"] = -rising["alpha5"]
    rising["short_alpha20"] = -rising["alpha20"]
    res["rising_si_short"] = {
        "rule": f"chg_pct >= +{RISING_CHG_PCT}% (short, alpha sign-flipped)",
        "5d": _stats(rising, "short_alpha5"),
        "20d": _stats(rising, "short_alpha20"),
    }

    # (c) Short-squeeze setup: high DTC AND positive recent price momentum (long).
    squeeze = w[(w["dtc_pct_rank"] >= 0.80) & (w["mom10"] > 0)]
    res["squeeze_setup"] = {
        "rule": "dtc_pct_rank >= 0.80 AND mom10 > 0 (long)",
        "5d": _stats(squeeze, "alpha5"),
        "20d": _stats(squeeze, "alpha20"),
    }

    return res


# --------------------------------------------------------------------------- #
# 6. Co-trigger with inst_score > 0.03
# --------------------------------------------------------------------------- #

def attach_inst_score(obs: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Add an as-of inst_score column (most recent visible score <= observable)."""
    from inst_score_lookup import compute_inst_score_history

    lo = obs["observable"].min().strftime("%Y-%m-%d")
    hi = obs["observable"].max().strftime("%Y-%m-%d")
    lookup = compute_inst_score_history(tickers, lo, hi)

    # Build per-ticker sorted arrays of (date, score) for non-zero scores.
    per: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for (tk, ds), sc in lookup.items():
        per.setdefault(tk, []).append((pd.Timestamp(ds), float(sc)))
    for tk in per:
        per[tk].sort(key=lambda x: x[0])

    def asof(tk: str, when: pd.Timestamp) -> float:
        arr = per.get(tk)
        if not arr:
            return 0.0
        val = 0.0
        for d, s in arr:
            if d <= when:
                val = s
            else:
                break
        return val

    obs = obs.copy()
    obs["inst_score"] = [asof(t, o) for t, o in zip(obs["ticker"], obs["observable"])]
    return obs


def evaluate_cotrigger(obs: pd.DataFrame, start: str, end: str) -> dict:
    w = obs[(obs["observable"] >= pd.Timestamp(start)) & (obs["observable"] <= pd.Timestamp(end))].copy()
    res: dict = {"window": [start, end]}
    if w.empty or "inst_score" not in w.columns:
        return res

    inst = w[w["inst_score"] > 0.03]
    res["inst_only"] = {"5d": _stats(inst, "alpha5"), "20d": _stats(inst, "alpha20")}

    # inst_score gate AND high-SI contrarian (does SI add to the inst gate?)
    combo_high = inst[inst["si_z"] >= HIGH_SI_Z]
    res["inst_AND_high_si"] = {"5d": _stats(combo_high, "alpha5"), "20d": _stats(combo_high, "alpha20")}

    # inst_score gate AND NOT rising SI (filter out names where shorts are piling)
    combo_filter = inst[inst["chg_pct"] < RISING_CHG_PCT]
    res["inst_AND_not_rising_si"] = {
        "5d": _stats(combo_filter, "alpha5"),
        "20d": _stats(combo_filter, "alpha20"),
    }
    return res


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def load_universe() -> list[str]:
    import yaml

    d = yaml.safe_load(open("universe.yaml", encoding="utf-8"))
    ts: set[str] = set()
    for acct in d.get("accounts", {}).values():
        for t in (acct.get("tickers") or []):
            ts.add(t)
        for t in (acct.get("current_holdings") or []):
            ts.add(t)
    for t in (d.get("watchlist") or []):
        ts.add(t)
    for t in (d.get("conviction_holds") or []):
        ts.add(t)
    for t in (d.get("cost_basis") or {}).keys():
        ts.add(t)
    return sorted(t for t in ts if isinstance(t, str) and is_tradeable_symbol(t))


def main() -> None:
    tickers = load_universe()
    print(f"Universe: {len(tickers)} tradeable tickers")

    obs = build_observations(tickers)
    print(f"Observations (ticker x settlement with fwd returns): {len(obs)}")
    print(f"Tickers with FINRA SI data: {obs['ticker'].nunique()}")

    obs = attach_inst_score(obs, tickers)

    results: dict = {
        "experiment": "exp245",
        "data_source": "FINRA Consolidated Short Interest (free API, bi-monthly, 2017-12+)",
        "n_observations": int(len(obs)),
        "n_tickers_with_si": int(obs["ticker"].nunique()),
        "publication_lag_days": PUBLICATION_LAG_DAYS,
        "windows": {},
        "cotrigger": {},
    }
    for name, (s, e) in WINDOWS.items():
        results["windows"][name] = evaluate_window(obs, s, e)
        results["cotrigger"][name] = evaluate_cotrigger(obs, s, e)

    Path("output/exp245_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("Wrote output/exp245_results.json")

    # Console summary (ASCII only -- Windows cp1252 stdout).
    for name in WINDOWS:
        w = results["windows"][name]
        print(f"\n=== {name} {w['window']} (n_obs={w.get('n_total_obs')}) ===")
        if "baseline" in w:
            b = w["baseline"]["20d"]
            print(f"  baseline 20d:        n={b['n']:>4} hit={b['hit_rate']} mean_alpha={b['mean_alpha_pp']}pp")
            for k in ("high_si_contrarian", "rising_si_short", "squeeze_setup"):
                v = w[k]["20d"]
                print(f"  {k:<20} 20d: n={v['n']:>4} hit={v['hit_rate']} mean_alpha={v['mean_alpha_pp']}pp")
        c = results["cotrigger"][name]
        if "inst_only" in c:
            io = c["inst_only"]["20d"]
            ia = c["inst_AND_high_si"]["20d"]
            inr = c["inst_AND_not_rising_si"]["20d"]
            print(f"  inst_only 20d:       n={io['n']:>4} hit={io['hit_rate']} mean_alpha={io['mean_alpha_pp']}pp")
            print(f"  inst+high_si 20d:    n={ia['n']:>4} hit={ia['hit_rate']} mean_alpha={ia['mean_alpha_pp']}pp")
            print(f"  inst+not_rising 20d: n={inr['n']:>4} hit={inr['hit_rate']} mean_alpha={inr['mean_alpha_pp']}pp")


if __name__ == "__main__":
    main()
