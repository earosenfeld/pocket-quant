"""
Correlation analysis across held positions.

The factor view groups tickers by category but doesn't measure actual
co-movement. This computes pairwise daily-return correlations to surface
the REAL diversification picture:
  - Two stocks in different "factor" buckets but with 0.85 correlation =
    they're really one bet
  - Two stocks in the same "factor" bucket but with 0.30 correlation =
    they actually diversify

Methodology:
  - 90 trading days of daily returns (~4.5 months)
  - Pearson correlation matrix
  - Surface: average portfolio correlation, top correlated pairs,
    most-isolated holdings (good diversifiers)

Cached 24h since correlations change slowly.
"""

import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_TTL_HOURS = 24
DIVERSIFICATION_CACHE_TTL_HOURS = 12
_DIVERSIFICATION_CACHE_PATH = OUTPUT_DIR / "diversification_cache.json"


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < CACHE_TTL_HOURS


def compute_correlations(tickers: list[str], lookback_days: int = 130) -> dict:
    """
    Returns dict with:
      - matrix:        ticker → {ticker → corr} mapping (only valid tickers)
      - avg_pairwise:  mean off-diagonal correlation (lower = better diversified)
      - top_correlated_pairs: list of (t1, t2, corr) with corr > 0.7
      - low_correlated:      list of tickers with avg correlation < 0.3 (good diversifiers)
    """
    from data_pipeline import fetch_ohlcv

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    returns = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty or len(df) < 30:
                continue
            close = df["Close"].squeeze()
            r = close.pct_change().dropna()
            if len(r) >= 30:
                returns[ticker] = r
        except Exception as e:
            logger.debug("skip %s: %s", ticker, e)
            continue

    if len(returns) < 2:
        return {"matrix": {}, "avg_pairwise": 0.0, "top_correlated_pairs": [],
                "low_correlated": [], "n_tickers": len(returns)}

    # Align series on common dates
    df_ret = pd.DataFrame(returns).dropna(how="any")
    if df_ret.empty:
        return {"matrix": {}, "avg_pairwise": 0.0, "top_correlated_pairs": [],
                "low_correlated": [], "n_tickers": len(returns)}

    corr_matrix = df_ret.corr()

    # Convert to nested dict for JSON
    matrix_dict = {}
    for t1 in corr_matrix.index:
        matrix_dict[t1] = {t2: round(float(corr_matrix.loc[t1, t2]), 3)
                           for t2 in corr_matrix.columns}

    # Off-diagonal mean (true diversification metric)
    n = len(corr_matrix)
    if n >= 2:
        off_diag_sum = corr_matrix.values.sum() - n  # remove diagonal (1s)
        off_diag_count = n * (n - 1)
        avg_pairwise = round(float(off_diag_sum / off_diag_count), 3)
    else:
        avg_pairwise = 0.0

    # Top correlated pairs (high concentration warning)
    pairs = []
    for i, t1 in enumerate(corr_matrix.index):
        for j, t2 in enumerate(corr_matrix.columns):
            if j <= i:
                continue
            c = float(corr_matrix.loc[t1, t2])
            if c >= 0.7:
                pairs.append({"t1": t1, "t2": t2, "corr": round(c, 3)})
    pairs.sort(key=lambda x: -x["corr"])

    # Low-correlated tickers (good diversifiers)
    avg_per_ticker = {}
    for t in corr_matrix.index:
        others = [float(corr_matrix.loc[t, o]) for o in corr_matrix.columns if o != t]
        if others:
            avg_per_ticker[t] = round(float(np.mean(others)), 3)
    low_corr = sorted(avg_per_ticker.items(), key=lambda x: x[1])[:5]
    low_correlated = [{"ticker": t, "avg_corr": c} for t, c in low_corr]

    return {
        "matrix": matrix_dict,
        "avg_pairwise": avg_pairwise,
        "top_correlated_pairs": pairs[:15],
        "low_correlated": low_correlated,
        "n_tickers": n,
        "lookback_days": lookback_days,
    }


def run_portfolio_correlation(universe_yaml: str = "universe.yaml",
                              force_refresh: bool = False) -> dict:
    """Run correlation on currently-held positions across all accounts."""
    cache_path = OUTPUT_DIR / "portfolio_correlation.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not force_refresh and _cache_is_fresh(cache_path):
        try:
            with open(cache_path) as f:
                return json.load(f)
        except Exception:
            pass

    import yaml
    with open(universe_yaml) as f:
        u = yaml.safe_load(f)

    # Gather all currently-held tickers
    held = set()
    for acct in u.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            held.add(t)
    held = sorted(held)

    result = compute_correlations(held)
    result["generated"] = datetime.now().isoformat(timespec="seconds")
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def _load_diversification_cache() -> dict:
    if not _DIVERSIFICATION_CACHE_PATH.exists():
        return {}
    try:
        with open(_DIVERSIFICATION_CACHE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_diversification_cache(cache: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(_DIVERSIFICATION_CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _diversification_cache_key(candidate_ticker: str, holdings_tickers: list) -> str:
    return f"{candidate_ticker}|{','.join(sorted(holdings_tickers))}"


def build_holdings_returns_df(tickers: list, lookback_days: int = 90) -> pd.DataFrame:
    """Fetch and align daily returns for a list of tickers over lookback_days.

    Tickers with insufficient data (<30 rows) are silently dropped.
    Returns an empty DataFrame if no tickers resolve.
    """
    from data_pipeline import fetch_ohlcv

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days + 20)).strftime("%Y-%m-%d")

    returns = {}
    for ticker in tickers:
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty or len(df) < 30:
                continue
            close = df["Close"].squeeze()
            r = close.pct_change().dropna()
            if len(r) >= 30:
                returns[ticker] = r
        except Exception as e:
            logger.debug("build_holdings_returns_df: skip %s: %s", ticker, e)

    if not returns:
        return pd.DataFrame()

    return pd.DataFrame(returns).dropna(how="any")


def compute_diversification_score(
    candidate_ticker: str,
    holdings_returns_df: "pd.DataFrame | None",
    lookback_days: int = 90,
) -> "dict | None":
    """Compute diversification score for a BUY candidate vs current holdings.

    Returns dict:
      - diversification_score: [0, 1] — 1=uncorrelated (good), 0=identical (bad)
      - avg_corr:              mean |corr| across holdings
      - max_corr:              max |corr| with any single holding
      - max_corr_with:         ticker name with highest absolute correlation
      - diversification_tier:  "LOW" (<0.5), "MEDIUM" (0.5-0.7), "HIGH" (>0.7 = correlated = bad)

    Returns None if the candidate is not a tradeable symbol or data fetch fails.
    Cold start (empty/None holdings): returns diversification_score=1.0.
    """
    from ticker_utils import is_tradeable_symbol

    if not is_tradeable_symbol(candidate_ticker):
        return None

    if holdings_returns_df is None or holdings_returns_df.empty:
        return {
            "diversification_score": 1.0,
            "avg_corr": 0.0,
            "max_corr": 0.0,
            "max_corr_with": None,
            "diversification_tier": "LOW",
        }

    holdings_tickers = list(holdings_returns_df.columns)

    cache = _load_diversification_cache()
    cache_key = _diversification_cache_key(candidate_ticker, holdings_tickers)
    if cache_key in cache:
        entry = cache[cache_key]
        age_hours = (time.time() - entry.get("cached_at", 0)) / 3600
        if age_hours < DIVERSIFICATION_CACHE_TTL_HOURS:
            return {k: v for k, v in entry.items() if k != "cached_at"}

    from data_pipeline import fetch_ohlcv

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=lookback_days + 20)).strftime("%Y-%m-%d")

    try:
        df = fetch_ohlcv(candidate_ticker, start, end)
        if df is None or df.empty or len(df) < 30:
            return None
        close = df["Close"].squeeze()
        candidate_returns = close.pct_change().dropna()
        if len(candidate_returns) < 30:
            return None
    except Exception as e:
        logger.debug("diversification: failed to fetch %s: %s", candidate_ticker, e)
        return None

    aligned = holdings_returns_df.join(
        candidate_returns.rename(candidate_ticker), how="inner"
    )
    if aligned.empty or len(aligned) < 10:
        return {
            "diversification_score": 1.0,
            "avg_corr": 0.0,
            "max_corr": 0.0,
            "max_corr_with": None,
            "diversification_tier": "LOW",
        }

    cand_col = aligned[candidate_ticker]
    corr_by_holding = {}
    for ticker in holdings_tickers:
        if ticker not in aligned.columns:
            continue
        hold_col = aligned[ticker]
        if hold_col.std() == 0 or cand_col.std() == 0:
            corr_by_holding[ticker] = 0.0
        else:
            corr_by_holding[ticker] = float(cand_col.corr(hold_col))

    if not corr_by_holding:
        result = {
            "diversification_score": 1.0,
            "avg_corr": 0.0,
            "max_corr": 0.0,
            "max_corr_with": None,
            "diversification_tier": "LOW",
        }
    else:
        abs_corrs = {t: abs(c) for t, c in corr_by_holding.items()}
        avg_corr = float(np.mean(list(abs_corrs.values())))
        max_corr_ticker = max(abs_corrs, key=abs_corrs.__getitem__)
        max_corr = abs_corrs[max_corr_ticker]

        diversification_score = float(np.clip(1.0 - avg_corr, 0.0, 1.0))

        if avg_corr > 0.7:
            tier = "HIGH"
        elif avg_corr >= 0.5:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        result = {
            "diversification_score": round(diversification_score, 3),
            "avg_corr": round(avg_corr, 3),
            "max_corr": round(max_corr, 3),
            "max_corr_with": max_corr_ticker,
            "diversification_tier": tier,
        }

    cache[cache_key] = {**result, "cached_at": time.time()}
    _save_diversification_cache(cache)

    return result


def rank_buy_candidates_by_diversification(
    candidates: list,
    holdings_returns_df: "pd.DataFrame | None",
) -> list:
    """Re-rank BUY candidates by penalizing those with high correlation to current holdings.

    Each candidate dict must have a 'ticker' key.
    Adds to each: diversification_score, max_corr_with, max_corr_value, diversification_tier.

    Sorts by (original_priority * diversification_score) descending so highly-correlated
    candidates drop below equally-ranked uncorrelated ones.
    """
    if not candidates:
        return []

    enriched = []
    for i, cand in enumerate(candidates):
        ticker = cand.get("ticker", "")
        div_result = compute_diversification_score(ticker, holdings_returns_df)

        if div_result is None:
            div_score = 1.0
            div_tier = "LOW"
            max_corr_with = None
            max_corr_val = 0.0
        else:
            div_score = div_result["diversification_score"]
            div_tier = div_result["diversification_tier"]
            max_corr_with = div_result["max_corr_with"]
            max_corr_val = div_result["max_corr"]

        inst_score = cand.get("inst_score", 0.0)
        original_priority = inst_score if inst_score > 0 else 1.0 / (i + 1)

        enriched.append({
            **cand,
            "diversification_score": div_score,
            "max_corr_with": max_corr_with,
            "max_corr_value": max_corr_val,
            "diversification_tier": div_tier,
            "_rank_key": original_priority * div_score,
        })

    enriched.sort(key=lambda x: -x["_rank_key"])
    for e in enriched:
        e.pop("_rank_key", None)

    return enriched


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    print("Computing portfolio correlation...")
    result = run_portfolio_correlation(force_refresh=True)

    print()
    print("=" * 60)
    print(f"PORTFOLIO CORRELATION ({result['n_tickers']} held tickers)")
    print("=" * 60)
    print(f"Avg pairwise correlation: {result['avg_pairwise']:.3f}")
    print(f"  (0.0 = uncorrelated   0.5 = moderate   1.0 = identical)")
    print()
    print("Top correlated pairs (0.7+ = effectively one bet):")
    for p in result["top_correlated_pairs"][:10]:
        print(f"  {p['t1']:6s} <-> {p['t2']:6s}  corr={p['corr']:+.2f}")
    print()
    print("Best diversifiers (lowest avg correlation):")
    for d in result["low_correlated"]:
        print(f"  {d['ticker']:6s}  avg_corr={d['avg_corr']:+.2f}")
