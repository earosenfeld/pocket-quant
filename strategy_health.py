"""
strategy_health.py — rolling Sharpe, drawdown, per-ticker attribution,
alpha decay detection, and regime drift monitoring.

Public API:
  compute_strategy_health(asof_date=None) -> dict

Returned dict:
  status:           'GREEN' | 'YELLOW' | 'RED' | 'UNAVAILABLE'
  sharpe_30d:       float | None
  sharpe_90d:       float | None
  drawdown_90d:     float | None  (negative, e.g. -0.05 = -5%)
  spy_sharpe_30d:   float | None
  spy_sharpe_90d:   float | None
  contributors:     list of {ticker, return_30d, weight, contribution} sorted desc
  top_positive:     first 3 contributors with return_30d > 0
  bottom_negative:  last 3 contributors with return_30d < 0
  alpha_decay:      {slope_per_week, t_stat, decay_flag, lookback_weeks,
                     insufficient_data}
  regime_drift:     {drift_flag, out_of_range, current_values, training_ranges}
  reason:           str (set when UNAVAILABLE)
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
HEALTH_CACHE_FILE = OUTPUT_DIR / "strategy_health.json"
HEALTH_CACHE_TTL = 3600  # 1h


# ---------------------------------------------------------------------------
# Helpers (duplicated from drift_detector to keep modules independent)
# ---------------------------------------------------------------------------

def _sharpe(returns: np.ndarray, rf_annual: float = 0.05) -> float:
    if len(returns) < 5:
        return 0.0
    excess = returns - rf_annual / 252
    std = float(np.std(excess, ddof=1))
    if std == 0.0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252))


def _drawdown_from_peak(returns: np.ndarray) -> float:
    """Current drawdown from the rolling peak of the cumulative return series."""
    if len(returns) < 2:
        return 0.0
    cum = np.cumprod(1.0 + returns)
    peak = float(np.max(cum))
    current = float(cum[-1])
    if peak <= 0:
        return 0.0
    return (current - peak) / peak


def _load_holdings() -> dict:
    """Returns {ticker: {shares, avg_cost}} for actively held positions."""
    uni_path = ROOT / "universe.yaml"
    if not uni_path.exists():
        return {}
    try:
        uni = yaml.safe_load(uni_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    held_tickers: set = set()
    for acct_data in (uni.get("accounts") or {}).values():
        for t in (acct_data.get("current_holdings") or []):
            if isinstance(t, str) and t and not t.startswith("$"):
                held_tickers.add(t.upper())

    cost_basis = uni.get("cost_basis") or {}
    holdings = {}
    for ticker, cb in cost_basis.items():
        tk = ticker.upper()
        if tk not in held_tickers:
            continue
        shares = float(cb.get("shares", 0) or 0)
        if shares <= 0:
            continue
        avg_cost = float(cb.get("avg_cost", 0) or 0)
        holdings[tk] = {"shares": shares, "avg_cost": avg_cost}

    return holdings


def _fetch_prices(tickers: list[str], lookback_days: int, asof_date: date) -> pd.DataFrame:
    """Return Close price DataFrame for tickers over lookback_days."""
    import yfinance as yf

    end_dt = pd.Timestamp(asof_date)
    start_dt = end_dt - pd.Timedelta(days=lookback_days + 30)

    raw = yf.download(
        tickers,
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        return pd.DataFrame()

    if "Close" in raw.columns:
        prices = raw["Close"]
    else:
        prices = raw

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    return prices


def _portfolio_weights(holdings: dict, columns: list[str]) -> dict[str, float]:
    """Cost-basis weights; falls back to equal weight."""
    raw: dict[str, float] = {}
    for t in columns:
        h = holdings.get(t, {})
        raw[t] = h.get("shares", 0) * h.get("avg_cost", 0)
    total = sum(raw.values())
    if total <= 0:
        n = max(len(columns), 1)
        return {t: 1.0 / n for t in columns}
    return {t: v / total for t, v in raw.items()}


# ---------------------------------------------------------------------------
# Alpha decay detection
# ---------------------------------------------------------------------------

def compute_alpha_decay(
    returns_history: np.ndarray,
    spy_returns: np.ndarray,
    lookback_weeks: int = 8,
) -> dict:
    """
    Compute rolling weekly alpha trend over the last `lookback_weeks` weeks.

    Returns:
      slope_per_week:    linear trend of weekly alpha (pp/week, or None)
      t_stat:            t-statistic of the trend slope (or None)
      decay_flag:        True if slope < -0.5pp/week AND t_stat < -1.5
      lookback_weeks:    the requested lookback
      insufficient_data: True when there aren't enough weeks to fit a trend
    """
    n_days_needed = lookback_weeks * 5  # ~5 trading days per week
    if len(returns_history) < n_days_needed or len(spy_returns) < n_days_needed:
        return {
            "slope_per_week": None,
            "t_stat": None,
            "decay_flag": False,
            "lookback_weeks": lookback_weeks,
            "insufficient_data": True,
        }

    # Align lengths
    n = min(len(returns_history), len(spy_returns))
    port_r = np.asarray(returns_history[-n:], dtype=float)
    spy_r = np.asarray(spy_returns[-n:], dtype=float)

    # Aggregate into weekly alpha: compound daily returns within each 5-day chunk
    weekly_alpha = []
    for i in range(lookback_weeks):
        start = n - (lookback_weeks - i) * 5
        end = start + 5
        if end > n:
            break
        port_week = float(np.prod(1.0 + port_r[start:end]) - 1.0)
        spy_week = float(np.prod(1.0 + spy_r[start:end]) - 1.0)
        weekly_alpha.append(port_week - spy_week)

    if len(weekly_alpha) < 3:
        return {
            "slope_per_week": None,
            "t_stat": None,
            "decay_flag": False,
            "lookback_weeks": lookback_weeks,
            "insufficient_data": True,
        }

    x = np.arange(len(weekly_alpha), dtype=float)
    y = np.array(weekly_alpha, dtype=float)

    # OLS fit
    x_mean, y_mean = x.mean(), y.mean()
    ss_xx = float(np.sum((x - x_mean) ** 2))
    ss_xy = float(np.sum((x - x_mean) * (y - y_mean)))

    if ss_xx == 0.0:
        return {
            "slope_per_week": 0.0,
            "t_stat": 0.0,
            "decay_flag": False,
            "lookback_weeks": lookback_weeks,
            "insufficient_data": False,
        }

    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    residuals = y - (slope * x + intercept)
    n_pts = len(x)
    dof = n_pts - 2
    if dof < 1:
        t_stat = 0.0
    else:
        mse = float(np.sum(residuals ** 2)) / dof
        se_slope = float(np.sqrt(mse / ss_xx)) if mse > 0 else 0.0
        t_stat = slope / se_slope if se_slope > 0 else 0.0

    # slope expressed as percentage points per week
    slope_pp = slope * 100.0

    decay_flag = bool(slope_pp < -0.5 and t_stat < -1.5)

    return {
        "slope_per_week": round(slope_pp, 4),
        "t_stat": round(t_stat, 4),
        "decay_flag": decay_flag,
        "lookback_weeks": lookback_weeks,
        "insufficient_data": False,
    }


# ---------------------------------------------------------------------------
# Regime drift detection
# ---------------------------------------------------------------------------

# Training data ranges (2014-2025, the ML model's training window).
# Hardcoded from historical observation; update quarterly via weight_optimizer.
TRAINING_MACRO_MIN = {
    "vix":     9.1,   # all-time VIX low ~9.1 (2017)
    "t10y3m": -1.67,  # deeply inverted 2022-2023
    "epu":    42.0,   # EPU daily trough ~42 (calm pre-Trump period)
    "hy":      2.47,  # HY OAS near-term low ~2.47% (2021)
}
TRAINING_MACRO_MAX = {
    "vix":    85.47,  # COVID peak ~82 (daily close), intraday ~85
    "t10y3m":  4.04,  # steepest pre-inversion in training window
    "epu":   600.0,   # trade-war / COVID EPU spike ~580-600
    "hy":     12.0,   # COVID HY OAS peak ~12%
}


def detect_regime_drift(
    current_macro: dict,
    training_macro_min: dict,
    training_macro_max: dict,
) -> dict:
    """
    Check whether any macro indicator is outside the range seen in training data.

    `current_macro` keys: 'vix', 't10y3m', 'epu', 'hy'
    Returns:
      drift_flag:       True if any indicator is outside training range
      out_of_range:     list of indicator names that are out of range
      current_values:   dict of current macro values (None if unavailable)
      training_ranges:  dict of {indicator: {min, max}}
    """
    out_of_range: list[str] = []
    for key in ("vix", "t10y3m", "epu", "hy"):
        val = current_macro.get(key)
        lo = training_macro_min.get(key)
        hi = training_macro_max.get(key)
        if val is None or lo is None or hi is None:
            continue
        if val < lo or val > hi:
            out_of_range.append(key)

    training_ranges = {
        k: {"min": training_macro_min.get(k), "max": training_macro_max.get(k)}
        for k in ("vix", "t10y3m", "epu", "hy")
    }

    return {
        "drift_flag": len(out_of_range) > 0,
        "out_of_range": out_of_range,
        "current_values": {k: current_macro.get(k) for k in ("vix", "t10y3m", "epu", "hy")},
        "training_ranges": training_ranges,
    }


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_strategy_health(
    asof_date: Optional[date] = None,
    use_cache: bool = True,
) -> dict:
    """
    Compute rolling 30d/90d Sharpe, drawdown from 90d peak, and per-ticker
    attribution vs SPY benchmark.

    Returns a dict with keys: status, sharpe_30d, sharpe_90d, drawdown_90d,
    spy_sharpe_30d, spy_sharpe_90d, contributors, top_positive, bottom_negative.
    """
    if use_cache and HEALTH_CACHE_FILE.exists():
        try:
            cached = json.loads(HEALTH_CACHE_FILE.read_text(encoding="utf-8"))
            if time.time() - cached.get("_computed_at", 0) < HEALTH_CACHE_TTL:
                return cached
        except Exception:
            pass

    result = _compute(asof_date or date.today())
    result["_computed_at"] = time.time()

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        HEALTH_CACHE_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    except Exception:
        pass

    return result


def _fetch_macro_current() -> dict:
    """
    Fetch current values for VIX, T10Y3M, EPU, and HY spread.
    Uses yfinance for VIX and existing FRED caches for the others.
    Returns a dict with keys 'vix', 't10y3m', 'epu', 'hy' (None on failure).
    """
    import yfinance as yf
    import requests

    result: dict = {"vix": None, "t10y3m": None, "epu": None, "hy": None}

    # VIX from yfinance
    try:
        vix_df = yf.download("^VIX", period="5d", progress=False, auto_adjust=True)
        if not vix_df.empty:
            close = vix_df["Close"]
            if hasattr(close, "squeeze"):
                close = close.squeeze()
            result["vix"] = round(float(close.dropna().iloc[-1]), 2)
    except Exception:
        pass

    # T10Y3M, EPU, HY from FRED cache (24h TTL maintained by market_health)
    fred_series = {"t10y3m": "T10Y3M", "epu": "USEPUINDXD", "hy": "BAMLH0A0HYM2"}
    for key, series_id in fred_series.items():
        cache_path = OUTPUT_DIR / f"fred_cache_{series_id}.parquet"
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                s = df.iloc[:, 0].dropna()
                if not s.empty:
                    result[key] = round(float(s.iloc[-1]), 4)
                    continue
            except Exception:
                pass
        # Fallback: lightweight FRED fetch
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            from io import StringIO
            raw = pd.read_csv(StringIO(resp.text))
            date_col = next((c for c in raw.columns if "date" in c.lower()), None)
            if date_col:
                raw[date_col] = pd.to_datetime(raw[date_col])
                raw = raw.set_index(date_col)
                raw = raw.replace(".", np.nan).apply(pd.to_numeric, errors="coerce").dropna()
                if not raw.empty:
                    result[key] = round(float(raw.iloc[-1, 0]), 4)
        except Exception:
            pass

    return result


def _compute(asof_date: date) -> dict:
    holdings = _load_holdings()
    if not holdings:
        return {"status": "UNAVAILABLE", "reason": "No active holdings in universe.yaml"}

    tickers = [t for t in holdings if t.isalpha() and len(t) <= 5]
    if not tickers:
        return {"status": "UNAVAILABLE", "reason": "No valid equity tickers in holdings"}

    all_tickers = tickers + ["SPY"]

    try:
        prices = _fetch_prices(all_tickers, lookback_days=100, asof_date=asof_date)
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": f"Price fetch failed: {exc}"}

    if prices.empty:
        return {"status": "UNAVAILABLE", "reason": "yfinance returned no data"}

    # Separate SPY
    spy_col = "SPY" if "SPY" in prices.columns else None
    spy_prices = prices[[spy_col]] if spy_col else pd.DataFrame()
    port_prices = prices[[c for c in prices.columns if c != "SPY"]]

    # Drop tickers with too many NaNs
    port_prices = port_prices.dropna(axis=1, thresh=20)
    if port_prices.empty:
        return {"status": "UNAVAILABLE", "reason": "No usable price data after NaN filter"}

    valid_tickers = list(port_prices.columns)
    weights = _portfolio_weights(holdings, valid_tickers)

    returns_all = port_prices.pct_change().dropna(how="all")

    # 30d window
    r30 = returns_all.tail(30)
    # 90d window
    r90 = returns_all.tail(90)

    def _port_returns(returns_df: pd.DataFrame) -> np.ndarray:
        if returns_df.empty:
            return np.array([])
        pr = pd.Series(0.0, index=returns_df.index)
        for t, w in weights.items():
            if t in returns_df.columns:
                pr += returns_df[t].fillna(0.0) * w
        return pr.dropna().values

    pr30 = _port_returns(r30)
    pr90 = _port_returns(r90)

    sharpe_30d = round(_sharpe(pr30), 3) if len(pr30) >= 5 else None
    sharpe_90d = round(_sharpe(pr90), 3) if len(pr90) >= 20 else None
    drawdown_90d = round(_drawdown_from_peak(pr90), 4) if len(pr90) >= 5 else None

    # SPY benchmarks + SPY daily returns for alpha decay
    spy_sharpe_30d = spy_sharpe_90d = None
    spy_arr90: np.ndarray = np.array([])
    if not spy_prices.empty:
        spy_ret = spy_prices.pct_change().dropna(how="all")
        spy_col_name = spy_prices.columns[0]
        if spy_col_name in spy_ret.columns:
            spy_arr30 = spy_ret[spy_col_name].tail(30).dropna().values
            spy_arr90 = spy_ret[spy_col_name].tail(90).dropna().values
            if len(spy_arr30) >= 5:
                spy_sharpe_30d = round(_sharpe(spy_arr30), 3)
            if len(spy_arr90) >= 20:
                spy_sharpe_90d = round(_sharpe(spy_arr90), 3)

    # Per-ticker 30d return + contribution
    contributors = []
    for t in valid_tickers:
        if t not in r30.columns:
            continue
        col = r30[t].dropna()
        if len(col) < 5:
            continue
        ret_30d = float((1 + col).prod() - 1)
        w = weights.get(t, 0.0)
        contributors.append({
            "ticker": t,
            "return_30d": round(ret_30d, 4),
            "weight": round(w, 4),
            "contribution": round(ret_30d * w, 5),
        })

    contributors.sort(key=lambda x: x["contribution"], reverse=True)
    top_positive = [c for c in contributors if c["return_30d"] > 0][:3]
    bottom_negative = [c for c in reversed(contributors) if c["return_30d"] < 0][:3]

    # Status badge based on 30d Sharpe
    if sharpe_30d is None:
        status = "UNAVAILABLE"
    elif sharpe_30d > 0.5:
        status = "GREEN"
    elif sharpe_30d >= 0:
        status = "YELLOW"
    else:
        status = "RED"

    # Alpha decay — use 90d portfolio returns vs SPY
    alpha_decay = compute_alpha_decay(pr90, spy_arr90, lookback_weeks=8)

    # Regime drift — fetch current macro + compare to training ranges
    current_macro = _fetch_macro_current()
    regime_drift = detect_regime_drift(current_macro, TRAINING_MACRO_MIN, TRAINING_MACRO_MAX)

    return {
        "status": status,
        "sharpe_30d": sharpe_30d,
        "sharpe_90d": sharpe_90d,
        "drawdown_90d": drawdown_90d,
        "spy_sharpe_30d": spy_sharpe_30d,
        "spy_sharpe_90d": spy_sharpe_90d,
        "contributors": contributors,
        "top_positive": top_positive,
        "bottom_negative": bottom_negative,
        "alpha_decay": alpha_decay,
        "regime_drift": regime_drift,
        "n_holdings": len(valid_tickers),
        "n_days_30d": len(pr30),
        "n_days_90d": len(pr90),
    }
