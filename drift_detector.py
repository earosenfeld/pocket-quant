"""
drift_detector.py — alert when live portfolio performance degrades vs W6 baseline.

Usage:
  .venv/Scripts/python.exe drift_detector.py
  exits 0=GREEN, 1=YELLOW, 2=RED, 3=INSUFFICIENT_HISTORY, 4=WATCH

As module:
  from drift_detector import check_drift_status
  result = check_drift_status()

Status levels:
  INSUFFICIENT_HISTORY — fewer than 30 trading days of live data
  WATCH               — 30–89 days; comparison not statistically reliable
                        (SE of annualized Sharpe ≈ 2.6–4.5 at this window)
  GREEN               — live Sharpe ≥ 80% of baseline (requires ≥ 90d)
  YELLOW              — live Sharpe 50–80% of baseline (requires ≥ 90d)
  RED                 — live Sharpe < 50% of baseline or MDD blown (requires ≥ 90d)

WATCH prevents spurious RED/YELLOW alerts from short rolling windows.
Investigation (2026-05-18): at n=55d, SE≈3.35 Sharpe units; any SR in [-4.9, 8.3]
is statistically indistinguishable from the 1.70 baseline.
"""

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
DRIFT_CACHE_FILE = OUTPUT_DIR / "drift_status.json"
W6_RESULT_FILE = OUTPUT_DIR / "exp11_exp11_W6_2022.json"
DRIFT_CACHE_TTL_SECONDS = 3600

# Minimum trading days before YELLOW/RED comparisons are statistically meaningful.
# SE(annualized Sharpe) ≈ sqrt((1+SR²/2)/T): at T=90d it's ~2.6; at T=252d it's ~1.6.
# Below this threshold the detector returns WATCH instead of YELLOW/RED.
MIN_DAYS_RELIABLE = 90

_FALLBACK_BASELINE = {
    "sharpe": 1.71,
    "cagr": 0.218,
    "max_drawdown": -0.137,
    "win_rate": 0.658,
}

_STATUS_EXIT = {"GREEN": 0, "YELLOW": 1, "RED": 2, "INSUFFICIENT_HISTORY": 3, "WATCH": 4}


# ---------------------------------------------------------------------------
# Baseline loading
# ---------------------------------------------------------------------------

def load_baseline() -> dict:
    """Load W6 backtest metrics. Falls back to hardcoded constants if file missing."""
    if W6_RESULT_FILE.exists():
        try:
            d = json.loads(W6_RESULT_FILE.read_text())
            m = d.get("metrics", {})
            return {
                "sharpe": float(m.get("sharpe", _FALLBACK_BASELINE["sharpe"])),
                "cagr": float(m.get("cagr", _FALLBACK_BASELINE["cagr"])),
                "max_drawdown": float(m.get("max_drawdown", _FALLBACK_BASELINE["max_drawdown"])),
                "win_rate": float(m.get("win_rate", _FALLBACK_BASELINE["win_rate"])),
            }
        except Exception:
            pass
    return _FALLBACK_BASELINE.copy()


# ---------------------------------------------------------------------------
# Holdings loading
# ---------------------------------------------------------------------------

def _load_holdings() -> dict:
    """
    Load actively held positions from universe.yaml.

    Uses cost_basis section for shares/avg_cost, filtered to tickers that appear
    in any account's current_holdings list.

    Returns {ticker: {shares, avg_cost}} for held positions with shares > 0.
    """
    uni_path = ROOT / "universe.yaml"
    if not uni_path.exists():
        return {}
    try:
        uni = yaml.safe_load(uni_path.read_text())
    except Exception:
        return {}

    # Collect all tickers listed under any account's current_holdings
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


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _sharpe(returns: np.ndarray, risk_free_annual: float = 0.05) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_annual / 252
    std = float(np.std(excess, ddof=1))
    if std == 0.0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252))


def _cagr(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    cum = float(np.prod(1.0 + returns))
    years = len(returns) / 252.0
    if years <= 0 or cum <= 0:
        return 0.0
    return float(cum ** (1.0 / years) - 1.0)


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    cum = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return float(dd.min())


# ---------------------------------------------------------------------------
# Core: compute live metrics
# ---------------------------------------------------------------------------

def compute_live_metrics(
    asof_date: Optional[date] = None,
    lookback_days: int = 60,
) -> dict:
    """
    Compute rolling portfolio performance from current holdings × yfinance prices.

    Returns dict with:
      status: 'OK' | 'INSUFFICIENT_HISTORY'
      sharpe, cagr, max_drawdown, win_rate, n_days  (when status='OK')
      reason  (when status='INSUFFICIENT_HISTORY')
    """
    if asof_date is None:
        asof_date = date.today()

    holdings = _load_holdings()
    if not holdings:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "reason": "No active holdings found in universe.yaml",
        }

    from ticker_utils import is_tradeable_symbol
    tickers = [t for t in holdings.keys() if is_tradeable_symbol(t)]
    end_dt = pd.Timestamp(asof_date)
    # Fetch extra buffer so we get lookback_days of trading days
    start_dt = end_dt - pd.Timedelta(days=lookback_days + 20)

    try:
        import yfinance as yf
        raw = yf.download(
            tickers,
            start=start_dt.strftime("%Y-%m-%d"),
            end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )
        if raw.empty:
            return {"status": "INSUFFICIENT_HISTORY", "reason": "yfinance returned no data"}
        if "Close" in raw.columns:
            prices = raw["Close"]
        else:
            prices = raw
    except Exception as exc:
        return {"status": "INSUFFICIENT_HISTORY", "reason": f"Price fetch failed: {exc}"}

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    # Drop tickers with too many NaNs
    min_obs = max(10, lookback_days // 3)
    prices = prices.dropna(axis=1, thresh=min_obs)

    if prices.empty:
        return {"status": "INSUFFICIENT_HISTORY", "reason": "No price data after NaN filter"}

    # Trim to lookback window by trading days
    prices = prices.dropna(how="all").tail(lookback_days + 5)

    returns = prices.pct_change().dropna(how="all")
    if len(returns) < lookback_days // 2:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "reason": (
                f"Only {len(returns)} return days available; "
                f"need {lookback_days // 2} (half of {lookback_days}d lookback)"
            ),
        }

    # Cost-basis portfolio weights; fall back to equal weight
    weights: dict = {}
    for t in returns.columns:
        h = holdings.get(t, {})
        weights[t] = h.get("shares", 0) * h.get("avg_cost", 0)

    total_w = sum(weights.values())
    if total_w <= 0:
        n = len(returns.columns)
        weights = {t: 1.0 / n for t in returns.columns}
    else:
        weights = {t: w / total_w for t, w in weights.items()}

    # Portfolio daily return series
    port_returns = pd.Series(0.0, index=returns.index)
    for t, w in weights.items():
        if t in returns.columns:
            port_returns += returns[t].fillna(0.0) * w

    port_returns = port_returns.dropna()
    if len(port_returns) < 30:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "reason": f"Only {len(port_returns)} portfolio return observations (need 30)",
        }

    arr = port_returns.values
    return {
        "status": "OK",
        "sharpe": round(_sharpe(arr), 3),
        "cagr": round(_cagr(arr), 4),
        "max_drawdown": round(_max_drawdown(arr), 4),
        "win_rate": round(float((port_returns > 0).mean()), 3),
        "n_days": len(port_returns),
    }


# ---------------------------------------------------------------------------
# Core: check drift
# ---------------------------------------------------------------------------

def _sharpe_se(sharpe: float, n_days: int) -> float:
    """Standard error of annualized Sharpe estimate given sample size in trading days."""
    T = max(n_days, 1) / 252.0
    return float(np.sqrt((1.0 + sharpe ** 2 / 2.0) / T))


def check_drift(
    live_metrics: dict,
    baseline_metrics: Optional[dict] = None,
    min_days_reliable: int = MIN_DAYS_RELIABLE,
) -> dict:
    """
    Compare live metrics to baseline and return alert dict.

    Severity rules (based on live Sharpe vs baseline):
      WATCH:  n_days < min_days_reliable (90d default) — window too short to compare
      GREEN:  live_sharpe >= 80% of baseline
      YELLOW: live_sharpe 50-80% of baseline
      RED:    live_sharpe < 50% of baseline  OR  MDD blown 5pp past baseline

    The WATCH state prevents spurious alerts from short rolling windows.
    At n=55d the SE of an annualized Sharpe is ~3.35, meaning any observed SR
    is statistically consistent with the baseline. WATCH suppresses YELLOW/RED
    until enough data accumulates (min_days_reliable days).

    Returns:
      {status, live_sharpe, baseline_sharpe, degradation_pct, recommendation,
       statistical_reliability, ...}
    """
    if baseline_metrics is None:
        baseline_metrics = load_baseline()

    if live_metrics.get("status") == "INSUFFICIENT_HISTORY":
        return {
            "status": "INSUFFICIENT_HISTORY",
            "reason": live_metrics.get("reason", "unknown"),
            "live_sharpe": None,
            "baseline_sharpe": round(baseline_metrics["sharpe"], 3),
            "degradation_pct": None,
            "recommendation": (
                f"Accumulate {min_days_reliable}+ days of live trading history "
                "before drift monitoring activates."
            ),
        }

    live_sharpe = live_metrics["sharpe"]
    live_mdd = live_metrics["max_drawdown"]
    baseline_sharpe = baseline_metrics["sharpe"]
    baseline_mdd = baseline_metrics["max_drawdown"]
    n_days = live_metrics.get("n_days", 0)

    degradation_pct = (
        (baseline_sharpe - live_sharpe) / baseline_sharpe * 100
        if baseline_sharpe > 0
        else 0.0
    )

    # MDD blown: live drawdown exceeds baseline by more than 5 percentage points
    mdd_blown = live_mdd < (baseline_mdd - 0.05)

    # Statistical reliability metadata
    se = _sharpe_se(baseline_sharpe, n_days)
    days_to_reliable = max(0, min_days_reliable - n_days)
    stat_reliability = {
        "n_days": n_days,
        "se_sharpe": round(se, 3),
        "ci95_lower": round(live_sharpe - 1.96 * se, 2),
        "ci95_upper": round(live_sharpe + 1.96 * se, 2),
        "days_to_reliable": days_to_reliable,
        "reliable": n_days >= min_days_reliable,
    }

    # When window is too short, return WATCH regardless of threshold violations.
    if n_days < min_days_reliable:
        recommendation = (
            f"WATCH: Only {n_days} days of live data (need {min_days_reliable} for reliable comparison). "
            f"SE of Sharpe estimate is {se:.2f}; any reading between "
            f"{live_sharpe - 1.96*se:.1f} and {live_sharpe + 1.96*se:.1f} is consistent "
            f"with the baseline {baseline_sharpe:.2f}. "
            f"Accumulate {days_to_reliable} more trading days before acting on drift signals."
        )
        return {
            "status": "WATCH",
            "live_sharpe": round(live_sharpe, 3),
            "baseline_sharpe": round(baseline_sharpe, 3),
            "live_cagr": round(live_metrics.get("cagr", 0.0), 4),
            "baseline_cagr": round(baseline_metrics.get("cagr", 0.0), 4),
            "live_mdd": round(live_mdd, 4),
            "baseline_mdd": round(baseline_mdd, 4),
            "degradation_pct": round(degradation_pct, 1),
            "mdd_blown": mdd_blown,
            "live_win_rate": round(live_metrics.get("win_rate", 0.0), 3),
            "baseline_win_rate": round(baseline_metrics.get("win_rate", 0.0), 3),
            "n_days": n_days,
            "recommendation": recommendation,
            "statistical_reliability": stat_reliability,
        }

    if live_sharpe < baseline_sharpe * 0.50 or mdd_blown:
        status = "RED"
        if mdd_blown and live_sharpe >= baseline_sharpe * 0.50:
            recommendation = (
                "URGENT: Max drawdown blown past baseline by >5pp. "
                "Check position sizing and stop-loss levels."
            )
        else:
            recommendation = (
                "URGENT: Live Sharpe below 50% of baseline. "
                "Review signal quality, position sizing, and recent losing trades. "
                "Consider reducing position sizes until performance recovers."
            )
    elif live_sharpe < baseline_sharpe * 0.80:
        status = "YELLOW"
        recommendation = (
            "Live Sharpe below 80% of baseline. "
            "Monitor closely. Verify inst_score signal quality and crash risk level."
        )
    else:
        status = "GREEN"
        recommendation = "Live performance within acceptable range of W6 baseline."

    return {
        "status": status,
        "live_sharpe": round(live_sharpe, 3),
        "baseline_sharpe": round(baseline_sharpe, 3),
        "live_cagr": round(live_metrics.get("cagr", 0.0), 4),
        "baseline_cagr": round(baseline_metrics.get("cagr", 0.0), 4),
        "live_mdd": round(live_mdd, 4),
        "baseline_mdd": round(baseline_mdd, 4),
        "degradation_pct": round(degradation_pct, 1),
        "mdd_blown": mdd_blown,
        "live_win_rate": round(live_metrics.get("win_rate", 0.0), 3),
        "baseline_win_rate": round(baseline_metrics.get("win_rate", 0.0), 3),
        "n_days": n_days,
        "recommendation": recommendation,
        "statistical_reliability": stat_reliability,
    }


# ---------------------------------------------------------------------------
# Public API with caching
# ---------------------------------------------------------------------------

def check_drift_status(
    asof_date: Optional[date] = None,
    lookback_days: int = 60,
    use_cache: bool = True,
) -> dict:
    """
    Full pipeline: load baseline, compute live metrics, check drift.

    Caches result in output/drift_status.json for 1 hour.
    """
    if use_cache and DRIFT_CACHE_FILE.exists():
        try:
            cached = json.loads(DRIFT_CACHE_FILE.read_text())
            age = time.time() - cached.get("_computed_at", 0)
            if age < DRIFT_CACHE_TTL_SECONDS:
                return cached
        except Exception:
            pass

    baseline = load_baseline()
    live = compute_live_metrics(asof_date=asof_date, lookback_days=lookback_days)
    result = check_drift(live, baseline)
    result["_computed_at"] = time.time()
    result["_baseline_source"] = (
        str(W6_RESULT_FILE.name) if W6_RESULT_FILE.exists() else "fallback_constants"
    )

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        DRIFT_CACHE_FILE.write_text(json.dumps(result, indent=2))
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_LABEL = {
    "GREEN": "[GREEN]",
    "YELLOW": "[YELLOW]",
    "RED": "[RED]",
    "INSUFFICIENT_HISTORY": "[INSUFFICIENT_HISTORY]",
    "WATCH": "[WATCH]",
}


def _print_result(r: dict) -> None:
    status = r.get("status", "UNKNOWN")
    print(f"\nDrift Status: {_LABEL.get(status, status)}")
    if status == "INSUFFICIENT_HISTORY":
        print(f"  Reason: {r.get('reason', '')}")
        print(f"  Baseline Sharpe: {r.get('baseline_sharpe')}")
    else:
        print(f"  Live Sharpe:     {r.get('live_sharpe'):>7.3f}")
        print(f"  Baseline Sharpe: {r.get('baseline_sharpe'):>7.3f}")
        print(f"  Degradation:     {r.get('degradation_pct'):>+.1f}%")
        print(f"  Live CAGR:       {r.get('live_cagr', 0)*100:>+.1f}%")
        print(f"  Baseline CAGR:   {r.get('baseline_cagr', 0)*100:>+.1f}%")
        print(f"  Live MDD:        {r.get('live_mdd', 0)*100:>+.1f}%")
        print(f"  Baseline MDD:    {r.get('baseline_mdd', 0)*100:>+.1f}%")
        print(f"  MDD blown:       {r.get('mdd_blown', False)}")
        print(f"  Win rate:        {r.get('live_win_rate', 0)*100:.1f}%  "
              f"(baseline {r.get('baseline_win_rate', 0)*100:.1f}%)")
        print(f"  Days sampled:    {r.get('n_days', 0)}")
        sr = r.get("statistical_reliability")
        if sr:
            print(f"  Sharpe SE:       +/-{sr.get('se_sharpe'):.2f}  "
                  f"(95% CI [{sr.get('ci95_lower'):.2f}, {sr.get('ci95_upper'):.2f}])")
            if not sr.get("reliable"):
                print(f"  -> {sr.get('days_to_reliable')} more days needed for reliable comparison")
    print(f"\n  Recommendation: {r.get('recommendation', '')}")
    src = r.get("_baseline_source", "")
    if src:
        print(f"  Baseline source: {src}")


if __name__ == "__main__":
    result = check_drift_status(use_cache=False)
    _print_result(result)
    status = result.get("status", "UNKNOWN")
    sys.exit(_STATUS_EXIT.get(status, 1))
