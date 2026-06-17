# -*- coding: utf-8 -*-
"""
Per-regime and per-signal-layer P&L attribution.

Shows WHERE profit comes from and WHERE it leaks, so experiments can target
the weakest spots specifically.

Functions:
  regime_attribution(signals_with_returns, spy_history)
      → {regime: {n, hit_rate, avg_return, total_pnl_contribution_pct}}

  layer_attribution(signals_with_returns)
      → {layer: {n, hit_rate, avg_return, total_pnl_contribution_pct}}

  regime_x_layer_matrix(signals_with_returns)
      → pd.DataFrame (regimes × layers, cells = hit_rate_pct)

  compute_attribution_summary()
      → writes output/performance_attribution.json and returns the dict
"""

import json
import logging
import pathlib
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

OUTPUT_DIR = pathlib.Path("output")
SIGNALS_GLOB = "signals_*.json"

logger = logging.getLogger(__name__)

ALL_REGIMES = [
    "BULL_CALM",
    "BULL_VOLATILE",
    "BEAR_GRINDING",
    "BEAR_CRISIS",
    "NEUTRAL",
    "INSUFFICIENT_DATA",
]

BUY_LAYERS = ["inst_score", "ml_supported", "composite_above_50", "none"]
SELL_LAYERS = ["trailing_stop", "inst_exit", "composite_below_40", "ml_sell", "none"]


# ── internal helpers ──────────────────────────────────────────────────────────

def _pick_return(sig: dict) -> Optional[float]:
    """Prefer 5d return; fall back to 20d when available."""
    r5 = sig.get("return_5d")
    if r5 is not None:
        return r5
    return sig.get("return_20d")


def _hit(sig: dict, is_sell: bool) -> Optional[bool]:
    """True when the signal was correct (return in the expected direction)."""
    ret = _pick_return(sig)
    if ret is None:
        return None
    return ret < 0 if is_sell else ret > 0


def _pnl_contribution_pcts(groups: dict) -> dict:
    """
    For each group compute total_pnl_contribution_pct.
    total P&L = sum of all signed returns across all groups.
    Contribution = group_sum / |total| × 100, signed.
    """
    all_returns = []
    for stats in groups.values():
        all_returns.extend(stats.get("_raw_returns", []))

    total = sum(all_returns)
    if total == 0.0:
        for stats in groups.values():
            stats["total_pnl_contribution_pct"] = 0.0
    else:
        for stats in groups.values():
            grp_sum = sum(stats.get("_raw_returns", []))
            stats["total_pnl_contribution_pct"] = round(grp_sum / abs(total) * 100, 2)

    for stats in groups.values():
        stats.pop("_raw_returns", None)

    return groups


def _classify_regime_for_date(
    date_str: str,
    spy_history: dict,
    lookback_days: int = 63,
) -> str:
    """
    Classify the SPY regime as of date_str using a rolling lookback window.
    spy_history keys: spy_returns (pd.Series), vix_history (pd.Series), yc_history (pd.Series).
    """
    from clustering import classify_regime

    spy_returns: pd.Series = spy_history.get("spy_returns", pd.Series(dtype=float))
    vix_history: pd.Series = spy_history.get("vix_history", pd.Series(dtype=float))
    yc_history: pd.Series = spy_history.get("yc_history", pd.Series(dtype=float))

    if spy_returns.empty:
        return "INSUFFICIENT_DATA"

    try:
        target_date = pd.Timestamp(date_str)
    except Exception:
        return "INSUFFICIENT_DATA"

    # Slice to everything on or before the signal date
    spy_slice = spy_returns[spy_returns.index <= target_date]
    vix_slice = vix_history[vix_history.index <= target_date] if not vix_history.empty else pd.Series(dtype=float)
    yc_slice = yc_history[yc_history.index <= target_date] if not yc_history.empty else pd.Series(dtype=float)

    return classify_regime(spy_slice, vix_slice, yc_slice, lookback_days)


# ── public API ────────────────────────────────────────────────────────────────

def regime_attribution(
    signals_with_returns: list[dict],
    spy_history: dict,
) -> dict:
    """
    Group BUY signals by market regime at signal_date and compute performance.

    Args:
        signals_with_returns: List of signal dicts, each with at minimum:
            date, ticker, signal (BUY|SELL|SELL_REVIEW), return_5d, return_20d.
        spy_history: Dict with pd.Series keyed by spy_returns, vix_history, yc_history.

    Returns:
        {regime: {n, hit_rate, avg_return_pct, total_pnl_contribution_pct}}
    """
    groups: dict[str, dict] = {}

    for sig in signals_with_returns:
        if sig.get("signal") != "BUY":
            continue
        ret = _pick_return(sig)
        if ret is None:
            continue

        regime = _classify_regime_for_date(sig.get("date", ""), spy_history)
        if regime not in groups:
            groups[regime] = {
                "n": 0,
                "hits": 0,
                "_raw_returns": [],
            }
        groups[regime]["n"] += 1
        groups[regime]["_raw_returns"].append(ret)
        if ret > 0:
            groups[regime]["hits"] += 1

    result: dict[str, dict] = {}
    for regime, stats in groups.items():
        n = stats["n"]
        hits = stats["hits"]
        raw = stats["_raw_returns"]
        result[regime] = {
            "n": n,
            "hit_rate": round(hits / n, 4) if n > 0 else 0.0,
            "avg_return_pct": round(sum(raw) / n * 100, 2) if n > 0 else 0.0,
            "_raw_returns": raw,
        }

    _pnl_contribution_pcts(result)
    return result


def layer_attribution(signals_with_returns: list[dict]) -> dict:
    """
    Group BUY signals by primary_driver layer and compute performance.

    primary_driver is re-derived via signal_attribution.attribute_buy when
    the attribution field is absent from the signal dict.

    Returns:
        {layer: {n, hit_rate, avg_return_pct, total_pnl_contribution_pct}}
    """
    from signal_attribution import attribute_buy

    groups: dict[str, dict] = {}

    for sig in signals_with_returns:
        if sig.get("signal") != "BUY":
            continue
        ret = _pick_return(sig)
        if ret is None:
            continue

        attr = sig.get("attribution")
        if isinstance(attr, dict):
            driver = attr.get("primary_driver", "none")
        else:
            derived = attribute_buy(sig)
            driver = derived.get("primary_driver", "none")

        if driver not in groups:
            groups[driver] = {
                "n": 0,
                "hits": 0,
                "_raw_returns": [],
            }
        groups[driver]["n"] += 1
        groups[driver]["_raw_returns"].append(ret)
        if ret > 0:
            groups[driver]["hits"] += 1

    result: dict[str, dict] = {}
    for driver, stats in groups.items():
        n = stats["n"]
        hits = stats["hits"]
        raw = stats["_raw_returns"]
        result[driver] = {
            "n": n,
            "hit_rate": round(hits / n, 4) if n > 0 else 0.0,
            "avg_return_pct": round(sum(raw) / n * 100, 2) if n > 0 else 0.0,
            "_raw_returns": raw,
        }

    _pnl_contribution_pcts(result)
    return result


def regime_x_layer_matrix(signals_with_returns: list[dict], spy_history: Optional[dict] = None) -> pd.DataFrame:
    """
    Cross-tabulate regime × layer with hit rate as cells.

    Args:
        signals_with_returns: Same format as regime_attribution.
        spy_history: dict with spy_returns/vix_history/yc_history pd.Series.
                     When None, returns empty DataFrame (no network call).

    Returns:
        DataFrame — rows = regimes, columns = layer names, cells = hit_rate_pct or NaN.
    """
    from signal_attribution import attribute_buy

    if not signals_with_returns:
        return pd.DataFrame()

    if spy_history is None:
        spy_history = {}

    cells: dict = {}  # (regime, layer) → [returns]

    for sig in signals_with_returns:
        if sig.get("signal") != "BUY":
            continue
        ret = _pick_return(sig)
        if ret is None:
            continue

        regime = _classify_regime_for_date(sig.get("date", ""), spy_history)

        attr = sig.get("attribution")
        if isinstance(attr, dict):
            driver = attr.get("primary_driver", "none")
        else:
            derived = attribute_buy(sig)
            driver = derived.get("primary_driver", "none")

        key = (regime, driver)
        if key not in cells:
            cells[key] = []
        cells[key].append(ret)

    if not cells:
        return pd.DataFrame()

    regimes = sorted({k[0] for k in cells})
    layers = sorted({k[1] for k in cells})

    data = {}
    for layer in layers:
        col = []
        for regime in regimes:
            rets = cells.get((regime, layer), [])
            if rets:
                hit_rate_pct = sum(1 for r in rets if r > 0) / len(rets) * 100
                col.append(round(hit_rate_pct, 1))
            else:
                col.append(None)
        data[layer] = col

    df = pd.DataFrame(data, index=regimes)
    df.index.name = "Regime"
    return df


# ── data loading ──────────────────────────────────────────────────────────────

def _load_full_signals_with_returns() -> list[dict]:
    """
    Merge all signals_*.json with returns from live_signal_performance.json.
    Returns list of dicts with: date, ticker, signal, return_5d, return_20d,
    confidence_pct, inst_score, composite_score, trailing_stop_status, attribution.
    """
    returns_map: dict[tuple, dict] = {}
    perf_path = OUTPUT_DIR / "live_signal_performance.json"
    if perf_path.exists():
        try:
            perf = json.loads(perf_path.read_text(encoding="utf-8"))
            for rs in perf.get("raw_signals", []):
                key = (rs.get("date", ""), rs.get("ticker", ""))
                if key not in returns_map:
                    returns_map[key] = {
                        "return_5d": rs.get("return_5d"),
                        "return_20d": rs.get("return_20d"),
                    }
        except Exception:
            pass

    records = []
    for path in sorted(OUTPUT_DIR.glob(SIGNALS_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        sig_date = data.get("date", "")
        for sig in data.get("signals", []):
            signal_type = sig.get("signal", "")
            if signal_type not in ("BUY", "SELL", "SELL_REVIEW"):
                continue
            key = (sig_date, sig.get("ticker", ""))
            ret = returns_map.get(key, {"return_5d": None, "return_20d": None})
            records.append({
                "date": sig_date,
                "ticker": sig.get("ticker", ""),
                "signal": signal_type,
                "confidence_pct": sig.get("confidence_pct"),
                "inst_score": sig.get("inst_score", 0.0),
                "composite_score": sig.get("composite_score", 50.0),
                "trailing_stop_status": sig.get("trailing_stop_status"),
                "attribution": sig.get("attribution"),
                "return_5d": ret.get("return_5d"),
                "return_20d": ret.get("return_20d"),
            })
    return records


def _fetch_spy_history() -> dict:
    """Fetch SPY, VIX, T10Y3M history for regime classification. Returns dict of pd.Series."""
    try:
        import yfinance as yf
        spy_raw = yf.download("SPY", period="3y", progress=False, auto_adjust=True)
        if spy_raw.empty:
            return {}
        spy_close = spy_raw["Close"].squeeze().dropna()
        spy_returns = spy_close.pct_change().dropna()

        vix_raw = yf.download("^VIX", period="3y", progress=False, auto_adjust=True)
        vix_series = vix_raw["Close"].squeeze().dropna() if not vix_raw.empty else pd.Series(dtype=float)

        from clustering import _load_yield_curve_series
        yc_series = _load_yield_curve_series()

        # Align all series to trading-day index
        if not vix_series.empty:
            vix_aligned = vix_series.reindex(spy_returns.index).ffill().bfill()
        else:
            vix_aligned = vix_series

        if not yc_series.empty:
            yc_aligned = yc_series.reindex(spy_returns.index).ffill().bfill()
        else:
            yc_aligned = yc_series

        return {
            "spy_returns": spy_returns,
            "vix_history": vix_aligned,
            "yc_history": yc_aligned,
        }
    except Exception as e:
        logger.warning("Could not fetch SPY history for regime classification: %s", e)
        return {}


# ── summary entry point ───────────────────────────────────────────────────────

def compute_attribution_summary(
    output_path: str = "output/performance_attribution.json",
) -> dict:
    """
    Run all attribution analyses and write results to output/performance_attribution.json.

    Includes:
      - regime_breakdown: per-regime hit rate / avg return / P&L contribution
      - layer_breakdown: per-layer same
      - regime_x_layer: cross-tab (serialized as nested dict)
      - alpha_decay_flag: from strategy_health.json
      - calibration_status: UNCALIBRATED / CALIBRATED based on signal count
      - generated_at: ISO timestamp
    """
    signals = _load_full_signals_with_returns()
    spy_history = _fetch_spy_history()

    regime_breakdown = regime_attribution(signals, spy_history)
    layer_breakdown = layer_attribution(signals)
    matrix_df = regime_x_layer_matrix(signals, spy_history)

    # Serialize matrix to nested dict for JSON
    matrix_dict: dict = {}
    if not matrix_df.empty:
        for regime_label in matrix_df.index:
            matrix_dict[str(regime_label)] = {}
            for layer_label in matrix_df.columns:
                val = matrix_df.loc[regime_label, layer_label]
                matrix_dict[str(regime_label)][str(layer_label)] = (
                    None if (val is None or (isinstance(val, float) and pd.isna(val))) else val
                )

    # Alpha decay + regime drift flags from strategy_health.json
    alpha_decay_flag = False
    regime_drift_flag = False
    sh_path = OUTPUT_DIR / "strategy_health.json"
    if sh_path.exists():
        try:
            sh = json.loads(sh_path.read_text(encoding="utf-8"))
            alpha_decay_flag = sh.get("alpha_decay", {}).get("decay_flag", False)
            regime_drift_flag = sh.get("regime_drift", {}).get("drift_flag", False)
        except Exception:
            pass

    # Calibration status from live signal count
    n_signals_with_returns = sum(1 for s in signals if _pick_return(s) is not None and s.get("signal") == "BUY")
    calibration_status = "CALIBRATED" if n_signals_with_returns >= 100 else f"UNCALIBRATED (n={n_signals_with_returns})"

    # Derive takeaway lines
    best_regime = max(regime_breakdown, key=lambda r: regime_breakdown[r]["hit_rate"], default=None)
    worst_layer = min(layer_breakdown, key=lambda l: layer_breakdown[l]["hit_rate"], default=None)

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_buy_signals_total": sum(1 for s in signals if s.get("signal") == "BUY"),
        "n_buy_signals_with_returns": n_signals_with_returns,
        "regime_breakdown": regime_breakdown,
        "layer_breakdown": layer_breakdown,
        "regime_x_layer": matrix_dict,
        "best_regime": best_regime,
        "worst_layer": worst_layer,
        "alpha_decay_flag": alpha_decay_flag,
        "regime_drift_flag": regime_drift_flag,
        "calibration_status": calibration_status,
    }

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Performance attribution written to %s", output_path)
    return result


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    result = compute_attribution_summary()
    best = result.get("best_regime")
    worst = result.get("worst_layer")
    print(f"  Best regime:  {best}")
    print(f"  Worst layer:  {worst}")
    print(f"  Calibration:  {result.get('calibration_status')}")
    print(f"  Alpha decay:  {result.get('alpha_decay_flag')}")
    print("  Wrote output/performance_attribution.json")
    sys.exit(0)
