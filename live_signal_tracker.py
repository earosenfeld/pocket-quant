"""
Live signal tracker — measures whether BUY signals from signals_*.json
actually produced positive forward returns.

Metrics computed per full scan:
  - live_buy_hit_rate_20d: % of BUY signals where 20d forward return > 0
  - live_ic_20d: Pearson correlation of confidence_pct vs 20d forward return
  - avg_return_5d / avg_return_20d: mean forward returns across all signals
  - calibration: confidence bucket → actual hit rate
  - per_ticker: per-ticker hit rate + avg return

Output: output/live_signal_performance.json
"""

import json
import math
import pathlib
import statistics
from datetime import date, timedelta, datetime
from typing import Optional

import yfinance as yf

OUTPUT_DIR = pathlib.Path("output")
SIGNALS_GLOB = "signals_*.json"

CALIBRATION_BUCKETS = [
    (0,   50,  "0-50%"),
    (50,  60,  "50-60%"),
    (60,  70,  "60-70%"),
    (70,  80,  "70-80%"),
    (80,  101, "80%+"),
]

MIN_SIGNALS_FOR_IC = 5


def _load_all_buy_signals() -> list[dict]:
    """Return list of {date, ticker, confidence_pct} for every BUY signal."""
    records: list[dict] = []
    for path in sorted(OUTPUT_DIR.glob(SIGNALS_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        sig_date = data.get("date", "")
        for sig in data.get("signals", []):
            if sig.get("signal") == "BUY":
                records.append({
                    "date": sig_date,
                    "ticker": sig.get("ticker", ""),
                    "confidence_pct": sig.get("confidence_pct"),
                })
    return records


def _fetch_forward_return(
    ticker: str,
    signal_date: str,
    horizon_days: int,
    _yf_download=None,
) -> Optional[float]:
    """
    Fetch the `horizon_days`-calendar-day forward return for ticker starting
    on signal_date.  Uses yfinance daily close.  Returns None if insufficient
    data.

    `_yf_download` injectable for tests.
    """
    try:
        start = date.fromisoformat(signal_date)
    except ValueError:
        return None

    from ticker_utils import is_tradeable_symbol
    if not is_tradeable_symbol(ticker):
        return None

    end = start + timedelta(days=horizon_days + 14)  # buffer for weekends/holidays
    download = _yf_download if _yf_download is not None else yf.download

    df = download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if df is None or df.empty:
        return None

    closes = df["Close"]
    if hasattr(closes, "squeeze"):
        closes = closes.squeeze()

    closes = closes.dropna()
    if len(closes) < 2:
        return None

    # First available close on or after signal_date = entry price
    entry_price = float(closes.iloc[0])
    if entry_price == 0:
        return None

    # Collect trading days; advance until we have ~horizon_days calendar days
    target_date = start + timedelta(days=horizon_days)
    # Find the last row whose index date <= target_date + 5 trading-day buffer
    valid = closes[closes.index.date <= target_date + timedelta(days=7)]
    if valid.empty or len(valid) < 2:
        # Future date — not yet measurable
        return None

    exit_price = float(valid.iloc[-1])
    return (exit_price - entry_price) / entry_price


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    n = len(xs)
    if n < MIN_SIGNALS_FOR_IC:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return num / (sx * sy)


def compute_signal_performance(
    signals: Optional[list[dict]] = None,
    _yf_download=None,
) -> dict:
    """
    Core computation.  Pass `signals` list directly for tests, else loads from
    output/signals_*.json.  Pass `_yf_download` to inject mock price data.
    """
    if signals is None:
        signals = _load_all_buy_signals()

    results: list[dict] = []
    today = date.today()

    for sig in signals:
        ticker = sig.get("ticker", "")
        sig_date = sig.get("date", "")
        conf = sig.get("confidence_pct")
        if not ticker or not sig_date:
            continue

        try:
            d = date.fromisoformat(sig_date)
        except ValueError:
            continue

        r5 = None
        r20 = None

        # 5d measurable if signal was >=7 calendar days ago
        if (today - d).days >= 7:
            r5 = _fetch_forward_return(ticker, sig_date, 5, _yf_download)

        # 20d measurable if signal was >=28 calendar days ago
        if (today - d).days >= 28:
            r20 = _fetch_forward_return(ticker, sig_date, 20, _yf_download)

        results.append({
            "date": sig_date,
            "ticker": ticker,
            "confidence_pct": conf,
            "return_5d": r5,
            "return_20d": r20,
        })

    # --- aggregate stats over signals with measured 20d return ---
    measured_20d = [r for r in results if r["return_20d"] is not None]
    measured_5d  = [r for r in results if r["return_5d"]  is not None]

    def _safe_mean(vals):
        return statistics.mean(vals) if vals else None

    avg_20d = _safe_mean([r["return_20d"] for r in measured_20d])
    avg_5d  = _safe_mean([r["return_5d"]  for r in measured_5d])

    hit_rate_20d = None
    if measured_20d:
        n_pos = sum(1 for r in measured_20d if r["return_20d"] > 0)
        hit_rate_20d = n_pos / len(measured_20d) * 100

    hit_rate_5d = None
    if measured_5d:
        n_pos5 = sum(1 for r in measured_5d if r["return_5d"] > 0)
        hit_rate_5d = n_pos5 / len(measured_5d) * 100

    def _calibration_from(pool: list[dict], ret_key: str) -> list[dict]:
        cal = []
        for lo, hi, label in CALIBRATION_BUCKETS:
            bucket = [
                r for r in pool
                if r.get("confidence_pct") is not None and lo <= r["confidence_pct"] < hi
            ]
            if bucket:
                hr = sum(1 for r in bucket if r[ret_key] > 0) / len(bucket) * 100
                avg_ret = _safe_mean([r[ret_key] for r in bucket])
                cal.append({
                    "bucket": label,
                    "n": len(bucket),
                    "hit_rate_pct": round(hr, 1),
                    "avg_return_pct": round((avg_ret or 0) * 100, 2),
                })
            else:
                cal.append({"bucket": label, "n": 0, "hit_rate_pct": None, "avg_return_pct": None})
        return cal

    def _per_ticker_from(pool: list[dict], ret_key: str) -> list[dict]:
        tm: dict[str, list] = {}
        for r in pool:
            tm.setdefault(r["ticker"], []).append(r[ret_key])
        rows = []
        for ticker, rets in sorted(tm.items()):
            rows.append({
                "ticker": ticker,
                "n_signals": len(rets),
                "hit_rate_pct": round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1),
                "avg_return_pct": round(statistics.mean(rets) * 100, 2),
            })
        rows.sort(key=lambda x: -(x["avg_return_pct"] or 0))
        return rows

    # IC (confidence_pct vs 20d return) — only where both non-None
    ic_pairs = [
        (r["confidence_pct"], r["return_20d"])
        for r in measured_20d
        if r["confidence_pct"] is not None
    ]
    ic_20d = _pearson([p[0] for p in ic_pairs], [p[1] for p in ic_pairs]) if ic_pairs else None

    ic_pairs_5d = [
        (r["confidence_pct"], r["return_5d"])
        for r in measured_5d
        if r["confidence_pct"] is not None
    ]
    ic_5d = _pearson([p[0] for p in ic_pairs_5d], [p[1] for p in ic_pairs_5d]) if ic_pairs_5d else None

    calibration    = _calibration_from(measured_20d, "return_20d")
    calibration_5d = _calibration_from(measured_5d,  "return_5d")
    per_ticker     = _per_ticker_from(measured_20d,   "return_20d")
    per_ticker_5d  = _per_ticker_from(measured_5d,    "return_5d")

    return {
        "generated": datetime.utcnow().isoformat() + "Z",
        "total_buy_signals": len(results),
        "signals_with_20d_return": len(measured_20d),
        "signals_with_5d_return": len(measured_5d),
        "live_buy_hit_rate_20d": round(hit_rate_20d, 1) if hit_rate_20d is not None else None,
        "live_buy_hit_rate_5d": round(hit_rate_5d, 1) if hit_rate_5d is not None else None,
        "avg_return_20d_pct": round(avg_20d * 100, 2) if avg_20d is not None else None,
        "avg_return_5d_pct": round(avg_5d * 100, 2) if avg_5d is not None else None,
        "live_ic_20d": round(ic_20d, 4) if ic_20d is not None else None,
        "live_ic_5d": round(ic_5d, 4) if ic_5d is not None else None,
        "calibration": calibration,
        "calibration_5d": calibration_5d,
        "per_ticker": per_ticker,
        "per_ticker_5d": per_ticker_5d,
        "raw_signals": results,
    }


def _load_all_attributed_signals() -> list[dict]:
    """Return all BUY/SELL/SELL_REVIEW signals for attribution performance computation."""
    records: list[dict] = []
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
            records.append({
                "date": sig_date,
                "ticker": sig.get("ticker", ""),
                "signal": signal_type,
                "confidence_pct": sig.get("confidence_pct"),
                "inst_score": sig.get("inst_score", 0.0),
                "composite_score": sig.get("composite_score", 50.0),
                "trailing_stop_status": sig.get("trailing_stop_status"),
                "attribution": sig.get("attribution"),
            })
    return records


def compute_attribution_performance(
    signals: Optional[list[dict]] = None,
    _yf_download=None,
) -> dict:
    """
    Compute per-layer hit rates from all historical BUY/SELL signals.

    For SELL layers: hit = 5d/20d forward return < 0  (SELL was correct)
    For BUY layers:  hit = 5d/20d forward return > 0  (BUY was correct)

    Attribution is derived from the stored attribution field when present;
    for signals without it (pre-attribution-feature), it is re-derived from
    the raw signal fields.
    """
    from signal_attribution import attribute_sell, attribute_buy

    if signals is None:
        signals = _load_all_attributed_signals()

    today = date.today()

    sell_layers = ["ml_sell", "trailing_stop_triggered", "inst_exit", "composite_below_40"]
    buy_layers = ["inst_score_passed", "ml_supported", "composite_above_50"]

    sell_returns: dict[str, dict[str, list]] = {l: {"5d": [], "20d": []} for l in sell_layers}
    buy_returns: dict[str, dict[str, list]] = {l: {"5d": [], "20d": []} for l in buy_layers}

    for sig in signals:
        ticker = sig.get("ticker", "")
        sig_date = sig.get("date", "")
        signal_type = sig.get("signal", "")
        if not ticker or not sig_date:
            continue

        attr = sig.get("attribution")
        if attr is None:
            if signal_type in ("SELL", "SELL_REVIEW"):
                attr = attribute_sell(sig)
            elif signal_type == "BUY":
                attr = attribute_buy(sig)
            else:
                continue

        try:
            d = date.fromisoformat(sig_date)
        except ValueError:
            continue

        r5 = None
        r20 = None
        if (today - d).days >= 7:
            r5 = _fetch_forward_return(ticker, sig_date, 5, _yf_download)
        if (today - d).days >= 28:
            r20 = _fetch_forward_return(ticker, sig_date, 20, _yf_download)

        if signal_type in ("SELL", "SELL_REVIEW"):
            for layer in sell_layers:
                if attr.get(layer):
                    if r5 is not None:
                        sell_returns[layer]["5d"].append(r5)
                    if r20 is not None:
                        sell_returns[layer]["20d"].append(r20)
        elif signal_type == "BUY":
            for layer in buy_layers:
                if attr.get(layer):
                    if r5 is not None:
                        buy_returns[layer]["5d"].append(r5)
                    if r20 is not None:
                        buy_returns[layer]["20d"].append(r20)

    def _layer_stats(returns: list, is_sell: bool) -> dict:
        n = len(returns)
        if n == 0:
            return {"n": 0, "hit_rate_pct": None, "avg_return_pct": None}
        hits = sum(1 for r in returns if (r < 0 if is_sell else r > 0))
        return {
            "n": n,
            "hit_rate_pct": round(hits / n * 100, 1),
            "avg_return_pct": round(statistics.mean(returns) * 100, 2),
        }

    result: dict = {
        "generated": datetime.utcnow().isoformat() + "Z",
        "sell_layers": {},
        "buy_layers": {},
    }
    for layer in sell_layers:
        result["sell_layers"][layer] = {
            "5d": _layer_stats(sell_returns[layer]["5d"], is_sell=True),
            "20d": _layer_stats(sell_returns[layer]["20d"], is_sell=True),
        }
    for layer in buy_layers:
        result["buy_layers"][layer] = {
            "5d": _layer_stats(buy_returns[layer]["5d"], is_sell=False),
            "20d": _layer_stats(buy_returns[layer]["20d"], is_sell=False),
        }
    return result


def run_tracker(_yf_download=None) -> dict:
    """Compute performance and write output/live_signal_performance.json."""
    perf = compute_signal_performance(_yf_download=_yf_download)
    out_path = OUTPUT_DIR / "live_signal_performance.json"
    out_path.write_text(json.dumps(perf, indent=2), encoding="utf-8")

    # Also compute per-layer attribution performance (non-fatal)
    try:
        attr_perf = compute_attribution_performance(_yf_download=_yf_download)
        attr_path = OUTPUT_DIR / "signal_attribution_perf.json"
        attr_path.write_text(json.dumps(attr_perf, indent=2), encoding="utf-8")
    except Exception:
        pass

    return perf


if __name__ == "__main__":
    import sys
    print("Computing live signal performance…")
    result = run_tracker()
    n = result["signals_with_20d_return"]
    hr = result["live_buy_hit_rate_20d"]
    ic = result["live_ic_20d"]
    print(f"  Signals with 20d return: {n}")
    print(f"  BUY hit rate (20d>0): {hr}%" if hr is not None else "  BUY hit rate: insufficient data")
    print(f"  IC (conf vs 20d ret): {ic}" if ic is not None else "  IC: insufficient data")
    print(f"  Wrote output/live_signal_performance.json")
    sys.exit(0)
