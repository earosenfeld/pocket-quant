"""
Experiment 31: VIX term-structure as defensive signal.

Steps:
  1. Fetch ^VIX, ^VIX9D, ^VIX3M, ^VIX6M, SPY, SPXS daily close 2015-2025
  2. Compute curve metrics + find inversion events (VIX > VIX3M, >= 2 trading days)
  3. Forward return analysis: SPY returns 5/15/30/60d after inversion start vs baseline
  4. Backtest 3 variants on W2/W3/W6:
       A: production strategy as-is (run_strategy_backtest)
       B: replay trades, block BUYs for 10d after inversion start
       C: replay trades, block BUYs + 5% SPXS hedge during pause window
  5. Write output/exp31_findings.md + output/exp31_results.json

CONSTRAINTS: Does NOT modify strategy_backtest.py.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.WARNING)

from strategy_backtest import BacktestConfig, run_strategy_backtest

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH",
    "XOM", "WMT", "JNJ", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "LLY", "AVGO", "COST", "TMO", "MCD", "ACN", "DHR", "NEE", "IBM",
    "INTC", "PLTR", "POET", "SYRE", "NIO", "MELI", "BND", "EDV", "GLD", "TLT",
]

WINDOWS = [
    ("W2", "2017-01-01", "2020-01-01", "bull + Q4-2018 vol spike"),
    ("W3", "2019-01-01", "2022-01-01", "COVID crash + V-recovery"),
    ("W6", "2022-04-01", "2025-04-01", "rate shock + AI rally"),
]

PAUSE_DAYS = 10      # trading days after inversion start to suppress BUYs
MIN_INV_DAYS = 2     # minimum trading days for a sustained inversion
HEDGE_FRAC = 0.05    # fraction of portfolio allocated to SPXS in Variant C


# ─────────────────────────────────────────────────────────────────────
# Phase 1: Fetch data
# ─────────────────────────────────────────────────────────────────────

def _normalize_series(s: pd.Series) -> pd.Series:
    """Strip timezone, normalize to date."""
    idx = s.index
    if hasattr(idx, "tz") and idx.tz is not None:
        idx = idx.tz_localize(None)
    s = s.copy()
    s.index = pd.to_datetime(idx).normalize()
    return s


def fetch_vix_panel(start: str = "2015-01-01", end: str = "2026-01-01") -> pd.DataFrame:
    symbols = {
        "VIX":   "^VIX",
        "VIX9D": "^VIX9D",
        "VIX3M": "^VIX3M",
        "VIX6M": "^VIX6M",
        "SPY":   "SPY",
        "SPXS":  "SPXS",
    }
    series = {}
    for name, sym in symbols.items():
        try:
            raw = yf.download(sym, start=start, end=end, progress=False, auto_adjust=True)
            if raw.empty:
                print(f"[WARN] {sym}: empty")
                continue
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = _normalize_series(close.rename(name))
            series[name] = close
            print(f"[OK] {name} ({sym}): {len(close)} days, "
                  f"{close.index[0].date()} to {close.index[-1].date()}")
        except Exception as exc:
            print(f"[WARN] {sym}: {exc}")

    df = pd.DataFrame(series)
    df = df.dropna(subset=["VIX", "SPY"])
    print(f"[VIX PANEL] {len(df)} trading days (VIX+SPY required)")
    return df


def fetch_price_panel(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch close prices for universe tickers over a window (for replay)."""
    frames = {}
    for t in tickers:
        try:
            raw = yf.download(t, start=start, end=end, progress=False, auto_adjust=True)
            if raw.empty:
                continue
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = _normalize_series(close.rename(t))
            frames[t] = close
        except Exception:
            pass
    if not frames:
        return pd.DataFrame()
    panel = pd.DataFrame(frames)
    panel = panel.ffill().bfill()
    return panel


# ─────────────────────────────────────────────────────────────────────
# Phase 2: Compute metrics + find inversion events
# ─────────────────────────────────────────────────────────────────────

def compute_curve_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "VIX9D" in df.columns:
        df["vix_9d_ratio"] = df["VIX9D"] / df["VIX"]
    if "VIX3M" in df.columns:
        df["vix_3m_inversion"] = df["VIX"] - df["VIX3M"]   # >0 = inverted
        df["term_slope"] = (df["VIX3M"] - df["VIX"]) / df["VIX"]  # pos = contango
    if "VIX6M" in df.columns:
        df["vix_6m_slope"] = (df["VIX6M"] - df["VIX"]) / df["VIX"]
    return df


def find_inversion_events(df: pd.DataFrame, min_days: int = 2) -> list[dict]:
    """Return list of {start, end, calendar_days, trading_days, peak_magnitude, peak_vix}."""
    if "vix_3m_inversion" not in df.columns:
        print("[ERROR] vix_3m_inversion column missing — VIX3M may not have data")
        return []

    events: list[dict] = []
    inverted = (df["vix_3m_inversion"] > 0)
    in_event = False
    start_dt = None
    peak = 0.0

    for dt, is_inv in inverted.items():
        if is_inv:
            if not in_event:
                in_event = True
                start_dt = dt
                peak = float(df.loc[dt, "vix_3m_inversion"])
            else:
                peak = max(peak, float(df.loc[dt, "vix_3m_inversion"]))
        else:
            if in_event:
                td = int(inverted.loc[start_dt:dt].sum())
                if td >= min_days:
                    events.append({
                        "start": start_dt.strftime("%Y-%m-%d"),
                        "end": dt.strftime("%Y-%m-%d"),
                        "calendar_days": (dt - start_dt).days,
                        "trading_days": td,
                        "peak_magnitude": round(peak, 2),
                        "peak_vix": round(float(df.loc[start_dt:dt, "VIX"].max()), 1),
                    })
                in_event = False
                peak = 0.0

    if in_event and start_dt is not None:
        dt = df.index[-1]
        td = int(inverted.loc[start_dt:dt].sum())
        if td >= min_days:
            events.append({
                "start": start_dt.strftime("%Y-%m-%d"),
                "end": dt.strftime("%Y-%m-%d"),
                "calendar_days": (dt - start_dt).days,
                "trading_days": td,
                "peak_magnitude": round(peak, 2),
                "peak_vix": round(float(df.loc[start_dt:dt, "VIX"].max()), 1),
            })

    return events


# ─────────────────────────────────────────────────────────────────────
# Phase 3: Forward return analysis
# ─────────────────────────────────────────────────────────────────────

def forward_return_analysis(
    df: pd.DataFrame,
    events: list[dict],
    horizons: list[int] = [5, 15, 30, 60],
) -> dict:
    spy = df["SPY"]
    idx = spy.index

    def spy_fwd(start: pd.Timestamp, n: int) -> float | None:
        future = idx[idx > start]
        if len(future) < n:
            return None
        return float(spy.loc[future[n - 1]] / spy.loc[start] - 1)

    # Event start dates
    ev_starts = []
    for ev in events:
        dt = pd.Timestamp(ev["start"])
        if dt in spy.index:
            ev_starts.append(dt)

    # Inversion-active dates (for baseline exclusion)
    inv_dates: set[pd.Timestamp] = set()
    for ev in events:
        sd, ed = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
        for d in idx:
            if sd <= d <= ed:
                inv_dates.add(d)

    non_inv = [d for d in idx if d not in inv_dates]
    # Sub-sample every 20 trading days to reduce autocorrelation
    baseline_starts = [d for i, d in enumerate(non_inv) if i % 20 == 0]

    result = {}
    for h in horizons:
        ev_rets = [r for s in ev_starts if (r := spy_fwd(s, h)) is not None]
        bl_rets = [r for s in baseline_starts if (r := spy_fwd(s, h)) is not None]
        if not ev_rets or not bl_rets:
            continue
        ea = np.array(ev_rets)
        ba = np.array(bl_rets)
        result[f"{h}d"] = {
            "event_n":                 len(ea),
            "event_mean_ret":          round(float(ea.mean()), 4),
            "event_median_ret":        round(float(np.median(ea)), 4),
            "baseline_n":              len(ba),
            "baseline_mean_ret":       round(float(ba.mean()), 4),
            "baseline_median_ret":     round(float(np.median(ba)), 4),
            "mean_ret_delta":          round(float(ea.mean() - ba.mean()), 4),
            "pct_event_negative":      round(float((ea < 0).mean()), 3),
            "pct_baseline_negative":   round(float((ba < 0).mean()), 3),
            "pct_event_decline_5pct":  round(float((ea < -0.05).mean()), 3),
            "pct_baseline_decline_5pct": round(float((ba < -0.05).mean()), 3),
        }
    return result


# ─────────────────────────────────────────────────────────────────────
# Phase 4: Backtest overlay variants
# ─────────────────────────────────────────────────────────────────────

def _strip_tz(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return tz-naive DatetimeIndex normalized to calendar date."""
    if hasattr(idx, "tz") and idx.tz is not None:
        idx = idx.tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(idx).normalize())


def compute_pause_dates(
    events: list[dict], all_dates: pd.DatetimeIndex, pause_days: int
) -> set[pd.Timestamp]:
    """
    Return set of tz-naive trading dates within pause_days trading days of each event start.
    """
    all_dates_naive = _strip_tz(all_dates)
    pause_set: set[pd.Timestamp] = set()
    for ev in events:
        sd = pd.Timestamp(ev["start"])  # already tz-naive from strftime
        future = all_dates_naive[all_dates_naive >= sd]
        for d in future[:pause_days]:
            pause_set.add(d)
    return pause_set


def _equity_metrics(equity: pd.Series, rfr: float = 0.04) -> dict:
    if equity is None or len(equity) < 10:
        return {}
    rets = equity.pct_change().dropna()
    n = len(equity)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (252.0 / n) - 1)
    vol  = float(rets.std() * math.sqrt(252))
    sharpe = (cagr - rfr) / vol if vol > 1e-9 else 0.0
    mdd  = float(((equity - equity.cummax()) / equity.cummax()).min())
    return {
        "cagr":   round(cagr, 4),
        "sharpe": round(sharpe, 4),
        "mdd":    round(mdd, 4),
        "vol":    round(vol, 4),
    }


def replay_trades_filtered(
    baseline_result,
    price_panel: pd.DataFrame,
    pause_dates: set[pd.Timestamp],
    spxs_series: pd.Series | None = None,
    hedge_frac: float = 0.05,
) -> pd.Series:
    """
    Walk the baseline trade list.  BUYs on pause_dates are skipped (cash held instead).
    Subsequent SELLs for never-opened positions are also skipped.
    On pause days with spxs_series, add hedge_frac * SPXS return contribution.

    Returns: equity curve pd.Series indexed by date.
    """
    cfg = baseline_result.config
    initial = cfg.initial_capital
    # Use pre-computed tz-naive dates if available, else strip tz
    all_dates = getattr(baseline_result, "_eq_dates_naive", None)
    if all_dates is None:
        all_dates = _strip_tz(baseline_result.equity_curve.index)

    # Group trades by date string
    buys_by_date:  dict[str, list] = defaultdict(list)
    sells_by_date: dict[str, list] = defaultdict(list)
    for tr in baseline_result.trades:
        if tr.action == "BUY":
            buys_by_date[tr.date].append(tr)
        elif tr.action in ("SELL", "SELL_REVIEW"):
            sells_by_date[tr.date].append(tr)

    cash = initial
    positions: dict[str, float] = {}  # ticker -> shares held
    equity_out: dict[pd.Timestamp, float] = {}

    prev_dt: pd.Timestamp | None = None

    for dt in all_dates:
        dt_str = dt.strftime("%Y-%m-%d")

        # ── SELLs: always execute (only if we own the position) ─────────────
        for tr in sells_by_date.get(dt_str, []):
            if tr.ticker in positions and positions[tr.ticker] > 0:
                cash += positions[tr.ticker] * tr.price
                del positions[tr.ticker]

        # ── BUYs: block during pause window ─────────────────────────────────
        if dt not in pause_dates:
            for tr in buys_by_date.get(dt_str, []):
                cost = tr.dollars
                if cost <= cash + 0.01:
                    shares = cost / tr.price if tr.price > 0 else 0
                    positions[tr.ticker] = positions.get(tr.ticker, 0.0) + shares
                    cash -= cost

        # ── Mark-to-market ───────────────────────────────────────────────────
        port_val = cash
        for ticker, shares in positions.items():
            if ticker in price_panel.columns and dt in price_panel.index:
                px = float(price_panel.loc[dt, ticker])
                if px > 0 and not math.isnan(px):
                    port_val += shares * px

        # ── SPXS hedge contribution (Variant C) ─────────────────────────────
        if (spxs_series is not None and dt in pause_dates
                and prev_dt is not None
                and prev_dt in spxs_series.index
                and dt in spxs_series.index):
            spxs_ret = float(spxs_series.loc[dt] / spxs_series.loc[prev_dt] - 1)
            port_val += port_val * hedge_frac * spxs_ret

        equity_out[dt] = port_val
        prev_dt = dt

    return pd.Series(equity_out)


def run_window_variants(
    window_id: str,
    start: str,
    end: str,
    regime: str,
    global_events: list[dict],
    vix_df: pd.DataFrame,
) -> dict:
    print(f"\n[{window_id}] {start} to {end} ({regime})")

    # ── Variant A: production strategy ──────────────────────────────────────
    cache_a = OUTPUT_DIR / f"exp31_varA_{window_id}.json"
    if cache_a.exists():
        print(f"[{window_id}] Variant A: loading cached result")
        with open(cache_a) as f:
            data_a = json.load(f)
        metrics_a = data_a.get("metrics", {})
        # Recreate equity curve from cached data for replay
        # We still need to run the backtest to get trades for B/C replay
        print(f"[{window_id}] Re-running baseline to get trade list for B/C replay...")
    else:
        print(f"[{window_id}] Variant A: running baseline backtest...")

    cfg_a = BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        max_positions=16,
        position_size_pct=0.08,
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=0.03,
        label=f"exp31_varA_{window_id}",
    )
    result_a = run_strategy_backtest(cfg_a)
    # Strip tz before metrics (equity_curve may be tz-aware)
    eq_a_naive = pd.Series(
        result_a.equity_curve.values,
        index=_strip_tz(result_a.equity_curve.index)
    )
    metrics_a = _equity_metrics(eq_a_naive)
    spy_metrics_a = result_a.benchmark_metrics.get("SPY", result_a.benchmark_metrics.get("spy", {}))

    if not cache_a.exists():
        with open(cache_a, "w") as f:
            json.dump({"metrics": metrics_a, "trade_count": len(result_a.trades),
                       "spy_metrics": spy_metrics_a}, f, indent=2)

    print(f"[{window_id}] Variant A: Sharpe={metrics_a.get('sharpe', 0):.3f}, "
          f"CAGR={metrics_a.get('cagr', 0)*100:.1f}%, MDD={metrics_a.get('mdd', 0)*100:.1f}%, "
          f"trades={len(result_a.trades)}")

    # ── Filter events to this window ─────────────────────────────────────────
    window_events = [
        ev for ev in global_events
        if ev["start"] >= start and ev["start"] < end
    ]
    print(f"[{window_id}] {len(window_events)} inversion events in window")

    # ── Fetch price panel for replay (B + C) ────────────────────────────────
    print(f"[{window_id}] Fetching price panel for B/C replay...")
    price_panel = fetch_price_panel(UNIVERSE, start, end)

    # Build tz-naive equity index for consistent comparisons
    eq_dates_naive = _strip_tz(result_a.equity_curve.index)

    spxs_in_window = (
        vix_df["SPXS"].loc[start:end] if "SPXS" in vix_df.columns else None
    )
    if spxs_in_window is not None:
        # vix_df already tz-naive; reindex to our tz-naive equity dates
        spxs_in_window = spxs_in_window.reindex(eq_dates_naive).ffill()

    pause_dates = compute_pause_dates(window_events, eq_dates_naive, PAUSE_DAYS)
    pct_paused = 100.0 * len(pause_dates) / max(len(result_a.equity_curve), 1)
    print(f"[{window_id}] {len(pause_dates)} pause trading days ({pct_paused:.1f}% of window)")

    # Attach tz-naive equity dates to result for replay
    result_a._eq_dates_naive = eq_dates_naive

    # ── Variant B: block BUYs during pause window ────────────────────────────
    print(f"[{window_id}] Variant B: replaying with BUY pause...")
    eq_b = replay_trades_filtered(
        result_a, price_panel, pause_dates, spxs_series=None
    )
    metrics_b = _equity_metrics(eq_b)
    print(f"[{window_id}] Variant B: Sharpe={metrics_b.get('sharpe', 0):.3f}, "
          f"CAGR={metrics_b.get('cagr', 0)*100:.1f}%, MDD={metrics_b.get('mdd', 0)*100:.1f}%")

    # ── Variant C: block BUYs + SPXS hedge ───────────────────────────────────
    print(f"[{window_id}] Variant C: replaying with BUY pause + SPXS hedge...")
    eq_c = replay_trades_filtered(
        result_a, price_panel, pause_dates, spxs_series=spxs_in_window, hedge_frac=HEDGE_FRAC
    )
    metrics_c = _equity_metrics(eq_c)
    print(f"[{window_id}] Variant C: Sharpe={metrics_c.get('sharpe', 0):.3f}, "
          f"CAGR={metrics_c.get('cagr', 0)*100:.1f}%, MDD={metrics_c.get('mdd', 0)*100:.1f}%")

    spy_sharpe = (
        result_a.benchmark_metrics.get("SPY", {}).get("sharpe", None)
        or result_a.benchmark_metrics.get("spy", {}).get("sharpe", None)
    )

    return {
        "window": window_id,
        "start": start,
        "end": end,
        "regime": regime,
        "inversion_events": len(window_events),
        "pause_trading_days": len(pause_dates),
        "pct_paused": round(pct_paused, 1),
        "trade_count_A": len(result_a.trades),
        "spy_sharpe": round(float(spy_sharpe), 3) if spy_sharpe else None,
        "varA": metrics_a,
        "varB": metrics_b,
        "varC": metrics_c,
        "sharpe_delta_B": round(metrics_b.get("sharpe", 0) - metrics_a.get("sharpe", 0), 4),
        "sharpe_delta_C": round(metrics_c.get("sharpe", 0) - metrics_a.get("sharpe", 0), 4),
        "mdd_delta_B":   round(metrics_b.get("mdd", 0) - metrics_a.get("mdd", 0), 4),
        "mdd_delta_C":   round(metrics_c.get("mdd", 0) - metrics_a.get("mdd", 0), 4),
    }


# ─────────────────────────────────────────────────────────────────────
# Phase 5: Write findings
# ─────────────────────────────────────────────────────────────────────

def write_findings(
    events: list[dict],
    df: pd.DataFrame,
    forward_returns: dict,
    window_results: list[dict],
    output_path: Path,
) -> None:
    # Summary stats on events
    durations = [ev["trading_days"] for ev in events]
    magnitudes = [ev["peak_magnitude"] for ev in events]
    vix_peaks  = [ev["peak_vix"] for ev in events]

    # Determine verdict
    # Promote if: Variant B or C improves Sharpe >= 0.05 in W2+W3 avg AND W6 is stable (delta >= -0.05)
    w2 = next((r for r in window_results if r["window"] == "W2"), None)
    w3 = next((r for r in window_results if r["window"] == "W3"), None)
    w6 = next((r for r in window_results if r["window"] == "W6"), None)

    best_variant = "B"
    if w2 and w3:
        avg_delta_b = (w2["sharpe_delta_B"] + w3["sharpe_delta_B"]) / 2
        avg_delta_c = (w2["sharpe_delta_C"] + w3["sharpe_delta_C"]) / 2
        best_avg = max(avg_delta_b, avg_delta_c)
        best_variant = "C" if avg_delta_c > avg_delta_b else "B"
        w6_delta_best = (w6["sharpe_delta_C"] if best_variant == "C" else w6["sharpe_delta_B"]) if w6 else 0.0

        if best_avg >= 0.05 and w6_delta_best >= -0.05:
            verdict = "ADD_TO_PRODUCTION"
            verdict_detail = (
                f"Variant {best_variant} improves W2+W3 avg Sharpe delta +{best_avg:.3f} "
                f"(>= +0.05 threshold) with W6 delta {w6_delta_best:+.3f} (stable >= -0.05)."
            )
        elif best_avg >= 0.02:
            verdict = "WEAK"
            verdict_detail = (
                f"Variant {best_variant} W2+W3 avg Sharpe delta +{best_avg:.3f} — below +0.05 threshold. "
                f"W6 delta: {w6_delta_best:+.3f}. Signal exists but not promotion-ready."
            )
        else:
            verdict = "NULL"
            verdict_detail = (
                f"Variant {best_variant} W2+W3 avg Sharpe delta {best_avg:+.3f} — no meaningful improvement."
            )
    else:
        verdict = "INCONCLUSIVE"
        verdict_detail = "Could not compute W2/W3/W6 comparison."
        best_avg = 0.0
        w6_delta_best = 0.0

    # Forward return signal strength
    fwd_30d = forward_returns.get("30d", {})
    signal_strong = (
        fwd_30d.get("mean_ret_delta", 0) < -0.02 and
        fwd_30d.get("pct_event_decline_5pct", 0) > fwd_30d.get("pct_baseline_decline_5pct", 0) * 1.5
    ) if fwd_30d else False

    # Recommended exp32
    if verdict == "ADD_TO_PRODUCTION":
        rec_exp32 = (
            "Exp32: Calibrate VIX term-structure parameters — sweep pause_days (5/10/15/20) "
            "and hedge_fraction (0/0.03/0.05/0.10) across all 6 windows. Also test combined "
            "VIX-inversion + exp26 V-recovery trigger (inversion should NOT override recovery mode)."
        )
    elif verdict == "WEAK":
        rec_exp32 = (
            "Exp32: Test shorter pause window (5d instead of 10d) and VIX9D/VIX > 1.1 as "
            "a stricter inversion filter to improve signal-to-noise. Check if W3 COVID crash "
            "dominates the signal."
        )
    else:
        rec_exp32 = (
            "Exp32: VIX term-structure null — pivot to PEAD (exp30) or drawdown cooling (exp29). "
            "If pursuing VIX: test VIX9D/VIX ratio > 1.15 as stronger signal filter."
        )

    # Build markdown
    lines = [
        "# Experiment 31: VIX Term-Structure as Defensive Signal",
        "",
        "## Setup",
        f"- Analysis window: 2015-01-01 to 2025-12-31",
        f"- Inversion definition: VIX > VIX3M sustained >= {MIN_INV_DAYS} trading days",
        f"- Pause window: {PAUSE_DAYS} trading days after inversion start",
        f"- SPXS hedge fraction: {HEDGE_FRAC*100:.0f}% (Variant C only)",
        f"- Windows tested: W2 (2017-2020), W3 (2019-2022), W6 (2022-2025)",
        "",
        "---",
        "",
        "## Inversion Event Summary",
        "",
        f"- **Total events (2015-2025):** {len(events)}",
    ]
    if events:
        lines += [
            f"- **Avg duration:** {np.mean(durations):.1f} trading days (range: {min(durations)}-{max(durations)})",
            f"- **Avg peak VIX3M inversion:** {np.mean(magnitudes):.1f} pts (max: {max(magnitudes):.1f})",
            f"- **Avg peak VIX level:** {np.mean(vix_peaks):.1f} (max: {max(vix_peaks):.1f})",
            "",
            "### Key events:",
        ]
        major = sorted(events, key=lambda e: e["peak_vix"], reverse=True)[:8]
        for ev in major:
            lines.append(
                f"  - {ev['start']} to {ev['end']} ({ev['trading_days']}td, "
                f"peak_inversion={ev['peak_magnitude']:.1f}pts, peak_VIX={ev['peak_vix']:.1f})"
            )

    lines += [
        "",
        "---",
        "",
        "## Forward Return Analysis (SPY after inversion start vs baseline)",
        "",
        "| Horizon | Event mean ret | Baseline mean ret | Delta | Event neg% | Baseline neg% | Event -5%% | Baseline -5%% |",
        "|---------|---------------|------------------|-------|-----------|--------------|-----------|--------------|",
    ]
    for h in ["5d", "15d", "30d", "60d"]:
        r = forward_returns.get(h, {})
        if r:
            lines.append(
                f"| {h:7} | {r['event_mean_ret']:+.2%}  ({r['event_n']}ev) | "
                f"{r['baseline_mean_ret']:+.2%}  ({r['baseline_n']}bl) | "
                f"{r['mean_ret_delta']:+.2%} | "
                f"{r['pct_event_negative']:.0%} | "
                f"{r['pct_baseline_negative']:.0%} | "
                f"{r['pct_event_decline_5pct']:.0%} | "
                f"{r['pct_baseline_decline_5pct']:.0%} |"
            )

    if fwd_30d:
        lines += [
            "",
            f"**30d signal strength:** event mean {fwd_30d['event_mean_ret']:+.2%} vs baseline "
            f"{fwd_30d['baseline_mean_ret']:+.2%} (delta {fwd_30d['mean_ret_delta']:+.2%}). "
            f"Prob >5% SPY decline within 30d of inversion: "
            f"**{fwd_30d['pct_event_decline_5pct']:.0%} (event) vs "
            f"{fwd_30d['pct_baseline_decline_5pct']:.0%} (baseline)**.",
            "",
            f"Signal assessment: **{'PREDICTIVE' if signal_strong else 'WEAK/MIXED'}** "
            f"({'inversion events precede significantly worse SPY returns' if signal_strong else 'limited forward predictive power'}).",
        ]

    lines += [
        "",
        "---",
        "",
        "## Strategy Overlay Backtest",
        "",
        "- **Variant A:** Production strategy (exp26 defaults, inst_score > 0.03, no ML, V-recovery on)",
        "- **Variant B:** Same but BUYs blocked for 10 trading days after each inversion start",
        f"- **Variant C:** Variant B + {HEDGE_FRAC*100:.0f}% SPXS (3x inverse SPY) hedge during pause window",
        "",
        "| Window | Regime | Inv events | Pause days | A Sharpe | B Sharpe | C Sharpe | delta-B | delta-C | A MDD | B MDD | C MDD |",
        "|--------|--------|-----------|-----------|---------|---------|---------|--------|--------|------|------|------|",
    ]
    for r in window_results:
        lines.append(
            f"| {r['window']} | {r['regime'][:20]} | {r['inversion_events']} | "
            f"{r['pause_trading_days']} ({r['pct_paused']:.0f}%) | "
            f"{r['varA'].get('sharpe', 0):.3f} | "
            f"{r['varB'].get('sharpe', 0):.3f} | "
            f"{r['varC'].get('sharpe', 0):.3f} | "
            f"{r['sharpe_delta_B']:+.3f} | "
            f"{r['sharpe_delta_C']:+.3f} | "
            f"{r['varA'].get('mdd', 0)*100:.1f}% | "
            f"{r['varB'].get('mdd', 0)*100:.1f}% | "
            f"{r['varC'].get('mdd', 0)*100:.1f}% |"
        )

    if w2 and w3 and w6:
        lines += [
            "",
            "**Aggregated (W2+W3):**",
            f"- Variant B avg Sharpe delta: {(w2['sharpe_delta_B'] + w3['sharpe_delta_B'])/2:+.3f}",
            f"- Variant C avg Sharpe delta: {(w2['sharpe_delta_C'] + w3['sharpe_delta_C'])/2:+.3f}",
            f"- Best variant: **{best_variant}** with W2+W3 avg delta: {best_avg:+.3f}",
            f"- W6 delta (Variant {best_variant}): {w6_delta_best:+.3f} "
            f"({'STABLE' if w6_delta_best >= -0.05 else 'DEGRADED'})",
        ]

    lines += [
        "",
        "---",
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        verdict_detail,
        "",
        "---",
        "",
        "## Recommended Exp32",
        "",
        rec_exp32,
        "",
    ]

    text = "\n".join(lines) + "\n"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[FINDINGS] Written to {output_path}")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("Experiment 31: VIX Term-Structure Defensive Signal")
    print("=" * 60)

    # Phase 1: Fetch VIX panel
    print("\n--- Phase 1: Fetching VIX term-structure data ---")
    vix_df = fetch_vix_panel()

    # Phase 2: Compute metrics + inversion events
    print("\n--- Phase 2: Computing inversion events ---")
    vix_df = compute_curve_metrics(vix_df)
    all_events = find_inversion_events(vix_df, min_days=MIN_INV_DAYS)
    print(f"[EVENTS] Found {len(all_events)} inversion events (2015-2025)")
    for ev in all_events:
        print(f"  {ev['start']} to {ev['end']} "
              f"({ev['trading_days']}td, peak_inv={ev['peak_magnitude']:.1f}, "
              f"peak_VIX={ev['peak_vix']:.1f})")

    # Phase 3: Forward return analysis
    print("\n--- Phase 3: Forward return analysis ---")
    fwd_rets = forward_return_analysis(vix_df, all_events)
    for h, r in fwd_rets.items():
        print(f"  {h}: event={r['event_mean_ret']:+.2%} vs baseline={r['baseline_mean_ret']:+.2%} "
              f"(delta {r['mean_ret_delta']:+.2%}, "
              f"decline>5pct: {r['pct_event_decline_5pct']:.0%} vs {r['pct_baseline_decline_5pct']:.0%})")

    # Phase 4: Backtest variants
    print("\n--- Phase 4: Strategy overlay backtest ---")
    window_results = []
    for window_id, start, end, regime in WINDOWS:
        wr = run_window_variants(window_id, start, end, regime, all_events, vix_df)
        window_results.append(wr)

    # Phase 5: Write findings
    print("\n--- Phase 5: Writing findings ---")

    # Save raw results JSON
    results_path = OUTPUT_DIR / "exp31_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "inversion_events": all_events,
            "event_count": len(all_events),
            "forward_returns": fwd_rets,
            "window_results": window_results,
        }, f, indent=2)
    print(f"[JSON] Saved to {results_path}")

    # Write markdown findings
    findings_path = OUTPUT_DIR / "exp31_findings.md"
    write_findings(all_events, vix_df, fwd_rets, window_results, findings_path)

    # Final summary
    print("\n" + "=" * 60)
    print("EXPERIMENT 31 COMPLETE")
    print("=" * 60)
    print(f"Inversion events: {len(all_events)}")
    for r in window_results:
        print(f"  {r['window']}: A={r['varA'].get('sharpe', 0):.3f}, "
              f"B={r['varB'].get('sharpe', 0):.3f} ({r['sharpe_delta_B']:+.3f}), "
              f"C={r['varC'].get('sharpe', 0):.3f} ({r['sharpe_delta_C']:+.3f})")


if __name__ == "__main__":
    main()
