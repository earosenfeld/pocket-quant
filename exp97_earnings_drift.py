"""exp97: Earnings event drift (PED + PEAD) backtest.

Two well-known earnings phenomena tested standalone on the watchlist universe,
W6 holdout 2022-04-01 -> 2025-04-01.

Variants:
  V1  Pre-earnings drift (PED): BUY 5 trading days before earnings, EXIT at
      close 1 day before announcement (avoid the gap). No surprise filter.
  V2  Post-earnings drift (PEAD long-only): on earnings date classify by
      Surprise(%); BEAT (>+5%) -> long at next close, hold 60 cal-days.
  V3  PEAD long-short: BEAT -> long, MISS (<-5%) -> short, hold 60 cal-days.
  V4  Avoidance overlay: hold equal-weight basket of event-bearing tickers,
      but exit 7 days BEFORE each earnings and re-enter the day after.
      Compared to V0 = same basket buy-and-hold.
  V5  Combined PED + PEAD-long (Tour-de-France).

Position sizing: equal weight 1/MAX_CONCURRENT. Costs: 5 bps/side slippage
(earnings names have higher impact than the W6 inst_score baseline).

Data: yfinance Ticker.earnings_dates (returns ~25 quarters per ticker,
covering 2020-2026). Cached to output/exp97_earnings_cache.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from ticker_utils import is_tradeable_symbol

OUT_DIR = Path("output")
CACHE_PATH = OUT_DIR / "exp97_earnings_cache.json"
START = "2021-06-01"
END = "2025-04-01"
HOLDOUT_START = "2022-04-01"

SLIPPAGE_BPS = 5.0
RF_ANNUAL = 0.03
TRADING_DAYS = 252
MAX_CONCURRENT_PED = 10
MAX_CONCURRENT_PEAD = 10

PED_ENTRY_DAYS_BEFORE = 5    # trading days
PED_EXIT_DAYS_BEFORE = 1     # close before announcement
PEAD_HOLD_DAYS = 60          # calendar days
SURPRISE_BEAT = 5.0          # %
SURPRISE_MISS = -5.0         # %
AVOID_DAYS_BEFORE = 7        # calendar days


def load_universe() -> list[str]:
    with open("universe.yaml") as f:
        u = yaml.safe_load(f)
    tickers: set[str] = set()
    for acc in (u.get("accounts") or {}).values():
        for t in (acc.get("tickers") or []):
            tickers.add(t)
        for t in (acc.get("current_holdings") or []):
            tickers.add(t)
    out = [t for t in tickers if is_tradeable_symbol(t)]
    etf_skip = {"SPY", "QQQ", "VOO", "VTI", "VGT", "SCHD", "SCHG", "BND", "EDV", "ARKK", "EEM",
                "GLD", "IAU", "TLT", "IEF", "SHY", "AGG", "LQD", "HYG", "EFA", "IWM", "DIA",
                "XLE", "XLF", "XLK", "XLV", "XLY", "XLP", "XLI", "XLB", "XLRE", "XLU", "XLC"}
    out = [t for t in out if t not in etf_skip]
    return sorted(out)


def fetch_prices(tickers: list[str]) -> pd.DataFrame:
    syms = list(set(tickers + ["SPY", "BND"]))
    print(f"Fetching {len(syms)} price series {START} -> {END}...")
    df = yf.download(syms, start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].copy()
    else:
        close = df[["Close"]].copy(); close.columns = syms
    close = close.dropna(how="all")
    holdout = close.loc[HOLDOUT_START:]
    coverage = holdout.notna().mean()
    keep = coverage[coverage >= 0.80].index.tolist()
    print(f"  kept {len(keep)} / {len(syms)} with >=80% coverage")
    return close[keep]


def fetch_earnings_events(tickers: list[str]) -> dict[str, list[dict]]:
    """Fetch earnings_dates per ticker. Cached to disk."""
    cache: dict = {}
    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    out: dict[str, list[dict]] = {}
    n_new = 0
    for tk in tickers:
        if tk in cache:
            out[tk] = cache[tk]
            continue
        try:
            ed = yf.Ticker(tk).earnings_dates
            time.sleep(0.05)
            if ed is None or len(ed) == 0:
                out[tk] = []
                cache[tk] = []
                continue
            rows: list[dict] = []
            for idx, row in ed.iterrows():
                d = idx.tz_convert(None) if getattr(idx, "tz", None) else idx
                try:
                    d_str = pd.Timestamp(d).strftime("%Y-%m-%d")
                except Exception:
                    continue
                surp = row.get("Surprise(%)")
                try:
                    surp_f = float(surp) if surp is not None and not pd.isna(surp) else None
                except Exception:
                    surp_f = None
                rows.append({"date": d_str, "surprise_pct": surp_f})
            out[tk] = rows
            cache[tk] = rows
            n_new += 1
            if n_new % 10 == 0:
                CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                print(f"  cached {n_new} new tickers")
        except Exception as e:
            print(f"  WARN: {tk} earnings_dates failed: {e}")
            out[tk] = []
            cache[tk] = []
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return out


def build_event_table(events: dict[str, list[dict]], close: pd.DataFrame) -> pd.DataFrame:
    """Snap earnings dates to nearest trading day on/after; require in holdout."""
    rows = []
    h_start = pd.Timestamp(HOLDOUT_START)
    h_end = pd.Timestamp(END)
    idx = close.index
    for tk, evs in events.items():
        if tk not in close.columns:
            continue
        for e in evs:
            try:
                d = pd.Timestamp(e["date"])
            except Exception:
                continue
            if pd.isna(d) or d < h_start or d > h_end:
                continue
            pos = idx.searchsorted(d)
            if pos >= len(idx):
                continue
            ann_dt = idx[pos]
            rows.append({
                "ticker": tk,
                "earnings_date": d,
                "ann_trading_date": ann_dt,
                "surprise_pct": e.get("surprise_pct"),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("ann_trading_date").reset_index(drop=True)
    return df


def perf_metrics(returns: pd.Series, name: str) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {"name": name, "sharpe": float("nan"), "cagr": float("nan"),
                "max_dd": float("nan"), "n_days": len(r)}
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * math.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - RF_ANNUAL) / ann_vol if ann_vol > 0 else float("nan")
    cum = (1 + r).cumprod()
    n_years = len(r) / TRADING_DAYS
    cagr = cum.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else float("nan")
    peak = cum.cummax()
    dd = (cum / peak - 1).min()
    return {
        "name": name,
        "sharpe": round(float(sharpe), 3),
        "cagr": round(float(cagr), 4),
        "vol": round(float(ann_vol), 4),
        "max_dd": round(float(dd), 4),
        "n_days": int(len(r)),
    }


def simulate_basket(
    close: pd.DataFrame,
    positions_by_day: dict[pd.Timestamp, dict[str, float]],
    trade_log_entries: list[dict],
    slippage_bps: float = SLIPPAGE_BPS,
) -> pd.Series:
    """Apply day-by-day positions dict {date: {ticker: weight}}, produce daily
    portfolio returns. Slippage on weight CHANGES (turnover-based).
    """
    idx = close.loc[HOLDOUT_START:].index
    rets = pd.Series(0.0, index=idx)
    prev_weights: dict[str, float] = {}
    for i, dt in enumerate(idx):
        w_today = positions_by_day.get(dt, {})
        # gross return from positions held going into today (using yesterday->today close)
        if i > 0:
            dt_prev = idx[i - 1]
            r = 0.0
            for tk, w in prev_weights.items():
                if tk not in close.columns:
                    continue
                px_t = close.at[dt, tk]
                px_p = close.at[dt_prev, tk]
                if pd.notna(px_t) and pd.notna(px_p) and px_p > 0:
                    r += w * ((px_t / px_p) - 1.0)
            rets.at[dt] = r
        # turnover cost (charged on entry to today's positions)
        turnover = 0.0
        all_keys = set(prev_weights) | set(w_today)
        for tk in all_keys:
            turnover += abs(w_today.get(tk, 0.0) - prev_weights.get(tk, 0.0))
        rets.at[dt] -= turnover * (slippage_bps / 10000)
        prev_weights = dict(w_today)
    return rets


def build_ped_positions(events: pd.DataFrame, close: pd.DataFrame) -> tuple[dict, list[dict]]:
    """V1 PED: enter PED_ENTRY_DAYS_BEFORE trading days before ann; exit at close
    PED_EXIT_DAYS_BEFORE day. Equal weight 1/MAX_CONCURRENT, skip if full."""
    idx = close.loc[HOLDOUT_START:].index
    positions_by_day: dict[pd.Timestamp, dict[str, float]] = {d: {} for d in idx}
    open_intervals: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    trades: list[dict] = []
    w = 1.0 / MAX_CONCURRENT_PED
    for _, ev in events.iterrows():
        ann_dt = ev["ann_trading_date"]
        pos = idx.searchsorted(ann_dt)
        entry_idx = pos - PED_ENTRY_DAYS_BEFORE
        exit_idx = pos - PED_EXIT_DAYS_BEFORE
        if entry_idx < 0 or exit_idx < 0 or exit_idx <= entry_idx:
            continue
        entry_dt = idx[entry_idx]
        exit_dt = idx[exit_idx]
        # capacity check
        concurrent_at_entry = sum(1 for s, e, _ in open_intervals if s <= entry_dt <= e)
        if concurrent_at_entry >= MAX_CONCURRENT_PED:
            continue
        open_intervals.append((entry_dt, exit_dt, ev["ticker"]))
        tk = ev["ticker"]
        # apply weight on [entry_dt, exit_dt]
        ep = idx.searchsorted(entry_dt)
        xp = idx.searchsorted(exit_dt)
        try:
            entry_px = float(close.at[entry_dt, tk])
            exit_px = float(close.at[exit_dt, tk])
            if pd.isna(entry_px) or pd.isna(exit_px):
                continue
        except (KeyError, ValueError):
            continue
        for k in range(ep, xp + 1):
            d = idx[k]
            positions_by_day[d][tk] = positions_by_day[d].get(tk, 0.0) + w
        trades.append({
            "ticker": tk,
            "entry": str(entry_dt.date()),
            "exit": str(exit_dt.date()),
            "ann": str(ann_dt.date()),
            "ret": (exit_px / entry_px) - 1.0,
            "hold_days": (exit_dt - entry_dt).days,
        })
    return positions_by_day, trades


def build_pead_positions(events: pd.DataFrame, close: pd.DataFrame,
                          long_only: bool) -> tuple[dict, list[dict]]:
    """V2/V3 PEAD: on ann date classify; BEAT long next close, MISS short (V3 only).
    Hold PEAD_HOLD_DAYS calendar days."""
    idx = close.loc[HOLDOUT_START:].index
    positions_by_day: dict[pd.Timestamp, dict[str, float]] = {d: {} for d in idx}
    open_intervals: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    trades: list[dict] = []
    w = 1.0 / MAX_CONCURRENT_PEAD
    for _, ev in events.iterrows():
        ann_dt = ev["ann_trading_date"]
        surp = ev["surprise_pct"]
        if surp is None or pd.isna(surp):
            continue
        if surp >= SURPRISE_BEAT:
            sign = +1
        elif surp <= SURPRISE_MISS:
            sign = -1 if not long_only else 0
        else:
            sign = 0
        if sign == 0:
            continue
        pos = idx.searchsorted(ann_dt)
        entry_idx = pos + 1  # next trading day close
        if entry_idx >= len(idx):
            continue
        entry_dt = idx[entry_idx]
        exit_target = entry_dt + pd.Timedelta(days=PEAD_HOLD_DAYS)
        xp = idx.searchsorted(exit_target)
        if xp >= len(idx):
            xp = len(idx) - 1
        exit_dt = idx[xp]
        if exit_dt <= entry_dt:
            continue
        concurrent_at_entry = sum(1 for s, e, _ in open_intervals if s <= entry_dt <= e)
        if concurrent_at_entry >= MAX_CONCURRENT_PEAD:
            continue
        open_intervals.append((entry_dt, exit_dt, ev["ticker"]))
        tk = ev["ticker"]
        try:
            entry_px = float(close.at[entry_dt, tk])
            exit_px = float(close.at[exit_dt, tk])
            if pd.isna(entry_px) or pd.isna(exit_px):
                continue
        except (KeyError, ValueError):
            continue
        ep = idx.searchsorted(entry_dt)
        for k in range(ep, xp + 1):
            d = idx[k]
            positions_by_day[d][tk] = positions_by_day[d].get(tk, 0.0) + sign * w
        trades.append({
            "ticker": tk,
            "entry": str(entry_dt.date()),
            "exit": str(exit_dt.date()),
            "ann": str(ann_dt.date()),
            "surprise_pct": surp,
            "side": "long" if sign > 0 else "short",
            "ret": sign * ((exit_px / entry_px) - 1.0),
            "hold_days": (exit_dt - entry_dt).days,
        })
    return positions_by_day, trades


def build_basket_positions(close: pd.DataFrame, tickers: list[str],
                            avoidance_events: Optional[pd.DataFrame] = None
                            ) -> dict[pd.Timestamp, dict[str, float]]:
    """V0/V4: equal-weight basket of event-bearing tickers; optionally exit
    AVOID_DAYS_BEFORE days before earnings, re-enter day after."""
    idx = close.loc[HOLDOUT_START:].index
    n = len(tickers)
    if n == 0:
        return {d: {} for d in idx}
    w = 1.0 / n
    positions_by_day: dict[pd.Timestamp, dict[str, float]] = {}
    # mark each ticker's "avoid" mask
    avoid_mask: dict[str, np.ndarray] = {tk: np.zeros(len(idx), dtype=bool) for tk in tickers}
    if avoidance_events is not None and not avoidance_events.empty:
        for _, ev in avoidance_events.iterrows():
            tk = ev["ticker"]
            if tk not in avoid_mask:
                continue
            ann_dt = ev["ann_trading_date"]
            pos = idx.searchsorted(ann_dt)
            start = max(0, pos - AVOID_DAYS_BEFORE)
            end = min(len(idx) - 1, pos + 1)  # exit day before, re-enter day after ann
            avoid_mask[tk][start:end + 1] = True
    for i, d in enumerate(idx):
        positions_by_day[d] = {}
        for tk in tickers:
            if tk not in close.columns:
                continue
            if avoid_mask[tk][i]:
                continue
            px = close.at[d, tk] if d in close.index else None
            if px is None or pd.isna(px):
                continue
            positions_by_day[d][tk] = w
    return positions_by_day


def combine_positions(a: dict, b: dict, idx: pd.DatetimeIndex) -> dict:
    """V5 combine PED + PEAD-long, halve weights to keep total exposure ~1."""
    out: dict[pd.Timestamp, dict[str, float]] = {}
    for d in idx:
        merged: dict[str, float] = {}
        for tk, w in a.get(d, {}).items():
            merged[tk] = merged.get(tk, 0.0) + 0.5 * w
        for tk, w in b.get(d, {}).items():
            merged[tk] = merged.get(tk, 0.0) + 0.5 * w
        out[d] = merged
    return out


def summarize_trades(trades: list[dict]) -> dict:
    if not trades:
        return {"n_trades": 0, "win_rate": 0.0, "avg_hold_days": 0.0, "avg_ret": 0.0}
    rets = [tr["ret"] for tr in trades]
    wins = sum(1 for r in rets if r > 0)
    return {
        "n_trades": len(trades),
        "win_rate": round(wins / len(trades), 3),
        "avg_hold_days": round(float(np.mean([tr["hold_days"] for tr in trades])), 1),
        "avg_ret": round(float(np.mean(rets)), 4),
        "median_ret": round(float(np.median(rets)), 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = load_universe()
    print(f"Universe: {len(tickers)} equity tickers")
    close = fetch_prices(tickers)
    bt_tickers = [c for c in close.columns if c not in ("SPY", "BND")]
    events_raw = fetch_earnings_events(bt_tickers)
    n_with_events = sum(1 for v in events_raw.values() if v)
    print(f"Earnings data: {n_with_events} / {len(bt_tickers)} tickers")
    events = build_event_table(events_raw, close)
    print(f"In-window earnings events: {len(events)} (across {events['ticker'].nunique() if not events.empty else 0} tickers)")
    if events.empty:
        print("FATAL: no earnings events in window — aborting")
        return
    n_with_surp = int(events["surprise_pct"].notna().sum())
    n_beats = int((events["surprise_pct"] >= SURPRISE_BEAT).sum())
    n_misses = int((events["surprise_pct"] <= SURPRISE_MISS).sum())
    print(f"  events with surprise: {n_with_surp}, beats: {n_beats}, misses: {n_misses}")
    idx = close.loc[HOLDOUT_START:].index

    # V1 PED
    print("\n[V1] PED 5d before -> 1d before ...")
    ped_pos, ped_trades = build_ped_positions(events, close)
    v1 = simulate_basket(close, ped_pos, ped_trades)
    m_v1 = perf_metrics(v1, "V1_PED")
    m_v1.update(summarize_trades(ped_trades))

    # V2 PEAD long-only
    print("[V2] PEAD long-only (BEAT, hold 60d) ...")
    pead_long_pos, pead_long_trades = build_pead_positions(events, close, long_only=True)
    v2 = simulate_basket(close, pead_long_pos, pead_long_trades)
    m_v2 = perf_metrics(v2, "V2_PEAD_long")
    m_v2.update(summarize_trades(pead_long_trades))

    # V3 PEAD long-short
    print("[V3] PEAD long-short ...")
    pead_ls_pos, pead_ls_trades = build_pead_positions(events, close, long_only=False)
    v3 = simulate_basket(close, pead_ls_pos, pead_ls_trades)
    m_v3 = perf_metrics(v3, "V3_PEAD_long_short")
    m_v3.update(summarize_trades(pead_ls_trades))

    # V4 avoidance overlay vs V0 baseline (event-ticker basket)
    print("[V0/V4] Event-basket buy-hold vs avoidance overlay ...")
    event_tickers = sorted(events["ticker"].unique().tolist())
    v0_pos = build_basket_positions(close, event_tickers, avoidance_events=None)
    v4_pos = build_basket_positions(close, event_tickers, avoidance_events=events)
    v0 = simulate_basket(close, v0_pos, [])
    v4 = simulate_basket(close, v4_pos, [])
    m_v0 = perf_metrics(v0, "V0_basket_buy_hold")
    m_v4 = perf_metrics(v4, "V4_basket_avoid_earnings")

    # V5 combined PED + PEAD long
    print("[V5] Combined PED + PEAD-long ...")
    v5_pos = combine_positions(ped_pos, pead_long_pos, idx)
    v5 = simulate_basket(close, v5_pos, [])
    m_v5 = perf_metrics(v5, "V5_PED_plus_PEAD")
    m_v5["n_trades"] = m_v1.get("n_trades", 0) + m_v2.get("n_trades", 0)

    # Benchmarks
    spy = close["SPY"].pct_change().loc[HOLDOUT_START:].fillna(0)
    m_spy = perf_metrics(spy, "SPY_buy_hold")
    inst_baseline = {"sharpe": 1.67, "cagr": 0.216, "max_dd": -0.137,
                     "source": "exp8/exp11 W6 quoted"}

    variant_results = [m_v1, m_v2, m_v3, m_v0, m_v4, m_v5]
    best = max(variant_results, key=lambda d: d["sharpe"] if not math.isnan(d["sharpe"]) else -99)
    best_name = best["name"]

    # Verdict per spec
    ped_ship = m_v1["sharpe"] > 1.5
    pead_ship = m_v2["sharpe"] > 1.2 or m_v3["sharpe"] > 1.2
    v4_lift = m_v4["sharpe"] - m_v0["sharpe"]
    avoid_ship = v4_lift >= 0.10
    any_above_08 = any(m["sharpe"] >= 0.8 for m in variant_results
                       if not math.isnan(m["sharpe"]))
    if ped_ship or pead_ship or avoid_ship:
        verdict = "SHIP"
    elif not any_above_08:
        verdict = "NO_SHIP_PEAD_DEAD_ON_FREE_OHLCV"
    else:
        verdict = "NO_SHIP_MARGINAL"

    results = {
        "experiment": "exp97_earnings_drift",
        "date": datetime.utcnow().isoformat(),
        "window": {"start": HOLDOUT_START, "end": END},
        "universe_size": len(bt_tickers),
        "n_event_tickers": int(events["ticker"].nunique()),
        "n_events": int(len(events)),
        "n_beats": n_beats,
        "n_misses": n_misses,
        "slippage_bps_per_side": SLIPPAGE_BPS,
        "max_concurrent": MAX_CONCURRENT_PED,
        "params": {
            "ped_entry_days_before": PED_ENTRY_DAYS_BEFORE,
            "ped_exit_days_before": PED_EXIT_DAYS_BEFORE,
            "pead_hold_days": PEAD_HOLD_DAYS,
            "surprise_beat_pct": SURPRISE_BEAT,
            "surprise_miss_pct": SURPRISE_MISS,
            "avoid_days_before": AVOID_DAYS_BEFORE,
        },
        "variants": variant_results,
        "v4_lift_over_v0": round(v4_lift, 3),
        "benchmarks": {"spy_buy_hold": m_spy,
                       "inst_score_w6_quoted": inst_baseline},
        "best_variant": best_name,
        "best_sharpe": best["sharpe"],
        "verdict": verdict,
    }
    (OUT_DIR / "exp97_results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nWrote {OUT_DIR / 'exp97_results.json'}")

    # Findings
    lines = []
    lines.append("# exp97: Earnings Event Drift (PED + PEAD) - Findings\n")
    lines.append(f"**Date:** {datetime.utcnow().date()}")
    lines.append(f"**Window:** {HOLDOUT_START} -> {END} (W6 holdout)")
    lines.append(f"**Universe:** {len(bt_tickers)} equity tickers ({n_with_events} with earnings data)")
    lines.append(f"**Events:** {len(events)} in window, beats {n_beats}, misses {n_misses}")
    lines.append(f"**Costs:** {SLIPPAGE_BPS} bps/side slippage (earnings names higher impact)")
    lines.append(f"**Max concurrent:** {MAX_CONCURRENT_PED} positions, equal-weight\n")
    lines.append("## Variants\n")
    lines.append("| Variant | Sharpe | CAGR | MaxDD | Trades | Win% | Avg Hold (d) | Avg Ret |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in variant_results:
        n_tr = m.get("n_trades", "-")
        wr = m.get("win_rate", "-")
        ah = m.get("avg_hold_days", "-")
        ar = m.get("avg_ret", "-")
        ar_str = f"{ar:.2%}" if isinstance(ar, float) else ar
        cagr_str = f"{m['cagr']:.2%}" if not math.isnan(m['cagr']) else "n/a"
        dd_str = f"{m['max_dd']:.2%}" if not math.isnan(m['max_dd']) else "n/a"
        lines.append(f"| {m['name']} | {m['sharpe']} | {cagr_str} | {dd_str} | {n_tr} | {wr} | {ah} | {ar_str} |")
    lines.append("\n## Benchmarks\n")
    lines.append("| Strategy | Sharpe | CAGR | MaxDD |")
    lines.append("|---|---|---|---|")
    lines.append(f"| SPY buy-and-hold | {m_spy['sharpe']} | {m_spy['cagr']:.2%} | {m_spy['max_dd']:.2%} |")
    lines.append(f"| Inst_score W6 (quoted) | {inst_baseline['sharpe']} | {inst_baseline['cagr']:.1%} | {inst_baseline['max_dd']:.1%} |")
    lines.append(f"\nBest variant: **{best_name}** (Sharpe {best['sharpe']})")
    lines.append(f"V4 avoidance lift over V0 buy-hold basket: **{v4_lift:+.3f} Sharpe**\n")
    lines.append(f"## Verdict: **{verdict}**\n")
    lines.append(f"- PED Sharpe > 1.5: {'YES' if ped_ship else 'NO'} (V1={m_v1['sharpe']})")
    lines.append(f"- PEAD standalone Sharpe > 1.2: {'YES' if pead_ship else 'NO'} (V2={m_v2['sharpe']}, V3={m_v3['sharpe']})")
    lines.append(f"- V4 avoidance lift >= 0.10 Sharpe: {'YES' if avoid_ship else 'NO'} ({v4_lift:+.3f})")
    lines.append("\n## Caveats\n")
    lines.append("- yfinance Surprise(%) is EPS-only; ignores guidance which often drives the actual drift.")
    lines.append("- ~25-quarter window per ticker; coverage thinner for non-mega-caps.")
    lines.append("- PED entry at fixed -5d ignores any pre-announcement IV ramp — naive vol exposure not hedged.")
    lines.append("- PEAD short leg (V3) cannot model borrow cost; assume 0 (optimistic).")
    lines.append("- Equal-weight 1/10 sizing; no sector cap; possible single-event clustering on big EPS days.")
    lines.append("- 5 bps/side covers spread but not impact for small-caps (POET/INO/SYRE).")
    (OUT_DIR / "exp97_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'exp97_findings.md'}")
    print(f"\nVerdict: {verdict} (best Sharpe {best['sharpe']} -> {best_name})")


if __name__ == "__main__":
    main()
