"""
Experiment 15: VIX multiplier + re-entry threshold calibration.

Two-stage sweep:
  Stage A — VIX widen/tighten multipliers (5×3 = 15 cells) on T5_wide only
  Stage B — Re-entry params (threshold × window × position_mult) using Stage A optimal

Step 2 — Cross-tier validation of Stage A+B winner vs static baseline and exp13 defaults.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
import yaml

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXP6_CACHE = OUTPUT_DIR / "exp6_ohlcv_cache.json"
VIX_CACHE  = OUTPUT_DIR / "exp13_vix_cache.json"

SIM_START = "2020-01-01"
SIM_END   = "2025-04-30"
COST_BPS  = 5
ENTRY_EVERY = 30

# Exp6 Sharpe-optimal base widths per tier
TIER_BASE_WIDTH = {
    "T1_low":       30.0,
    "T2_mid_low":   22.0,
    "T3_normal":    30.0,
    "T4_growth":    18.0,
    "T5_wide":      22.0,
    "T6_very_wide": 18.0,
}

TIER_LABELS = {
    "T1_low":       "Low-vol (<1%/d) — ETFs, defensives",
    "T2_mid_low":   "Mid-low (1-1.8%/d) — KO, JNJ, SCHD",
    "T3_normal":    "Normal (1.8-2.5%/d) — MSFT, GOOGL",
    "T4_growth":    "Growth (2.5-3.5%/d) — NVDA, TSLA",
    "T5_wide":      "Speculative (3.5-5%/d) — PLTR",
    "T6_very_wide": "Very wide (>=5%/d) — POET, INTC",
}

# Stage A sweep params
WIDEN_MULTS   = [1.10, 1.25, 1.40, 1.60, 2.00]
TIGHTEN_MULTS = [0.70, 0.85, 1.00]

# Stage B sweep params
REENTRY_THRESHOLDS = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0]
REENTRY_WINDOWS    = [7, 10, 15, 21, 30]
REENTRY_MULTS      = [1.0, 1.25, 1.5, 2.0]

# Exp13 defaults for comparison
EXP13_WIDEN    = 1.25
EXP13_TIGHTEN  = 0.85
EXP13_THRESH   = 10.0
EXP13_WINDOW   = 15
EXP13_MULT     = 1.5


def classify_tier(daily_vol_pct: float) -> str:
    if daily_vol_pct < 1.0: return "T1_low"
    if daily_vol_pct < 1.8: return "T2_mid_low"
    if daily_vol_pct < 2.5: return "T3_normal"
    if daily_vol_pct < 3.5: return "T4_growth"
    if daily_vol_pct < 5.0: return "T5_wide"
    return "T6_very_wide"


def build_vix_regime_map() -> dict:
    if VIX_CACHE.exists():
        try:
            return json.loads(VIX_CACHE.read_text(encoding="utf-8"))
        except Exception:
            pass
    raise RuntimeError("VIX cache not found — run exp13_vix_trail.py first.")


def load_exp6_cache() -> dict:
    if EXP6_CACHE.exists():
        return json.loads(EXP6_CACHE.read_text(encoding="utf-8"))
    return {}


def get_ticker_series(ticker: str, cache: dict) -> "pd.Series | None":
    cache_key = f"{ticker}_2026-05-13"
    data = cache.get(cache_key)
    if not data or not isinstance(data, dict):
        return None
    s = pd.Series({pd.Timestamp(k): float(v) for k, v in data.items()})
    s = s.sort_index()
    mask = (s.index >= SIM_START) & (s.index <= SIM_END)
    s = s[mask]
    if len(s) < 200:
        return None
    return s


def collect_tickers(universe: dict) -> set:
    tickers = set()
    for acct in universe.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            if t and not t.startswith("0"): tickers.add(t)
        for t in acct.get("tickers", []):
            if t and not t.startswith("^"): tickers.add(t)
    for t in ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "INTC", "PLTR", "POET", "SYRE", "TSLA"]:
        tickers.add(t)
    bad = {"000CVR000", "111CVR111", "PRVMF"}
    return tickers - bad


def apply_cost(ret_pct: float) -> float:
    return ret_pct - COST_BPS / 100.0


def simulate_parametric(
    close_arr: np.ndarray,
    dates: list,
    regime_map: dict,
    base_width: float,
    widen_mult: float,
    tighten_mult: float,
    use_vix: bool,
    use_reentry: bool,
    reentry_threshold_pct: float = 10.0,
    reentry_window_days: int = 15,
    reentry_position_mult: float = 1.5,
) -> list:
    """Core simulation — parametric VIX multipliers and re-entry settings."""
    n = len(close_arr)
    trades = []
    t = 0

    while t < n - 1:
        entry_price = close_arr[t]
        entry_regime = regime_map.get(dates[t], "NORMAL")

        peak = entry_price
        exit_day = n - 1
        exit_price = close_arr[n - 1]
        triggered = False

        for day in range(t + 1, n):
            price = close_arr[day]
            if use_vix:
                reg = regime_map.get(dates[day], "NORMAL")
                if reg == "HIGH_VOL":
                    mult = widen_mult
                elif reg == "LOW_VOL":
                    mult = tighten_mult
                else:
                    mult = 1.0
            else:
                mult = 1.0

            trail_pct = base_width * mult
            if price > peak:
                peak = price
            stop = peak * (1.0 - trail_pct / 100.0)

            if price <= stop:
                exit_day = day
                exit_price = price
                triggered = True
                break

        raw_ret = (exit_price - entry_price) / entry_price * 100.0
        adj_ret = apply_cost(raw_ret)
        days_held = exit_day - t

        # False cut: price recovers >5% above exit within 30 days
        false_cut = False
        if triggered and exit_day + 1 < n:
            window = close_arr[exit_day + 1: min(exit_day + 31, n)]
            if len(window) > 0 and float(np.max(window)) > exit_price * 1.05:
                false_cut = True

        trade = {
            "entry_day":         t,
            "exit_day":          exit_day,
            "entry_price":       entry_price,
            "exit_price":        exit_price,
            "raw_ret_pct":       raw_ret,
            "adj_ret_pct":       adj_ret,
            "days_held":         days_held,
            "false_cut":         false_cut,
            "triggered":         triggered,
            "entry_regime":      entry_regime,
            "reentry_fired":     False,
            "reentry_delta_pct": 0.0,
            "reentry_profitable": False,
        }

        next_t = exit_day + ENTRY_EVERY

        if use_reentry and triggered and exit_day + 1 < n:
            reentry_window_end = min(exit_day + reentry_window_days + 1, n)
            threshold_price = exit_price * (1.0 + reentry_threshold_pct / 100.0)
            for rd in range(exit_day + 1, reentry_window_end):
                if close_arr[rd] >= threshold_price:
                    reentry_price = close_arr[rd]
                    reentry_trail = base_width * reentry_position_mult
                    re_peak = reentry_price
                    re_exit_day = n - 1
                    re_exit_price = close_arr[n - 1]

                    for rday in range(rd + 1, n):
                        rprice = close_arr[rday]
                        if rprice > re_peak:
                            re_peak = rprice
                        re_stop = re_peak * (1.0 - reentry_trail / 100.0)
                        if rprice <= re_stop:
                            re_exit_day = rday
                            re_exit_price = rprice
                            break

                    re_ret = (re_exit_price - reentry_price) / reentry_price * 100.0
                    re_adj = apply_cost(re_ret)

                    trade["reentry_fired"] = True
                    trade["reentry_delta_pct"] = re_adj
                    trade["reentry_profitable"] = re_adj > 0
                    next_t = re_exit_day + ENTRY_EVERY
                    break

        trades.append(trade)
        t = next_t

    return trades


def ann_ret_from_trades(trades: list) -> float:
    if not trades:
        return 0.0
    rets = [t["adj_ret_pct"] / 100.0 for t in trades]
    days = [t["days_held"] for t in trades]
    avg_days = float(np.mean(days)) or 1.0
    return float(np.mean(rets)) * (252.0 / avg_days) * 100.0


def sharpe_from_trades(trades: list) -> float:
    if len(trades) < 3:
        return 0.0
    rets = [t["adj_ret_pct"] for t in trades]
    mu = float(np.mean(rets))
    sd = float(np.std(rets, ddof=1))
    return mu / sd if sd > 0.001 else 0.0


def compute_metrics(trades: list) -> dict:
    if not trades:
        return {"n": 0, "ann_ret": 0.0, "sharpe": 0.0, "false_cut_rate": 0.0,
                "median_days": 0.0, "n_reentries": 0, "recovery_capture_pct": 0.0}
    reentry_trades = [t for t in trades if t["reentry_fired"]]
    pos_reentry = sum(1 for t in reentry_trades if t.get("reentry_profitable", False))
    rec_pct = (pos_reentry / len(reentry_trades) * 100.0) if reentry_trades else 0.0
    return {
        "n":                    len(trades),
        "ann_ret":              round(ann_ret_from_trades(trades), 2),
        "sharpe":               round(sharpe_from_trades(trades), 3),
        "false_cut_rate":       round(float(np.mean([t["false_cut"] for t in trades])), 3),
        "median_days":          round(float(np.median([t["days_held"] for t in trades])), 1),
        "n_reentries":          len(reentry_trades),
        "recovery_capture_pct": round(rec_pct, 1),
    }


def run_stage_a(t5_tickers: list, regime_map: dict) -> tuple:
    """Stage A: sweep widen × tighten on T5_wide tickers, re-entry at exp13 defaults."""
    print("\n=== STAGE A: VIX Multiplier Sweep (T5_wide) ===")
    base_width = TIER_BASE_WIDTH["T5_wide"]

    # Baseline (static, no VIX)
    all_static = []
    for (close_arr, dates) in t5_tickers:
        t = simulate_parametric(
            close_arr, dates, regime_map, base_width,
            widen_mult=1.0, tighten_mult=1.0,
            use_vix=False, use_reentry=False
        )
        all_static.extend(t)
    static_metrics = compute_metrics(all_static)
    print(f"  Static baseline: ann_ret={static_metrics['ann_ret']:.1f}% sharpe={static_metrics['sharpe']:.3f}")

    # Exp13 defaults (VIX-only, no re-entry) for reference
    all_exp13_vix = []
    for (close_arr, dates) in t5_tickers:
        t = simulate_parametric(
            close_arr, dates, regime_map, base_width,
            widen_mult=EXP13_WIDEN, tighten_mult=EXP13_TIGHTEN,
            use_vix=True, use_reentry=False
        )
        all_exp13_vix.extend(t)
    exp13_vix_metrics = compute_metrics(all_exp13_vix)
    print(f"  Exp13 VIX-only (1.25/0.85): ann_ret={exp13_vix_metrics['ann_ret']:.1f}%")

    # Exp13 C defaults (VIX + re-entry at 10%/15d/1.5x)
    all_exp13_c = []
    for (close_arr, dates) in t5_tickers:
        t = simulate_parametric(
            close_arr, dates, regime_map, base_width,
            widen_mult=EXP13_WIDEN, tighten_mult=EXP13_TIGHTEN,
            use_vix=True, use_reentry=True,
            reentry_threshold_pct=EXP13_THRESH,
            reentry_window_days=EXP13_WINDOW,
            reentry_position_mult=EXP13_MULT,
        )
        all_exp13_c.extend(t)
    exp13_c_metrics = compute_metrics(all_exp13_c)
    print(f"  Exp13 C (1.25/0.85, 10%/15d/1.5x): ann_ret={exp13_c_metrics['ann_ret']:.1f}% "
          f"capture={exp13_c_metrics['recovery_capture_pct']:.1f}%")

    # Sweep grid
    heatmap = {}
    best_ann = -999.0
    best_params = (EXP13_WIDEN, EXP13_TIGHTEN)
    best_metrics = exp13_c_metrics

    total_cells = len(WIDEN_MULTS) * len(TIGHTEN_MULTS)
    cell = 0
    for wm in WIDEN_MULTS:
        heatmap[wm] = {}
        for tm in TIGHTEN_MULTS:
            cell += 1
            all_trades = []
            for (close_arr, dates) in t5_tickers:
                t = simulate_parametric(
                    close_arr, dates, regime_map, base_width,
                    widen_mult=wm, tighten_mult=tm,
                    use_vix=True, use_reentry=True,
                    reentry_threshold_pct=EXP13_THRESH,
                    reentry_window_days=EXP13_WINDOW,
                    reentry_position_mult=EXP13_MULT,
                )
                all_trades.extend(t)
            m = compute_metrics(all_trades)
            heatmap[wm][tm] = m
            print(f"  [{cell}/{total_cells}] widen={wm:.2f} tight={tm:.2f}: "
                  f"ann_ret={m['ann_ret']:.1f}% sharpe={m['sharpe']:.3f} "
                  f"capture={m['recovery_capture_pct']:.1f}%")
            if m["ann_ret"] > best_ann:
                best_ann = m["ann_ret"]
                best_params = (wm, tm)
                best_metrics = m

    w_star, t_star = best_params
    print(f"\nStage A optimal: widen={w_star:.2f} tighten={t_star:.2f} → "
          f"ann_ret={best_ann:.1f}% vs exp13_C={exp13_c_metrics['ann_ret']:.1f}%")

    return {
        "static_metrics":    static_metrics,
        "exp13_vix_metrics": exp13_vix_metrics,
        "exp13_c_metrics":   exp13_c_metrics,
        "heatmap":           heatmap,
        "w_star":            w_star,
        "t_star":            t_star,
        "best_metrics":      best_metrics,
    }


def run_stage_b(t5_tickers: list, regime_map: dict, w_star: float, t_star: float,
                exp13_c_ann_ret: float) -> tuple:
    """Stage B: sweep re-entry params using Stage A optimal VIX multipliers."""
    print("\n=== STAGE B: Re-entry Parameter Sweep (T5_wide) ===")
    base_width = TIER_BASE_WIDTH["T5_wide"]

    # Phase 1: threshold × window (mult fixed at 1.5)
    print("\n  Phase 1: threshold × window (mult=1.5 fixed)")
    phase1 = {}
    best_ph1_ann = -999.0
    best_thresh = EXP13_THRESH
    best_window = EXP13_WINDOW

    total = len(REENTRY_THRESHOLDS) * len(REENTRY_WINDOWS)
    cell = 0
    for thresh in REENTRY_THRESHOLDS:
        phase1[thresh] = {}
        for window in REENTRY_WINDOWS:
            cell += 1
            all_trades = []
            for (close_arr, dates) in t5_tickers:
                t = simulate_parametric(
                    close_arr, dates, regime_map, base_width,
                    widen_mult=w_star, tighten_mult=t_star,
                    use_vix=True, use_reentry=True,
                    reentry_threshold_pct=thresh,
                    reentry_window_days=window,
                    reentry_position_mult=1.5,
                )
                all_trades.extend(t)
            m = compute_metrics(all_trades)
            phase1[thresh][window] = m
            print(f"  [{cell}/{total}] thresh={thresh:.0f}% win={window}d: "
                  f"ann_ret={m['ann_ret']:.1f}% capture={m['recovery_capture_pct']:.1f}% "
                  f"n_reentry={m['n_reentries']}")
            if m["ann_ret"] > best_ph1_ann:
                best_ph1_ann = m["ann_ret"]
                best_thresh = thresh
                best_window = window

    print(f"\n  Phase 1 optimal: thresh={best_thresh:.0f}% win={best_window}d → "
          f"ann_ret={best_ph1_ann:.1f}%")

    # Phase 2: optimize re-entry position multiplier
    print("\n  Phase 2: position multiplier (thresh+window fixed)")
    phase2 = {}
    best_ph2_ann = -999.0
    best_mult = EXP13_MULT

    for mult in REENTRY_MULTS:
        all_trades = []
        for (close_arr, dates) in t5_tickers:
            t = simulate_parametric(
                close_arr, dates, regime_map, base_width,
                widen_mult=w_star, tighten_mult=t_star,
                use_vix=True, use_reentry=True,
                reentry_threshold_pct=best_thresh,
                reentry_window_days=best_window,
                reentry_position_mult=mult,
            )
            all_trades.extend(t)
        m = compute_metrics(all_trades)
        phase2[mult] = m
        print(f"  mult={mult:.2f}: ann_ret={m['ann_ret']:.1f}% sharpe={m['sharpe']:.3f} "
              f"capture={m['recovery_capture_pct']:.1f}%")
        if m["ann_ret"] > best_ph2_ann:
            best_ph2_ann = m["ann_ret"]
            best_mult = mult
            best_final_metrics = m

    print(f"\n  Phase 2 optimal: mult={best_mult:.2f} → ann_ret={best_ph2_ann:.1f}%")
    print(f"  Delta vs exp13_C: {best_ph2_ann - exp13_c_ann_ret:+.1f}pp")

    return {
        "phase1_grid":   phase1,
        "phase2_grid":   phase2,
        "best_thresh":   best_thresh,
        "best_window":   best_window,
        "best_mult":     best_mult,
        "best_metrics":  best_final_metrics,
    }


def run_cross_tier_validation(
    all_ticker_data: dict, regime_map: dict,
    w_star: float, t_star: float,
    best_thresh: float, best_window: int, best_mult: float
) -> dict:
    """Step 2: Apply calibrated params to all tiers."""
    print("\n=== STEP 2: Cross-Tier Validation ===")

    tiers_to_test = ["T2_mid_low", "T3_normal", "T4_growth", "T5_wide", "T6_very_wide"]
    results = {}

    for tier in tiers_to_test:
        base_width = TIER_BASE_WIDTH[tier]
        tickers_in_tier = [
            (info["close_arr"], info["dates"])
            for info in all_ticker_data.values()
            if info["tier"] == tier
        ]
        if not tickers_in_tier:
            print(f"  {tier}: no tickers, skipping")
            continue

        # Static baseline (A)
        all_a = []
        for (ca, d) in tickers_in_tier:
            all_a.extend(simulate_parametric(ca, d, regime_map, base_width,
                widen_mult=1.0, tighten_mult=1.0, use_vix=False, use_reentry=False))

        # Exp13 C defaults
        all_exp13 = []
        for (ca, d) in tickers_in_tier:
            all_exp13.extend(simulate_parametric(
                ca, d, regime_map, base_width,
                widen_mult=EXP13_WIDEN, tighten_mult=EXP13_TIGHTEN,
                use_vix=True, use_reentry=True,
                reentry_threshold_pct=EXP13_THRESH,
                reentry_window_days=EXP13_WINDOW,
                reentry_position_mult=EXP13_MULT,
            ))

        # Calibrated (exp15 winner)
        all_cal = []
        for (ca, d) in tickers_in_tier:
            all_cal.extend(simulate_parametric(
                ca, d, regime_map, base_width,
                widen_mult=w_star, tighten_mult=t_star,
                use_vix=True, use_reentry=True,
                reentry_threshold_pct=best_thresh,
                reentry_window_days=best_window,
                reentry_position_mult=best_mult,
            ))

        ma = compute_metrics(all_a)
        me = compute_metrics(all_exp13)
        mc = compute_metrics(all_cal)

        results[tier] = {
            "static":    ma,
            "exp13_c":   me,
            "calibrated": mc,
            "n_tickers": len(tickers_in_tier),
            "cal_vs_static": round(mc["ann_ret"] - ma["ann_ret"], 2),
            "cal_vs_exp13":  round(mc["ann_ret"] - me["ann_ret"], 2),
            "wins_vs_exp13": mc["ann_ret"] >= me["ann_ret"],
        }
        print(f"  {tier} ({len(tickers_in_tier)} tickers): "
              f"static={ma['ann_ret']:.1f}% exp13={me['ann_ret']:.1f}% "
              f"cal={mc['ann_ret']:.1f}% (Δexp13={mc['ann_ret']-me['ann_ret']:+.1f}pp)")

    n_wins = sum(1 for r in results.values() if r["wins_vs_exp13"])
    print(f"\n  Calibrated wins vs exp13 in {n_wins}/{len(results)} tiers")
    return results


def write_findings(stage_a: dict, stage_b: dict, cross_tier: dict,
                   run_date: str) -> None:
    w_star     = stage_a["w_star"]
    t_star     = stage_a["t_star"]
    best_thresh = stage_b["best_thresh"]
    best_window = stage_b["best_window"]
    best_mult   = stage_b["best_mult"]
    best_cal    = stage_b["best_metrics"]
    exp13_c     = stage_a["exp13_c_metrics"]
    static      = stage_a["static_metrics"]

    cal_vs_static = best_cal["ann_ret"] - static["ann_ret"]
    cal_vs_exp13  = best_cal["ann_ret"] - exp13_c["ann_ret"]
    n_wins = sum(1 for r in cross_tier.values() if r["wins_vs_exp13"])
    n_tiers = len(cross_tier)

    lines = []
    lines.append("# Experiment 15: VIX Multiplier + Re-Entry Threshold Calibration")
    lines.append(f"\n**Run date:** {run_date}  ")
    lines.append(f"**Sim window:** {SIM_START} to {SIM_END}  ")
    lines.append(f"**Baseline (exp13 C):** widen=1.25, tighten=0.85, thresh=10%, window=15d, mult=1.5x  ")
    lines.append(f"**Goal:** Push exp13's +7.9pp T5 lift higher; generalize across tiers\n")

    lines.append("---\n")
    lines.append("## Stage A: VIX Multiplier Heatmap (T5_wide)\n")
    lines.append("Re-entry held at exp13 defaults (10%/15d/1.5x). Cell values = annualized return (%).\n")

    # Heatmap table
    hmap = stage_a["heatmap"]
    header = "| widen \\ tighten |" + "".join(f" {tm:.2f} |" for tm in TIGHTEN_MULTS)
    sep    = "|---|" + "|".join("---" for _ in TIGHTEN_MULTS) + "|"
    lines.append(header)
    lines.append(sep)
    for wm in WIDEN_MULTS:
        row = f"| **{wm:.2f}** |"
        for tm in TIGHTEN_MULTS:
            m = hmap[wm][tm]
            marker = " ★" if (wm == w_star and tm == t_star) else ""
            row += f" {m['ann_ret']:.1f}%{marker} |"
        lines.append(row)

    lines.append(f"\n**★ Optimal:** widen={w_star:.2f}, tighten={t_star:.2f} → "
                 f"ann_ret={stage_a['best_metrics']['ann_ret']:.1f}% "
                 f"(exp13 default 1.25/0.85 = {exp13_c['ann_ret']:.1f}%)")
    delta_a = stage_a["best_metrics"]["ann_ret"] - exp13_c["ann_ret"]
    lines.append(f"**Stage A lift vs exp13 C:** {delta_a:+.1f}pp on T5_wide\n")

    lines.append("---\n")
    lines.append("## Stage B: Re-Entry Parameter Sweep (T5_wide)\n")
    lines.append(f"Using Stage A optimal: widen={w_star:.2f}, tighten={t_star:.2f}\n")

    lines.append("### Phase 1: threshold × window (mult=1.5 fixed)\n")
    p1 = stage_b["phase1_grid"]
    header = "| thresh \\ window |" + "".join(f" {w}d |" for w in REENTRY_WINDOWS)
    sep    = "|---|" + "|".join("---" for _ in REENTRY_WINDOWS) + "|"
    lines.append(header)
    lines.append(sep)
    for thresh in REENTRY_THRESHOLDS:
        row = f"| **{thresh:.0f}%** |"
        for window in REENTRY_WINDOWS:
            m = p1[thresh][window]
            marker = " ★" if (thresh == best_thresh and window == best_window) else ""
            row += f" {m['ann_ret']:.1f}%{marker} |"
        lines.append(row)

    lines.append(f"\n**★ Best (Phase 1):** thresh={best_thresh:.0f}%, window={best_window}d, "
                 f"ann_ret={stage_b['phase1_grid'][best_thresh][best_window]['ann_ret']:.1f}%\n")

    lines.append("### Phase 2: position multiplier (thresh+window fixed)\n")
    lines.append("| mult | ann_ret | sharpe | capture_rate |")
    lines.append("|---|---|---|---|")
    p2 = stage_b["phase2_grid"]
    for mult in REENTRY_MULTS:
        m = p2[mult]
        star = " ★" if mult == best_mult else ""
        lines.append(f"| {mult:.2f}x{star} | {m['ann_ret']:.1f}% | "
                     f"{m['sharpe']:.3f} | {m['recovery_capture_pct']:.1f}% |")

    lines.append(f"\n**Calibrated winner:** widen={w_star:.2f}, tighten={t_star:.2f}, "
                 f"thresh={best_thresh:.0f}%, window={best_window}d, mult={best_mult:.2f}x")
    lines.append(f"**T5 ann_ret:** {best_cal['ann_ret']:.1f}% | "
                 f"**Sharpe:** {best_cal['sharpe']:.3f} | "
                 f"**Capture rate:** {best_cal['recovery_capture_pct']:.1f}%")
    lines.append(f"**vs static baseline:** {cal_vs_static:+.1f}pp | "
                 f"**vs exp13 C:** {cal_vs_exp13:+.1f}pp\n")

    lines.append("---\n")
    lines.append("## Step 2: Cross-Tier Validation\n")
    lines.append("| Tier | Static | Exp13 C | Calibrated | Δ vs Static | Δ vs Exp13 | Wins? |")
    lines.append("|---|---|---|---|---|---|---|")
    for tier in ["T2_mid_low", "T3_normal", "T4_growth", "T5_wide", "T6_very_wide"]:
        if tier not in cross_tier:
            continue
        r = cross_tier[tier]
        win_icon = "✓" if r["wins_vs_exp13"] else "✕"
        lines.append(f"| {tier} | {r['static']['ann_ret']:.1f}% | {r['exp13_c']['ann_ret']:.1f}% | "
                     f"{r['calibrated']['ann_ret']:.1f}% | {r['cal_vs_static']:+.1f}pp | "
                     f"{r['cal_vs_exp13']:+.1f}pp | {win_icon} |")

    lines.append(f"\n**Cross-tier verdict:** Calibrated wins vs exp13 in {n_wins}/{n_tiers} tiers tested\n")

    lines.append("---\n")
    lines.append("## Narrative\n")

    a_sensitivity = "suggesting the exp13 defaults were already near-optimal for VIX multiplier choice" if abs(delta_a) < 2.0 else "showing meaningful sensitivity to multiplier calibration"
    lines.append(
        f"Stage A swept 15 VIX multiplier combinations on T5_wide (speculative tier — PLTR, "
        f"highest exp13 lift at +36.2pp). The optimal VIX multipliers found were widen={w_star:.2f}x "
        f"(HIGH_VOL) and tighten={t_star:.2f}x (LOW_VOL), vs exp13 defaults 1.25x/0.85x. "
        f"This produced {delta_a:+.1f}pp improvement over exp13 C on T5, {a_sensitivity}."
    )

    ph1_best = stage_b["phase1_grid"][best_thresh][best_window]
    if best_thresh < 10:
        thresh_desc = "much more aggressive than exp13 defaults (10%/15d)"
    elif best_thresh == 10 and best_window == 15:
        thresh_desc = "consistent with exp13 defaults (10%/15d)"
    else:
        thresh_desc = "a meaningful shift from exp13 defaults (10%/15d)"
    capture_change = "improved" if best_cal["recovery_capture_pct"] > 28.7 else ("unchanged" if best_cal["recovery_capture_pct"] == 28.7 else "reduced")
    lines.append(
        f"\nStage B optimized re-entry parameters. Phase 1 (30 cells: threshold x window) found "
        f"thresh={best_thresh:.0f}%/window={best_window}d optimal (ann_ret={ph1_best['ann_ret']:.1f}%), "
        f"{thresh_desc}. "
        f"Phase 2 (position multiplier sweep) found {best_mult:.2f}x optimal. "
        f"Final recovery capture rate: {best_cal['recovery_capture_pct']:.1f}% "
        f"({capture_change} vs exp13's 28.7%)."
    )

    if cal_vs_exp13 >= 3.0:
        verdict = (
            f"The calibrated combination adds {cal_vs_exp13:+.1f}pp over exp13 C (>{3.0}pp threshold) "
            f"and {cal_vs_static:+.1f}pp over the static baseline — ACTIONABLE. "
            f"Recommended defaults for trailing_stops.py: widen={w_star:.2f}x in HIGH_VOL, "
            f"tighten={t_star:.2f}x in LOW_VOL, re-entry at {best_thresh:.0f}% recovery within "
            f"{best_window} trading days at {best_mult:.2f}x base width. "
            f"Cross-tier generalization: {n_wins}/{n_tiers} tiers improved — "
            f"{'strong generalization, safe to apply broadly' if n_wins >= 4 else 'partial generalization; consider T5-specific override vs per-tier calibration'}."
        )
    elif cal_vs_exp13 > 0:
        verdict = (
            f"The calibrated combination adds {cal_vs_exp13:+.1f}pp over exp13 C but falls below the "
            f"3pp actionability threshold — MARGINAL. Exp13 defaults (1.25/0.85, 10%/15d/1.5x) are "
            f"already near-optimal on T5_wide. Cross-tier: {n_wins}/{n_tiers} tiers improved. "
            f"Keep exp13 C defaults; flag for re-test with longer OOS window (2015-2025)."
        )
    else:
        verdict = (
            f"The calibrated combination shows NO improvement over exp13 C ({cal_vs_exp13:+.1f}pp) — "
            f"NULL RESULT. Exp13 defaults (1.25/0.85, 10%/15d/1.5x) are already near-optimal. "
            f"Further parameter sweeping is unlikely to yield meaningful gains on this universe/window."
        )
    lines.append(f"\n{verdict}")

    lines.append("\n---\n")
    lines.append("## Recommended Exp 16\n")

    if cal_vs_exp13 >= 3.0 and n_wins >= 4:
        lines.append(
            "**Exp 16 (Live integration of calibrated trailing stops):** "
            f"Calibrated VIX-conditional trailing stops (widen={w_star:.2f}x, tighten={t_star:.2f}x, "
            f"re-entry thresh={best_thresh:.0f}%/window={best_window}d/mult={best_mult:.2f}x) "
            "are ready for integration into trailing_stops.py. "
            "Build a VIX-aware trailing stop calculator that reads the live VIX from yfinance, "
            "classifies regime (>22=HIGH_VOL, <15=LOW_VOL), applies multipliers to per-tier base widths, "
            "and tracks re-entry opportunities for recently-triggered positions. "
            "Verify on 2015-2019 OOS window before production deploy."
        )
    elif n_wins < 3:
        lines.append(
            "**Exp 16 (Per-tier calibration):** "
            "The universal calibrated params didn't generalize broadly. "
            "Test per-tier optimal VIX multipliers separately: run Stage A independently for "
            "T2_mid_low, T3_normal, T4_growth, T6_very_wide. "
            "Build a tier-specific multiplier table rather than one universal setting. "
            "Expected payoff: +3-8pp per tier with tailored settings."
        )
    else:
        lines.append(
            "**Exp 16 (ATR-normalized trailing stops):** "
            "Fixed-pct VIX-conditional trails have been thoroughly characterized. "
            "Test Average True Range (ATR) as the trailing stop mechanism instead: "
            "stop = peak − N×ATR(14d), which self-adapts to volatility by construction. "
            "Sweep N ∈ [1.5, 2.0, 2.5, 3.0, 4.0] across tiers. ATR trails may outperform "
            "fixed-pct because they adapt continuously rather than at VIX thresholds."
        )

    (OUTPUT_DIR / "exp15_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nFindings written to output/exp15_findings.md")


def main():
    print(f"Experiment 15 — VIX multiplier + re-entry calibration ({datetime.today().strftime('%Y-%m-%d')})")

    regime_map = build_vix_regime_map()
    print(f"Regime map: {len(regime_map)} days loaded from cache")

    with open("universe.yaml", encoding="utf-8") as f:
        universe = yaml.safe_load(f)

    cache = load_exp6_cache()
    tickers = sorted(collect_tickers(universe))
    print(f"Universe: {len(tickers)} tickers")

    all_ticker_data = {}
    skip = []
    for ticker in tickers:
        s = get_ticker_series(ticker, cache)
        if s is None:
            skip.append(ticker)
            continue
        close_arr = s.values.astype(float)
        dates = [str(idx.date()) for idx in s.index]
        returns = pd.Series(close_arr).pct_change().dropna()
        vol_pct = float(returns.tail(90).std() * 100)
        tier = classify_tier(vol_pct)
        all_ticker_data[ticker] = {
            "close_arr": close_arr,
            "dates":     dates,
            "vol_pct":   vol_pct,
            "tier":      tier,
        }

    print(f"Loaded {len(all_ticker_data)} tickers (skipped: {skip})")

    # T5_wide tickers for Stage A and B
    t5_tickers = [
        (info["close_arr"], info["dates"])
        for info in all_ticker_data.values()
        if info["tier"] == "T5_wide"
    ]
    print(f"T5_wide tickers: {sum(1 for info in all_ticker_data.values() if info['tier'] == 'T5_wide')}")

    if not t5_tickers:
        print("ERROR: No T5_wide tickers found — aborting")
        return

    # Stage A
    stage_a = run_stage_a(t5_tickers, regime_map)

    # Stage B
    stage_b = run_stage_b(
        t5_tickers, regime_map,
        stage_a["w_star"], stage_a["t_star"],
        stage_a["exp13_c_metrics"]["ann_ret"]
    )

    # Cross-tier validation
    cross_tier = run_cross_tier_validation(
        all_ticker_data, regime_map,
        stage_a["w_star"], stage_a["t_star"],
        stage_b["best_thresh"], stage_b["best_window"], stage_b["best_mult"]
    )

    # Save raw JSON
    def _safe(x):
        if isinstance(x, (np.floating, np.integer)):
            return float(x)
        return x

    raw_out = {
        "meta": {
            "run_date":    datetime.today().strftime("%Y-%m-%d"),
            "sim_start":   SIM_START,
            "sim_end":     SIM_END,
            "n_tickers":   len(all_ticker_data),
            "skipped":     skip,
            "n_t5_tickers": len(t5_tickers),
        },
        "stage_a": {
            "static_metrics":    stage_a["static_metrics"],
            "exp13_c_metrics":   stage_a["exp13_c_metrics"],
            "w_star":            stage_a["w_star"],
            "t_star":            stage_a["t_star"],
            "best_metrics":      stage_a["best_metrics"],
        },
        "stage_b": {
            "best_thresh":  stage_b["best_thresh"],
            "best_window":  stage_b["best_window"],
            "best_mult":    stage_b["best_mult"],
            "best_metrics": stage_b["best_metrics"],
        },
        "cross_tier": cross_tier,
    }

    (OUTPUT_DIR / "exp15_results.json").write_text(
        json.dumps(raw_out, indent=2, default=_safe), encoding="utf-8"
    )
    print("Raw results saved to output/exp15_results.json")

    write_findings(stage_a, stage_b, cross_tier, datetime.today().strftime("%Y-%m-%d"))


if __name__ == "__main__":
    main()
