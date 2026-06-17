"""
Experiment 13: VIX-conditional trail widths + re-entry rule.

Variants:
  A — static base-width (exp6 Sharpe-optimal per tier)
  B — VIX-conditional: 1.25x HIGH_VOL (>22), 0.85x LOW_VOL (<15), 1.0x NORMAL
  C — VIX-conditional + re-entry: if price recovers >10% above exit within 15 days, re-enter at 1.5x base

Addresses exp5 V-recovery failure and exp6 recommendation.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import yfinance as yf
import yaml

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXP6_CACHE = OUTPUT_DIR / "exp6_ohlcv_cache.json"
VIX_CACHE  = OUTPUT_DIR / "exp13_vix_cache.json"

SIM_START = "2020-01-01"
SIM_END   = "2025-04-30"
COST_BPS  = 5  # round-trip cost (5 bps = 0.05%)
ENTRY_EVERY = 30  # rolling entry cadence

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


def classify_tier(daily_vol_pct: float) -> str:
    if daily_vol_pct < 1.0: return "T1_low"
    if daily_vol_pct < 1.8: return "T2_mid_low"
    if daily_vol_pct < 2.5: return "T3_normal"
    if daily_vol_pct < 3.5: return "T4_growth"
    if daily_vol_pct < 5.0: return "T5_wide"
    return "T6_very_wide"


# ── VIX panel ─────────────────────────────────────────────────────────────────
def build_vix_regime_map() -> dict:
    """Returns {date_str: regime_str} for SIM_START..SIM_END."""
    if VIX_CACHE.exists():
        try:
            return json.loads(VIX_CACHE.read_text(encoding="utf-8"))
        except Exception:
            pass

    print("Fetching ^VIX...")
    start_pad = (datetime.strptime(SIM_START, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    df = yf.download("^VIX", start=start_pad, end=SIM_END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].rename(columns={"Close": "vix"}).dropna()
    df["vix_5d"] = df["vix"].rolling(5, min_periods=3).mean()

    def _regime(v):
        if pd.isna(v): return "NORMAL"
        if v > 22:     return "HIGH_VOL"
        if v < 15:     return "LOW_VOL"
        return "NORMAL"

    df["regime"] = df["vix_5d"].apply(_regime)

    regime_map = {str(idx.date()): row["regime"] for idx, row in df.iterrows()}
    VIX_CACHE.write_text(json.dumps(regime_map), encoding="utf-8")
    print(f"  VIX rows: {len(df)}")
    return regime_map


# ── OHLCV loading ──────────────────────────────────────────────────────────────
def load_exp6_cache() -> dict:
    if EXP6_CACHE.exists():
        return json.loads(EXP6_CACHE.read_text(encoding="utf-8"))
    return {}


def get_ticker_series(ticker: str, cache: dict) -> pd.Series | None:
    """Returns Close Series (DatetimeIndex) filtered to SIM_START..SIM_END."""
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


# ── Core simulation ────────────────────────────────────────────────────────────
def apply_cost(ret_pct: float) -> float:
    return ret_pct - COST_BPS / 100.0  # 5 bps = 0.05%


def vix_multiplier(regime: str) -> float:
    if regime == "HIGH_VOL": return 1.25
    if regime == "LOW_VOL":  return 0.85
    return 1.0


def simulate_variant(
    close_arr: np.ndarray,
    dates: list,         # list of date strings aligned with close_arr
    regime_map: dict,
    base_width: float,
    use_vix: bool,
    use_reentry: bool,
) -> list[dict]:
    n = len(close_arr)
    trades = []
    t = 0

    while t < n - 1:
        entry_price = close_arr[t]
        entry_regime = regime_map.get(dates[t], "NORMAL")

        peak = entry_price
        # Dynamic stop: recalculated each day based on current VIX regime
        # For variant A: trail_pct fixed throughout

        exit_day = n - 1
        exit_price = close_arr[n - 1]
        triggered = False

        for day in range(t + 1, n):
            price = close_arr[day]
            reg = regime_map.get(dates[day], "NORMAL") if use_vix else "NORMAL"
            trail_pct = base_width * vix_multiplier(reg) if use_vix else base_width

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
            "entry_day":       t,
            "exit_day":        exit_day,
            "entry_price":     entry_price,
            "exit_price":      exit_price,
            "raw_ret_pct":     raw_ret,
            "adj_ret_pct":     adj_ret,
            "days_held":       days_held,
            "false_cut":       false_cut,
            "triggered":       triggered,
            "entry_regime":    entry_regime,
            "reentry_fired":   False,
            "reentry_delta_pct": 0.0,
        }

        next_t = exit_day + ENTRY_EVERY

        # Re-entry rule (Variant C only)
        if use_reentry and triggered and exit_day + 1 < n:
            reentry_window_end = min(exit_day + 16, n)  # up to 15 trading days
            for rd in range(exit_day + 1, reentry_window_end):
                if close_arr[rd] > exit_price * 1.10:
                    # Fire re-entry at 1.5x base width
                    reentry_price = close_arr[rd]
                    reentry_trail = base_width * 1.5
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
                    next_t = re_exit_day + ENTRY_EVERY
                    break

        trades.append(trade)
        t = next_t

    return trades


# ── Metrics ───────────────────────────────────────────────────────────────────
def ann_ret_from_trades(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    rets = [t["adj_ret_pct"] / 100.0 for t in trades]
    days = [t["days_held"] for t in trades]
    avg_days = float(np.mean(days)) or 1.0
    return float(np.mean(rets)) * (252.0 / avg_days) * 100.0


def sharpe_from_trades(trades: list[dict]) -> float:
    if len(trades) < 3:
        return 0.0
    rets = [t["adj_ret_pct"] for t in trades]
    mu = float(np.mean(rets))
    sd = float(np.std(rets, ddof=1))
    return mu / sd if sd > 0.001 else 0.0


def compute_metrics(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "ann_ret": 0.0, "sharpe": 0.0, "false_cut_rate": 0.0,
                "median_days": 0.0, "n_reentries": 0, "recovery_capture_pct": 0.0}
    reentry_trades = [t for t in trades if t["reentry_fired"]]
    pos_reentry = sum(1 for t in reentry_trades if t["reentry_delta_pct"] > 0)
    rec_pct = (pos_reentry / len(reentry_trades) * 100.0) if reentry_trades else 0.0
    return {
        "n":                   len(trades),
        "ann_ret":             round(ann_ret_from_trades(trades), 2),
        "sharpe":              round(sharpe_from_trades(trades), 3),
        "false_cut_rate":      round(float(np.mean([t["false_cut"] for t in trades])), 3),
        "median_days":         round(float(np.median([t["days_held"] for t in trades])), 1),
        "n_reentries":         len(reentry_trades),
        "recovery_capture_pct": round(rec_pct, 1),
    }


def per_regime_metrics(trades: list[dict]) -> dict:
    result = {}
    for reg in ["HIGH_VOL", "LOW_VOL", "NORMAL"]:
        sub = [t for t in trades if t["entry_regime"] == reg]
        if not sub:
            result[reg] = {"n": 0, "ann_ret": 0.0, "sharpe": 0.0, "false_cut_rate": 0.0}
        else:
            result[reg] = {
                "n":             len(sub),
                "ann_ret":       round(ann_ret_from_trades(sub), 2),
                "sharpe":        round(sharpe_from_trades(sub), 3),
                "false_cut_rate": round(float(np.mean([t["false_cut"] for t in sub])), 3),
            }
    return result


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    regime_map = build_vix_regime_map()
    print(f"Regime map: {len(regime_map)} days")

    # Regime distribution for context
    regime_counts = defaultdict(int)
    for v in regime_map.values():
        regime_counts[v] += 1
    print(f"Regime counts: {dict(regime_counts)}")

    with open("universe.yaml", encoding="utf-8") as f:
        universe = yaml.safe_load(f)
    tickers = sorted(collect_tickers(universe))
    print(f"Universe: {len(tickers)} tickers")

    cache = load_exp6_cache()

    # Classify tickers + load price series
    ticker_data = {}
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
        ticker_data[ticker] = {
            "close_arr": close_arr,
            "dates":     dates,
            "vol_pct":   vol_pct,
            "tier":      tier,
            "n_days":    len(close_arr),
        }
        print(f"  {ticker}: vol={vol_pct:.2f}%/d tier={tier} days={len(close_arr)}")

    print(f"\nSimulating {len(ticker_data)} tickers (skipped: {skip})")

    # Accumulate per tier × variant
    tier_variant_trades: dict[str, dict[str, list]] = defaultdict(lambda: {"A": [], "B": [], "C": []})
    ticker_results = {}

    for ticker, info in ticker_data.items():
        close_arr = info["close_arr"]
        dates     = info["dates"]
        tier      = info["tier"]
        base_w    = TIER_BASE_WIDTH[tier]

        trades_A = simulate_variant(close_arr, dates, regime_map, base_w, use_vix=False, use_reentry=False)
        trades_B = simulate_variant(close_arr, dates, regime_map, base_w, use_vix=True,  use_reentry=False)
        trades_C = simulate_variant(close_arr, dates, regime_map, base_w, use_vix=True,  use_reentry=True)

        tier_variant_trades[tier]["A"].extend(trades_A)
        tier_variant_trades[tier]["B"].extend(trades_B)
        tier_variant_trades[tier]["C"].extend(trades_C)

        ticker_results[ticker] = {
            "tier":    tier,
            "vol_pct": info["vol_pct"],
            "A": compute_metrics(trades_A),
            "B": compute_metrics(trades_B),
            "C": compute_metrics(trades_C),
        }
        print(f"  {ticker} [{tier}] A={ticker_results[ticker]['A']['ann_ret']:.1f}%"
              f" B={ticker_results[ticker]['B']['ann_ret']:.1f}%"
              f" C={ticker_results[ticker]['C']['ann_ret']:.1f}%")

    # Per-tier aggregate
    tier_results = {}
    for tier in sorted(tier_variant_trades.keys()):
        var = tier_variant_trades[tier]
        tier_results[tier] = {
            "A": compute_metrics(var["A"]),
            "B": compute_metrics(var["B"]),
            "C": compute_metrics(var["C"]),
            "regime_breakdown": {
                "A": per_regime_metrics(var["A"]),
                "B": per_regime_metrics(var["B"]),
                "C": per_regime_metrics(var["C"]),
            },
            "n_tickers": sum(1 for tr in ticker_results.values() if tr["tier"] == tier),
        }

    # Aggregate across all tiers (weighted by n_trades)
    agg = {v: {"n": 0, "ann_ret_sum": 0.0, "sharpe_sum": 0.0,
               "false_cut_sum": 0.0, "n_reentries": 0} for v in ["A", "B", "C"]}
    all_trades = {"A": [], "B": [], "C": []}
    for tier in tier_variant_trades:
        for v in ["A", "B", "C"]:
            all_trades[v].extend(tier_variant_trades[tier][v])

    agg_metrics = {
        "A": compute_metrics(all_trades["A"]),
        "B": compute_metrics(all_trades["B"]),
        "C": compute_metrics(all_trades["C"]),
    }

    print(f"\nAggregate: A={agg_metrics['A']['ann_ret']:.1f}%/{agg_metrics['A']['sharpe']:.3f}"
          f" B={agg_metrics['B']['ann_ret']:.1f}%/{agg_metrics['B']['sharpe']:.3f}"
          f" C={agg_metrics['C']['ann_ret']:.1f}%/{agg_metrics['C']['sharpe']:.3f}")

    # Per-regime aggregate
    agg_regime = {
        "A": per_regime_metrics(all_trades["A"]),
        "B": per_regime_metrics(all_trades["B"]),
        "C": per_regime_metrics(all_trades["C"]),
    }

    raw_out = {
        "meta": {"run_date": datetime.today().strftime("%Y-%m-%d"), "sim_start": SIM_START,
                 "sim_end": SIM_END, "n_tickers": len(ticker_data), "skipped": skip,
                 "regime_counts": dict(regime_counts)},
        "tier_results":   tier_results,
        "agg_metrics":    agg_metrics,
        "agg_regime":     agg_regime,
        "ticker_results": ticker_results,
    }
    # JSON-safe: convert numpy types
    (OUTPUT_DIR / "exp13_results.json").write_text(
        json.dumps(raw_out, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x),
        encoding="utf-8"
    )
    print("Raw results saved to output/exp13_results.json")

    write_findings(tier_results, agg_metrics, agg_regime, ticker_results, raw_out["meta"])
    print("Findings written to output/exp13_findings.md")


def write_findings(tier_results, agg_metrics, agg_regime, ticker_results, meta):
    lines = []
    lines.append("# Experiment 13: VIX-Conditional Trail Widths + Re-Entry Rule")
    lines.append(f"\n**Run date:** {meta['run_date']}  \n**Sim window:** {meta['sim_start']} to {meta['sim_end']}  ")
    lines.append(f"**Tickers simulated:** {meta['n_tickers']}  ")
    lines.append(f"**Skipped:** {', '.join(meta['skipped']) if meta['skipped'] else 'none'}  ")
    lines.append(f"**VIX regimes:** HIGH_VOL={meta['regime_counts'].get('HIGH_VOL',0)}d, "
                 f"LOW_VOL={meta['regime_counts'].get('LOW_VOL',0)}d, "
                 f"NORMAL={meta['regime_counts'].get('NORMAL',0)}d")

    lines.append("\n## Variants\n")
    lines.append("- **A (baseline):** per-tier optimal width from exp6, static throughout")
    lines.append("- **B (VIX-cond):** width × 1.25 when VIX 5d > 22, × 0.85 when VIX 5d < 15, × 1.0 otherwise (applied dynamically each day)")
    lines.append("- **C (VIX-cond + re-entry):** same as B, plus if stopped-out and price recovers >10% within 15 days, re-enter at 1.5× base width")
    lines.append("\nBase widths: T1=30%, T2=22%, T3=30%, T4=18%, T5=22%, T6=18% (from exp6 Sharpe-optimal)")

    lines.append("\n---\n")
    lines.append("## Aggregate Results (all tiers combined)\n")
    lines.append("| Metric | Variant A | Variant B | B vs A | Variant C | C vs A |")
    lines.append("|---|---|---|---|---|---|")
    A, B, C = agg_metrics["A"], agg_metrics["B"], agg_metrics["C"]
    lines.append(f"| Ann. return (after 5bps) | {A['ann_ret']:.1f}% | {B['ann_ret']:.1f}% | {B['ann_ret']-A['ann_ret']:+.1f}pp | {C['ann_ret']:.1f}% | {C['ann_ret']-A['ann_ret']:+.1f}pp |")
    lines.append(f"| Sharpe | {A['sharpe']:.3f} | {B['sharpe']:.3f} | {B['sharpe']-A['sharpe']:+.3f} | {C['sharpe']:.3f} | {C['sharpe']-A['sharpe']:+.3f} |")
    lines.append(f"| False-cut rate | {A['false_cut_rate']:.1%} | {B['false_cut_rate']:.1%} | {B['false_cut_rate']-A['false_cut_rate']:+.1%} | {C['false_cut_rate']:.1%} | {C['false_cut_rate']-A['false_cut_rate']:+.1%} |")
    lines.append(f"| Median days held | {A['median_days']:.0f} | {B['median_days']:.0f} | {B['median_days']-A['median_days']:+.0f} | {C['median_days']:.0f} | {C['median_days']-A['median_days']:+.0f} |")
    lines.append(f"| N trades | {A['n']} | {B['n']} | — | {C['n']} | — |")
    lines.append(f"| Re-entries fired | — | — | — | {C['n_reentries']} | — |")
    lines.append(f"| Recovery capture % | — | — | — | {C['recovery_capture_pct']:.1f}% | — |")

    C_vs_A_ann = C['ann_ret'] - A['ann_ret']
    if C_vs_A_ann >= 3.0:
        lines.append(f"\n**ACTION FLAG: Variant C beats baseline by {C_vs_A_ann:.1f}pp annualized — ACTIONABLE**")
    elif C_vs_A_ann >= 1.0:
        lines.append(f"\n*Variant C shows modest improvement (+{C_vs_A_ann:.1f}pp) — worth further testing*")
    else:
        lines.append(f"\n*Variant C shows marginal or no improvement ({C_vs_A_ann:+.1f}pp) — not actionable at this threshold*")

    lines.append("\n---\n")
    lines.append("## Per-Tier Results\n")

    best_per_tier = {}
    for tier in sorted(tier_results.keys()):
        tr = tier_results[tier]
        A, B, C = tr["A"], tr["B"], tr["C"]
        label = TIER_LABELS.get(tier, tier)
        base_w = TIER_BASE_WIDTH[tier]

        # Best variant by annualized return
        best_v = max(["A", "B", "C"], key=lambda v: tr[v]["ann_ret"])
        best_per_tier[tier] = best_v

        lines.append(f"### {tier} — {label}  (base width: {base_w}%)\n")
        lines.append("| Metric | A (static) | B (VIX-cond) | B vs A | C (VIX+re-entry) | C vs A |")
        lines.append("|---|---|---|---|---|---|")
        lines.append(f"| Ann. return | {A['ann_ret']:.1f}% | {B['ann_ret']:.1f}% | {B['ann_ret']-A['ann_ret']:+.1f}pp | {C['ann_ret']:.1f}% | {C['ann_ret']-A['ann_ret']:+.1f}pp |")
        lines.append(f"| Sharpe | {A['sharpe']:.3f} | {B['sharpe']:.3f} | {B['sharpe']-A['sharpe']:+.3f} | {C['sharpe']:.3f} | {C['sharpe']-A['sharpe']:+.3f} |")
        lines.append(f"| False-cut rate | {A['false_cut_rate']:.1%} | {B['false_cut_rate']:.1%} | {B['false_cut_rate']-A['false_cut_rate']:+.1%} | {C['false_cut_rate']:.1%} | {C['false_cut_rate']-A['false_cut_rate']:+.1%} |")
        lines.append(f"| Median days | {A['median_days']:.0f} | {B['median_days']:.0f} | — | {C['median_days']:.0f} | — |")
        lines.append(f"| N trades | {A['n']} | {B['n']} | — | {C['n']} | — |")
        if C["n_reentries"] > 0:
            lines.append(f"| Re-entries | — | — | — | {C['n_reentries']} ({C['recovery_capture_pct']:.0f}% profitable) | — |")
        lines.append(f"\n**Best variant:** {best_v}")
        lines.append("")

    lines.append("---\n")
    lines.append("## Per-Regime Alpha Contribution\n")
    lines.append("### How much alpha came from each VIX regime?\n")
    lines.append("| Regime | A ann_ret | B ann_ret | B delta | C ann_ret | C delta |")
    lines.append("|---|---|---|---|---|---|")
    for reg in ["HIGH_VOL", "LOW_VOL", "NORMAL"]:
        a_reg = agg_regime["A"][reg]
        b_reg = agg_regime["B"][reg]
        c_reg = agg_regime["C"][reg]
        lines.append(f"| {reg} (n_A={a_reg['n']}) | {a_reg['ann_ret']:.1f}% | {b_reg['ann_ret']:.1f}% | {b_reg['ann_ret']-a_reg['ann_ret']:+.1f}pp | {c_reg['ann_ret']:.1f}% | {c_reg['ann_ret']-a_reg['ann_ret']:+.1f}pp |")

    lines.append("\n*Note: per-regime n differs across variants because re-entry in C shifts subsequent entry days/regimes.*")

    lines.append("\n---\n")
    lines.append("## Best Variant Per Tier\n")
    lines.append("| Tier | Best Variant | VIX-cond adds alpha? |")
    lines.append("|---|---|---|")
    for tier in sorted(best_per_tier.keys()):
        bv = best_per_tier[tier]
        vix_wins = "Yes" if bv in ["B", "C"] else "No (static A wins)"
        lines.append(f"| {tier} | {bv} | {vix_wins} |")

    lines.append("\n---\n")
    lines.append("## Narrative\n")

    agg_A = agg_metrics["A"]
    agg_B = agg_metrics["B"]
    agg_C = agg_metrics["C"]
    b_delta = agg_B["ann_ret"] - agg_A["ann_ret"]
    c_delta = agg_C["ann_ret"] - agg_A["ann_ret"]
    fc_b_delta = agg_B["false_cut_rate"] - agg_A["false_cut_rate"]
    fc_c_delta = agg_C["false_cut_rate"] - agg_A["false_cut_rate"]

    n_vix_wins = sum(1 for v in best_per_tier.values() if v in ["B", "C"])

    lines.append(f"VIX-conditional trail widths (Variant B) produced a {b_delta:+.1f}pp annualized return delta vs static baseline (Variant A), "
                 f"with false-cut rate {fc_b_delta:+.1%}. This tests whether widening trail stops during HIGH_VOL regimes (VIX 5d > 22) "
                 f"prevents premature exits during transient panic spikes and tightening during LOW_VOL regimes locks in gains more efficiently. "
                 f"VIX-conditional logic improved performance in {n_vix_wins}/6 tiers by annualized return.")

    lines.append(f"\nThe re-entry rule (Variant C) adds {c_delta-b_delta:+.1f}pp beyond Variant B ({c_delta:+.1f}pp vs baseline). "
                 f"When Variant C fires a re-entry ({agg_C['n_reentries']} events total), "
                 f"{agg_C['recovery_capture_pct']:.0f}% of those re-entry sub-trades were profitable. "
                 f"{'This is a meaningful recovery capture rate, suggesting the V-recovery failure mode (exp5) is addressable via re-entry.' if agg_C['recovery_capture_pct'] > 50 else 'The mixed recovery rate suggests noise in re-entry signals — the 15-day window may catch some momentum continuation but also some dead-cat bounces.'} "
                 f"False-cut rate under C vs A: {fc_c_delta:+.1%}.")

    lines.append(f"\nAggregate verdict: {'Variant C is actionable — the combined VIX-conditional + re-entry system delivers meaningful improvement over static trails.' if c_delta >= 3.0 else 'Neither variant clears the 3pp actionability threshold. VIX-conditional dynamics appear to trade off one source of error for another rather than eliminate false cuts net.'} "
                 f"The 2020-2025 window covers COVID crash, 2022 rate shock, and 2023-2025 AI bull — regime diversity is adequate for a signal check, though not a full OOS validation.")

    lines.append("\n---\n")
    lines.append("## Recommended Exp 14\n")

    if c_delta >= 3.0:
        lines.append(
            "**Exp 14 (VIX threshold calibration):** Variant C clears the actionability bar. "
            "Sweep re-entry threshold (5%, 10%, 15%, 20% recovery) and window length (5, 10, 15, 20 trading days) "
            "to find the optimal re-entry sensitivity. Also test VIX multipliers beyond 1.25/0.85 (e.g. 1.5x/0.75x). "
            "If calibrated C beats A by 5pp+, incorporate conditional width into trailing_stops.py as a live feature."
        )
    elif b_delta > 0 or c_delta > 0:
        lines.append(
            "**Exp 14 (regime-conditional position sizing):** VIX-conditional trail shows directional improvement "
            "but below actionability threshold. Rather than trail widths alone, test position size scaling: "
            "reduce size 0.75x in HIGH_VOL, increase 1.25x in LOW_VOL. This directly addresses the exp11 V-recovery "
            "insight (inst_score gate holds through brief corrections) — sizing down during panic and up during calm "
            "may improve Sharpe without needing the trail-width complexity. "
            "Combine with inst_threshold=0.03, ml_confirm=False (exp11 winner config)."
        )
    else:
        lines.append(
            "**Exp 14 (ATR-based trailing stops):** VIX-conditional fixed-percentage trails did not add alpha. "
            "Instead, test Average True Range (ATR) normalized trails: stop = peak - N×ATR(14d). "
            "ATR is already VIX-adaptive by construction (expands in volatile regimes, contracts in calm ones) "
            "without needing an explicit VIX gate. Sweep N in [2, 3, 4, 5] across tiers. "
            "This tests whether the fundamental issue is the fixed-pct model, not the VIX overlay."
        )

    findings_path = OUTPUT_DIR / "exp13_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
