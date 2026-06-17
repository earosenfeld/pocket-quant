"""
Experiment 6: Trailing stop vol-tier optimization.

Sweeps trail widths [6..30]% across 4 vol tiers for all tickers in universe.yaml
current_holdings + watchlist. Determines optimal trail width per tier vs current
heuristics (10/13/16/20/25/30).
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
CACHE_FILE = OUTPUT_DIR / "exp6_ohlcv_cache.json"

# ── Vol tier cutoffs (daily vol %) matching trailing_stops.py ────────────────
def classify_tier(daily_vol_pct: float) -> str:
    if daily_vol_pct < 1.0:
        return "T1_low"        # TIGHT 10%
    if daily_vol_pct < 1.8:
        return "T2_mid_low"    # TIGHT-NORMAL 13%
    if daily_vol_pct < 2.5:
        return "T3_normal"     # NORMAL 16%
    if daily_vol_pct < 3.5:
        return "T4_growth"     # WIDER 20%
    if daily_vol_pct < 5.0:
        return "T5_wide"       # WIDE 25%
    return "T6_very_wide"      # VERY WIDE 30%

CURRENT_HEURISTIC = {
    "T1_low":       10.0,
    "T2_mid_low":   13.0,
    "T3_normal":    16.0,
    "T4_growth":    20.0,
    "T5_wide":      25.0,
    "T6_very_wide": 30.0,
}

TIER_LABELS = {
    "T1_low":       "Low-vol (<1%/d) — ETFs, defensives",
    "T2_mid_low":   "Mid-low (1-1.8%/d) — KO, JNJ, SCHD",
    "T3_normal":    "Normal (1.8-2.5%/d) — MSFT, GOOGL",
    "T4_growth":    "Growth (2.5-3.5%/d) — NVDA, TSLA",
    "T5_wide":      "Speculative (3.5-5%/d) — PLTR, POET",
    "T6_very_wide": "Very wide (≥5%/d) — NIO, INO",
}

SWEEP_WIDTHS = [6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30]

# ── Collect tickers from universe ─────────────────────────────────────────────
def collect_tickers(universe: dict) -> set:
    tickers = set()
    for acct in universe.get("accounts", {}).values():
        for t in acct.get("current_holdings", []):
            if t and not t.startswith("0"):  # skip CVR/options-like codes
                tickers.add(t)
        for t in acct.get("tickers", []):
            if t and not t.startswith("^"):
                tickers.add(t)
    # extra high-value names
    for t in ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "INTC", "PLTR", "POET", "SYRE", "TSLA"]:
        tickers.add(t)
    # remove non-equity codes
    bad = {"000CVR000", "111CVR111", "PRVMF"}
    return tickers - bad


# ── Fetch with disk cache ──────────────────────────────────────────────────────
def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def fetch_ohlcv_cached(ticker: str, cache: dict, end_date: str) -> pd.DataFrame | None:
    """Fetch 5yr daily OHLCV, using disk cache keyed by ticker+date."""
    cache_key = f"{ticker}_{end_date}"
    if cache_key in cache:
        data = cache[cache_key]
        if data is None:
            return None
        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        return df

    start = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=365 * 6)).strftime("%Y-%m-%d")
    try:
        df = yf.download(ticker, start=start, end=end_date, progress=False, auto_adjust=True)
        time.sleep(0.3)  # rate limit
    except Exception as e:
        print(f"  yfinance error for {ticker}: {e}")
        cache[cache_key] = None
        return None

    if df is None or df.empty:
        cache[cache_key] = None
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep only Close
    if "Close" not in df.columns:
        cache[cache_key] = None
        return None

    df = df[["Close"]].dropna()
    if len(df) < 200:
        cache[cache_key] = None
        return None

    # Serialize: store as dict {date_str: close}
    cache[cache_key] = {str(idx.date()): float(row["Close"]) for idx, row in df.iterrows()}
    return df


# ── Simulation ─────────────────────────────────────────────────────────────────
def simulate_trail(close: np.ndarray, trail_pct: float, entry_every: int = 30) -> list[dict]:
    """
    Rolling entry simulation:
    - Enter long on day T (every entry_every days)
    - Track running peak from entry
    - Exit when price < peak * (1 - trail_pct/100)
    Returns list of trade dicts.
    """
    n = len(close)
    trades = []
    t = 0
    while t < n - 1:
        entry_price = close[t]
        peak = entry_price
        stop = peak * (1 - trail_pct / 100)
        exit_day = None
        exit_price = None
        for day in range(t + 1, n):
            price = close[day]
            if price > peak:
                peak = price
                stop = peak * (1 - trail_pct / 100)
            if price < stop:
                exit_day = day
                exit_price = price
                break
        if exit_day is None:
            # Held to end
            exit_day = n - 1
            exit_price = close[exit_day]

        held_return = (exit_price - entry_price) / entry_price * 100
        peak_return = (peak - entry_price) / entry_price * 100
        days_held = exit_day - t

        # False cut: did price recover above exit_price + 5% within 30 days post-exit?
        false_cut = False
        if exit_day < n - 1:
            recovery_window = close[exit_day + 1: min(exit_day + 31, n)]
            if len(recovery_window) > 0 and np.max(recovery_window) > exit_price * 1.05:
                false_cut = True

        # True cut: price did NOT recover (stayed below exit_price within 30 days)
        true_cut = not false_cut and (exit_day < n - 1)

        trades.append({
            "entry_day": t,
            "exit_day": exit_day,
            "entry_price": entry_price,
            "peak_price": peak,
            "exit_price": exit_price,
            "held_return_pct": held_return,
            "peak_return_pct": peak_return,
            "days_held": days_held,
            "false_cut": false_cut,
            "true_cut": true_cut,
        })
        t = exit_day + entry_every  # next entry after exit
    return trades


def annualized_return(trades: list[dict]) -> float:
    """Simple geometric mean of trade returns (not compounded, just averaged)."""
    if not trades:
        return 0.0
    returns = [t["held_return_pct"] / 100 for t in trades]
    mean_r = np.mean(returns)
    avg_days = np.mean([t["days_held"] for t in trades]) or 1
    # Annualize
    return mean_r * (252 / avg_days) * 100


def sharpe_equivalent(trades: list[dict]) -> float:
    """Mean return / std of returns (trade-level Sharpe proxy)."""
    if len(trades) < 3:
        return 0.0
    returns = [t["held_return_pct"] for t in trades]
    mean_r = np.mean(returns)
    std_r = np.std(returns, ddof=1)
    if std_r < 0.001:
        return 0.0
    return mean_r / std_r


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    with open("universe.yaml", encoding="utf-8") as f:
        universe = yaml.safe_load(f)

    tickers = sorted(collect_tickers(universe))
    print(f"Collected {len(tickers)} tickers: {tickers}")

    end_date = datetime.today().strftime("%Y-%m-%d")
    cache = load_cache()

    # ── Download + classify tickers ──────────────────────────────────────────
    ticker_data = {}  # ticker -> {close_array, daily_vol, tier}
    skip_tickers = []
    for ticker in tickers:
        print(f"  Fetching {ticker}...")
        df = fetch_ohlcv_cached(ticker, cache, end_date)
        save_cache(cache)

        if df is None or len(df) < 500:  # need ~2yr min, prefer 3yr
            print(f"    SKIP {ticker}: insufficient data ({len(df) if df is not None else 0} rows)")
            skip_tickers.append(ticker)
            continue

        close = df["Close"].values.astype(float)
        # Realized 90d rolling vol (annualized), then avg for classification
        returns = pd.Series(close).pct_change().dropna()
        # Use last 90d for tier classification
        daily_vol_pct = float(returns.tail(90).std() * 100)
        tier = classify_tier(daily_vol_pct)

        # Min 3yr clean data
        if len(df) < 756:
            print(f"    SKIP {ticker}: <3yr data ({len(df)} rows)")
            skip_tickers.append(ticker)
            continue

        ticker_data[ticker] = {
            "close": close,
            "daily_vol_pct": daily_vol_pct,
            "tier": tier,
            "n_days": len(close),
        }
        print(f"    {ticker}: vol={daily_vol_pct:.2f}%/d tier={tier} days={len(close)}")

    print(f"\nSimulating {len(ticker_data)} tickers (skipped {len(skip_tickers)}: {skip_tickers})")

    # ── Per-width simulation ──────────────────────────────────────────────────
    # Accumulate: tier -> width -> list of trades
    tier_width_trades: dict[str, dict[float, list]] = defaultdict(lambda: defaultdict(list))
    # Also per-ticker results for spot-check
    ticker_results: dict[str, dict] = {}

    for ticker, info in ticker_data.items():
        close = info["close"]
        tier = info["tier"]
        ticker_width_stats = {}

        for w in SWEEP_WIDTHS:
            trades = simulate_trail(close, w, entry_every=30)
            if not trades:
                continue
            tier_width_trades[tier][w].extend(trades)
            ticker_width_stats[w] = {
                "n_trades": len(trades),
                "mean_return_pct": float(np.mean([t["held_return_pct"] for t in trades])),
                "ann_return_pct": annualized_return(trades),
                "sharpe": sharpe_equivalent(trades),
                "false_cut_rate": float(np.mean([t["false_cut"] for t in trades])),
                "true_cut_rate": float(np.mean([t["true_cut"] for t in trades])),
                "win_rate": float(np.mean([1 if t["held_return_pct"] > 0 else 0 for t in trades])),
                "avg_days_held": float(np.mean([t["days_held"] for t in trades])),
            }

        # Best width for this ticker
        if ticker_width_stats:
            best_w = max(ticker_width_stats, key=lambda w: ticker_width_stats[w]["sharpe"])
            current_w = CURRENT_HEURISTIC.get(tier, 20)
            ticker_results[ticker] = {
                "tier": tier,
                "daily_vol_pct": info["daily_vol_pct"],
                "n_days": info["n_days"],
                "best_width": best_w,
                "current_heuristic": current_w,
                "delta_from_heuristic": best_w - current_w,
                "width_stats": ticker_width_stats,
            }

    # ── Aggregate per tier × width ────────────────────────────────────────────
    tier_summaries: dict[str, dict] = {}
    for tier in sorted(tier_width_trades.keys()):
        width_agg = {}
        for w in SWEEP_WIDTHS:
            trades = tier_width_trades[tier][w]
            if not trades:
                continue
            returns = [t["held_return_pct"] for t in trades]
            false_cuts = [t["false_cut"] for t in trades]
            true_cuts = [t["true_cut"] for t in trades]
            wins = [1 if r > 0 else 0 for r in returns]
            days = [t["days_held"] for t in trades]
            ann_r = annualized_return(trades)
            sharpe = sharpe_equivalent(trades)
            width_agg[w] = {
                "n_trades": len(trades),
                "mean_return_pct": float(np.mean(returns)),
                "median_return_pct": float(np.median(returns)),
                "ann_return_pct": ann_r,
                "sharpe": sharpe,
                "false_cut_rate": float(np.mean(false_cuts)),
                "true_cut_rate": float(np.mean(true_cuts)),
                "win_rate": float(np.mean(wins)),
                "avg_days_held": float(np.mean(days)),
            }

        if not width_agg:
            continue

        # Optimal: maximize Sharpe
        best_w_sharpe = max(width_agg, key=lambda w: width_agg[w]["sharpe"])
        # Optimal: maximize annualized return
        best_w_ann = max(width_agg, key=lambda w: width_agg[w]["ann_return_pct"])

        current_w = CURRENT_HEURISTIC.get(tier, 20)
        current_stats = width_agg.get(current_w, {})

        tier_summaries[tier] = {
            "tier_label": TIER_LABELS.get(tier, tier),
            "current_heuristic": current_w,
            "optimal_sharpe_width": best_w_sharpe,
            "optimal_ann_width": best_w_ann,
            "delta_sharpe": best_w_sharpe - current_w,
            "delta_ann": best_w_ann - current_w,
            "current_false_cut_rate": current_stats.get("false_cut_rate", 0),
            "optimal_false_cut_rate": width_agg[best_w_sharpe].get("false_cut_rate", 0),
            "current_sharpe": current_stats.get("sharpe", 0),
            "optimal_sharpe": width_agg[best_w_sharpe].get("sharpe", 0),
            "current_ann_return": current_stats.get("ann_return_pct", 0),
            "optimal_ann_return": width_agg[best_w_sharpe].get("ann_return_pct", 0),
            "width_table": width_agg,
            "n_tickers": sum(1 for t in ticker_results.values() if t["tier"] == tier),
        }

    # Save raw JSON
    raw_out = {
        "tier_summaries": tier_summaries,
        "ticker_results": ticker_results,
        "skip_tickers": skip_tickers,
        "n_simulated": len(ticker_data),
        "sweep_widths": SWEEP_WIDTHS,
        "end_date": end_date,
    }
    out_path = OUTPUT_DIR / "exp6_results.json"
    out_path.write_text(json.dumps(raw_out, indent=2), encoding="utf-8")
    print(f"\nRaw results saved to {out_path}")

    # ── Write findings.md ─────────────────────────────────────────────────────
    write_findings(tier_summaries, ticker_results, skip_tickers, len(ticker_data), end_date)
    print("Findings written to output/exp6_findings.md")
    return tier_summaries, ticker_results, skip_tickers


def write_findings(tier_summaries, ticker_results, skip_tickers, n_simulated, end_date):
    lines = []
    lines.append("# Experiment 6: Trailing Stop Vol-Tier Optimization")
    lines.append(f"\n**Run date:** {end_date}  \n**Tickers simulated:** {n_simulated}  ")
    lines.append(f"**Skipped (insufficient data):** {', '.join(skip_tickers) if skip_tickers else 'none'}")
    lines.append(f"\nSweep widths: {SWEEP_WIDTHS}%")
    lines.append("\nSimulation: enter long every 30 days from entry, track peak, exit when price < peak×(1-W%). False cut = price recovers >5% within 30d post-exit.")

    lines.append("\n---\n")
    lines.append("## Per-Tier Summary")

    big_shifts = []
    for tier in sorted(tier_summaries.keys()):
        ts = tier_summaries[tier]
        lines.append(f"\n### {tier} — {ts['tier_label']}")
        lines.append(f"- **Current heuristic:** {ts['current_heuristic']}%")
        lines.append(f"- **Optimal (Sharpe):** {ts['optimal_sharpe_width']}% (delta: {ts['delta_sharpe']:+.0f}pp)")
        lines.append(f"- **Optimal (Ann. return):** {ts['optimal_ann_width']}% (delta: {ts['delta_ann']:+.0f}pp)")
        lines.append(f"- **Sharpe improvement:** {ts['current_sharpe']:.3f} → {ts['optimal_sharpe']:.3f} ({(ts['optimal_sharpe']-ts['current_sharpe'])/max(abs(ts['current_sharpe']),0.001)*100:+.1f}%)")
        lines.append(f"- **Ann. return improvement:** {ts['current_ann_return']:.1f}% → {ts['optimal_ann_return']:.1f}%")
        lines.append(f"- **False-cut rate at heuristic:** {ts['current_false_cut_rate']:.1%} → at optimal: {ts['optimal_false_cut_rate']:.1%}")
        lines.append(f"- **Tickers in tier:** {ts['n_tickers']}")

        if abs(ts['delta_sharpe']) > 5:
            big_shifts.append((tier, ts['current_heuristic'], ts['optimal_sharpe_width'], ts['delta_sharpe']))

        # Width table
        lines.append("\n| Width | Mean Ret% | Ann Ret% | Sharpe | FalseCut% | TrueCut% | WinRate% | AvgDays |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for w in SWEEP_WIDTHS:
            if w not in ts["width_table"]:
                continue
            row = ts["width_table"][w]
            marker = " **<-- current**" if w == ts["current_heuristic"] else ""
            opt_mark = " **<-- optimal**" if w == ts["optimal_sharpe_width"] else ""
            lines.append(
                f"| {w}%{marker}{opt_mark} | {row['mean_return_pct']:.2f} | {row['ann_return_pct']:.1f} | "
                f"{row['sharpe']:.3f} | {row['false_cut_rate']:.1%} | {row['true_cut_rate']:.1%} | "
                f"{row['win_rate']:.1%} | {row['avg_days_held']:.0f} |"
            )

    lines.append("\n---\n")
    lines.append("## Heatmap: Tier × Trail Width → Sharpe")
    lines.append("\n| Tier | " + " | ".join(f"{w}%" for w in SWEEP_WIDTHS) + " |")
    lines.append("|---" * (len(SWEEP_WIDTHS) + 1) + "|")
    for tier in sorted(tier_summaries.keys()):
        ts = tier_summaries[tier]
        row_vals = []
        for w in SWEEP_WIDTHS:
            if w in ts["width_table"]:
                s = ts["width_table"][w]["sharpe"]
                marker = "*" if w == ts["optimal_sharpe_width"] else ""
                row_vals.append(f"{s:.3f}{marker}")
            else:
                row_vals.append("—")
        lines.append(f"| {tier} | " + " | ".join(row_vals) + " |")

    lines.append("\n---\n")
    lines.append("## Big Shifts (>5pp delta from current heuristic)")
    if big_shifts:
        for tier, current, optimal, delta in big_shifts:
            lines.append(f"- **{tier}**: heuristic {current}% → optimal {optimal}% (delta {delta:+.0f}pp) — **FLAG: recommend updating LOGIC_SPEC.md §7**")
    else:
        lines.append("- No tier shows >5pp optimal vs heuristic. Current heuristics broadly validated.")

    lines.append("\n---\n")
    lines.append("## Per-Ticker Spot-Check (high-value names)")
    spot_tickers = [t for t in ["PLTR", "INTC", "POET", "NVDA", "TSLA", "NIO", "META", "BABA"] if t in ticker_results]
    for t in spot_tickers:
        tr = ticker_results[t]
        w_stats = tr["width_stats"].get(tr["best_width"], {})
        tier_opt = tier_summaries.get(tr["tier"], {}).get("optimal_sharpe_width", "?")
        custom = "YES — custom width recommended" if tr["best_width"] != tier_opt else "No — matches tier optimal"
        lines.append(f"\n### {t}")
        lines.append(f"- Tier: {tr['tier']} | Vol: {tr['daily_vol_pct']:.2f}%/d")
        lines.append(f"- Tier heuristic: {tr['current_heuristic']}% | Ticker-optimal: {tr['best_width']}% (delta {tr['delta_from_heuristic']:+.0f}pp)")
        lines.append(f"- Matches tier optimal ({tier_opt}%): {custom}")
        lines.append(f"- At ticker-optimal: Sharpe={w_stats.get('sharpe', 0):.3f}, Ann.ret={w_stats.get('ann_return_pct', 0):.1f}%, FalseCut={w_stats.get('false_cut_rate', 0):.1%}")

    lines.append("\n---\n")
    lines.append("## Comparison to LOGIC_SPEC.md §7 Heuristics")
    lines.append("\n| Tier | Heuristic | Optimal (Sharpe) | Delta | Verdict |")
    lines.append("|---|---|---|---|---|")
    for tier in sorted(tier_summaries.keys()):
        ts = tier_summaries[tier]
        delta = ts["delta_sharpe"]
        if abs(delta) <= 2:
            verdict = "Validated"
        elif abs(delta) <= 5:
            verdict = "Minor adjustment worth testing"
        else:
            verdict = "**Update recommended**"
        lines.append(f"| {tier} | {ts['current_heuristic']}% | {ts['optimal_sharpe_width']}% | {delta:+.0f}pp | {verdict} |")

    lines.append("\n---\n")
    lines.append("## False-Cut Rate: Heuristic vs Optimal")
    lines.append("\n| Tier | False-cut @ heuristic | False-cut @ optimal | Improvement |")
    lines.append("|---|---|---|---|")
    for tier in sorted(tier_summaries.keys()):
        ts = tier_summaries[tier]
        improvement = ts["current_false_cut_rate"] - ts["optimal_false_cut_rate"]
        lines.append(f"| {tier} | {ts['current_false_cut_rate']:.1%} | {ts['optimal_false_cut_rate']:.1%} | {improvement:+.1%} |")

    lines.append("\n---\n")
    lines.append("## Recommended Exp 7")
    lines.append("""
Based on Exp 6 findings:

**If big shifts found (>5pp):** Exp 7 = implement optimal widths in trailing_stops.py, run 2yr OOS backtest
comparing TRIGGERED-and-recovered vs TRIGGERED-and-fell cases to validate false-cut reduction is real alpha
vs data-fitting artifact.

**If no big shifts:** Exp 7 = test adaptive trail widths — instead of fixed width per tier, widen trail during
high-VIX regimes (VIX > 22: multiply trail by 1.25×) and tighten in low-vol regimes (VIX < 15: multiply by 0.85×).
Hypothesis: most false cuts happen during brief panic spikes that recover — a VIX-conditional width should cut
false-cut rate in high-vol regimes while keeping stop tight when market is calm.

Additionally, from Exp 5 finding (sole failure mode = V-recovery): Exp 7 should test a re-entry rule —
if a trailing stop triggers AND price recovers >10% within 15 days, re-enter at close+1 with 1.5× normal trail width.
This directly addresses the W2 (2017-2020) Sharpe failure.
""")

    findings_path = OUTPUT_DIR / "exp6_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
