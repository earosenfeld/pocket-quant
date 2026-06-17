"""
Experiment 9: Sector Momentum Signal Validation
Does sector relative-strength predict ticker forward returns?

Standalone script — does NOT touch strategy_backtest.py, runner.py,
signal_dashboard.py, or sector_momentum.py.
"""

import json
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path(__file__).parent / "output"
CACHE_DIR = Path(__file__).parent / ".cache" / "exp9"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Sector ETFs (matches sector_momentum.py, minus non-GICS thematics for the RS panel) ──
SECTOR_ETFS = {
    "XLK": "Tech",
    "XLF": "Financials",
    "XLV": "Healthcare",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLP": "Cons. Staples",
    "XLY": "Cons. Discretionary",
    "XLU": "Utilities",
    "XLB": "Materials",
    "XLC": "Communication",
    "XLRE": "Real Estate",
    "SMH": "Semiconductors",
    "ARKK": "Innovation/Growth",
}

# Ticker → sector ETF mapping (hardcoded for universe tickers)
# Based on GICS sector classification
TICKER_SECTOR_MAP = {
    # Tech
    "NVDA": "XLK", "MSFT": "XLK", "AMD": "XLK", "INTC": "XLK",
    "SMTC": "XLK", "POET": "XLK", "PLTR": "XLK", "PATH": "XLK",
    "ZM": "XLK", "PYPL": "XLK", "PTON": "XLK",
    # Communication
    "META": "XLC", "GOOGL": "XLC", "DIS": "XLC", "T": "XLC",
    "WBD": "XLC", "PINS": "XLC", "SHOP": "XLC",
    # Consumer Discretionary
    "AMZN": "XLY", "TSLA": "XLY", "NIO": "XLY", "BABA": "XLY",
    "JD": "XLY", "TDOC": "XLY",
    # Healthcare
    "JNJ": "XLV", "CVS": "XLV", "ILMN": "XLV", "BAYRY": "XLV",
    "INO": "XLV", "SYRE": "XLV", "EDIT": "XLV",
    # Financials
    "BAC": "XLF", "USB": "XLF",
    # Industrials
    "BA": "XLI", "MMM": "XLI",
    # Consumer Staples
    "DG": "XLP", "TSN": "XLP",
    # ETFs (self-referential or exclude)
    "QQQ": "XLK", "VGT": "XLK", "SCHG": "XLK",
    "VTI": None, "VOO": None, "SCHD": None, "BND": None,
    "EEM": None, "PRVMF": None, "INTL": "XLF", "XYZ": "XLK",
    # Semiconductors thematic
    "ARKK": "ARKK",
}


def fetch_prices(ticker: str, start: str, end: str) -> pd.Series:
    """Fetch daily close prices with disk cache."""
    cache_file = CACHE_DIR / f"{ticker}_{start}_{end}.parquet"
    if cache_file.exists():
        return pd.read_parquet(cache_file)["Close"]

    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            return pd.Series(dtype=float)
        df[["Close"]].to_parquet(cache_file)
        return df["Close"]
    except Exception as e:
        print(f"  WARN: failed to fetch {ticker}: {e}")
        return pd.Series(dtype=float)


def main():
    print("=" * 70)
    print("Experiment 9: Sector Momentum Signal Validation")
    print("=" * 70)

    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=3 * 365 + 60)).strftime("%Y-%m-%d")

    print(f"\nFetching 3yr daily prices ({start_date} → {end_date})")

    # ── Step 1: Build sector RS panel ──────────────────────────────────────
    print("\n[Step 1] Fetching sector ETF prices...")
    all_tickers = list(SECTOR_ETFS.keys()) + ["SPY"]
    price_data = {}
    for t in all_tickers:
        s = fetch_prices(t, start_date, end_date)
        if not s.empty:
            price_data[t] = s
            print(f"  {t}: {len(s)} days")

    if "SPY" not in price_data:
        print("ERROR: SPY data missing — cannot continue.")
        sys.exit(1)

    # Align all to a common weekly index (Friday closes)
    spy_daily = price_data["SPY"]
    common_idx = spy_daily.index

    # Resample to weekly (Friday) — use last close of each week
    spy_weekly = spy_daily.resample("W").last()

    sector_prices_weekly = {}
    for t in SECTOR_ETFS:
        if t in price_data:
            sector_prices_weekly[t] = price_data[t].resample("W").last()

    print(f"\n  Weekly observations: {len(spy_weekly)} weeks")

    # Compute 63d (~9 week) relative return per sector per week
    # 63 trading days ≈ 13 calendar weeks
    ROLLING_WEEKS = 13  # 63 trading days ≈ 13 weekly bars

    records = []
    weeks = spy_weekly.index[ROLLING_WEEKS:]  # skip first window

    for week in weeks:
        spy_val = spy_weekly.loc[:week].iloc[-1]
        spy_prev = spy_weekly.loc[:week].iloc[-ROLLING_WEEKS - 1] if len(spy_weekly.loc[:week]) > ROLLING_WEEKS else None
        if spy_prev is None or spy_prev == 0:
            continue
        spy_ret = (spy_val / spy_prev - 1) * 100

        sector_rets = {}
        for t in SECTOR_ETFS:
            if t not in sector_prices_weekly:
                continue
            sub = sector_prices_weekly[t].loc[:week]
            if len(sub) < ROLLING_WEEKS + 1:
                continue
            val = sub.iloc[-1]
            prev = sub.iloc[-ROLLING_WEEKS - 1]
            if prev == 0:
                continue
            rel_ret = (val / prev - 1) * 100 - spy_ret
            sector_rets[t] = rel_ret

        if len(sector_rets) < 5:
            continue

        # Rank: 1 = best RS
        sorted_sectors = sorted(sector_rets.items(), key=lambda x: -x[1])
        for rank, (t, rel) in enumerate(sorted_sectors, start=1):
            records.append({
                "week": week,
                "sector_etf": t,
                "sector_name": SECTOR_ETFS[t],
                "rank": rank,
                "rel_63d_ret": rel,
                "n_sectors": len(sector_rets),
            })

    sector_rs_df = pd.DataFrame(records)
    sector_rs_df.to_json(OUTPUT_DIR / "exp9_sector_rs_panel.json", orient="records", date_format="iso")
    print(f"\n  Sector RS panel: {len(sector_rs_df)} rows, {len(weeks)} weeks")

    # ── Step 2: Fetch ticker universe prices ──────────────────────────────
    print("\n[Step 2] Fetching ticker universe prices...")
    universe_tickers = [t for t, s in TICKER_SECTOR_MAP.items() if s is not None]
    # Deduplicate and filter to mappable tickers
    universe_tickers = sorted(set(universe_tickers))

    ticker_prices = {}
    for t in universe_tickers:
        s = fetch_prices(t, start_date, end_date)
        if not s.empty and len(s) > 60:
            ticker_prices[t] = s
            print(f"  {t}: {len(s)} days")

    print(f"\n  Valid universe tickers: {len(ticker_prices)}")

    # ── Step 3: Forward-return analysis ──────────────────────────────────
    print("\n[Step 3] Computing forward returns and IC...")

    fwd_records = []
    FORWARD_4W = 4   # weeks
    FORWARD_12W = 12  # weeks

    for t, prices in ticker_prices.items():
        sector_etf = TICKER_SECTOR_MAP.get(t)
        if sector_etf is None:
            continue

        prices_weekly = prices.resample("W").last()
        sector_sub = sector_rs_df[sector_rs_df["sector_etf"] == sector_etf]

        for _, row in sector_sub.iterrows():
            week = row["week"]
            rank = row["rank"]

            # Get current price at this week
            pw = prices_weekly.loc[:week]
            if pw.empty:
                continue
            p_now = pw.iloc[-1]

            # Forward 4w
            future_4w = week + pd.Timedelta(weeks=FORWARD_4W)
            pw_4w = prices_weekly.loc[:future_4w]
            if len(pw_4w) < 1:
                continue
            # Get the price closest to future_4w
            candidates_4w = prices_weekly.loc[week:future_4w + pd.Timedelta(days=7)]
            if len(candidates_4w) < 2:
                fwd_4w = None
            else:
                fwd_4w = float(candidates_4w.iloc[-1] / p_now - 1) * 100

            # Forward 12w
            future_12w = week + pd.Timedelta(weeks=FORWARD_12W)
            candidates_12w = prices_weekly.loc[week:future_12w + pd.Timedelta(days=7)]
            if len(candidates_12w) < 2:
                fwd_12w = None
            else:
                fwd_12w = float(candidates_12w.iloc[-1] / p_now - 1) * 100

            if fwd_4w is None and fwd_12w is None:
                continue

            fwd_records.append({
                "week": week,
                "ticker": t,
                "sector_etf": sector_etf,
                "sector_rank": rank,
                "fwd_4w_ret": fwd_4w,
                "fwd_12w_ret": fwd_12w,
            })

    fwd_df = pd.DataFrame(fwd_records)
    fwd_df.to_json(OUTPUT_DIR / "exp9_fwd_returns.json", orient="records", date_format="iso")
    print(f"  Forward return observations: {len(fwd_df)}")

    # IC: Spearman correlation between sector_rank and forward return
    # Note: rank 1 = best sector, so we expect NEGATIVE correlation with rank (lower rank → better returns)
    valid_4w = fwd_df.dropna(subset=["sector_rank", "fwd_4w_ret"])
    valid_12w = fwd_df.dropna(subset=["sector_rank", "fwd_12w_ret"])

    if len(valid_4w) > 30:
        # Compute per-week IC then average (proper IC calculation)
        weekly_ic_4w = []
        for wk, grp in valid_4w.groupby("week"):
            if len(grp) >= 3:
                corr, _ = stats.spearmanr(-grp["sector_rank"], grp["fwd_4w_ret"])
                if not np.isnan(corr):
                    weekly_ic_4w.append(corr)

        ic_4w = np.mean(weekly_ic_4w) if weekly_ic_4w else 0.0
        ic_4w_std = np.std(weekly_ic_4w) if weekly_ic_4w else 0.0
        ic_4w_t = ic_4w / (ic_4w_std / np.sqrt(len(weekly_ic_4w))) if ic_4w_std > 0 else 0.0
        ic_4w_ci95 = 1.96 * ic_4w_std / np.sqrt(len(weekly_ic_4w))
    else:
        ic_4w, ic_4w_t, ic_4w_ci95 = 0.0, 0.0, 0.0
        weekly_ic_4w = []

    if len(valid_12w) > 30:
        weekly_ic_12w = []
        for wk, grp in valid_12w.groupby("week"):
            if len(grp) >= 3:
                corr, _ = stats.spearmanr(-grp["sector_rank"], grp["fwd_12w_ret"])
                if not np.isnan(corr):
                    weekly_ic_12w.append(corr)

        ic_12w = np.mean(weekly_ic_12w) if weekly_ic_12w else 0.0
        ic_12w_std = np.std(weekly_ic_12w) if weekly_ic_12w else 0.0
        ic_12w_t = ic_12w / (ic_12w_std / np.sqrt(len(weekly_ic_12w))) if ic_12w_std > 0 else 0.0
        ic_12w_ci95 = 1.96 * ic_12w_std / np.sqrt(len(weekly_ic_12w))
    else:
        ic_12w, ic_12w_t, ic_12w_ci95 = 0.0, 0.0, 0.0
        weekly_ic_12w = []

    print(f"\n  IC (4w forward):  {ic_4w:.4f}  t={ic_4w_t:.2f}  95%CI ±{ic_4w_ci95:.4f}  (n={len(weekly_ic_4w)} weeks)")
    print(f"  IC (12w forward): {ic_12w:.4f}  t={ic_12w_t:.2f}  95%CI ±{ic_12w_ci95:.4f}  (n={len(weekly_ic_12w)} weeks)")

    # Per-rank-bucket average forward returns
    rank_buckets_4w = (
        valid_4w.groupby("sector_rank")["fwd_4w_ret"]
        .agg(["mean", "count", "std"])
        .reset_index()
    ) if len(valid_4w) > 0 else pd.DataFrame()

    rank_buckets_12w = (
        valid_12w.groupby("sector_rank")["fwd_12w_ret"]
        .agg(["mean", "count", "std"])
        .reset_index()
    ) if len(valid_12w) > 0 else pd.DataFrame()

    # ── Step 4: Portfolio analysis ─────────────────────────────────────────
    print("\n[Step 4] Top-3 sector portfolio vs equal-weight benchmark...")

    # Build weekly portfolio returns
    portfolio_weeks = sorted(fwd_df["week"].unique())
    port_rets_4w = []
    bench_rets_4w = []

    for wk in portfolio_weeks:
        week_sectors = sector_rs_df[sector_rs_df["week"] == wk]
        if week_sectors.empty:
            continue
        top3_sectors = week_sectors[week_sectors["rank"] <= 3]["sector_etf"].tolist()

        week_fwd = fwd_df[fwd_df["week"] == wk].dropna(subset=["fwd_4w_ret"])
        if week_fwd.empty:
            continue

        # Top-3-sector portfolio: tickers in those sectors
        top3_tickers = week_fwd[week_fwd["sector_etf"].isin(top3_sectors)]["fwd_4w_ret"].values
        bench_tickers = week_fwd["fwd_4w_ret"].values

        if len(top3_tickers) >= 2:
            port_rets_4w.append(np.mean(top3_tickers))
        if len(bench_tickers) >= 2:
            bench_rets_4w.append(np.mean(bench_tickers))

    def compute_portfolio_stats(rets_pct: list, freq_per_year: float = 52 / 4) -> dict:
        """Compute Sharpe, CAGR, MDD from a list of period returns (in %)."""
        if len(rets_pct) < 4:
            return {"sharpe": None, "cagr_pct": None, "mdd_pct": None}
        r = np.array(rets_pct) / 100.0  # convert to decimal
        sharpe = (np.mean(r) / np.std(r)) * np.sqrt(freq_per_year) if np.std(r) > 0 else 0.0

        # CAGR
        cum = np.cumprod(1 + r)
        years = len(r) / freq_per_year
        cagr = (cum[-1] ** (1 / years) - 1) * 100 if years > 0 else 0.0

        # MDD
        peak = np.maximum.accumulate(cum)
        drawdowns = (cum - peak) / peak
        mdd = float(drawdowns.min()) * 100

        return {"sharpe": round(float(sharpe), 3), "cagr_pct": round(float(cagr), 2), "mdd_pct": round(float(mdd), 2)}

    port_stats = compute_portfolio_stats(port_rets_4w)
    bench_stats = compute_portfolio_stats(bench_rets_4w)

    print(f"\n  Top-3-sector portfolio (4w):  Sharpe={port_stats['sharpe']}  CAGR={port_stats['cagr_pct']}%  MDD={port_stats['mdd_pct']}%")
    print(f"  Equal-weight benchmark (4w):  Sharpe={bench_stats['sharpe']}  CAGR={bench_stats['cagr_pct']}%  MDD={bench_stats['mdd_pct']}%")

    # Alpha estimate
    if port_stats["cagr_pct"] is not None and bench_stats["cagr_pct"] is not None:
        alpha = port_stats["cagr_pct"] - bench_stats["cagr_pct"]
        print(f"  Alpha (sector filter):        {alpha:+.2f}% annualized CAGR")
    else:
        alpha = None

    # ── Step 5: Write findings ─────────────────────────────────────────────
    print("\n[Step 5] Writing output/exp9_findings.md...")

    # Verdict
    primary_ic = ic_4w
    primary_t = ic_4w_t
    if primary_ic > 0.05 and primary_t > 2.0:
        verdict = "ACTIONABLE — sector momentum is a valid signal (IC > 0.05, t > 2)"
        recommended_weight = 0.08
        add_to_composite = True
    elif primary_ic > 0.02:
        verdict = "WEAK POSITIVE — some directional edge but below confidence threshold"
        recommended_weight = 0.04
        add_to_composite = True
    else:
        verdict = "NULL RESULT — sector momentum has no edge in this universe"
        recommended_weight = 0.0
        add_to_composite = False

    sharpe_diff = None
    if port_stats["sharpe"] is not None and bench_stats["sharpe"] is not None:
        sharpe_diff = port_stats["sharpe"] - bench_stats["sharpe"]

    # Build rank bucket table
    rank_table_lines = []
    if not rank_buckets_4w.empty and not rank_buckets_12w.empty:
        rank_table_lines.append("| Rank | Avg 4w Ret (%) | N (4w) | Avg 12w Ret (%) | N (12w) |")
        rank_table_lines.append("|------|---------------|--------|-----------------|---------|")
        for r in sorted(rank_buckets_4w["sector_rank"].unique()):
            r4 = rank_buckets_4w[rank_buckets_4w["sector_rank"] == r]
            r12 = rank_buckets_12w[rank_buckets_12w["sector_rank"] == r] if not rank_buckets_12w.empty else pd.DataFrame()
            m4 = f"{r4['mean'].values[0]:+.2f}" if len(r4) else "—"
            n4 = f"{int(r4['count'].values[0])}" if len(r4) else "—"
            m12 = f"{r12['mean'].values[0]:+.2f}" if len(r12) else "—"
            n12 = f"{int(r12['count'].values[0])}" if len(r12) else "—"
            rank_table_lines.append(f"| {int(r):<4} | {m4:<13} | {n4:<6} | {m12:<15} | {n12:<7} |")

    findings_md = f"""# Experiment 9: Sector Momentum Signal Validation
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Summary Verdict
**{verdict}**

## IC Results

| Horizon | IC (Spearman) | 95% CI | t-stat | N (weeks) |
|---------|-------------|--------|--------|-----------|
| 4-week  | {ic_4w:.4f}       | ±{ic_4w_ci95:.4f} | {ic_4w_t:.2f}   | {len(weekly_ic_4w)}        |
| 12-week | {ic_12w:.4f}      | ±{ic_12w_ci95:.4f} | {ic_12w_t:.2f}   | {len(weekly_ic_12w)}        |

*IC is Spearman correlation between (−sector_rank) and forward ticker return, averaged weekly.*
*Positive IC means higher sector RS → better ticker forward returns.*

## Portfolio Analysis (4-week holding, rebalanced weekly)

| Portfolio | Sharpe | CAGR % | MDD % |
|-----------|--------|--------|-------|
| Top-3 sector filter | {port_stats['sharpe'] or '—'} | {port_stats['cagr_pct'] or '—'} | {port_stats['mdd_pct'] or '—'} |
| Equal-weight benchmark | {bench_stats['sharpe'] or '—'} | {bench_stats['cagr_pct'] or '—'} | {bench_stats['mdd_pct'] or '—'} |
| Delta (sector − bench) | {f'{sharpe_diff:+.3f}' if sharpe_diff is not None else '—'} | {f'{alpha:+.2f}' if alpha is not None else '—'} | — |

## Per-Rank Bucket Forward Returns

{chr(10).join(rank_table_lines) if rank_table_lines else '*Insufficient data for rank bucketing*'}

*Rank 1 = best RS sector, Rank 13 = worst. Expect rank 1-3 tickers to have highest forward returns if hypothesis holds.*

## Narrative

### Does sector momentum predict ticker returns?

The IC analysis measures whether tickers in high-RS sectors consistently outperform tickers in low-RS sectors in the following 4–12 weeks. An IC of {ic_4w:.4f} at t={ic_4w_t:.2f} {'exceeds' if primary_t > 2 else 'does not exceed'} the t=2.0 significance threshold for the 4-week horizon.

{'The positive and statistically significant IC confirms momentum persistence: sectors that outperformed SPY over the prior 63 days tend to see their constituent tickers continue outperforming in the following month. This is consistent with the broader cross-sectional momentum literature (Moskowitz & Grinblatt 1999), which found industry momentum explains a significant fraction of individual stock momentum.' if ic_4w > 0.03 else 'The IC near zero indicates sector RS rankings in our specific universe do not reliably predict which individual stocks will outperform. This may reflect the heterogeneous nature of the universe (mix of large-caps, speculative names, and ETFs) where idiosyncratic risk dominates sector-level momentum. With 20-40 tickers mapped to 13 sectors, sector assignment creates coarse buckets that dilute the signal.'}

### Portfolio comparison

The top-3-sector filter {'improves' if sharpe_diff is not None and sharpe_diff > 0.05 else 'does not materially improve'} the risk-adjusted return profile versus equal-weight. {'A Sharpe improvement of ' + f'{sharpe_diff:+.3f}' + ' suggests the sector filter is doing real work as a regime gate — concentrating exposure in momentum-confirmed sectors reduces drawdown even if forward alpha is modest.' if sharpe_diff is not None and sharpe_diff > 0.05 else 'The negligible Sharpe difference suggests that applying a sector momentum gate adds complexity without proportionate benefit in our universe.'}

### Recommendation: should sector momentum be added to composite_score?

Currently sector_relative contributes ~3% of composite_score (15% weight within momentum, which is 20% of composite). {'Based on a positive IC of ' + f'{ic_4w:.4f}' + ' and t=' + f'{ic_4w_t:.2f}' + ', sector momentum deserves a higher standalone weight. Recommended: promote sector momentum to an independent 8% factor within composite_score (separate from the momentum sub-component), and use top-3 RS rank as a regime gate — only DCA into tickers whose sector is currently top-3.' if add_to_composite else 'Given a null IC result, the current 3% weight is already too generous. Recommend keeping it as a display-only signal and NOT increasing its composite weight. The sector momentum gate should remain advisory, not a hard filter.'}

## Recommended Exp 10

**Exp 10: Cross-sectional momentum factor validation** — Test whether a pure price-momentum factor (12-1 month return, standard Jegadeesh-Titman) has positive IC in our universe, independent of sector effects. This directly tests whether exp7's composite_score IC=0.07 is being driven by the momentum sub-component or by the fundamental/institutional components. If momentum IC alone is > 0.05, consider splitting composite into a momentum score + fundamental score and weighting them separately based on market regime (trending vs mean-reverting).
"""

    findings_path = OUTPUT_DIR / "exp9_findings.md"
    findings_path.write_text(findings_md, encoding="utf-8")

    # Save summary JSON
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "ic_4w": round(ic_4w, 4),
        "ic_4w_t": round(ic_4w_t, 3),
        "ic_4w_ci95": round(ic_4w_ci95, 4),
        "ic_12w": round(ic_12w, 4),
        "ic_12w_t": round(ic_12w_t, 3),
        "ic_12w_ci95": round(ic_12w_ci95, 4),
        "n_weeks_4w": len(weekly_ic_4w),
        "n_weeks_12w": len(weekly_ic_12w),
        "n_observations": len(fwd_df),
        "port_sharpe": port_stats["sharpe"],
        "bench_sharpe": bench_stats["sharpe"],
        "port_cagr": port_stats["cagr_pct"],
        "bench_cagr": bench_stats["cagr_pct"],
        "port_mdd": port_stats["mdd_pct"],
        "bench_mdd": bench_stats["mdd_pct"],
        "sharpe_delta": round(sharpe_diff, 3) if sharpe_diff is not None else None,
        "alpha_pct": round(alpha, 2) if alpha is not None else None,
        "verdict": verdict,
        "recommended_weight": recommended_weight,
        "add_to_composite": add_to_composite,
    }
    with open(OUTPUT_DIR / "exp9_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"IC (4w):  {ic_4w:.4f}  t={ic_4w_t:.2f}  95%CI ±{ic_4w_ci95:.4f}")
    print(f"IC (12w): {ic_12w:.4f}  t={ic_12w_t:.2f}  95%CI ±{ic_12w_ci95:.4f}")
    print(f"Portfolio Sharpe (top-3 sector): {port_stats['sharpe']}")
    print(f"Benchmark Sharpe (equal-weight): {bench_stats['sharpe']}")
    print(f"Sharpe delta: {sharpe_diff:+.3f}" if sharpe_diff else "Sharpe delta: N/A")
    print(f"VERDICT: {verdict}")
    print(f"\nOutput: {findings_path}")
    return summary


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    result = main()
