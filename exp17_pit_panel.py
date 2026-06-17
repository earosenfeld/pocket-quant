#!/usr/bin/env python3
"""Build point-in-time fundamentals panel + re-run exp7 composite IC analysis.

Outputs:
  output/exp17_fundamentals_pit.parquet  — per (ticker, week) PIT metrics + scores
  output/exp17_exp7_rerun.json           — IC + portfolio metrics with PIT composite
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

from edgar_xbrl_fetcher import build_pit_panel, ticker_to_cik

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

# Same exp7/exp12 universe & window
UNIVERSE = sorted({
    "AMZN", "AMD", "BABA", "BAC", "BA", "BAYRY", "CVS", "DG", "DIS",
    "EDIT", "GOOGL", "ILMN", "INO", "INTC", "INTL", "JD", "JNJ",
    "META", "MMM", "MSFT", "NIO", "NVDA", "PATH", "PINS", "PLTR",
    "POET", "PTON", "PYPL", "SHOP", "SMTC", "SYRE", "T", "TDOC",
    "TSLA", "TSN", "USB", "WBD", "XYZ", "ZM",
})

BT_START = "2023-04-07"
BT_END   = "2025-04-04"


def main():
    print("=" * 72)
    print("Exp17: PIT fundamentals panel + exp7 re-run")
    print("=" * 72)

    # Load exp7 feature panel for momentum + smart_money (already PIT/lagged)
    exp7_feat = pd.read_parquet(OUTPUT / "exp7_features.parquet")
    print(f"\n[1] exp7 features: {len(exp7_feat)} rows, {exp7_feat['ticker'].nunique()} tickers")
    weekly_grid = sorted(exp7_feat["week"].unique())

    # Load price cache for P/E + P/B
    price_cache = pd.read_parquet(OUTPUT / "exp7_price_cache.parquet")
    prices_dict = {}
    if isinstance(price_cache.columns, pd.MultiIndex):
        try:
            close_df = price_cache["Close"]
        except Exception:
            close_df = price_cache
    else:
        close_df = price_cache
    for t in close_df.columns:
        s = close_df[t].dropna()
        if len(s) > 0:
            prices_dict[t] = pd.DataFrame({"Close": s})
    print(f"    price cache: {len(prices_dict)} tickers")

    # CIK coverage check
    cik_hits = [(t, ticker_to_cik(t)) for t in UNIVERSE]
    no_cik = [t for t, c in cik_hits if c is None]
    if no_cik:
        print(f"    no CIK (likely foreign / delisted): {no_cik}")
    tickers_with_cik = [t for t, c in cik_hits if c is not None]
    print(f"    CIK coverage: {len(tickers_with_cik)}/{len(UNIVERSE)} tickers")

    # Build PIT panel (this is the expensive step — fetches XBRL once per CIK)
    cache_path = OUTPUT / "exp17_fundamentals_pit.parquet"
    if cache_path.exists():
        print(f"\n[2] Loading PIT panel cache {cache_path}")
        pit = pd.read_parquet(cache_path)
    else:
        print(f"\n[2] Building PIT panel ({len(tickers_with_cik)} tickers × {len(weekly_grid)} weeks)...")
        pit = build_pit_panel(tickers_with_cik, weekly_grid, prices_dict=prices_dict, verbose=True)
        pit.to_parquet(cache_path, index=False)
        print(f"    wrote {cache_path}")

    print(f"\n    PIT panel: {len(pit)} rows, "
          f"{pit['ticker'].nunique()} tickers, {pit['week'].nunique()} weeks")

    # Coverage diagnostics
    cov = pit.groupby("ticker").apply(lambda g: g["roe"].notna().mean()).sort_values()
    print("    ROE coverage per ticker (fraction non-NaN):")
    for t, c in cov.items():
        marker = " <" if c < 0.5 else ""
        print(f"      {t}: {c:.2f}{marker}")

    # Sanity: META values at 2024-11-08 should equal smoke-test
    sm = pit[(pit["ticker"] == "META") & (pit["week"] == "2024-11-03")]
    if not sm.empty:
        r = sm.iloc[0]
        print(f"\n    META 2024-11-03 sanity: "
              f"rev_ttm={r['rev_ttm']/1e9:.1f}B  "
              f"roe={r['roe']:.3f}  "
              f"op_margin={r['op_margin']:.3f}")

    # ── Merge PIT into exp7 frame ─────────────────────────────────────────────
    print("\n[3] Merging PIT scores into exp7 frame...")
    merged = exp7_feat.merge(
        pit[["week", "ticker", "quality_pit", "value_pit", "earnings_pit",
             "roe", "debt_equity", "op_margin", "fcf_margin",
             "rev_growth_yoy", "eps_growth_yoy", "rd_intensity",
             "current_ratio", "pe", "pb", "rev_ttm", "ni_ttm"]],
        on=["week", "ticker"], how="left"
    )
    print(f"    merged: {len(merged)} rows, "
          f"PIT-quality nonNaN={merged['quality_pit'].notna().sum()}, "
          f"PIT-value nonNaN={merged['value_pit'].notna().sum()}, "
          f"PIT-earnings nonNaN={merged['earnings_pit'].notna().sum()}")

    # Fill missing PIT scores with neutral 50 (so they don't help/hurt ranking)
    merged["quality_pit"]  = merged["quality_pit"].fillna(50.0)
    merged["value_pit"]    = merged["value_pit"].fillna(50.0)
    merged["earnings_pit"] = merged["earnings_pit"].fillna(50.0)

    # PIT composite uses same weights as exp7 but PIT-derived Q/V/E
    # (momentum and smart_money already PIT/lagged in exp7)
    merged["composite_pit"] = (
        merged["smart_money"] * 0.30
        + merged["quality_pit"] * 0.20
        + merged["momentum"]    * 0.20
        + merged["value_pit"]   * 0.15
        + merged["earnings_pit"]* 0.15
    )

    # ── IC computation ────────────────────────────────────────────────────────
    print("\n[4] Computing IC for original composite vs PIT composite...")
    def compute_ic(df, score_col, ret_col):
        ics = []
        for week, g in df.groupby("week"):
            if len(g) < 5:
                continue
            corr = g[score_col].rank().corr(g[ret_col].rank(), method="spearman")
            if not np.isnan(corr):
                ics.append(corr)
        arr = np.array(ics)
        n = len(arr)
        if n == 0:
            return arr, 0.0, 0.0, 0.0, 0
        m  = float(arr.mean())
        s  = float(arr.std())
        t  = m / (s/np.sqrt(n) + 1e-10)
        return arr, m, s, t, n

    def boot_ci(ics, n=1000):
        if len(ics) == 0:
            return 0.0, 0.0
        np.random.seed(42)
        means = [np.mean(np.random.choice(ics, len(ics), replace=True)) for _ in range(n)]
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    ic_results = {}
    for label, col in [("composite_orig", "composite"),
                       ("composite_pit", "composite_pit"),
                       ("quality_orig", "quality"),
                       ("quality_pit",  "quality_pit"),
                       ("value_orig",   "value"),
                       ("value_pit",    "value_pit"),
                       ("earnings_orig","earnings"),
                       ("earnings_pit", "earnings_pit"),
                       ("momentum",     "momentum"),
                       ("smart_money",  "smart_money")]:
        for horizon in ("fwd_1w", "fwd_4w"):
            arr, m, s, t, n = compute_ic(merged, col, horizon)
            lo, hi = boot_ci(arr)
            ic_results[f"{label}__{horizon}"] = {
                "ic_mean": round(m, 4),
                "ic_std":  round(s, 4),
                "t_stat":  round(t, 3),
                "ci_lo":   round(lo, 4),
                "ci_hi":   round(hi, 4),
                "n_weeks": n,
            }

    # ── Decile portfolio sim (exp7-style) ─────────────────────────────────────
    def sim_decile(df, score_col, tc_bps=5):
        tc = tc_bps / 10_000.0
        weeks = sorted(df["week"].unique())
        p1, p_ls = [], []
        for wk in weeks:
            g = df[df["week"] == wk].dropna(subset=[score_col, "fwd_1w"]).copy()
            if len(g) < 5:
                continue
            g["rank"] = g[score_col].rank(ascending=False, method="first")
            n = len(g)
            top = g[g["rank"] <= max(1, n // 10)]
            bot = g[g["rank"] > n - max(1, n // 10)]
            if not top.empty:
                p1.append(top["fwd_1w"].mean() - tc)
            if not top.empty and not bot.empty:
                p_ls.append((top["fwd_1w"].mean() - tc) - (bot["fwd_1w"].mean() - tc))
        return pd.Series(p1), pd.Series(p_ls)

    def pmetric(rets):
        r = rets.dropna()
        if len(r) == 0:
            return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0, "total": 0.0}
        cum = (1.0 + r).cumprod()
        total = float(cum.iloc[-1]) - 1.0
        n_yr = len(r) / 52.0
        cagr = (1 + total)**(1/max(n_yr,0.01)) - 1
        sharpe = float(r.mean()) / (float(r.std()) + 1e-10) * (52**0.5)
        rmx = cum.cummax()
        mdd = float(((cum - rmx)/rmx).min())
        return {"sharpe": round(sharpe,3), "cagr": round(cagr,4),
                "mdd": round(mdd,4), "total": round(total,4)}

    print("\n[5] Decile portfolio sims (P1=top-decile long, P_LS=long-short)...")
    portfolios = {}
    for label, col in [("orig", "composite"), ("pit", "composite_pit")]:
        p1, pls = sim_decile(merged, col)
        portfolios[label] = {"P1": pmetric(p1), "P_LS": pmetric(pls)}
        print(f"    {label}: P1 sharpe={portfolios[label]['P1']['sharpe']}  "
              f"P_LS sharpe={portfolios[label]['P_LS']['sharpe']}")

    # ── Save merged frame + results ───────────────────────────────────────────
    merged.to_parquet(OUTPUT / "exp17_merged_features.parquet", index=False)

    out = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "n_tickers_universe": len(UNIVERSE),
        "n_tickers_with_cik": len(tickers_with_cik),
        "n_tickers_pit": int(pit["ticker"].nunique()),
        "n_weeks": int(pit["week"].nunique()),
        "no_cik": no_cik,
        "ic_results": ic_results,
        "portfolios": portfolios,
        "coverage": {t: round(float(c),3) for t, c in cov.items()},
    }
    out_path = OUTPUT / "exp17_exp7_rerun.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[6] Wrote {out_path}")
    print("\nIC summary (post vs pre):")
    print(f"  composite_orig 1w: IC={ic_results['composite_orig__fwd_1w']['ic_mean']:+.4f} "
          f"t={ic_results['composite_orig__fwd_1w']['t_stat']:+.2f}")
    print(f"  composite_pit  1w: IC={ic_results['composite_pit__fwd_1w']['ic_mean']:+.4f} "
          f"t={ic_results['composite_pit__fwd_1w']['t_stat']:+.2f}")
    print(f"  composite_orig 4w: IC={ic_results['composite_orig__fwd_4w']['ic_mean']:+.4f} "
          f"t={ic_results['composite_orig__fwd_4w']['t_stat']:+.2f}")
    print(f"  composite_pit  4w: IC={ic_results['composite_pit__fwd_4w']['ic_mean']:+.4f} "
          f"t={ic_results['composite_pit__fwd_4w']['t_stat']:+.2f}")

    return out


if __name__ == "__main__":
    main()
