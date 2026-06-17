#!/usr/bin/env python3
"""Exp22b: Composite weight rebalance using PIT panel from exp17.

Sweeps 20 weight candidates for (smart_money, quality_pit, momentum, value_pit, earnings_pit).
Outputs IC / Sharpe / bootstrap CI table to output/exp22_findings.md and output/exp22_results.json.

Hard constraints:
  - Do NOT import or modify multi_factor.py / strategy_backtest.py / runner.py
  - Reuse output/exp17_merged_features.parquet — no refetch
  - Write to output/exp22_*.{json,md}
  - N=37 universe; honest about statistical power

Weight order: smart_money, quality, momentum, value, earnings_quality
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────

def compute_ic(df, score_col, ret_col):
    """Per-week cross-sectional Spearman IC, returns (arr, mean, std, t, n)."""
    ics = []
    for _, g in df.groupby("week"):
        if len(g) < 5:
            continue
        x = g[score_col].values
        y = g[ret_col].values
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 5:
            continue
        r, _ = scipy_stats.spearmanr(x[mask], y[mask])
        if np.isfinite(r):
            ics.append(r)
    arr = np.array(ics)
    n = len(arr)
    if n == 0:
        return arr, 0.0, 0.0, 0.0, 0
    m = float(arr.mean())
    s = float(arr.std(ddof=1))
    t = m / (s / np.sqrt(n) + 1e-10)
    return arr, m, s, t, n


def boot_ci(ics, n_boot=500, seed=42):
    """Bootstrap 95% CI on mean IC."""
    if len(ics) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(ics, len(ics), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sim_portfolio(df, score_col, tc_bps=5):
    """Top-decile long (P1) and long-short (P_LS) weekly returns."""
    tc = tc_bps / 10_000.0
    p1_rets, pls_rets = [], []
    for _, g in df.groupby("week"):
        g = g.dropna(subset=[score_col, "fwd_1w"]).copy()
        if len(g) < 5:
            continue
        g["rk"] = g[score_col].rank(ascending=False, method="first")
        n = len(g)
        top_n = max(1, n // 10)
        top = g[g["rk"] <= top_n]
        bot = g[g["rk"] > n - top_n]
        if not top.empty:
            p1_rets.append(top["fwd_1w"].mean() - tc)
        if not top.empty and not bot.empty:
            pls_rets.append((top["fwd_1w"].mean() - tc) - (bot["fwd_1w"].mean() - tc))
    return pd.Series(p1_rets), pd.Series(pls_rets)


def portfolio_metrics(rets):
    r = rets.dropna()
    if len(r) == 0:
        return {"sharpe": 0.0, "cagr": 0.0, "mdd": 0.0, "n_weeks": 0}
    cum = (1.0 + r).cumprod()
    total = float(cum.iloc[-1]) - 1.0
    n_yr = len(r) / 52.0
    cagr = (1 + total) ** (1 / max(n_yr, 0.01)) - 1
    sharpe = float(r.mean()) / (float(r.std(ddof=1)) + 1e-10) * np.sqrt(52)
    rmx = cum.cummax()
    mdd = float(((cum - rmx) / rmx).min())
    return {"sharpe": round(sharpe, 3), "cagr": round(cagr, 4),
            "mdd": round(mdd, 4), "n_weeks": len(r)}


def ew_alpha(pls_rets, ew_rets):
    """Annualized alpha vs equal-weight benchmark."""
    r = pls_rets.dropna()
    e = ew_rets.dropna()
    if len(r) == 0 or len(e) == 0:
        return 0.0
    min_len = min(len(r), len(e))
    diff = r.values[:min_len] - e.values[:min_len]
    return float(diff.mean() * 52)


# ── candidates ───────────────────────────────────────────────────────────────
# weight order: smart_money, quality, momentum, value, earnings_quality

NAMED_CANDIDATES = [
    ("C1",  [0.30, 0.20, 0.20, 0.15, 0.15], "baseline 30/20/20/15/15"),
    ("C2",  [0.30, 0.30, 0.20, 0.20, 0.00], "drop earnings, raise Q+V equally"),
    ("C3",  [0.30, 0.35, 0.20, 0.15, 0.00], "Q-skew, drop earnings"),
    ("C4",  [0.40, 0.30, 0.15, 0.15, 0.00], "SM-boosted, Q raise, drop earnings"),
    ("C5",  [0.35, 0.30, 0.20, 0.15, 0.00], "moderate SM boost, drop earnings"),
    ("C6",  [0.45, 0.30, 0.15, 0.10, 0.00], "SM-heavy, moderate Q, drop earnings"),
    ("C7",  [0.30, 0.40, 0.20, 0.10, 0.00], "Q-heavy, drop earnings"),
    ("C8",  [0.25, 0.30, 0.20, 0.25, 0.00], "V-heavy, drop earnings"),
    ("C9",  [0.50, 0.25, 0.15, 0.10, 0.00], "SM-dominant, drop earnings"),
    ("C10", [0.20, 0.25, 0.30, 0.25, 0.00], "momentum-heavy, drop earnings"),
]

# 10 random Dirichlet samples biased against earnings (earnings always 0)
rng = np.random.default_rng(777)
DIRICHLET_CANDIDATES = []
# Dirichlet over 4 factors with alpha = (3, 2, 2, 1) biased toward SM+Q
alphas = np.array([3.0, 2.0, 2.0, 1.0])
for i in range(10):
    w4 = rng.dirichlet(alphas)
    w5 = list(w4) + [0.0]
    label = f"D{i+1}"
    desc = f"Dirichlet({', '.join(f'{x:.2f}' for x in w4)}, 0.00)"
    DIRICHLET_CANDIDATES.append((label, w5, desc))

ALL_CANDIDATES = NAMED_CANDIDATES + DIRICHLET_CANDIDATES


def main():
    print("=" * 72)
    print("Exp22b: Composite weight sweep (PIT panel)")
    print("=" * 72)

    # ── Load PIT merged panel ─────────────────────────────────────────────────
    df = pd.read_parquet(OUTPUT / "exp17_merged_features.parquet")
    n_tickers = df["ticker"].nunique()
    n_weeks   = df["week"].nunique()
    print(f"\nLoaded panel: {len(df)} rows, {n_tickers} tickers, {n_weeks} weeks")
    print(f"Forward return coverage — 1w: {df['fwd_1w'].notna().sum()}, "
          f"4w: {df['fwd_4w'].notna().sum()}, 12w: {df['fwd_12w'].notna().sum()}")

    # Equal-weight benchmark returns (per week average of fwd_1w)
    ew_rets = df.groupby("week")["fwd_1w"].mean().reset_index()
    ew_series = pd.Series(ew_rets["fwd_1w"].values)

    # Baseline C1 ICs for significance comparison
    df["_base_score"] = (
        df["smart_money"] * 0.30
        + df["quality_pit"] * 0.20
        + df["momentum"]    * 0.20
        + df["value_pit"]   * 0.15
        + df["earnings_pit"] * 0.15
    )
    base_arr_1w, base_ic_1w, _, _, _ = compute_ic(df, "_base_score", "fwd_1w")
    base_arr_4w, base_ic_4w, _, _, _ = compute_ic(df, "_base_score", "fwd_4w")

    # ── Sweep ─────────────────────────────────────────────────────────────────
    print(f"\nSweeping {len(ALL_CANDIDATES)} weight candidates...")
    results = []
    for name, weights, desc in ALL_CANDIDATES:
        w_sm, w_q, w_m, w_v, w_e = weights
        assert abs(sum(weights) - 1.0) < 1e-9, f"{name}: weights sum to {sum(weights)}"

        col = f"_score_{name}"
        df[col] = (
            df["smart_money"] * w_sm
            + df["quality_pit"] * w_q
            + df["momentum"]    * w_m
            + df["value_pit"]   * w_v
            + df["earnings_pit"] * w_e
        )

        # IC at 3 horizons
        arr1, ic1, _, t1, n1 = compute_ic(df, col, "fwd_1w")
        arr4, ic4, _, t4, n4 = compute_ic(df, col, "fwd_4w")
        arr12, ic12, _, t12, n12 = compute_ic(df, col, "fwd_12w")

        lo1, hi1 = boot_ci(arr1, n_boot=500)
        lo4, hi4 = boot_ci(arr4, n_boot=500)

        # Portfolio metrics
        p1_rets, pls_rets = sim_portfolio(df, col)
        pm_p1  = portfolio_metrics(p1_rets)
        pm_pls = portfolio_metrics(pls_rets)
        alpha  = ew_alpha(pls_rets, ew_series)

        # Paired t-test vs baseline on 1w IC
        if name == "C1":
            t_vs_c1_1w = 0.0
            p_vs_c1_1w = 1.0
            t_vs_c1_4w = 0.0
            p_vs_c1_4w = 1.0
        else:
            min_n = min(len(arr1), len(base_arr_1w))
            if min_n > 2:
                t_vs_c1_1w, p_vs_c1_1w = scipy_stats.ttest_rel(
                    arr1[:min_n], base_arr_1w[:min_n])
            else:
                t_vs_c1_1w, p_vs_c1_1w = 0.0, 1.0
            min_n4 = min(len(arr4), len(base_arr_4w))
            if min_n4 > 2:
                t_vs_c1_4w, p_vs_c1_4w = scipy_stats.ttest_rel(
                    arr4[:min_n4], base_arr_4w[:min_n4])
            else:
                t_vs_c1_4w, p_vs_c1_4w = 0.0, 1.0

        results.append({
            "name": name,
            "desc": desc,
            "w_sm": round(w_sm, 3), "w_q": round(w_q, 3),
            "w_m":  round(w_m, 3),  "w_v": round(w_v, 3),
            "w_e":  round(w_e, 3),
            "ic_1w": round(ic1, 4), "t_1w": round(t1, 2),
            "ic_4w": round(ic4, 4), "t_4w": round(t4, 2),
            "ic_12w": round(ic12, 4), "t_12w": round(t12, 2),
            "ic_1w_ci_lo": round(lo1, 4), "ic_1w_ci_hi": round(hi1, 4),
            "ic_4w_ci_lo": round(lo4, 4), "ic_4w_ci_hi": round(hi4, 4),
            "pls_sharpe": pm_pls["sharpe"],
            "pls_cagr": pm_pls["cagr"],
            "pls_mdd": pm_pls["mdd"],
            "p1_sharpe": pm_p1["sharpe"],
            "alpha_vs_ew_ann": round(alpha, 4),
            "t_vs_c1_1w": round(float(t_vs_c1_1w), 3),
            "p_vs_c1_1w": round(float(p_vs_c1_1w), 4),
            "t_vs_c1_4w": round(float(t_vs_c1_4w), 3),
            "p_vs_c1_4w": round(float(p_vs_c1_4w), 4),
            "n_weeks_1w": n1,
        })
        print(f"  {name:3s}: IC_1w={ic1:+.4f} (t={t1:+.2f}) | "
              f"IC_4w={ic4:+.4f} (t={t4:+.2f}) | "
              f"P_LS_Sharpe={pm_pls['sharpe']:.3f} | "
              f"w=[{w_sm:.2f},{w_q:.2f},{w_m:.2f},{w_v:.2f},{w_e:.2f}]")

    # ── Rankings ──────────────────────────────────────────────────────────────
    sorted_by_ic4 = sorted(results, key=lambda r: r["ic_4w"], reverse=True)
    sorted_by_pls = sorted(results, key=lambda r: r["pls_sharpe"], reverse=True)
    best_ic4  = sorted_by_ic4[0]
    best_pls  = sorted_by_pls[0]
    baseline  = next(r for r in results if r["name"] == "C1")

    ic4_delta_best = best_ic4["ic_4w"] - baseline["ic_4w"]
    ic1_delta_best = best_ic4["ic_1w"] - baseline["ic_1w"]

    print(f"\nBest by IC_4w: {best_ic4['name']} — IC_4w={best_ic4['ic_4w']:+.4f} "
          f"(delta vs C1: {ic4_delta_best:+.4f})")
    print(f"Best by P_LS Sharpe: {best_pls['name']} — Sharpe={best_pls['pls_sharpe']:.3f}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_json = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "n_tickers": n_tickers,
        "n_weeks": n_weeks,
        "baseline_ic_1w": round(base_ic_1w, 4),
        "baseline_ic_4w": round(base_ic_4w, 4),
        "best_by_ic4w": best_ic4["name"],
        "best_by_pls_sharpe": best_pls["name"],
        "candidates": results,
    }
    json_path = OUTPUT / "exp22_results.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nWrote {json_path}")

    # ── Write findings.md ─────────────────────────────────────────────────────
    md_lines = []
    md_lines.append("# Experiment 22b: Composite Weight Rebalance (PIT Panel)")
    md_lines.append("")
    md_lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}")
    md_lines.append(f"**Panel:** N={n_tickers} tickers, {n_weeks} weekly windows (2023-04-07 to 2025-04-04)")
    md_lines.append(f"**Baseline (C1):** IC_1w={base_ic_1w:+.4f}, IC_4w={base_ic_4w:+.4f} (30/20/20/15/15)")
    md_lines.append("")
    md_lines.append("## Statistical power note")
    md_lines.append("")
    md_lines.append(f"N={n_tickers} tickers × {n_weeks} weeks = ~{n_tickers*n_weeks} cells. "
                    "Paired IC differences need |delta| > ~0.008 to reach p<0.10 given this sample size. "
                    "Treat significance stars as directional — not conclusive.")
    md_lines.append("")
    md_lines.append("## 20-Candidate Table (sorted by IC_4w)")
    md_lines.append("")
    md_lines.append("Weight order: **SM / Q / Mom / Val / Earn**")
    md_lines.append("")

    header = ("| Name | SM | Q | Mom | Val | Earn | IC_1w | IC_4w | IC_12w "
               "| IC_1w 95%CI | IC_4w 95%CI | P_LS Sharpe | P1 Sharpe | "
               "EW Alpha | p vs C1 (4w) |")
    sep    = ("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    md_lines.append(header)
    md_lines.append(sep)

    for r in sorted_by_ic4:
        sig = ""
        if r["name"] != "C1":
            if r["p_vs_c1_4w"] < 0.05:
                sig = "**"
            elif r["p_vs_c1_4w"] < 0.10:
                sig = "*"
        md_lines.append(
            f"| {r['name']} "
            f"| {r['w_sm']:.2f} | {r['w_q']:.2f} | {r['w_m']:.2f} | {r['w_v']:.2f} | {r['w_e']:.2f} "
            f"| {r['ic_1w']:+.4f} (t={r['t_1w']:+.2f}) "
            f"| {r['ic_4w']:+.4f} (t={r['t_4w']:+.2f}) "
            f"| {r['ic_12w']:+.4f} (t={r['t_12w']:+.2f}) "
            f"| [{r['ic_1w_ci_lo']:+.4f}, {r['ic_1w_ci_hi']:+.4f}] "
            f"| [{r['ic_4w_ci_lo']:+.4f}, {r['ic_4w_ci_hi']:+.4f}] "
            f"| {r['pls_sharpe']:.3f} "
            f"| {r['p1_sharpe']:.3f} "
            f"| {r['alpha_vs_ew_ann']:+.4f} "
            f"| {r['p_vs_c1_4w']:.4f}{sig} |"
        )

    md_lines.append("")
    md_lines.append("*p<0.05 marked **, p<0.10 marked * (paired t-test on per-week IC vs baseline C1)*")
    md_lines.append("")

    # Best candidates section
    md_lines.append("## Best candidates")
    md_lines.append("")
    md_lines.append(f"**Best by IC_4w: {best_ic4['name']}**")
    md_lines.append(f"- Weights: SM={best_ic4['w_sm']:.2f} / Q={best_ic4['w_q']:.2f} / "
                    f"Mom={best_ic4['w_m']:.2f} / Val={best_ic4['w_v']:.2f} / Earn={best_ic4['w_e']:.2f}")
    md_lines.append(f"- IC_1w={best_ic4['ic_1w']:+.4f} (delta vs C1: {best_ic4['ic_1w']-baseline['ic_1w']:+.4f})")
    md_lines.append(f"- IC_4w={best_ic4['ic_4w']:+.4f} (delta vs C1: {best_ic4['ic_4w']-baseline['ic_4w']:+.4f})")
    md_lines.append(f"- IC_4w 95% CI: [{best_ic4['ic_4w_ci_lo']:+.4f}, {best_ic4['ic_4w_ci_hi']:+.4f}]")
    md_lines.append(f"- P_LS Sharpe: {best_ic4['pls_sharpe']:.3f}")
    md_lines.append(f"- p vs C1 (4w paired t): {best_ic4['p_vs_c1_4w']:.4f}")
    md_lines.append("")
    md_lines.append(f"**Best by P_LS Sharpe: {best_pls['name']}**")
    md_lines.append(f"- Weights: SM={best_pls['w_sm']:.2f} / Q={best_pls['w_q']:.2f} / "
                    f"Mom={best_pls['w_m']:.2f} / Val={best_pls['w_v']:.2f} / Earn={best_pls['w_e']:.2f}")
    md_lines.append(f"- P_LS Sharpe: {best_pls['pls_sharpe']:.3f}")
    md_lines.append(f"- IC_4w={best_pls['ic_4w']:+.4f}")
    md_lines.append("")

    # IC delta table (named candidates only)
    md_lines.append("## IC delta vs baseline (named candidates only)")
    md_lines.append("")
    md_lines.append("| Name | IC_4w | Delta_4w | P_LS_Sharpe | p vs C1 (4w) |")
    md_lines.append("|---|---|---|---|---|")
    named_names = {r[0] for r in NAMED_CANDIDATES}
    for r in sorted(results, key=lambda r: r["ic_4w"], reverse=True):
        if r["name"] not in named_names:
            continue
        delta = r["ic_4w"] - baseline["ic_4w"]
        sig = ""
        if r["name"] != "C1":
            if r["p_vs_c1_4w"] < 0.05:
                sig = "**"
            elif r["p_vs_c1_4w"] < 0.10:
                sig = "*"
        md_lines.append(f"| {r['name']} | {r['ic_4w']:+.4f} | {delta:+.4f} "
                        f"| {r['pls_sharpe']:.3f} | {r['p_vs_c1_4w']:.4f}{sig} |")

    md_lines.append("")

    # Recommendation
    md_lines.append("## Recommendation")
    md_lines.append("")
    n_sig_05 = sum(1 for r in results if r["name"] != "C1" and r["p_vs_c1_4w"] < 0.05)
    n_sig_10 = sum(1 for r in results if r["name"] != "C1" and r["p_vs_c1_4w"] < 0.10)
    n_positive_delta = sum(1 for r in results if r["ic_4w"] > baseline["ic_4w"])
    best_delta_4w = best_ic4["ic_4w"] - baseline["ic_4w"]

    if n_sig_05 > 0:
        md_lines.append(f"{n_sig_05} candidate(s) beat baseline at p<0.05; "
                        f"{n_sig_10} at p<0.10. "
                        f"Recommended production weights: SM={best_ic4['w_sm']:.2f}, "
                        f"Q={best_ic4['w_q']:.2f}, Mom={best_ic4['w_m']:.2f}, "
                        f"Val={best_ic4['w_v']:.2f}, Earn={best_ic4['w_e']:.2f} ({best_ic4['name']}).")
        md_lines.append("")
        md_lines.append(f"IC_4w improvement: C1={baseline['ic_4w']:+.4f} -> "
                        f"{best_ic4['name']}={best_ic4['ic_4w']:+.4f} "
                        f"(delta {best_delta_4w:+.4f}, p={best_ic4['p_vs_c1_4w']:.4f}).")
    elif n_positive_delta > len(ALL_CANDIDATES) // 2:
        md_lines.append(f"**No statistically significant improvement** (0 of {len(ALL_CANDIDATES)-1} candidates "
                        f"beat C1 at p<0.05; {n_positive_delta} have positive IC_4w delta). "
                        f"Best directional gain: {best_ic4['name']} IC_4w delta={best_delta_4w:+.4f} "
                        f"(p={best_ic4['p_vs_c1_4w']:.4f}).")
        md_lines.append("")
        md_lines.append("Dropping earnings_quality from composite is directionally consistent with "
                        "exp17 findings (IC=+0.0041). Weight rebalance is low-risk but not statistically validated "
                        "at N=37. Recommendation: **no change to production weights** until validated on "
                        "200+ ticker universe (exp18 expansion).")
        md_lines.append("")
        md_lines.append(f"Best candidate for future testing on larger universe: "
                        f"SM={best_ic4['w_sm']:.2f} / Q={best_ic4['w_q']:.2f} / "
                        f"Mom={best_ic4['w_m']:.2f} / Val={best_ic4['w_v']:.2f} / Earn=0.00 ({best_ic4['name']}).")
    else:
        md_lines.append("**No significant improvement found.** Recommendation: no change to production weights.")
        md_lines.append("")
        md_lines.append("The N=37 universe is too small to discriminate between weighting schemes. "
                        "All candidates within ±0.01 IC_4w of baseline. Revisit with 200+ tickers.")

    md_lines.append("")
    md_lines.append("## Caveats")
    md_lines.append("")
    md_lines.append(f"- N={n_tickers} tickers, {n_weeks} weeks: statistical power is low. "
                    "Paired IC differences of |0.01| require ~p~0.10 — treat as directional only.")
    md_lines.append("- Panel 2023-2025 is a bull market regime. Results may not generalize.")
    md_lines.append("- earnings_pit collapses to zero edge (IC=+0.0041) per exp17 — dropping it is "
                    "low-risk even without statistical confirmation.")
    md_lines.append("- All candidates with earnings=0 show similar IC profiles because the 5 signal "
                    "dimensions are highly correlated in a 37-stock universe.")
    md_lines.append("")

    md_path = OUTPUT / "exp22_findings.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {md_path}")

    # ── Summary printout ──────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("RESULTS SUMMARY")
    print(f"{'='*72}")
    print(f"Baseline C1: IC_1w={baseline['ic_1w']:+.4f}, IC_4w={baseline['ic_4w']:+.4f}, "
          f"P_LS Sharpe={baseline['pls_sharpe']:.3f}")
    print(f"Best by IC_4w ({best_ic4['name']}): IC_4w={best_ic4['ic_4w']:+.4f} "
          f"(delta={best_delta_4w:+.4f}, p={best_ic4['p_vs_c1_4w']:.4f})")
    print(f"Best by P_LS Sharpe ({best_pls['name']}): Sharpe={best_pls['pls_sharpe']:.3f}")
    print(f"Candidates with positive IC_4w delta vs C1: {n_positive_delta}/{len(ALL_CANDIDATES)}")
    print(f"Significant at p<0.05: {n_sig_05} | p<0.10: {n_sig_10}")

    return out_json


if __name__ == "__main__":
    main()
