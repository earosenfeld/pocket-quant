"""
Exp28b: Sector-conditional composite weights.
Hypothesis: different GICS sectors benefit from different factor emphasis.
Production C9 baseline: SM=0.50 / Q=0.25 / Mom=0.15 / Val=0.10 / Earn=0.00

Uses output/exp17_merged_features.parquet (PIT panel from exp17/exp22b).
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

# ── sector assignments (GICS-based, hardcoded) ────────────────────────────────
SECTOR_MAP = {
    # Information Technology
    "AMD":  "Tech",
    "INTC": "Tech",
    "NVDA": "Tech",
    "MSFT": "Tech",
    "POET": "Tech",
    "SMTC": "Tech",
    "PATH": "Tech",
    "PLTR": "Tech",
    "PYPL": "Tech",
    "SHOP": "Tech",

    # Communication Services
    "META":  "Comm",
    "PINS":  "Comm",
    "T":     "Comm",
    "WBD":   "Comm",
    "DIS":   "Comm",
    "ZM":    "Comm",
    "GOOGL": "Comm",

    # Health Care
    "JNJ":   "Health",
    "CVS":   "Health",
    "ILMN":  "Health",
    "EDIT":  "Health",
    "INO":   "Health",
    "TDOC":  "Health",
    "SYRE":  "Health",
    "BAYRY": "Health",

    # Consumer / Industrial / Financials (residual)
    "AMZN": "ConsOther",
    "BABA": "ConsOther",
    "JD":   "ConsOther",
    "NIO":  "ConsOther",
    "TSLA": "ConsOther",
    "PTON": "ConsOther",
    "DG":   "ConsOther",
    "TSN":  "ConsOther",
    "MMM":  "ConsOther",
    "BA":   "ConsOther",
    "BAC":  "ConsOther",
    "USB":  "ConsOther",
    "XYZ":  "ConsOther",
}

SECTOR_LABELS = {
    "Tech":      "Technology (10 tickers)",
    "Comm":      "Communication Services (7 tickers)",
    "Health":    "Health Care (8 tickers)",
    "ConsOther": "Consumer/Industrial/Financial (13 tickers)",
}

# ── weight candidates ──────────────────────────────────────────────────────────
# Each tuple: (SM, Quality, Momentum, Value, Earnings)
CANDIDATES = {
    "C9_baseline":  (0.50, 0.25, 0.15, 0.10, 0.00),  # production
    "SM_heavy":     (0.70, 0.15, 0.10, 0.05, 0.00),
    "Q_heavy":      (0.30, 0.50, 0.10, 0.10, 0.00),
    "Mom_heavy":    (0.30, 0.20, 0.40, 0.10, 0.00),
    "Val_heavy":    (0.30, 0.20, 0.10, 0.40, 0.00),
    "Balanced":     (0.25, 0.25, 0.25, 0.25, 0.00),
    "Q_Mom":        (0.30, 0.35, 0.25, 0.10, 0.00),
    "SM_Mom":       (0.45, 0.15, 0.35, 0.05, 0.00),
}

FEAT_COLS = ["smart_money", "quality", "momentum", "value", "earnings"]


def compute_composite(df: pd.DataFrame, weights: tuple) -> pd.Series:
    w_sm, w_q, w_mom, w_val, w_earn = weights
    return (
        w_sm  * df["smart_money"] +
        w_q   * df["quality"] +
        w_mom * df["momentum"] +
        w_val * df["value"] +
        w_earn * df["earnings"]
    )


def spearman_ic(group: pd.DataFrame, weights: tuple) -> float:
    """IC = Spearman(composite, fwd_4w) across tickers in one week."""
    composite = compute_composite(group, weights)
    valid = group["fwd_4w"].notna() & composite.notna()
    if valid.sum() < 4:
        return np.nan
    rho, _ = stats.spearmanr(composite[valid], group["fwd_4w"][valid])
    return rho


def ic_series(df: pd.DataFrame, weights: tuple) -> np.ndarray:
    """Return array of weekly IC values for the given df slice + weights."""
    ics = []
    for _, wk in df.groupby("week"):
        ic = spearman_ic(wk, weights)
        if not np.isnan(ic):
            ics.append(ic)
    return np.array(ics)


def bootstrap_ci(ics: np.ndarray, n_boot: int = 500, alpha: float = 0.05):
    """Bootstrap mean IC with confidence interval."""
    if len(ics) < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(42)
    boot_means = [rng.choice(ics, size=len(ics), replace=True).mean() for _ in range(n_boot)]
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(np.mean(ics)), float(lo), float(hi)


def t_test_ic(ics_a: np.ndarray, ics_b: np.ndarray):
    """Paired t-test between two IC series (same weeks)."""
    min_len = min(len(ics_a), len(ics_b))
    if min_len < 5:
        return np.nan, np.nan
    t, p = stats.ttest_rel(ics_a[:min_len], ics_b[:min_len])
    return float(t), float(p)


def run_sector(sector_name: str, df_sector: pd.DataFrame, baseline_weights: tuple):
    """Run all candidates on one sector. Returns per-candidate results."""
    results = {}
    baseline_ics = ic_series(df_sector, baseline_weights)
    _, baseline_lo, baseline_hi = bootstrap_ci(baseline_ics)

    for cand_name, weights in CANDIDATES.items():
        ics = ic_series(df_sector, weights)
        mean_ic, lo, hi = bootstrap_ci(ics)
        t_stat, p_val = t_test_ic(ics, baseline_ics)
        results[cand_name] = {
            "mean_ic": mean_ic,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_weeks": len(ics),
            "t_vs_baseline": t_stat,
            "p_vs_baseline": p_val,
            "beats_baseline": mean_ic > (results["C9_baseline"]["mean_ic"] if "C9_baseline" in results else float("-inf")),
        }
    # flag winners
    baseline_mean = results["C9_baseline"]["mean_ic"]
    for cand_name in results:
        results[cand_name]["beats_baseline"] = (
            results[cand_name]["mean_ic"] > baseline_mean
            if not np.isnan(results[cand_name]["mean_ic"]) and not np.isnan(baseline_mean)
            else False
        )
    return results


def main():
    out_dir = Path("output")
    df = pd.read_parquet(out_dir / "exp17_merged_features.parquet")

    # assign sectors
    df["sector"] = df["ticker"].map(SECTOR_MAP)
    unmapped = df[df["sector"].isna()]["ticker"].unique()
    if len(unmapped):
        print(f"WARNING: unmapped tickers -> ConsOther: {list(unmapped)}")
        df["sector"] = df["sector"].fillna("ConsOther")

    print("Panel shape:", df.shape)
    print("Weeks:", df["week"].nunique(), "| Tickers:", df["ticker"].nunique())

    sector_counts = df[["ticker", "sector"]].drop_duplicates()["sector"].value_counts()
    print("\nSector cohort sizes (tickers):")
    for s, n in sector_counts.items():
        print(f"  {s}: {n}")

    baseline_weights = CANDIDATES["C9_baseline"]
    all_sector_results = {}
    best_per_sector = {}

    for sector in ["Tech", "Comm", "Health", "ConsOther"]:
        df_s = df[df["sector"] == sector].copy()
        n_tickers = df_s["ticker"].nunique()
        print(f"\n--- {SECTOR_LABELS[sector]} ({n_tickers} tickers, {df_s['week'].nunique()} weeks) ---")
        res = run_sector(sector, df_s, baseline_weights)
        all_sector_results[sector] = res

        # print summary table
        print(f"  {'Candidate':<16} {'IC_4w':>8} {'CI_lo':>8} {'CI_hi':>8} {'p_vs_C9':>9} {'beats':>6}")
        print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*9} {'-'*6}")
        for cname, r in sorted(res.items(), key=lambda x: x[1]["mean_ic"] if not np.isnan(x[1]["mean_ic"]) else -999, reverse=True):
            marker = "*" if r["beats_baseline"] and cname != "C9_baseline" else " "
            p_str = f"{r['p_vs_baseline']:.3f}" if not np.isnan(r["p_vs_baseline"]) else "  N/A"
            print(f"  {cname:<16} {r['mean_ic']:>8.4f} {r['ci_lo']:>8.4f} {r['ci_hi']:>8.4f} {p_str:>9} {marker:>6}")

        # pick best candidate per sector (not C9_baseline itself)
        non_baseline = {k: v for k, v in res.items() if k != "C9_baseline" and not np.isnan(v["mean_ic"])}
        if non_baseline:
            best_name = max(non_baseline, key=lambda k: non_baseline[k]["mean_ic"])
            best_per_sector[sector] = (best_name, res[best_name])
            print(f"  >> Sector winner: {best_name} (IC={res[best_name]['mean_ic']:.4f}, p={res[best_name]['p_vs_baseline']:.3f})")

    # ── pooled comparison: sector-conditional vs flat C9 ──────────────────────
    print("\n--- Pooled: sector-conditional vs flat C9 ---")
    cond_ics = []
    flat_ics = []

    for sector in ["Tech", "Comm", "Health", "ConsOther"]:
        df_s = df[df["sector"] == sector].copy()
        # pick best weights for this sector (could be C9 itself if no improvement)
        best_name, best_res = best_per_sector.get(sector, ("C9_baseline", all_sector_results[sector]["C9_baseline"]))
        best_weights = CANDIDATES[best_name]

        for week, wk_df in df_s.groupby("week"):
            ic_cond = spearman_ic(wk_df, best_weights)
            ic_flat = spearman_ic(wk_df, baseline_weights)
            if not np.isnan(ic_cond) and not np.isnan(ic_flat):
                cond_ics.append(ic_cond)
                flat_ics.append(ic_flat)

    cond_arr = np.array(cond_ics)
    flat_arr = np.array(flat_ics)

    cond_mean, cond_lo, cond_hi = bootstrap_ci(cond_arr)
    flat_mean, flat_lo, flat_hi = bootstrap_ci(flat_arr)
    t_pool, p_pool = t_test_ic(cond_arr, flat_arr)

    print(f"  Sector-conditional IC_4w: {cond_mean:.4f} [{cond_lo:.4f}, {cond_hi:.4f}]")
    print(f"  Flat C9             IC_4w: {flat_mean:.4f} [{flat_lo:.4f}, {flat_hi:.4f}]")
    print(f"  Delta: {cond_mean - flat_mean:+.4f}  t={t_pool:.3f}  p={p_pool:.3f}")

    # ── save results json ──────────────────────────────────────────────────────
    results_out = {
        "sector_results": {
            sector: {
                cname: {k: (None if isinstance(v, float) and np.isnan(v) else v)
                        for k, v in r.items()}
                for cname, r in cdict.items()
            }
            for sector, cdict in all_sector_results.items()
        },
        "best_per_sector": {
            sector: {"candidate": bn, "mean_ic": br["mean_ic"], "p": br["p_vs_baseline"]}
            for sector, (bn, br) in best_per_sector.items()
        },
        "pooled": {
            "cond_mean_ic": cond_mean, "cond_ci_lo": cond_lo, "cond_ci_hi": cond_hi,
            "flat_mean_ic": flat_mean, "flat_ci_lo": flat_lo, "flat_ci_hi": flat_hi,
            "delta_ic": cond_mean - flat_mean,
            "t_stat": t_pool, "p_val": p_pool,
            "n_pairs": len(cond_arr),
        },
    }
    with open(out_dir / "exp28_results.json", "w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2)
    print("\nSaved output/exp28_results.json")

    # ── write findings markdown ────────────────────────────────────────────────
    write_findings(all_sector_results, best_per_sector, results_out["pooled"])
    print("Saved output/exp28_findings.md")


def write_findings(sector_results, best_per_sector, pooled):
    lines = ["# Exp28: Sector-Conditional Composite Weights\n"]
    lines.append("**Hypothesis:** Different GICS sectors benefit from different factor emphasis.\n")
    lines.append("**Production baseline C9:** SM=0.50 / Q=0.25 / Mom=0.15 / Val=0.10 / Earn=0.00\n")
    lines.append("**Panel:** N=38 tickers, weekly IC_4w (Spearman), 500-iteration bootstrap CI.\n")
    lines.append("**Caveat:** Low power — each sector cohort has 7-13 tickers; treat p<0.10 as suggestive.\n\n")

    for sector, label in SECTOR_LABELS.items():
        lines.append(f"## {label}\n\n")
        res = sector_results[sector]
        base_ic = res["C9_baseline"]["mean_ic"]
        lines.append(f"**C9 baseline IC_4w:** {base_ic:.4f} [{res['C9_baseline']['ci_lo']:.4f}, {res['C9_baseline']['ci_hi']:.4f}]\n\n")
        lines.append("| Candidate | IC_4w | CI_lo | CI_hi | p vs C9 | Beats? |\n")
        lines.append("|-----------|-------|-------|-------|---------|--------|\n")
        for cname, r in sorted(res.items(), key=lambda x: x[1]["mean_ic"] if not np.isnan(x[1]["mean_ic"]) else -999, reverse=True):
            p_str = f"{r['p_vs_baseline']:.3f}" if not np.isnan(r["p_vs_baseline"]) else "N/A"
            beats = "YES*" if r["beats_baseline"] and cname != "C9_baseline" else ("—" if cname == "C9_baseline" else "no")
            ic_str = f"{r['mean_ic']:.4f}" if not np.isnan(r["mean_ic"]) else "N/A"
            lo_str = f"{r['ci_lo']:.4f}" if not np.isnan(r["ci_lo"]) else "N/A"
            hi_str = f"{r['ci_hi']:.4f}" if not np.isnan(r["ci_hi"]) else "N/A"
            lines.append(f"| {cname} | {ic_str} | {lo_str} | {hi_str} | {p_str} | {beats} |\n")
        lines.append("\n")

        if sector in best_per_sector:
            bn, br = best_per_sector[sector]
            sig = "significant (p<0.10)" if (not np.isnan(br["p_vs_baseline"]) and br["p_vs_baseline"] < 0.10) else "not significant"
            lines.append(f"**Sector winner:** `{bn}` (IC_4w={br['mean_ic']:.4f}, p={br['p_vs_baseline']:.3f} — {sig})\n\n")
            lines.append(f"**Weights:** SM={CANDIDATES[bn][0]} / Q={CANDIDATES[bn][1]} / Mom={CANDIDATES[bn][2]} / Val={CANDIDATES[bn][3]} / Earn={CANDIDATES[bn][4]}\n\n")

    lines.append("## Pooled: Sector-Conditional vs Flat C9\n\n")
    lines.append(f"- Sector-conditional IC_4w: **{pooled['cond_mean_ic']:.4f}** [{pooled['cond_ci_lo']:.4f}, {pooled['cond_ci_hi']:.4f}]\n")
    lines.append(f"- Flat C9 IC_4w:            **{pooled['flat_mean_ic']:.4f}** [{pooled['flat_ci_lo']:.4f}, {pooled['flat_ci_hi']:.4f}]\n")
    lines.append(f"- Delta: **{pooled['delta_ic']:+.4f}**  |  t={pooled['t_stat']:.3f}  p={pooled['p_val']:.3f}  |  N={pooled['n_pairs']} week-sector pairs\n\n")

    delta = pooled['delta_ic']
    p = pooled['p_val']
    if not np.isnan(p) and p < 0.05 and delta > 0:
        verdict = "PROMOTE (significant improvement p<0.05)"
    elif not np.isnan(p) and p < 0.10 and delta > 0:
        verdict = "MARGINAL — suggestive improvement but p<0.10 only; do not promote on this alone"
    else:
        verdict = "NULL — sector-conditional weights do not significantly beat flat C9 in this universe"

    lines.append(f"## Verdict\n\n**{verdict}**\n\n")
    lines.append("### Interpretation\n\n")
    lines.append("- N=38 tickers split into 4 cohorts of 7-13 tickers each — very low statistical power.\n")
    lines.append("- Any sector-specific improvement may be noise rather than a real effect.\n")
    lines.append("- If delta_ic > +0.005 with p<0.05, recommend A/B test on out-of-sample data (2025-2026).\n")
    lines.append("- If NULL: keep flat C9 globally; revisit at 200+ ticker scale (exp27/meta-learner direction).\n")

    with open("output/exp28_findings.md", "w", encoding="utf-8") as f:
        f.writelines(lines)


if __name__ == "__main__":
    main()
