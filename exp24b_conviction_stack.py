#!/usr/bin/env python3
"""
Experiment 24b: Conviction-stacking signal.

Hypothesis: when 3 signals agree (composite top-25%, inst_score>0.10, momentum top-25%),
portfolio returns are highest. When all 3 disagree (bottom-25% on each), exclude.

Data: exp17 PIT panel (output/exp17_merged_features.parquet) + inst_score from
      exp12 cache (output/exp12_inst_score_lookup.json).

Variants backtested (weekly rebalance, fwd_1w portfolio returns):
  BASELINE : long top-decile composite, equal-weight
  VARIANT_A: long top-decile, TRIPLE_HIGH tickers get 1.5x weight (normalized)
  VARIANT_B: long top-decile EXCLUDING TRIPLE_LOW tickers
  VARIANT_C: long TRIPLE_HIGH ONLY
  VARIANT_D: long ALIGNED_BUY (composite Q1 + inst HIGH, any momentum)

Outputs:
  output/exp24_results.json
  output/exp24_findings.md
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")

CWD = Path(__file__).parent
OUTPUT = CWD / "output"
OUTPUT.mkdir(exist_ok=True)

INST_CACHE = OUTPUT / "exp12_inst_score_lookup.json"
PIT_PANEL  = OUTPUT / "exp17_merged_features.parquet"

# Tier thresholds
TOP_Q_CUTOFF = 0.75   # composite/momentum rank >= 75th pct = Q1 (top 25%)
BOT_Q_CUTOFF = 0.25   # composite/momentum rank <= 25th pct = Q4 (bottom 25%)
INST_HIGH    = 0.10
INST_NEG     = -0.03

N_BOOTSTRAP  = 2000
WEEKS_PER_YEAR = 52.0


# ── Data loading ─────────────────────────────────────────────────────────────

def load_panel() -> pd.DataFrame:
    print("[1] Loading exp17 PIT panel...")
    df = pd.read_parquet(PIT_PANEL)
    print(f"    {len(df)} rows, {df['ticker'].nunique()} tickers, "
          f"{df['week'].nunique()} weeks")
    print(f"    date range: {df['week'].min()} to {df['week'].max()}")
    return df


def load_inst_scores() -> dict:
    print("[2] Loading inst_score cache (exp12)...")
    with open(INST_CACHE, encoding="utf-8") as f:
        raw = json.load(f)
    # raw keys: "TICKER|YYYY-MM-DD"
    lookup = {}
    for k, v in raw.items():
        parts = k.split("|")
        if len(parts) == 2:
            lookup[(parts[0], parts[1])] = float(v)
    print(f"    {len(lookup)} entries, "
          f"{len(set(t for t, _ in lookup))} tickers covered")
    return lookup


# ── Signal classification ─────────────────────────────────────────────────────

def classify_signals(df: pd.DataFrame, inst_lookup: dict) -> pd.DataFrame:
    """Add per-(ticker,week) signal tier columns."""
    print("[3] Classifying signal tiers...")

    out = df.copy()

    # Attach inst_score
    out["inst_score"] = out.apply(
        lambda r: inst_lookup.get((r["ticker"], r["week"]), 0.0), axis=1
    )

    # Cross-sectional ranks per week (0..1)
    out["comp_rank"]  = out.groupby("week")["composite"].rank(pct=True)
    out["mom_rank"]   = out.groupby("week")["momentum"].rank(pct=True)

    # Quartile labels
    def comp_q(rank):
        if rank >= TOP_Q_CUTOFF:
            return "Q1"
        elif rank <= BOT_Q_CUTOFF:
            return "Q4"
        else:
            return "MID"

    def inst_bucket(score):
        if score > INST_HIGH:
            return "HIGH"
        elif score > 0.03:
            return "MEDIUM"
        elif score >= INST_NEG:
            return "NEUTRAL"
        else:
            return "NEGATIVE"

    out["comp_q"]    = out["comp_rank"].map(comp_q)
    out["mom_q"]     = out["mom_rank"].map(lambda r: comp_q(r))  # same cutoffs
    out["inst_bkt"]  = out["inst_score"].map(inst_bucket)

    # Conviction tier
    def tier(row):
        c, m, i = row["comp_q"], row["mom_q"], row["inst_bkt"]
        if c == "Q1" and i == "HIGH" and m == "Q1":
            return "TRIPLE_HIGH"
        elif c == "Q4" and i == "NEGATIVE" and m == "Q4":
            return "TRIPLE_LOW"
        elif c == "Q1" and i == "HIGH":
            return "ALIGNED_BUY"
        elif c == "Q4" and i == "NEGATIVE":
            return "ALIGNED_SELL"
        else:
            return "MIXED"

    out["tier"] = out.apply(tier, axis=1)

    # Top-decile flag (for BASELINE / A / B)
    out["top_decile"] = out.groupby("week")["composite"].rank(pct=True) >= 0.90

    return out


# ── Portfolio construction ───────────────────────────────────────────────────

def build_portfolio_returns(df: pd.DataFrame, variant: str) -> pd.Series:
    """
    Return a pd.Series of weekly portfolio returns indexed by week.
    Uses fwd_1w (1-week forward return) for each selected ticker.
    """
    weeks = sorted(df["week"].unique())
    port_returns = {}

    for wk in weeks:
        wdf = df[df["week"] == wk].copy()

        if variant == "BASELINE":
            sel = wdf[wdf["top_decile"]]
            if len(sel) == 0:
                port_returns[wk] = 0.0
                continue
            weights = pd.Series(np.ones(len(sel)), index=sel.index)

        elif variant == "VARIANT_A":
            sel = wdf[wdf["top_decile"]]
            if len(sel) == 0:
                port_returns[wk] = 0.0
                continue
            weights = pd.Series(np.ones(len(sel)), index=sel.index)
            # TRIPLE_HIGH gets 1.5x
            triple_mask = sel["tier"] == "TRIPLE_HIGH"
            weights[triple_mask] = 1.5

        elif variant == "VARIANT_B":
            sel = wdf[wdf["top_decile"] & (wdf["tier"] != "TRIPLE_LOW")]
            if len(sel) == 0:
                port_returns[wk] = 0.0
                continue
            weights = pd.Series(np.ones(len(sel)), index=sel.index)

        elif variant == "VARIANT_C":
            sel = wdf[wdf["tier"] == "TRIPLE_HIGH"]
            if len(sel) == 0:
                port_returns[wk] = 0.0
                continue
            weights = pd.Series(np.ones(len(sel)), index=sel.index)

        elif variant == "VARIANT_D":
            sel = wdf[(wdf["comp_q"] == "Q1") & (wdf["inst_bkt"] == "HIGH")]
            if len(sel) == 0:
                port_returns[wk] = 0.0
                continue
            weights = pd.Series(np.ones(len(sel)), index=sel.index)

        else:
            raise ValueError(f"Unknown variant: {variant}")

        # Normalize weights
        weights = weights / weights.sum()

        # Weighted return
        rets = sel["fwd_1w"].fillna(0.0)
        port_returns[wk] = float((weights * rets.values).sum())

    return pd.Series(port_returns)


# ── Statistics ───────────────────────────────────────────────────────────────

def ic_stat(df: pd.DataFrame, signal_col: str = "composite") -> dict:
    """Pooled Spearman IC of signal vs fwd_4w (cross-sectional)."""
    sub = df[["week", signal_col, "fwd_4w"]].dropna()
    if len(sub) < 10:
        return {"ic": float("nan"), "t": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    ic_per_week = sub.groupby("week").apply(
        lambda g: stats.spearmanr(g[signal_col], g["fwd_4w"])[0]
    ).dropna()
    ic_mean = ic_per_week.mean()
    ic_std  = ic_per_week.std()
    n = len(ic_per_week)
    t_stat = ic_mean / (ic_std / np.sqrt(n)) if ic_std > 0 else 0.0
    se = ic_std / np.sqrt(n)
    return {
        "ic": round(float(ic_mean), 4),
        "t": round(float(t_stat), 3),
        "ci_lo": round(float(ic_mean - 1.96 * se), 4),
        "ci_hi": round(float(ic_mean + 1.96 * se), 4),
        "n_weeks": int(n),
    }


def portfolio_stats(rets: pd.Series, variant_name: str) -> dict:
    """Sharpe, CAGR, MDD, n_trades from weekly return series."""
    r = rets.dropna()
    active = r[r != 0.0]
    n_active = int(len(active))

    if len(r) < 4:
        return {
            "variant": variant_name,
            "sharpe": float("nan"),
            "cagr": float("nan"),
            "mdd": float("nan"),
            "n_weeks": 0,
            "n_active_weeks": 0,
        }

    ann_ret = float((1 + r).prod() ** (WEEKS_PER_YEAR / len(r)) - 1)
    ann_vol = float(r.std() * np.sqrt(WEEKS_PER_YEAR))
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum = (1 + r).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    mdd = float(dd.min())

    return {
        "variant": variant_name,
        "sharpe": round(sharpe, 4),
        "cagr": round(ann_ret * 100, 2),
        "mdd": round(mdd * 100, 2),
        "n_weeks": int(len(r)),
        "n_active_weeks": n_active,
    }


def bootstrap_sharpe(rets: pd.Series, n_boot: int = N_BOOTSTRAP) -> tuple:
    """Bootstrap 95% CI on annualized Sharpe."""
    r = rets.dropna().values
    if len(r) < 8:
        return float("nan"), float("nan")
    sharpes = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        sample = rng.choice(r, size=len(r), replace=True)
        ann_ret = float((1 + sample).prod() ** (WEEKS_PER_YEAR / len(sample)) - 1)
        ann_vol = float(sample.std() * np.sqrt(WEEKS_PER_YEAR))
        sharpes.append(ann_ret / ann_vol if ann_vol > 0 else 0.0)
    sharpes = np.array(sharpes)
    return round(float(np.percentile(sharpes, 2.5)), 3), round(float(np.percentile(sharpes, 97.5)), 3)


def lift_significance(base_rets: pd.Series, var_rets: pd.Series) -> dict:
    """Paired t-test of weekly returns: variant vs baseline."""
    idx = base_rets.index.intersection(var_rets.index)
    b = base_rets.loc[idx]
    v = var_rets.loc[idx]
    diff = v - b
    n = len(diff)
    if n < 4:
        return {"lift_pct": float("nan"), "t": float("nan"), "p": float("nan")}
    t, p = stats.ttest_1samp(diff.values, 0.0)
    ann_lift = float(diff.mean() * WEEKS_PER_YEAR * 100)
    return {
        "lift_ann_pct": round(ann_lift, 2),
        "t": round(float(t), 3),
        "p": round(float(p), 4),
        "n_weeks": n,
    }


# ── IC per variant signal ────────────────────────────────────────────────────

def variant_ic(df: pd.DataFrame, variant: str) -> dict:
    """IC of the variant's selection signal vs fwd_4w."""
    if variant == "BASELINE":
        # top-decile: use comp_rank as signal
        return ic_stat(df, "composite")
    elif variant == "VARIANT_A":
        # composite + 0.5 bonus for TRIPLE_HIGH
        df2 = df.copy()
        df2["signal_a"] = df2["comp_rank"] + (df2["tier"] == "TRIPLE_HIGH").astype(float) * 0.5
        return ic_stat(df2, "signal_a")
    elif variant == "VARIANT_B":
        sub = df[df["tier"] != "TRIPLE_LOW"]
        return ic_stat(sub, "composite")
    elif variant == "VARIANT_C":
        sub = df[df["tier"] == "TRIPLE_HIGH"]
        return ic_stat(sub, "composite") if len(sub) > 10 else {"ic": float("nan"), "t": float("nan")}
    elif variant == "VARIANT_D":
        sub = df[(df["comp_q"] == "Q1") & (df["inst_bkt"] == "HIGH")]
        return ic_stat(sub, "composite") if len(sub) > 10 else {"ic": float("nan"), "t": float("nan")}
    return {}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("Experiment 24b: Conviction-Stacking Signal")
    print("=" * 72)

    df = load_panel()
    inst_lookup = load_inst_scores()
    df = classify_signals(df, inst_lookup)

    # ── Tier counts ────────────────────────────────────────────────────────
    print("\n[4] Tier distribution:")
    tier_counts = df["tier"].value_counts().to_dict()
    for t, c in sorted(tier_counts.items(), key=lambda x: -x[1]):
        flag = " << SPARSE (< 100)" if t == "TRIPLE_HIGH" and c < 100 else ""
        print(f"    {t:15s}: {c:5d} cells{flag}")

    triple_high_n = tier_counts.get("TRIPLE_HIGH", 0)
    sparse_warning = triple_high_n < 100

    # Per-week tier counts
    weekly_triple = df[df["tier"] == "TRIPLE_HIGH"].groupby("week").size()
    print(f"\n    TRIPLE_HIGH per week: mean={weekly_triple.mean():.2f}, "
          f"max={weekly_triple.max()}, min={weekly_triple.min()}, "
          f"zero-weeks={(weekly_triple == 0).sum() if len(weekly_triple) < df['week'].nunique() else df['week'].nunique() - len(weekly_triple)}")

    # ── Inst_score coverage ────────────────────────────────────────────────
    inst_nonzero = (df["inst_score"] != 0.0).sum()
    print(f"\n    inst_score coverage: {inst_nonzero}/{len(df)} cells "
          f"({100*inst_nonzero/len(df):.1f}%)")
    print(f"    inst HIGH (>0.10) cells: {(df['inst_bkt']=='HIGH').sum()}")
    print(f"    inst NEGATIVE (<-0.03) cells: {(df['inst_bkt']=='NEGATIVE').sum()}")

    # ── Run variants ───────────────────────────────────────────────────────
    VARIANTS = ["BASELINE", "VARIANT_A", "VARIANT_B", "VARIANT_C", "VARIANT_D"]

    print("\n[5] Running portfolio backtests...")
    all_rets = {}
    all_stats = {}
    all_ci = {}
    all_ic = {}

    base_rets = None
    for v in VARIANTS:
        rets = build_portfolio_returns(df, v)
        all_rets[v] = rets
        if v == "BASELINE":
            base_rets = rets
        s = portfolio_stats(rets, v)
        ci_lo, ci_hi = bootstrap_sharpe(rets)
        ic = variant_ic(df, v)
        all_stats[v] = s
        all_ci[v] = (ci_lo, ci_hi)
        all_ic[v] = ic
        active = int((rets != 0).sum())
        print(f"    {v:12s}: Sharpe={s['sharpe']:6.3f}  CAGR={s['cagr']:6.1f}%  "
              f"MDD={s['mdd']:6.1f}%  active_wks={active}  "
              f"IC={ic.get('ic', float('nan')):.4f}  "
              f"Sharpe_CI=[{ci_lo},{ci_hi}]")

    # ── Lift significance ──────────────────────────────────────────────────
    print("\n[6] Triple-agreement lift vs BASELINE:")
    lifts = {}
    for v in ["VARIANT_A", "VARIANT_B", "VARIANT_C", "VARIANT_D"]:
        lift = lift_significance(base_rets, all_rets[v])
        lifts[v] = lift
        sig = "**" if lift.get("p", 1.0) < 0.05 else ("*" if lift.get("p", 1.0) < 0.10 else "")
        print(f"    {v:12s}: ann_lift={lift.get('lift_ann_pct', float('nan')):+.2f}%  "
              f"t={lift.get('t', float('nan')):.3f}  p={lift.get('p', float('nan')):.4f}  {sig}")

    # ── Best variant ───────────────────────────────────────────────────────
    sharpes = {v: all_stats[v]["sharpe"] for v in VARIANTS}
    best_v = max(sharpes, key=lambda v: sharpes[v] if not np.isnan(sharpes[v]) else -999)
    best_sharpe = sharpes[best_v]
    baseline_sharpe = sharpes["BASELINE"]
    lift_vs_base = round(best_sharpe - baseline_sharpe, 4) if not np.isnan(best_sharpe) else float("nan")

    print(f"\n    Best variant: {best_v} Sharpe={best_sharpe:.4f} "
          f"(baseline={baseline_sharpe:.4f}, lift={lift_vs_base:+.4f})")

    # ── Save results ───────────────────────────────────────────────────────
    results = {
        "experiment": "exp24b",
        "panel": str(PIT_PANEL),
        "n_tickers": int(df["ticker"].nunique()),
        "n_weeks": int(df["week"].nunique()),
        "n_total_cells": int(len(df)),
        "tier_counts": tier_counts,
        "triple_high_n": triple_high_n,
        "sparse_warning": sparse_warning,
        "variants": {},
        "lifts": lifts,
        "best_variant": best_v,
        "best_sharpe": float(best_sharpe),
        "baseline_sharpe": float(baseline_sharpe),
        "sharpe_lift_vs_baseline": float(lift_vs_base),
    }
    for v in VARIANTS:
        results["variants"][v] = {
            **all_stats[v],
            "ic": all_ic[v].get("ic"),
            "ic_t": all_ic[v].get("t"),
            "ic_n_weeks": all_ic[v].get("n_weeks"),
            "sharpe_ci_lo": all_ci[v][0],
            "sharpe_ci_hi": all_ci[v][1],
        }

    results_path = OUTPUT / "exp24_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[7] Saved results to {results_path}")

    # ── Findings markdown ──────────────────────────────────────────────────
    write_findings(results, all_stats, all_ci, all_ic, lifts, tier_counts,
                   sparse_warning, triple_high_n, best_v)

    print("\n=== DONE ===")
    print(f"Best: {best_v} Sharpe={best_sharpe:.3f} vs BASELINE={baseline_sharpe:.3f}")
    print(f"TRIPLE_HIGH cells: {triple_high_n} {'(SPARSE < 100)' if sparse_warning else '(OK)'}")
    return results


def write_findings(results, all_stats, all_ci, all_ic, lifts, tier_counts,
                   sparse_warning, triple_high_n, best_v):
    VARIANTS = ["BASELINE", "VARIANT_A", "VARIANT_B", "VARIANT_C", "VARIANT_D"]

    variant_desc = {
        "BASELINE":  "Long top-decile composite, equal-weight",
        "VARIANT_A": "Top-decile, TRIPLE_HIGH gets 1.5x weight (normalized)",
        "VARIANT_B": "Top-decile EXCLUDING TRIPLE_LOW tickers",
        "VARIANT_C": "Long TRIPLE_HIGH ONLY",
        "VARIANT_D": "Long ALIGNED_BUY (comp Q1 + inst HIGH, any momentum)",
    }

    base_sh = all_stats["BASELINE"]["sharpe"]

    lines = [
        "# Experiment 24b: Conviction-Stacking Signal — Findings",
        "",
        f"**Universe:** {results['n_tickers']} tickers | "
        f"**Weeks:** {results['n_weeks']} | "
        f"**Cells:** {results['n_total_cells']}  ",
        f"**Panel:** exp17 PIT merged features + exp12 inst_score cache  ",
        f"**Window:** 2023-04-07 to 2025-04-04  ",
        "",
        "---",
        "",
        "## Tier Distribution",
        "",
        "| Tier | N cells | Notes |",
        "|------|---------|-------|",
    ]
    for tier, cnt in sorted(tier_counts.items(), key=lambda x: -x[1]):
        note = ""
        if tier == "TRIPLE_HIGH" and sparse_warning:
            note = "**SPARSE < 100 — low power**"
        elif tier == "TRIPLE_HIGH":
            note = "OK"
        lines.append(f"| {tier} | {cnt} | {note} |")

    lines += [
        "",
        f"**TRIPLE_HIGH cells:** {triple_high_n} "
        f"{'**SPARSE (< 100) — treat results with caution**' if sparse_warning else '(OK >= 100)'}",
        "",
        "---",
        "",
        "## 5-Variant Metrics Table",
        "",
        "| Variant | Description | Sharpe | CAGR (%) | MDD (%) | "
        "IC (4w) | IC-t | Sharpe 95% CI | Active wks |",
        "|---------|-------------|--------|----------|---------|"
        "--------|------|---------------|------------|",
    ]

    for v in VARIANTS:
        s = all_stats[v]
        ci = all_ci[v]
        ic = all_ic[v]
        ic_val = ic.get("ic", float("nan"))
        ic_t   = ic.get("t", float("nan"))
        ci_str = f"[{ci[0]}, {ci[1]}]" if not (ci[0] != ci[0]) else "n/a"
        ic_str = f"{ic_val:.4f}" if ic_val == ic_val else "n/a"
        ict_str = f"{ic_t:.3f}" if ic_t == ic_t else "n/a"
        bold_s = f"**{s['sharpe']:.3f}**" if v == best_v else f"{s['sharpe']:.3f}"
        lines.append(
            f"| {v} | {variant_desc[v]} | {bold_s} | "
            f"{s['cagr']:.1f} | {s['mdd']:.1f} | "
            f"{ic_str} | {ict_str} | {ci_str} | {s['n_active_weeks']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Triple-Agreement Lift vs BASELINE",
        "",
        "| Variant | Ann. Lift (%) | t-stat | p-value | Significant? |",
        "|---------|---------------|--------|---------|--------------|",
    ]
    for v in ["VARIANT_A", "VARIANT_B", "VARIANT_C", "VARIANT_D"]:
        lt = lifts[v]
        lift_pct = lt.get("lift_ann_pct", float("nan"))
        t_val = lt.get("t", float("nan"))
        p_val = lt.get("p", float("nan"))
        sig = "Yes (p<0.05)" if p_val < 0.05 else ("Marginal (p<0.10)" if p_val < 0.10 else "No")
        lp_str = f"{lift_pct:+.2f}" if lift_pct == lift_pct else "n/a"
        t_str  = f"{t_val:.3f}" if t_val == t_val else "n/a"
        p_str  = f"{p_val:.4f}" if p_val == p_val else "n/a"
        lines.append(f"| {v} | {lp_str} | {t_str} | {p_str} | {sig} |")

    lines += [
        "",
        "---",
        "",
        "## Key Findings",
        "",
        f"- **Best variant:** {best_v} — Sharpe={results['best_sharpe']:.3f} "
        f"vs BASELINE={results['baseline_sharpe']:.3f} "
        f"(lift={results['sharpe_lift_vs_baseline']:+.3f})",
        "",
    ]

    # Determine verdict
    best_lift = lifts.get(best_v, {}) if best_v != "BASELINE" else {}
    best_p = best_lift.get("p", 1.0) if best_v != "BASELINE" else 1.0

    if sparse_warning:
        lines += [
            "- **Power warning:** TRIPLE_HIGH has < 100 cells — "
            "any tier-specific result (VARIANT_C) is underpowered.",
            "",
        ]

    lines += [
        "## Recommended Production Rule",
        "",
    ]

    if best_v == "BASELINE" or (best_p > 0.10 and not any(
        lifts[v].get("p", 1.0) < 0.10 for v in lifts
    )):
        lines += [
            "**NULL RESULT** — no variant beats BASELINE at p<0.10.",
            "",
            "Triple-agreement conviction stacking does not add statistically "
            "significant alpha over the baseline top-decile composite ranking "
            "in this universe (N=37, 2023-2025).",
            "",
            "- Do NOT add conviction multiplier to production sizing.",
            "- Revisit with expanded universe (200+ tickers, exp18 scale) "
            "where TRIPLE_HIGH can accumulate sufficient cells.",
        ]
    elif best_p < 0.05:
        sh = results["best_sharpe"]
        lift = results["sharpe_lift_vs_baseline"]
        lines += [
            f"**ACTIONABLE** — {best_v} delivers statistically significant "
            f"Sharpe lift of {lift:+.3f} (p<0.05).",
            "",
        ]
        if best_v == "VARIANT_A":
            lines += [
                "- Apply 1.5x position multiplier for TRIPLE_HIGH tickers in "
                "top-decile portfolio (normalize weights after boost).",
                "- Condition: composite Q1 (top 25%) + inst_score > 0.10 + "
                "momentum Q1 (top 25%).",
            ]
        elif best_v == "VARIANT_B":
            lines += [
                "- Exclude TRIPLE_LOW tickers (composite Q4 + inst NEGATIVE + "
                "momentum Q4) from top-decile selection.",
                "- Improves Sharpe by removing worst-conviction names.",
            ]
        elif best_v == "VARIANT_C":
            lines += [
                "- Hold TRIPLE_HIGH tickers only (very concentrated — "
                "monitor for sparse-weeks with 0 holdings).",
            ]
        elif best_v == "VARIANT_D":
            lines += [
                "- Hold ALIGNED_BUY tickers (composite Q1 + inst HIGH, "
                "any momentum) — broader than TRIPLE_HIGH, still conviction-filtered.",
            ]
    else:
        lines += [
            f"**MARGINAL** — {best_v} shows positive lift (p<0.10) but not "
            "significant at p<0.05.  Do not promote to production without "
            "larger sample. Consider as hypothesis for exp18-scale test.",
        ]

    lines += [
        "",
        "---",
        f"*Generated by exp24b_conviction_stack.py — exp24b run 2026-05-13*",
    ]

    findings_path = OUTPUT / "exp24_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[8] Saved findings to {findings_path}")


if __name__ == "__main__":
    main()
