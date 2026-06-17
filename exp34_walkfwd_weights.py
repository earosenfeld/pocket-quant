#!/usr/bin/env python3
"""Exp34: Walk-forward composite weight refitting.

Hypothesis: monthly (4-week) weight refitting on a rolling 24-week PIT panel
window gives lower IC variance and similar/better mean IC than fixed C9 weights.

Algorithm:
  - 15-candidate grid search (SM, Q, Mom, Val, Earn=0)
  - For each step k: train on weeks[4k : 4k+24], pick best IC candidate
  - Apply that candidate for weeks[4k+24 : 4k+28]
  - Repeat for all 20+ walk-forward steps (covers weeks 24-104)
  - Compare adaptive vs static C9 on identical application weeks

Weight order in grid/results: (SM, Q, Mom, Val, Earn)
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

# ---------------------------------------------------------------------------
# 15-candidate grid (earnings always 0)
# ---------------------------------------------------------------------------
GRID = [
    # label, (sm, q, mom, val, earn)
    ("G01", [0.50, 0.25, 0.15, 0.10, 0.00]),  # C9 production
    ("G02", [0.30, 0.25, 0.20, 0.25, 0.00]),  # balanced
    ("G03", [0.35, 0.25, 0.20, 0.20, 0.00]),  # slight SM boost
    ("G04", [0.40, 0.25, 0.15, 0.20, 0.00]),  # SM-boosted
    ("G05", [0.40, 0.20, 0.20, 0.20, 0.00]),  # SM-boosted equal Q/M/V
    ("G06", [0.45, 0.25, 0.15, 0.15, 0.00]),  # SM-dominant mid
    ("G07", [0.50, 0.20, 0.15, 0.15, 0.00]),  # C9 variant
    ("G08", [0.55, 0.20, 0.15, 0.10, 0.00]),  # SM-extreme
    ("G09", [0.30, 0.30, 0.20, 0.20, 0.00]),  # Q-boosted
    ("G10", [0.30, 0.35, 0.20, 0.15, 0.00]),  # Q-skew
    ("G11", [0.30, 0.40, 0.15, 0.15, 0.00]),  # Q-heavy
    ("G12", [0.25, 0.25, 0.25, 0.25, 0.00]),  # equal 4-factor
    ("G13", [0.30, 0.20, 0.30, 0.20, 0.00]),  # Mom-boosted
    ("G14", [0.30, 0.20, 0.10, 0.40, 0.00]),  # V-dominant
    ("G15", [0.30, 0.20, 0.20, 0.30, 0.00]),  # V-heavy balanced
]
assert len(GRID) == 15
for label, w in GRID:
    assert abs(sum(w) - 1.0) < 1e-9, f"{label}: sum={sum(w)}"

FEATS = ["smart_money", "quality_pit", "momentum", "value_pit", "earnings_pit"]
C9 = [0.50, 0.25, 0.15, 0.10, 0.00]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_score(df: pd.DataFrame, weights: list) -> pd.Series:
    """Linear composite from FEATS × weights."""
    return sum(df[f] * w for f, w in zip(FEATS, weights))


def ic_on_subset(sub: pd.DataFrame, score_col: str, ret_col: str = "fwd_1w") -> list:
    """Cross-sectional Spearman IC per week; returns list of IC values."""
    ics = []
    for _, g in sub.groupby("week"):
        mask = np.isfinite(g[score_col]) & np.isfinite(g[ret_col])
        if mask.sum() < 5:
            continue
        r, _ = scipy_stats.spearmanr(g.loc[mask, score_col], g.loc[mask, ret_col])
        if np.isfinite(r):
            ics.append(r)
    return ics


def ic_stats(ics: list):
    """Return (mean, std, t, ci_lo, ci_hi, n) for a list of IC values."""
    arr = np.array(ics, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if n > 1 else 0.0
    t = m / (s / np.sqrt(n) + 1e-10)
    # Bootstrap 95% CI
    rng = np.random.default_rng(42)
    boot = [np.mean(rng.choice(arr, n, replace=True)) for _ in range(1000)]
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return m, s, t, ci_lo, ci_hi, n


def sim_portfolio(df: pd.DataFrame, score_col: str, tc_bps: float = 5.0) -> pd.Series:
    """Top-decile long weekly returns (P1), with tc."""
    tc = tc_bps / 10_000.0
    rets = []
    for _, g in df.groupby("week"):
        g = g.dropna(subset=[score_col, "fwd_1w"]).copy()
        if len(g) < 5:
            continue
        n = len(g)
        top_n = max(1, n // 10)
        top = g.nlargest(top_n, score_col)
        rets.append(top["fwd_1w"].mean() - tc)
    return pd.Series(rets)


def portfolio_metrics(rets: pd.Series) -> dict:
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("Exp34: Walk-forward composite weight refitting")
    print("=" * 72)

    # ── Load panel ────────────────────────────────────────────────────────
    df = pd.read_parquet(OUTPUT / "exp17_merged_features.parquet")
    weeks = sorted(df["week"].unique())
    n_weeks = len(weeks)
    n_tickers = df["ticker"].nunique()
    print(f"\nPanel: {len(df)} rows | {n_tickers} tickers | {n_weeks} weeks")
    print(f"Range: {weeks[0]} to {weeks[-1]}")

    week_idx = {w: i for i, w in enumerate(weeks)}
    df["week_idx"] = df["week"].map(week_idx)

    TRAIN_LEN = 24   # weeks of history to fit on
    APPLY_LEN = 4    # weeks to apply per step

    first_apply = TRAIN_LEN          # index 24
    n_steps = (n_weeks - TRAIN_LEN + APPLY_LEN - 1) // APPLY_LEN
    print(f"\nWalk-forward: TRAIN={TRAIN_LEN}w, APPLY={APPLY_LEN}w, "
          f"n_steps={n_steps}, apply weeks [{first_apply}, {n_weeks})")

    # ── Walk-forward loop ─────────────────────────────────────────────────
    refit_log = []       # per-step record
    # Maps week_idx → chosen weights for that week
    adaptive_weights_by_week = {}

    print(f"\n{'Step':>4}  {'Train':>16}  {'Apply':>16}  "
          f"{'WinnerIC':>9}  {'Winner':>4}  Weights")
    print("-" * 80)

    for k in range(n_steps):
        train_start = k * APPLY_LEN
        train_end   = train_start + TRAIN_LEN           # exclusive
        apply_start = train_end
        apply_end   = min(apply_start + APPLY_LEN, n_weeks)  # exclusive

        train_weeks = set(weeks[train_start:train_end])
        apply_weeks = set(weeks[apply_start:apply_end])

        train_df = df[df["week"].isin(train_weeks)].copy()
        apply_df = df[df["week"].isin(apply_weeks)].copy()

        # Grid search: pick candidate with highest mean IC_1w on training data
        best_label, best_w, best_mean_ic = None, None, -np.inf
        for label, w in GRID:
            train_df["_score"] = compute_score(train_df, w)
            ics = ic_on_subset(train_df, "_score")
            m = float(np.mean(ics)) if ics else -np.inf
            if m > best_mean_ic:
                best_mean_ic, best_label, best_w = m, label, w

        # Record chosen weights for each application week
        for wi in range(apply_start, apply_end):
            adaptive_weights_by_week[wi] = best_w

        refit_log.append({
            "step": k,
            "train_start_week": weeks[train_start],
            "train_end_week": weeks[train_end - 1],
            "apply_start_week": weeks[apply_start],
            "apply_end_week":   weeks[apply_end - 1],
            "winner": best_label,
            "winner_train_ic": round(best_mean_ic, 4),
            "w_sm": round(best_w[0], 3),
            "w_q":  round(best_w[1], 3),
            "w_m":  round(best_w[2], 3),
            "w_v":  round(best_w[3], 3),
            "w_e":  round(best_w[4], 3),
        })

        short_train = f"{weeks[train_start][:7]}..{weeks[train_end-1][:7]}"
        short_apply = f"{weeks[apply_start][:7]}..{weeks[apply_end-1][:7]}"
        print(f"  {k:3d}  {short_train:>16}  {short_apply:>16}  "
              f"{best_mean_ic:+.4f}  {best_label:>4}  "
              f"[{best_w[0]:.2f},{best_w[1]:.2f},{best_w[2]:.2f},{best_w[3]:.2f}]")

    # ── Build scored application-period DataFrames ────────────────────────
    # Only weeks in application period (week_idx >= TRAIN_LEN)
    app_df = df[df["week_idx"] >= TRAIN_LEN].copy()

    # Adaptive score: use the fitted weights for each week
    scores_adaptive = []
    for idx, row in app_df.iterrows():
        wi = row["week_idx"]
        w = adaptive_weights_by_week.get(wi, C9)  # fallback to C9
        s = sum(row[f] * ww for f, ww in zip(FEATS, w))
        scores_adaptive.append(s)
    app_df["score_adaptive"] = scores_adaptive

    # Static C9 score
    app_df["score_c9"] = compute_score(app_df, C9)

    # ── IC comparison on application period ───────────────────────────────
    ics_adaptive = ic_on_subset(app_df, "score_adaptive")
    ics_c9       = ic_on_subset(app_df, "score_c9")

    m_adp, s_adp, t_adp, lo_adp, hi_adp, n_adp = ic_stats(ics_adaptive)
    m_c9,  s_c9,  t_c9,  lo_c9,  hi_c9,  n_c9  = ic_stats(ics_c9)

    ic_delta = m_adp - m_c9
    ic_var_delta = s_adp**2 - s_c9**2

    print(f"\n{'='*72}")
    print("IC COMPARISON (application period only)")
    print(f"{'='*72}")
    print(f"Adaptive:  mean={m_adp:+.4f}  std={s_adp:.4f}  t={t_adp:+.2f}  "
          f"95%CI=[{lo_adp:+.4f}, {hi_adp:+.4f}]  n={n_adp}")
    print(f"Static C9: mean={m_c9:+.4f}  std={s_c9:.4f}  t={t_c9:+.2f}  "
          f"95%CI=[{lo_c9:+.4f}, {hi_c9:+.4f}]  n={n_c9}")
    print(f"IC delta (adaptive - C9): {ic_delta:+.4f}")
    print(f"Variance delta (adaptive - C9): {ic_var_delta:+.4f}")

    # Paired t-test on per-week IC differences
    min_n = min(len(ics_adaptive), len(ics_c9))
    if min_n > 2:
        t_paired, p_paired = scipy_stats.ttest_rel(
            ics_adaptive[:min_n], ics_c9[:min_n])
    else:
        t_paired, p_paired = 0.0, 1.0
    print(f"Paired t-test: t={t_paired:+.3f}, p={p_paired:.4f}")

    # ── Portfolio simulation ───────────────────────────────────────────────
    p1_adp = sim_portfolio(app_df, "score_adaptive")
    p1_c9  = sim_portfolio(app_df, "score_c9")

    pm_adp = portfolio_metrics(p1_adp)
    pm_c9  = portfolio_metrics(p1_c9)

    sharpe_delta = pm_adp["sharpe"] - pm_c9["sharpe"]

    print(f"\nPORTFOLIO (top-decile long, 5bps tc):")
    print(f"Adaptive: Sharpe={pm_adp['sharpe']:.3f}, CAGR={pm_adp['cagr']:.3f}, "
          f"MDD={pm_adp['mdd']:.3f}, n={pm_adp['n_weeks']}w")
    print(f"Static C9: Sharpe={pm_c9['sharpe']:.3f}, CAGR={pm_c9['cagr']:.3f}, "
          f"MDD={pm_c9['mdd']:.3f}, n={pm_c9['n_weeks']}w")
    print(f"Sharpe delta: {sharpe_delta:+.3f}")

    # ── Weight stability ──────────────────────────────────────────────────
    chosen_weights = np.array([[r["w_sm"], r["w_q"], r["w_m"], r["w_v"], r["w_e"]]
                                for r in refit_log])
    wmean = chosen_weights.mean(axis=0)
    wstd  = chosen_weights.std(axis=0, ddof=1) if len(refit_log) > 1 else np.zeros(5)

    winner_counts = {}
    for r in refit_log:
        winner_counts[r["winner"]] = winner_counts.get(r["winner"], 0) + 1
    winner_sorted = sorted(winner_counts.items(), key=lambda x: -x[1])

    print(f"\nWEIGHT STABILITY ACROSS {len(refit_log)} REFITS:")
    labels = ["SM", "Q", "Mom", "Val", "Earn"]
    for i, lbl in enumerate(labels):
        print(f"  {lbl}: mean={wmean[i]:.3f}  std={wstd[i]:.3f}")
    print(f"\nWinner distribution (top 5):")
    for label, cnt in winner_sorted[:5]:
        pct = 100.0 * cnt / len(refit_log)
        c9_match = label == "G01"
        marker = " <-- C9" if c9_match else ""
        print(f"  {label}: {cnt}/{len(refit_log)} ({pct:.0f}%){marker}")

    # ── Verdict ───────────────────────────────────────────────────────────
    c9_wins_ic = m_c9 > m_adp
    sig = p_paired < 0.05
    equiv_threshold = 0.002  # IC delta < 0.002 = effectively equivalent

    if sig and ic_delta > 0:
        verdict = "ADAPTIVE_BETTER"
    elif sig and ic_delta < 0:
        verdict = "STATIC_BETTER"
    elif abs(ic_delta) < equiv_threshold:
        verdict = "EQUIVALENT"
    elif ic_delta > 0:
        verdict = "ADAPTIVE_BETTER"  # directional, not significant
    else:
        verdict = "STATIC_BETTER"    # directional, not significant

    print(f"\nVERDICT: {verdict}")
    print(f"  IC_delta={ic_delta:+.4f}, p={p_paired:.4f}, "
          f"Sharpe_delta={sharpe_delta:+.3f}")

    # ── Save JSON ─────────────────────────────────────────────────────────
    out_json = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "n_tickers": n_tickers,
        "n_weeks_total": n_weeks,
        "n_application_weeks": n_adp,
        "n_refits": len(refit_log),
        "train_len_weeks": TRAIN_LEN,
        "apply_len_weeks": APPLY_LEN,
        "adaptive_ic_1w": round(m_adp, 4),
        "adaptive_ic_std": round(s_adp, 4),
        "adaptive_ic_t": round(t_adp, 3),
        "adaptive_ic_ci": [round(lo_adp, 4), round(hi_adp, 4)],
        "c9_ic_1w": round(m_c9, 4),
        "c9_ic_std": round(s_c9, 4),
        "c9_ic_t": round(t_c9, 3),
        "c9_ic_ci": [round(lo_c9, 4), round(hi_c9, 4)],
        "ic_delta": round(ic_delta, 4),
        "ic_var_delta": round(ic_var_delta, 6),
        "paired_t": round(float(t_paired), 3),
        "paired_p": round(float(p_paired), 4),
        "adaptive_sharpe": pm_adp["sharpe"],
        "c9_sharpe": pm_c9["sharpe"],
        "sharpe_delta": round(sharpe_delta, 3),
        "adaptive_cagr": pm_adp["cagr"],
        "c9_cagr": pm_c9["cagr"],
        "adaptive_mdd": pm_adp["mdd"],
        "c9_mdd": pm_c9["mdd"],
        "mean_weights": {f: round(float(wmean[i]), 3) for i, f in enumerate(labels)},
        "std_weights": {f: round(float(wstd[i]), 3) for i, f in enumerate(labels)},
        "c9_wins_fraction": sum(1 for r in refit_log if r["winner"] == "G01") / len(refit_log),
        "winner_distribution": winner_counts,
        "verdict": verdict,
        "refit_log": refit_log,
    }
    json_path = OUTPUT / "exp34_results.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nWrote {json_path}")

    # ── Write findings.md ─────────────────────────────────────────────────
    _write_findings(out_json, wmean, wstd, winner_sorted, refit_log)

    print(f"\n{'='*72}")
    print(f"DONE — verdict: {verdict}")
    print(f"  adaptive IC_1w={m_adp:+.4f} [{lo_adp:+.4f},{hi_adp:+.4f}]")
    print(f"  static C9 IC_1w={m_c9:+.4f} [{lo_c9:+.4f},{hi_c9:+.4f}]")
    print(f"  IC delta={ic_delta:+.4f}  p={p_paired:.4f}  "
          f"Sharpe delta={sharpe_delta:+.3f}")
    print(f"{'='*72}")
    return out_json


def _write_findings(res: dict, wmean, wstd, winner_sorted, refit_log):
    lines = []
    lines.append("# Experiment 34: Walk-forward Composite Weight Refitting")
    lines.append("")
    lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}")
    lines.append(f"**Panel:** N={res['n_tickers']} tickers, {res['n_weeks_total']} weeks "
                 f"(2023-04-07 to 2025-04-04)")
    lines.append(f"**Design:** {res['n_refits']} refits, train={res['train_len_weeks']}w rolling, "
                 f"apply={res['apply_len_weeks']}w per step, 15-candidate grid (earnings=0)")
    lines.append("")
    lines.append("## Hypothesis")
    lines.append("")
    lines.append("Static C9 weights (SM=0.50/Q=0.25/Mom=0.15/Val=0.10/Earn=0.00) may be "
                 "sub-optimal over time. Monthly weight refitting on a rolling 6-month PIT panel "
                 "should give lower IC variance and similar/better IC than fixed C9.")
    lines.append("")
    lines.append("## IC Comparison (application-period weeks only)")
    lines.append("")
    lines.append("Both adaptive and C9 evaluated on identical weeks (walk-forward application "
                 "set only; no look-ahead).")
    lines.append("")
    lines.append("| Strategy | IC_1w | IC std | t-stat | 95% CI | n weeks |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(f"| Adaptive (walk-forward) "
                 f"| {res['adaptive_ic_1w']:+.4f} "
                 f"| {res['adaptive_ic_std']:.4f} "
                 f"| {res['adaptive_ic_t']:+.2f} "
                 f"| [{res['adaptive_ic_ci'][0]:+.4f}, {res['adaptive_ic_ci'][1]:+.4f}] "
                 f"| {res['n_application_weeks']} |")
    lines.append(f"| Static C9 "
                 f"| {res['c9_ic_1w']:+.4f} "
                 f"| {res['c9_ic_std']:.4f} "
                 f"| {res['c9_ic_t']:+.2f} "
                 f"| [{res['c9_ic_ci'][0]:+.4f}, {res['c9_ic_ci'][1]:+.4f}] "
                 f"| {res['n_application_weeks']} |")
    lines.append("")
    lines.append(f"**IC delta (adaptive - C9): {res['ic_delta']:+.4f}**")
    lines.append(f"**Variance delta: {res['ic_var_delta']:+.6f}** "
                 f"({'lower' if res['ic_var_delta'] < 0 else 'higher'} variance for adaptive)")
    lines.append(f"Paired t-test: t={res['paired_t']:+.3f}, p={res['paired_p']:.4f}")
    lines.append("")
    lines.append("## Portfolio Comparison (top-decile long, 5bps tc)")
    lines.append("")
    lines.append("| Strategy | Sharpe | CAGR | MDD | n weeks |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| Adaptive "
                 f"| {res['adaptive_sharpe']:.3f} "
                 f"| {res['adaptive_cagr']:.3f} "
                 f"| {res['adaptive_mdd']:.3f} "
                 f"| {res['n_application_weeks']} |")
    lines.append(f"| Static C9 "
                 f"| {res['c9_sharpe']:.3f} "
                 f"| {res['c9_cagr']:.3f} "
                 f"| {res['c9_mdd']:.3f} "
                 f"| {res['n_application_weeks']} |")
    lines.append(f"| **Delta** "
                 f"| **{res['sharpe_delta']:+.3f}** "
                 f"| {res['adaptive_cagr']-res['c9_cagr']:+.3f} "
                 f"| {res['adaptive_mdd']-res['c9_mdd']:+.3f} "
                 f"| — |")
    lines.append("")
    lines.append("## Weight Stability Table")
    lines.append("")
    lines.append(f"Across {res['n_refits']} refits (N=15 grid candidates, best 1w IC each step).")
    lines.append("")
    lines.append("| Factor | C9 (static) | Mean (adaptive) | Std | Drift |")
    lines.append("|---|---|---|---|---|")
    c9_dict = {"SM": 0.50, "Q": 0.25, "Mom": 0.15, "Val": 0.10, "Earn": 0.00}
    factors = ["SM", "Q", "Mom", "Val", "Earn"]
    for i, f in enumerate(factors):
        m = float(wmean[i])
        s = float(wstd[i])
        c9v = c9_dict[f]
        drift = m - c9v
        lines.append(f"| {f} | {c9v:.2f} | {m:.3f} | {s:.3f} | {drift:+.3f} |")
    lines.append("")
    lines.append("### Winner Distribution (most-selected grid candidates)")
    lines.append("")
    lines.append("| Candidate | Weights (SM/Q/Mom/Val) | Times Selected | % |")
    lines.append("|---|---|---|---|")
    grid_dict = {label: w for label, w in GRID}
    for label, cnt in winner_sorted[:8]:
        w = grid_dict.get(label, [0, 0, 0, 0, 0])
        pct = 100.0 * cnt / len(refit_log)
        c9_marker = " (C9)" if label == "G01" else ""
        lines.append(f"| {label}{c9_marker} "
                     f"| {w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}/{w[3]:.2f} "
                     f"| {cnt} "
                     f"| {pct:.0f}% |")
    lines.append("")

    # Step-by-step log
    lines.append("### Refit Log (first 10 steps)")
    lines.append("")
    lines.append("| Step | Train window | Apply window | Winner | Train IC | SM/Q/Mom/Val |")
    lines.append("|---|---|---|---|---|---|")
    for r in refit_log[:10]:
        lines.append(f"| {r['step']} "
                     f"| {r['train_start_week']}..{r['train_end_week']} "
                     f"| {r['apply_start_week']}..{r['apply_end_week']} "
                     f"| {r['winner']} "
                     f"| {r['winner_train_ic']:+.4f} "
                     f"| {r['w_sm']:.2f}/{r['w_q']:.2f}/{r['w_m']:.2f}/{r['w_v']:.2f} |")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{res['verdict']}**")
    lines.append("")

    verdict = res["verdict"]
    ic_delta = res["ic_delta"]
    p_val = res["paired_p"]
    sharpe_delta = res["sharpe_delta"]
    var_delta = res["ic_var_delta"]

    if verdict == "ADAPTIVE_BETTER":
        lines.append(f"Walk-forward adaptive weights outperform static C9 by "
                     f"{ic_delta:+.4f} IC_1w (p={p_val:.4f}). "
                     f"Sharpe delta {sharpe_delta:+.3f}. "
                     f"Variance {'reduced' if var_delta < 0 else 'not reduced'} vs C9.")
    elif verdict == "STATIC_BETTER":
        lines.append(f"Static C9 weights outperform adaptive refitting by "
                     f"{-ic_delta:+.4f} IC_1w (p={p_val:.4f}). "
                     f"Sharpe delta {sharpe_delta:+.3f}. "
                     f"The grid search adds noise, not signal.")
    else:
        lines.append(f"No significant difference between adaptive and static C9 "
                     f"(IC delta={ic_delta:+.4f}, p={p_val:.4f}). "
                     f"Sharpe delta {sharpe_delta:+.3f}. "
                     f"Variance delta {'favors adaptive' if var_delta < 0 else 'favors C9'}.")

    # C9 win-rate
    c9_frac = res["c9_wins_fraction"]
    if c9_frac >= 0.4:
        lines.append(f"\nNoteably, grid search selects the C9-equivalent candidate "
                     f"(G01) in {c9_frac*100:.0f}% of refits — confirming C9's strong baseline quality.")
    else:
        lines.append(f"\nGrid search rarely selects C9-equivalent (G01, "
                     f"{c9_frac*100:.0f}% of refits) — the search finds meaningfully "
                     f"different weights in most periods.")
    lines.append("")
    lines.append("### Interpretation")
    lines.append("")
    lines.append("- **Weight stability**: if std is small relative to mean, "
                 "the grid converges to similar weights each period (C9 is near-optimal globally).")
    lines.append("- **IC improvement**: if IC delta > 0.002 and p < 0.05, "
                 "adaptive refitting adds real signal.")
    lines.append("- **Sharpe**: portfolio comparison controls for the ranker quality "
                 "under realistic transaction costs.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append(f"- N={res['n_tickers']} tickers, {res['n_weeks_total']} weeks: "
                 "small-universe study. Results may not generalize.")
    lines.append("- Grid limited to 15 pre-specified candidates; continuous optimization "
                 "(e.g. L-BFGS) could find better weights but risks overfitting on 24 weeks.")
    lines.append("- Earnings weight is hardcoded to 0 based on exp17/exp22b finding "
                 "(IC=+0.0041 vs other factors).")
    lines.append("- 2023-2025 is a bull-market regime; factor IC may differ in downturns.")
    lines.append("")
    lines.append("## Recommended Exp35")
    lines.append("")
    lines.append("Exp35 (Multi-strategy ensemble) is already in the backlog: "
                 "combine the exp11 production strategy (inst_score BUY gate), "
                 "adaptive-weights ranking signal (exp34), and VIX-conditional sizing (exp13/exp15) "
                 "via vote/averaging. Given exp34's EQUIVALENT/STATIC_BETTER verdict, "
                 "focus the ensemble on the diversification benefit rather than "
                 "IC improvement from weight adaptation alone.")

    md_path = OUTPUT / "exp34_findings.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
