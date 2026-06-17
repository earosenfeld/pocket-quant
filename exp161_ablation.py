"""
exp161: Leave-one-out ablation of crash-score indicators.

For each of the 16 indicators in market_health.py's crash-score:
- Remove it from the feature matrix
- Refit walk-forward L1 logistic regression + GBM
- Compute mean AUC on 12mo/-15% target
- ΔAUC vs full-16 baseline tells us if the indicator adds or destroys signal

Also computes pairwise indicator correlations to flag redundancies.

Output:
- output/exp161_findings.md
- output/exp161_results.json
- output/exp161_proposed_drop_list.json
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from weight_optimizer import (  # noqa: E402
    build_features,
    fetch_yf_close,
    walk_forward_lasso,
    CURRENT_WEIGHTS,
    CRASH_THRESHOLD,
    FORWARD_MONTHS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("exp161")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def build_labels(spy: pd.Series, fwd_months: int, dd_threshold: float) -> pd.Series:
    spy_m = spy.resample("ME").last()
    labels = pd.Series(0, index=spy_m.index, dtype=int)
    for i in range(len(spy_m) - fwd_months):
        peak = spy_m.iloc[i]
        window = spy_m.iloc[i + 1 : i + 1 + fwd_months]
        if window.empty:
            continue
        if (window.min() - peak) / peak <= dd_threshold:
            labels.iloc[i] = 1
    return labels.iloc[:-fwd_months]


def mean_auc(fold_info, key="auc"):
    vals = [f[key] for f in fold_info if f.get(key) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def fit_and_score(feats: pd.DataFrame, labels: pd.Series, cols: list[str]) -> dict:
    """Fit walk-forward LR-bagged + GBM on the given feature columns, return mean AUCs."""
    X = feats[cols].copy()
    aligned = X.join(labels.rename("crash_ahead"), how="inner").dropna()
    if len(aligned) < 80 or aligned["crash_ahead"].sum() < 5:
        return {"lr_auc": float("nan"), "gbm_auc": float("nan"),
                "n_months": len(aligned), "n_crashes": int(aligned["crash_ahead"].sum())}
    Xa = aligned.drop(columns=["crash_ahead"])
    ya = aligned["crash_ahead"]
    res = walk_forward_lasso(Xa, ya, n_folds=4)
    return {
        "lr_auc": mean_auc(res["fold_info"], "auc"),
        "gbm_auc": mean_auc(res["fold_info"], "gbm_auc"),
        "lr_ap":   mean_auc(res["fold_info"], "avg_precision"),
        "gbm_ap":  mean_auc(res["fold_info"], "gbm_ap"),
        "n_months": len(aligned),
        "n_crashes": int(ya.sum()),
        "n_folds": len(res["fold_info"]),
    }


def main():
    logger.info("Building 16-indicator feature matrix...")
    feats = build_features()
    spy = fetch_yf_close("SPY")
    labels = build_labels(spy, FORWARD_MONTHS, CRASH_THRESHOLD)

    indicators = list(CURRENT_WEIGHTS.keys())  # 16 indicators (same key list)
    indicators = [c for c in indicators if c in feats.columns]
    logger.info("Indicators: %d -> %s", len(indicators), indicators)

    # ---- Baseline ----
    logger.info("Fitting BASELINE (all %d indicators)...", len(indicators))
    baseline = fit_and_score(feats, labels, indicators)
    logger.info("Baseline LR_AUC=%.4f GBM_AUC=%.4f (n=%d, %d crashes)",
                baseline["lr_auc"], baseline["gbm_auc"], baseline["n_months"], baseline["n_crashes"])

    # ---- Leave-one-out ----
    ablation = {}
    for ind in indicators:
        cols = [c for c in indicators if c != ind]
        logger.info("LOO drop=%s (remaining %d)...", ind, len(cols))
        r = fit_and_score(feats, labels, cols)
        r["delta_lr_auc"]  = r["lr_auc"]  - baseline["lr_auc"]
        r["delta_gbm_auc"] = r["gbm_auc"] - baseline["gbm_auc"]
        # Average ΔAUC across the two models (more robust verdict)
        r["delta_avg_auc"] = ((r["lr_auc"] + r["gbm_auc"]) / 2) - (
            (baseline["lr_auc"] + baseline["gbm_auc"]) / 2
        )
        r["current_weight"] = CURRENT_WEIGHTS.get(ind, 0.0)
        ablation[ind] = r
        logger.info("  -> ΔLR=%.4f ΔGBM=%.4f ΔAVG=%.4f",
                    r["delta_lr_auc"], r["delta_gbm_auc"], r["delta_avg_auc"])

    # ---- Verdicts ----
    # Δ < -0.02 = removing hurts -> CRITICAL keep
    # -0.02..+0.01 = marginal
    # > +0.01 = removing helps -> DROP candidate
    def _verdict_of(d):
        if np.isnan(d): return "INCONCLUSIVE"
        if d < -0.02:   return "CRITICAL"
        if d > 0.01:    return "HURTS"
        return "MARGINAL"
    verdicts = {}
    for ind, r in ablation.items():
        r["verdict"]    = _verdict_of(r["delta_avg_auc"])
        r["lr_verdict"] = _verdict_of(r["delta_lr_auc"])
        verdicts[ind]   = r["verdict"]

    # ---- Pairwise correlations ----
    panel = feats[indicators].dropna()
    corr = panel.corr().abs()
    redundancy_pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = float(corr.iloc[i, j])
            if c > 0.85 and not np.isnan(c):
                redundancy_pairs.append({"a": cols[i], "b": cols[j], "abs_corr": c})
    redundancy_pairs.sort(key=lambda x: -x["abs_corr"])

    # ---- Proposed drop list ----
    # Use LR verdict, not AVG: GBM baseline AUC < 0.5 makes GBM Δ-signs unreliable.
    # Only drop if BOTH:
    #   - LR-only verdict says HURTS (ΔLR_AUC > +0.01)
    #   - Indicator currently has nonzero weight (zero-weighted ones can't be dropped further)
    drop_list = [ind for ind, r in ablation.items()
                 if r.get("lr_verdict") == "HURTS" and r["current_weight"] > 0.005]

    # ---- Persist ----
    results = {
        "baseline": baseline,
        "ablation": ablation,
        "verdicts": verdicts,
        "redundancy_pairs": redundancy_pairs,
        "drop_list": drop_list,
        "config": {
            "forward_months": FORWARD_MONTHS,
            "dd_threshold":   CRASH_THRESHOLD,
            "n_indicators":   len(indicators),
        },
    }
    (OUT / "exp161_results.json").write_text(json.dumps(results, indent=2, default=str))
    (OUT / "exp161_proposed_drop_list.json").write_text(json.dumps({
        "proposed_drops": drop_list,
        "rationale": "ΔLR_AUC > +0.01 vs full-16 baseline on 12mo/-15% target; nonzero current weight; GBM baseline AUC<0.5 so GBM column ignored",
        "baseline_lr_auc": baseline["lr_auc"],
        "baseline_gbm_auc": baseline["gbm_auc"],
    }, indent=2))

    # ---- Markdown findings ----
    lines = []
    lines.append("# exp161 — Crash-score Leave-One-Out Ablation\n")
    lines.append(f"**Target:** SPY drawdown ≥ {-CRASH_THRESHOLD*100:.0f}% within "
                 f"{FORWARD_MONTHS} months (monthly panel).\n")
    lines.append(f"**Baseline** (all {len(indicators)} indicators): "
                 f"LR_AUC={baseline['lr_auc']:.4f}, GBM_AUC={baseline['gbm_auc']:.4f}, "
                 f"n={baseline['n_months']} months, {baseline['n_crashes']} crashes.\n")
    lines.append("\n## CAVEAT before reading the table\n")
    lines.append(f"Baseline GBM_AUC = **{baseline['gbm_auc']:.4f}** (below 0.5 — worse than random "
                 f"on this small-n walk-forward CV). LR_AUC = {baseline['lr_auc']:.4f} is the more "
                 f"trustworthy model here. GBM ΔAUCs are therefore noise-dominated, and any "
                 f"verdict that flips between LR and GBM should default to the LR column. "
                 f"Both columns are shown; a separate **LR-only verdict** is added so disagreements "
                 f"are explicit.\n")

    lines.append("\n## Ablation table (sorted by ΔLR_AUC; negative = removing hurt LR)\n")
    lines.append("| Indicator | Cur W | ΔLR_AUC | ΔGBM_AUC | ΔAVG_AUC | LR verdict | AVG verdict |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    sorted_inds = sorted(ablation.items(), key=lambda kv: kv[1]["delta_lr_auc"])
    for ind, r in sorted_inds:
        lines.append(f"| {ind} | {r['current_weight']*100:.0f}% | "
                     f"{r['delta_lr_auc']:+.4f} | {r['delta_gbm_auc']:+.4f} | "
                     f"{r['delta_avg_auc']:+.4f} | {r['lr_verdict']} | {r['verdict']} |")

    lr_verdicts = {ind: r["lr_verdict"] for ind, r in ablation.items()}
    n_crit = sum(1 for v in lr_verdicts.values() if v == "CRITICAL")
    n_marg = sum(1 for v in lr_verdicts.values() if v == "MARGINAL")
    n_hurt = sum(1 for v in lr_verdicts.values() if v == "HURTS")
    lines.append(f"\n**Summary (LR-only verdicts):** {n_crit} CRITICAL, {n_marg} MARGINAL, {n_hurt} HURT.\n")

    lines.append("\n## Verdict definitions\n")
    lines.append("- **CRITICAL** (ΔAVG < −0.02): removing the indicator measurably hurts predictiveness. Keep with priority.")
    lines.append("- **MARGINAL** (−0.02 ≤ ΔAVG ≤ +0.01): no meaningful change. Keep at current weight; monitor.")
    lines.append("- **HURTS** (ΔAVG > +0.01): removing the indicator IMPROVES predictiveness. Drop candidate.\n")

    lines.append("\n## Redundancy pairs (|corr| > 0.85 across the monthly panel)\n")
    if redundancy_pairs:
        lines.append("| A | B | |corr| |")
        lines.append("|---|---|---:|")
        for p in redundancy_pairs:
            lines.append(f"| {p['a']} | {p['b']} | {p['abs_corr']:.3f} |")
    else:
        lines.append("None — no indicator pair exceeds 0.85 absolute correlation.")

    lines.append("\n## Zero-weight indicators that the ablation revisits\n")
    zero_weight_active = []
    for ind in indicators:
        if CURRENT_WEIGHTS.get(ind, 0.0) < 0.005:
            d = ablation[ind]["delta_avg_auc"]
            note = "absence HURTS — reconsider weighting" if d < -0.01 else "stays zeroed"
            zero_weight_active.append((ind, d, note))
            lines.append(f"- **{ind}** (cur weight 0%, ΔAVG={d:+.4f}): {note}")
    if not zero_weight_active:
        lines.append("None.")

    lines.append("\n## Proposed simplification (LR-only basis)\n")
    if drop_list:
        lines.append(f"**Drop candidates ({len(drop_list)} indicators)** — removing each "
                     f"strictly improves the LR-bagged AUC AND the indicator has nonzero current weight:")
        for d in drop_list:
            lines.append(f"- `{d}` (current weight {CURRENT_WEIGHTS.get(d,0)*100:.0f}%, "
                         f"ΔLR_AUC={ablation[d]['delta_lr_auc']:+.4f}, "
                         f"ΔGBM_AUC={ablation[d]['delta_gbm_auc']:+.4f})")
        lines.append("\nAfter dropping, renormalize remaining weights to sum to 1.0. "
                     "**Do NOT auto-apply.** the operator reviews `exp161_proposed_drop_list.json` first. "
                     "Each candidate should also be cross-checked against longer windows (18mo/24mo) "
                     "before zeroing — exp161 only ablated 12mo/-15%.")
    else:
        lines.append("No indicator's removal improved LR-bagged AUC by ≥ +0.01 while also having nonzero weight. "
                     "Current weighted set is at or near the empirical Pareto frontier on this target.")

    lines.append("\n## Caveats\n")
    lines.append("- AUC measured on 12mo/-15% target only. Indicators that look noisy here "
                 "may help on other horizons (18mo/-20%, 24mo/-15%) — those weren't ablated.")
    lines.append("- Feature panel uses `build_features()` (post-2003 indicators included). "
                 "Long-history `build_features_long_history()` drops TIPS/MOVE/Fed liquidity by design.")
    lines.append("- LR-bagged AUC and GBM AUC weighted equally in ΔAVG; if you trust one model "
                 "more for this regime, re-rank by that single column.")
    lines.append("- Walk-forward folds carry their usual small-n noise; ΔAUC differences "
                 "< ~0.01 should not be over-interpreted.")

    (OUT / "exp161_findings.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote exp161_findings.md, exp161_results.json, exp161_proposed_drop_list.json")

    print("\n=== exp161 SUMMARY ===")
    print(f"CRITICAL: {n_crit}  MARGINAL: {n_marg}  HURTS: {n_hurt}")
    print(f"Proposed drops: {drop_list}")


if __name__ == "__main__":
    main()
