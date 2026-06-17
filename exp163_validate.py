"""
exp163: Multi-horizon validation of exp161's proposed crash-score drops and add-backs.

For each of 3 crash targets (12mo/-15%, 18mo/-20%, 24mo/-15%):
- Baseline LR_AUC with all 17 indicators
- Leave-one-out ΔAUC for each of exp161's 5 proposed DROPs
- Combined-drop ΔAUC (drop all 5 at once)
- Add-back ΔAUC (re-include cpi_yoy + move_index — both currently 0%-weighted)
- Combined proposal ΔAUC (drop 5 + add 2)

Decision rules per CEO task:
- DROP survives if combined ΔLR_AUC >= +0.02 on >=2 of 3 horizons
- ADD survives if including cpi_yoy/move_index gives ΔLR_AUC >= +0.02 on >=2 of 3 horizons

Output:
- output/exp163_findings.md
- output/exp163_results.json
- output/exp163_proposed_weights.json (only if either survives)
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
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("exp163")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# From exp161 (LR-only HURTS verdict, nonzero current weight)
PROPOSED_DROPS = [
    "fed_net_liquidity",
    "real_yield_10y",
    "margin_debt",
    "jobless_claims",
    "auto_delinquency",
]

# exp161 flagged these zero-weighted indicators as "absence HURTS"
PROPOSED_ADDS = ["cpi_yoy", "move_index"]

HORIZONS = [
    (12, -0.15, "12mo_-15pct"),
    (18, -0.20, "18mo_-20pct"),
    (24, -0.15, "24mo_-15pct"),
]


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


def mean_metric(fold_info, key):
    vals = [f[key] for f in fold_info if f.get(key) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def fit_and_score(feats: pd.DataFrame, labels: pd.Series, cols: list[str]) -> dict:
    X = feats[cols].copy()
    aligned = X.join(labels.rename("crash_ahead"), how="inner").dropna()
    if len(aligned) < 80 or aligned["crash_ahead"].sum() < 5:
        return {"lr_auc": float("nan"), "gbm_auc": float("nan"),
                "n_months": len(aligned), "n_crashes": int(aligned["crash_ahead"].sum())}
    Xa = aligned.drop(columns=["crash_ahead"])
    ya = aligned["crash_ahead"]
    res = walk_forward_lasso(Xa, ya, n_folds=4)
    return {
        "lr_auc":  mean_metric(res["fold_info"], "auc"),
        "gbm_auc": mean_metric(res["fold_info"], "gbm_auc"),
        "lr_ap":   mean_metric(res["fold_info"], "avg_precision"),
        "gbm_ap":  mean_metric(res["fold_info"], "gbm_ap"),
        "n_months": len(aligned),
        "n_crashes": int(ya.sum()),
        "raw_avg_abs_coef": res.get("raw_avg_abs_coef", {}),
        "optimized_weights": res.get("optimized_weights", {}),
    }


def run_horizon(feats: pd.DataFrame, spy: pd.Series, fwd: int, dd: float, label: str,
                full_cols: list[str]) -> dict:
    labels = build_labels(spy, fwd, dd)
    logger.info("[%s] labels: %d months, %d crashes",
                label, len(labels), int(labels.sum()))

    # Baseline = all 17
    logger.info("[%s] baseline (all %d)...", label, len(full_cols))
    baseline = fit_and_score(feats, labels, full_cols)

    # Drop set = baseline minus PROPOSED_DROPS
    keep_after_drop = [c for c in full_cols if c not in PROPOSED_DROPS]
    logger.info("[%s] combined-drop (%d cols)...", label, len(keep_after_drop))
    combined_drop = fit_and_score(feats, labels, keep_after_drop)

    # Per-indicator LOO over the proposed drops (to see if 12mo result reproduces)
    loo = {}
    for ind in PROPOSED_DROPS:
        cols = [c for c in full_cols if c != ind]
        r = fit_and_score(feats, labels, cols)
        r["delta_lr_auc"]  = r["lr_auc"]  - baseline["lr_auc"]
        r["delta_gbm_auc"] = r["gbm_auc"] - baseline["gbm_auc"]
        loo[ind] = r
        logger.info("  LOO drop=%-22s ΔLR=%+.4f ΔGBM=%+.4f",
                    ind, r["delta_lr_auc"], r["delta_gbm_auc"])

    # Add-back test: full-17 already contains all candidates as zero-weight features.
    # The ablation framework infers weight from data — we just need to confirm
    # whether their presence vs absence matters. So "without adds" = drop those 2.
    cols_without_adds = [c for c in full_cols if c not in PROPOSED_ADDS]
    logger.info("[%s] without-adds (drop cpi_yoy + move_index, %d cols)...",
                label, len(cols_without_adds))
    without_adds = fit_and_score(feats, labels, cols_without_adds)
    add_back_delta_lr = baseline["lr_auc"] - without_adds["lr_auc"]
    add_back_delta_gbm = baseline["gbm_auc"] - without_adds["gbm_auc"]

    # Combined proposal: drop 5 HURT + keep 2 ADDs
    combined_cols = [c for c in full_cols if c not in PROPOSED_DROPS]
    # combined_cols already includes the adds (since they're zero-weight features in CURRENT_WEIGHTS)
    logger.info("[%s] combined proposal (drop-5, keep-12 incl adds)...", label)
    combined_proposal = fit_and_score(feats, labels, combined_cols)

    # Also compute combined proposal WITHOUT the adds, for clean attribution
    no_adds_no_drops_cols = [c for c in full_cols
                             if c not in PROPOSED_DROPS and c not in PROPOSED_ADDS]
    combined_drop_no_adds = fit_and_score(feats, labels, no_adds_no_drops_cols)

    return {
        "label": label,
        "forward_months": fwd,
        "dd_threshold": dd,
        "n_months_baseline": baseline["n_months"],
        "n_crashes_baseline": baseline["n_crashes"],
        "baseline":              baseline,
        "combined_drop":         combined_drop,
        "without_adds":          without_adds,
        "combined_proposal":     combined_proposal,
        "combined_drop_no_adds": combined_drop_no_adds,
        "loo": loo,
        "deltas": {
            "drop_combined_lr":   combined_drop["lr_auc"]  - baseline["lr_auc"],
            "drop_combined_gbm":  combined_drop["gbm_auc"] - baseline["gbm_auc"],
            "add_back_lr":        add_back_delta_lr,    # presence vs absence of cpi+move
            "add_back_gbm":       add_back_delta_gbm,
            "full_proposal_lr":   combined_proposal["lr_auc"]  - baseline["lr_auc"],
            "full_proposal_gbm":  combined_proposal["gbm_auc"] - baseline["gbm_auc"],
        },
    }


def main():
    logger.info("Fetching feature matrix once for all 3 horizons...")
    feats = build_features()
    logger.info("Feature matrix shape: %s", feats.shape)
    spy = fetch_yf_close("SPY")

    full_cols = [c for c in CURRENT_WEIGHTS.keys() if c in feats.columns]
    logger.info("Indicators: %d -> %s", len(full_cols), full_cols)

    horizon_results = []
    for fwd, dd, lbl in HORIZONS:
        r = run_horizon(feats, spy, fwd, dd, lbl, full_cols)
        horizon_results.append(r)

    # ---- Decision logic ----
    DROP_THRESHOLD = 0.02
    ADD_THRESHOLD = 0.02

    drop_pass_count = sum(
        1 for r in horizon_results
        if not np.isnan(r["deltas"]["drop_combined_lr"])
        and r["deltas"]["drop_combined_lr"] >= DROP_THRESHOLD
    )
    add_pass_count = sum(
        1 for r in horizon_results
        if not np.isnan(r["deltas"]["add_back_lr"])
        and r["deltas"]["add_back_lr"] >= ADD_THRESHOLD
    )
    drop_survives = drop_pass_count >= 2
    add_survives = add_pass_count >= 2

    verdict = "NO_CHANGE"
    if drop_survives and add_survives:
        verdict = "BOTH_PASS"
    elif drop_survives:
        verdict = "DROP_PASS_ONLY"
    elif add_survives:
        verdict = "ADD_PASS_ONLY"

    # ---- Proposed final weights (only if something passes) ----
    proposed_weights = None
    if drop_survives or add_survives:
        # Take the combined-proposal LR-bagged weights from the best horizon (highest LR_AUC)
        best = max(
            horizon_results,
            key=lambda r: r["combined_proposal"].get("lr_auc", 0) or 0
        )
        opt = best["combined_proposal"].get("optimized_weights", {})
        # Renormalize only the kept indicators
        kept = {k: v for k, v in opt.items() if v > 0}
        s = sum(kept.values()) or 1.0
        proposed_weights = {
            "source_horizon": best["label"],
            "weights":        {k: v / s for k, v in kept.items()},
            "dropped":        [d for d in PROPOSED_DROPS if drop_survives],
            "added":          [a for a in PROPOSED_ADDS if add_survives],
        }
        (OUT / "exp163_proposed_weights.json").write_text(
            json.dumps(proposed_weights, indent=2, default=str)
        )

    # ---- Persist raw results ----
    results = {
        "verdict": verdict,
        "drop_survives": drop_survives,
        "add_survives": add_survives,
        "drop_pass_count": drop_pass_count,
        "add_pass_count": add_pass_count,
        "drop_threshold": DROP_THRESHOLD,
        "add_threshold": ADD_THRESHOLD,
        "horizons": horizon_results,
        "proposed_drops": PROPOSED_DROPS,
        "proposed_adds":  PROPOSED_ADDS,
        "proposed_weights": proposed_weights,
    }
    (OUT / "exp163_results.json").write_text(json.dumps(results, indent=2, default=str))

    # ---- Markdown findings ----
    lines = []
    lines.append("# exp163 — Multi-horizon Validation of exp161 Crash-score Drops + Add-backs\n")
    lines.append("**Goal:** validate exp161's proposed 5 indicator drops + 2 add-backs (cpi_yoy, "
                 "move_index) against THREE crash horizons before any production weight change. "
                 "exp161 itself flagged that its 12mo/-15% result might not generalize.\n")
    lines.append("**Decision rules:**")
    lines.append(f"- DROP survives if combined ΔLR_AUC ≥ +{DROP_THRESHOLD} on ≥2 of 3 horizons.")
    lines.append(f"- ADD survives if ΔLR_AUC ≥ +{ADD_THRESHOLD} on ≥2 of 3 horizons.\n")

    lines.append("## Headline\n")
    lines.append(f"**Verdict: `{verdict}`**")
    lines.append(f"- Combined-drop passes on {drop_pass_count}/3 horizons "
                 f"({'SURVIVES' if drop_survives else 'FAILS'}).")
    lines.append(f"- Add-back passes on {add_pass_count}/3 horizons "
                 f"({'SURVIVES' if add_survives else 'FAILS'}).\n")

    lines.append("## Horizon-level summary\n")
    lines.append("| Horizon | n_months | n_crashes | Baseline LR_AUC | Combined-drop ΔLR | Add-back ΔLR | Full-proposal ΔLR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in horizon_results:
        b = r["baseline"]
        d = r["deltas"]
        lines.append(
            f"| {r['label']} | {b['n_months']} | {b['n_crashes']} | "
            f"{b['lr_auc']:.4f} | {d['drop_combined_lr']:+.4f} | "
            f"{d['add_back_lr']:+.4f} | {d['full_proposal_lr']:+.4f} |"
        )
    lines.append("")

    lines.append("## GBM cross-check (for reference; LR is the trusted column)\n")
    lines.append("| Horizon | Baseline GBM_AUC | Combined-drop ΔGBM | Add-back ΔGBM | Full-proposal ΔGBM |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in horizon_results:
        b = r["baseline"]
        d = r["deltas"]
        lines.append(
            f"| {r['label']} | {b['gbm_auc']:.4f} | {d['drop_combined_gbm']:+.4f} | "
            f"{d['add_back_gbm']:+.4f} | {d['full_proposal_gbm']:+.4f} |"
        )
    lines.append("")

    lines.append("## Per-indicator LOO across horizons (the 5 exp161 DROP candidates)\n")
    lines.append("Reproducibility check — is each indicator's 'HURTS' verdict horizon-specific or robust?\n")
    lines.append("| Indicator |" + "".join(f" ΔLR {r['label']} |" for r in horizon_results) +
                 " robust HURTS? |")
    lines.append("|---" + "|---:" * len(horizon_results) + "|---|")
    for ind in PROPOSED_DROPS:
        deltas = [r["loo"][ind]["delta_lr_auc"] for r in horizon_results]
        n_hurts = sum(1 for d in deltas if not np.isnan(d) and d > 0.01)
        robust = "YES (≥2/3)" if n_hurts >= 2 else "NO"
        row = f"| {ind} |" + "".join(f" {d:+.4f} |" for d in deltas) + f" {robust} |"
        lines.append(row)
    lines.append("")

    lines.append("## Interactions (combined-drop vs sum of singles)\n")
    for r in horizon_results:
        sum_singles = sum(r["loo"][ind]["delta_lr_auc"] for ind in PROPOSED_DROPS
                          if not np.isnan(r["loo"][ind]["delta_lr_auc"]))
        combined = r["deltas"]["drop_combined_lr"]
        interaction = combined - sum_singles
        lines.append(
            f"- **{r['label']}**: sum-of-singles ΔLR={sum_singles:+.4f}, "
            f"combined-drop ΔLR={combined:+.4f}, interaction={interaction:+.4f} "
            f"({'compounds' if interaction > 0.005 else 'antagonistic' if interaction < -0.005 else 'additive'})"
        )
    lines.append("")

    lines.append("## Final verdict\n")
    if verdict == "NO_CHANGE":
        lines.append("**KEEP CURRENT WEIGHTS.** Neither the drop proposal nor the add-back proposal "
                     "cleared the +0.02 LR_AUC threshold on ≥2 of 3 horizons. exp161's 12mo-only "
                     "result does not generalize — consistent with exp160 finding that the production "
                     "weights are stable. No changes recommended.\n")
    else:
        lines.append(f"**PROPOSE TO OPERATOR** (do NOT auto-apply): verdict `{verdict}`.")
        if drop_survives:
            lines.append(f"- DROP survives on {drop_pass_count}/3 horizons. Candidates: {PROPOSED_DROPS}")
        if add_survives:
            lines.append(f"- ADD survives on {add_pass_count}/3 horizons. Candidates: {PROPOSED_ADDS}")
        lines.append(f"- See `output/exp163_proposed_weights.json` for renormalized weight vector.")
        lines.append("- Decision lies with the operator — `market_health.py` weights NOT modified.\n")

    lines.append("## Caveats\n")
    lines.append("- Same small-n walk-forward CV as exp161; ΔAUC < 0.01 is noise.")
    lines.append("- LR_AUC is the trusted column; GBM baseline AUC is structurally low on this "
                 "panel (exp161 noted GBM_AUC ≈ 0.32 at 12mo/-15%).")
    lines.append("- The 18mo/-20% horizon has fewer positives than 12mo/-15% (more stringent "
                 "drawdown); the 24mo/-15% has more (longer window catches more drawdowns). "
                 "If sample sizes are <10 crashes per fold, LR_AUC variance is large.")
    lines.append("- `market_health.py` and `weight_optimizer.py` production code NOT modified.")

    (OUT / "exp163_findings.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote exp163_findings.md, exp163_results.json")
    if proposed_weights:
        logger.info("Wrote exp163_proposed_weights.json")

    print(f"\n=== exp163 SUMMARY ===")
    print(f"Verdict: {verdict}")
    print(f"Drop survives: {drop_survives} ({drop_pass_count}/3)")
    print(f"Add survives:  {add_survives} ({add_pass_count}/3)")
    for r in horizon_results:
        d = r["deltas"]
        print(f"  {r['label']:>14}: drop ΔLR={d['drop_combined_lr']:+.4f}  "
              f"add ΔLR={d['add_back_lr']:+.4f}  full ΔLR={d['full_proposal_lr']:+.4f}")


if __name__ == "__main__":
    main()
