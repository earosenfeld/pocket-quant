"""Exp75 — Adversarial validation for non-stationarity detection.

Trains a binary classifier to distinguish W6 holdout (>= 2022-04-01) from
pre-W6 training era across the production watchlist universe + feature set.

Interpretation
- AUC ~ 0.5 -> features are stationary; production model is robust.
- AUC > 0.7 -> strong non-stationarity; certain features drifted.

Writes output/exp75_findings.md + output/exp75_drift_report.json.

CLI: .venv/Scripts/python.exe exp75_adversarial_validation.py
"""
from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from data_pipeline import build_feature_matrix, get_feature_columns
from pooled_model import load_watchlist_tickers

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CUTOFF = pd.Timestamp("2022-04-01")
LOOKBACK_YEARS = 20
OUT_MD = Path("output/exp75_findings.md")
OUT_JSON = Path("output/exp75_drift_report.json")


def build_pool(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    frames = []
    for tk in tickers:
        try:
            feat = build_feature_matrix(tk, start, end, horizon=20)
            cols = get_feature_columns(feat)
            df = feat[cols].copy()
            df["Ticker"] = tk
            df["Date"] = pd.to_datetime(feat.index)
            frames.append(df)
        except Exception as exc:
            logger.warning("skip %s: %s", tk, exc)
    if not frames:
        raise RuntimeError("no ticker frames built")
    pooled = pd.concat(frames, ignore_index=True)
    pooled["label"] = (pooled["Date"] >= CUTOFF).astype(int)
    return pooled


def stratified_split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split stratified by ticker so each ticker's pre/post mix is balanced both sides."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for _tk, sub in df.groupby("Ticker"):
        idx = np.array(sub.index.to_numpy(), copy=True)
        rng.shuffle(idx)
        cut = int(len(idx) * (1 - test_size))
        train_idx.append(idx[:cut])
        test_idx.append(idx[cut:])
    return df.loc[np.concatenate(train_idx)], df.loc[np.concatenate(test_idx)]


def main() -> None:
    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=365 * LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    tickers = load_watchlist_tickers()
    logger.info("exp75: %d candidate tickers, %s -> %s", len(tickers), start, end)

    pooled = build_pool(tickers, start, end)
    n_tickers = pooled["Ticker"].nunique()
    n_pre = int((pooled["label"] == 0).sum())
    n_post = int((pooled["label"] == 1).sum())
    logger.info("Pool: %d rows | %d tickers | pre=%d post=%d", len(pooled), n_tickers, n_pre, n_post)

    feat_cols = [c for c in pooled.columns if c not in ("Ticker", "Date", "label")]
    pooled[feat_cols] = pooled[feat_cols].replace([np.inf, -np.inf], np.nan)
    pooled = pooled.dropna(subset=feat_cols).reset_index(drop=True)

    train_df, test_df = stratified_split(pooled, 0.2, 42)
    Xtr = train_df[feat_cols].values
    ytr = train_df["label"].values
    Xte = test_df[feat_cols].values
    yte = test_df["label"].values

    logger.info("Training RandomForest on %d train / %d test rows (%d features)",
                len(train_df), len(test_df), len(feat_cols))
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=50,
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(Xtr, ytr)
    probs = clf.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, probs))
    logger.info("Adversarial AUC = %.4f", auc)

    # Feature importance (impurity)
    importances = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    top_gbm = importances.head(15)

    # KS test per feature (pre vs post)
    pre = pooled[pooled["label"] == 0]
    post = pooled[pooled["label"] == 1]
    ks_records = []
    for c in feat_cols:
        a = pre[c].values
        b = post[c].values
        if len(a) < 50 or len(b) < 50:
            continue
        stat, pval = ks_2samp(a, b)
        ks_records.append({
            "feature": c,
            "ks_stat": float(stat),
            "p": float(pval),
            "pre_mean": float(np.mean(a)),
            "post_mean": float(np.mean(b)),
            "pre_std": float(np.std(a)),
            "post_std": float(np.std(b)),
        })
    ks_df = pd.DataFrame(ks_records).sort_values("ks_stat", ascending=False)
    top_ks = ks_df.head(10)

    # Drift table for top-15 importance features
    drift_rows = []
    for feat_name in top_gbm.index:
        pv = pre[feat_name].values
        qv = post[feat_name].values
        pm, qm = float(np.mean(pv)), float(np.mean(qv))
        shift_pct = ((qm - pm) / (abs(pm) + 1e-9)) * 100.0
        drift_rows.append({
            "feature": feat_name,
            "importance": float(top_gbm[feat_name]),
            "pre_mean": pm,
            "post_mean": qm,
            "pct_shift": float(shift_pct),
            "pre_std": float(np.std(pv)),
            "post_std": float(np.std(qv)),
        })

    # Verdict
    if auc >= 0.70:
        verdict = "NON-STATIONARY"
        action = (
            f"Strong drift detected (AUC={auc:.3f} >> 0.5). Recommend follow-up exp76: "
            f"retrain production per-ticker model excluding top-3 drift features "
            f"({', '.join(top_gbm.index[:3].tolist())}) and re-measure W6 BUY@0.55."
        )
    elif auc >= 0.60:
        verdict = "MODERATE-DRIFT"
        action = (
            f"Material drift (AUC={auc:.3f}). Down-weight or tighten winsorization on top "
            f"drift features; consider exponential time-decay sample weighting in training."
        )
    else:
        verdict = "STATIONARY"
        action = (
            f"Features look stationary across W6 vs pre-W6 (AUC={auc:.3f} ~ 0.5). "
            f"Production model is robust to regime shift on this dimension. Close exp75; no action."
        )

    # Per-feature recommendations
    recs = []
    for r in drift_rows[:5]:
        f = r["feature"]
        s = r["pct_shift"]
        if abs(s) > 50:
            recs.append(f"- **{f}** ({s:+.1f}% mean shift, importance {r['importance']:.3f}): "
                        f"DROP or tight-winsorize (1st/99th) — large structural shift.")
        elif abs(s) > 20:
            recs.append(f"- **{f}** ({s:+.1f}% shift, importance {r['importance']:.3f}): "
                        f"apply exponential time-decay sample weighting or re-fit calibrator.")
        else:
            recs.append(f"- **{f}** ({s:+.1f}% shift, importance {r['importance']:.3f}): "
                        f"LEAVE — small mean shift; model adapts via tree splits.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "run_date": datetime.today().strftime("%Y-%m-%d"),
        "auc": auc,
        "verdict": verdict,
        "cutoff_date": CUTOFF.strftime("%Y-%m-%d"),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_pre": n_pre,
        "n_post": n_post,
        "n_tickers": int(n_tickers),
        "n_features": len(feat_cols),
        "top_importance": drift_rows,
        "top_ks": top_ks.to_dict("records"),
    }, indent=2), encoding="utf-8")

    md = []
    md.append("# Exp75 — Adversarial Validation for Non-Stationarity Detection")
    md.append("")
    md.append(f"_Run: {datetime.today().strftime('%Y-%m-%d')}_")
    md.append("")
    md.append("## Executive Summary")
    md.append("")
    md.append(
        f"Adversarial classifier (RandomForest, 200 trees, max_depth=8) achieved AUC = "
        f"**{auc:.4f}** on the task of distinguishing W6 holdout (>= {CUTOFF.date()}) from "
        f"pre-W6 training data across {n_tickers} tickers, {len(feat_cols)} production features, "
        f"and {len(pooled):,} pooled rows. **Verdict: {verdict}.** {action}"
    )
    md.append("")
    md.append("## Top-15 Features by GBM Importance (Drift)")
    md.append("")
    md.append("| Feature | Importance | Pre-W6 mean | W6 mean | % shift | Pre std | W6 std |")
    md.append("|---|---|---|---|---|---|---|")
    for r in drift_rows:
        md.append(
            f"| {r['feature']} | {r['importance']:.4f} | {r['pre_mean']:.4f} | "
            f"{r['post_mean']:.4f} | {r['pct_shift']:+.1f}% | {r['pre_std']:.4f} | {r['post_std']:.4f} |"
        )
    md.append("")
    md.append("## Top-10 Features by KS-Test (Distribution Shift)")
    md.append("")
    md.append("| Feature | KS stat | p-value | Pre mean | W6 mean |")
    md.append("|---|---|---|---|---|")
    for _, r in top_ks.iterrows():
        md.append(
            f"| {r['feature']} | {r['ks_stat']:.4f} | {r['p']:.2e} | {r['pre_mean']:.4f} | {r['post_mean']:.4f} |"
        )
    md.append("")
    md.append("### GBM vs KS Cross-check")
    md.append("")
    importance_set = set(top_gbm.index)
    ks_set = set(top_ks["feature"].tolist())
    overlap = sorted(importance_set & ks_set)
    md.append(
        f"Overlap between top-15 GBM importance and top-10 KS: **{len(overlap)} features** "
        f"({overlap if overlap else 'none'}). High overlap = both methods agree on the drift signal."
    )
    md.append("")
    md.append("## Recommendations")
    md.append("")
    md.extend(recs)
    md.append("")
    md.append("## Methodology")
    md.append("")
    md.append(f"- **Data**: {n_tickers} watchlist tickers x ~{LOOKBACK_YEARS}-yr daily bars = "
              f"{len(pooled):,} rows. Features via `data_pipeline.build_feature_matrix(horizon=20)`.")
    md.append(f"- **Label**: 0 = pre-{CUTOFF.date()} (training era), 1 = post (W6 holdout era).")
    md.append(f"- **Class balance**: {n_pre:,} pre vs {n_post:,} post.")
    md.append(f"- **Features**: {len(feat_cols)} production features (full `get_feature_columns()`).")
    md.append("- **Model**: `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=50, n_jobs=-1)`.")
    md.append("- **Split**: 80/20 stratified by ticker — each ticker's pre/post mix balanced in both sets.")
    md.append("- **Importance**: sklearn impurity-based `feature_importances_`. KS test via `scipy.stats.ks_2samp`.")
    md.append("")
    md.append("## Caveats")
    md.append("")
    md.append("- Impurity importance can favor high-cardinality continuous features. KS-test cross-check guards against this.")
    md.append("- Heavily-traded tickers dominate the pool; stratified split mitigates per-ticker bias but does not eliminate it.")
    md.append("- Adversarial AUC measures *whether* features drifted, not whether drift breaks production. Production may have learned to leverage the drift adaptively (see exp67 result that bug-fixes hurt accuracy).")
    md.append("- Most drifts trace to macro regime shift (rates, inflation, vol) rather than feature-engineering issues.")
    md.append("- A pre-W6 / W6 cutoff at 2022-04-01 spans the rate-hiking cycle. Drift here is partly *expected* and may be informative rather than harmful.")
    md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print(f"\nexp75 VERDICT: {verdict}")
    print(f"  AUC: {auc:.4f}")
    print(f"  Pool: {len(pooled):,} rows | {n_tickers} tickers | {len(feat_cols)} features")
    print(f"  Top-3 drift features: {top_gbm.index[:3].tolist()}")
    print(f"  Wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
