"""Exp76 — Adversarial validation on SCALE-FREE features only.

Closes the loop from exp75. Exp75 ran adversarial validation across all
51 production features and hit AUC = 0.8844 — driven entirely by absolute-
price features (OBV, SMA_200, BB_Upper, Dollar_Volume) reflecting nominal
2006->2026 price appreciation. Per-ticker production training normalizes
within-ticker, so that drift is priced in.

The production-relevant question: do SCALE-FREE features (ratios, percentages,
oscillators) drift? Those would survive per-ticker normalization and would
represent real regime shift.

Interpretation:
- AUC <= 0.55 -> production is stationary on scale-free features. SOLVED.
- AUC 0.55-0.70 -> mild drift. Monitoring recommended.
- AUC > 0.70 -> real regime drift. Feature engineering response needed.

Writes output/exp76_findings.md + output/exp76_drift_report.json.

CLI: .venv/Scripts/python.exe exp76_adversarial_scalefree.py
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

from data_pipeline import build_feature_matrix
from pooled_model import SCALE_FREE_FEATURES, load_watchlist_tickers, scale_free_columns

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CUTOFF = pd.Timestamp("2022-04-01")
LOOKBACK_YEARS = 20
OUT_MD = Path("output/exp76_findings.md")
OUT_JSON = Path("output/exp76_drift_report.json")


def build_pool(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    sf_cols_seen: list[str] = []
    for tk in tickers:
        try:
            feat = build_feature_matrix(tk, start, end, horizon=20)
            sf_cols = scale_free_columns(feat)
            if not sf_cols:
                logger.warning("skip %s: no scale-free cols", tk)
                continue
            if not sf_cols_seen:
                sf_cols_seen = sf_cols
            df = feat[sf_cols].copy()
            df["Ticker"] = tk
            df["Date"] = pd.to_datetime(feat.index)
            frames.append(df)
        except Exception as exc:
            logger.warning("skip %s: %s", tk, exc)
    if not frames:
        raise RuntimeError("no ticker frames built")
    pooled = pd.concat(frames, ignore_index=True)
    pooled["label"] = (pooled["Date"] >= CUTOFF).astype(int)
    return pooled, sf_cols_seen


def stratified_split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    logger.info("exp76: %d candidate tickers, %s -> %s", len(tickers), start, end)
    logger.info("Scale-free allowlist size: %d", len(SCALE_FREE_FEATURES))

    pooled, sf_cols = build_pool(tickers, start, end)
    n_tickers = pooled["Ticker"].nunique()
    n_pre = int((pooled["label"] == 0).sum())
    n_post = int((pooled["label"] == 1).sum())
    logger.info("Pool: %d rows | %d tickers | pre=%d post=%d | features=%d",
                len(pooled), n_tickers, n_pre, n_post, len(sf_cols))

    feat_cols = sf_cols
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
    logger.info("Adversarial AUC (scale-free only) = %.4f", auc)

    importances = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    top_gbm = importances.head(min(10, len(feat_cols)))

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

    drift_rows = []
    for feat_name in top_gbm.index:
        pv = pre[feat_name].values
        qv = post[feat_name].values
        pm, qm = float(np.mean(pv)), float(np.mean(qv))
        ps, qs = float(np.std(pv)), float(np.std(qv))
        mean_shift_pct = ((qm - pm) / (abs(pm) + 1e-9)) * 100.0
        std_shift_pct = ((qs - ps) / (abs(ps) + 1e-9)) * 100.0
        drift_rows.append({
            "feature": feat_name,
            "importance": float(top_gbm[feat_name]),
            "pre_mean": pm,
            "post_mean": qm,
            "mean_shift_pct": float(mean_shift_pct),
            "pre_std": ps,
            "post_std": qs,
            "std_shift_pct": float(std_shift_pct),
        })

    if auc > 0.70:
        verdict = "REAL-REGIME-DRIFT"
        action = (
            f"Scale-free features show real drift (AUC={auc:.3f} > 0.70). Per-ticker "
            f"normalization does NOT absorb this. Investigate top drift features "
            f"({', '.join(top_gbm.index[:3].tolist())}); consider regime-conditioning, "
            f"sample weighting, or feature redesign."
        )
    elif auc > 0.55:
        verdict = "MILD-DRIFT"
        action = (
            f"Mild scale-free drift (AUC={auc:.3f}). Monitor; no immediate action. "
            f"Track top features ({', '.join(top_gbm.index[:3].tolist())}) over next "
            f"quarter and re-run if AUC climbs."
        )
    else:
        verdict = "STATIONARY"
        action = (
            f"Production is stationary on scale-free features (AUC={auc:.3f} <= 0.55). "
            f"Exp75's high all-feature AUC (0.88) traced entirely to absolute-price drift, "
            f"which per-ticker training normalizes away. Model is robust to regime shift. "
            f"Close exp75-76 chain."
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "run_date": datetime.today().strftime("%Y-%m-%d"),
        "exp": "exp76",
        "auc": auc,
        "verdict": verdict,
        "cutoff_date": CUTOFF.strftime("%Y-%m-%d"),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_pre": n_pre,
        "n_post": n_post,
        "n_tickers": int(n_tickers),
        "n_features": len(feat_cols),
        "feature_list": feat_cols,
        "top_importance": drift_rows,
        "top_ks": top_ks.to_dict("records"),
        "exp75_comparison": {
            "exp75_auc_all_features": 0.8844,
            "exp76_auc_scalefree": auc,
            "delta": auc - 0.8844,
            "interpretation": (
                "exp75 AUC measured drift on ALL features incl. absolute price; "
                "exp76 isolates production-relevant drift (per-ticker training "
                "normalizes price-scale features away)."
            ),
        },
    }, indent=2), encoding="utf-8")

    md = []
    md.append("# Exp76 — Adversarial Validation on Scale-Free Features Only")
    md.append("")
    md.append(f"_Run: {datetime.today().strftime('%Y-%m-%d')}_")
    md.append("")
    md.append("## Executive Summary")
    md.append("")
    md.append(
        f"Adversarial RandomForest (200 trees, max_depth=8) trained to distinguish W6 "
        f"holdout (>= {CUTOFF.date()}) from pre-W6 across {n_tickers} tickers on "
        f"**only the {len(feat_cols)} scale-free features** used by the pooled model "
        f"(ratios, oscillators, normalized percentages). AUC = **{auc:.4f}** on "
        f"{len(pooled):,} pooled rows. **Verdict: {verdict}.** {action}"
    )
    md.append("")
    md.append("## Why scale-free only?")
    md.append("")
    md.append(
        "Exp75 (commit dadf2c4) hit adversarial AUC = 0.8844 on the full 51-feature set. "
        "Top drift features were all absolute-price columns (OBV, SMA_200, BB_Upper, "
        "Dollar_Volume) reflecting nominal 2006->2026 price appreciation. Production "
        "trains per-ticker, normalizing within-ticker, so that drift is priced in — "
        "it's a measurement artifact, not a production risk."
    )
    md.append("")
    md.append(
        "The production-relevant drift question is: do features that **survive** per-ticker "
        "normalization (ratios, percentages, oscillators) drift across regimes? That's "
        "what exp76 measures."
    )
    md.append("")
    md.append(f"## Comparison: exp75 vs exp76")
    md.append("")
    md.append("| Run | Features | n_features | Adversarial AUC | Interpretation |")
    md.append("|---|---|---|---|---|")
    md.append("| exp75 | All production | 51 | 0.8844 | Dominated by absolute-price drift |")
    md.append(f"| exp76 | Scale-free only | {len(feat_cols)} | {auc:.4f} | Production-relevant drift |")
    md.append(f"| Delta | — | — | {auc - 0.8844:+.4f} | Drop attributed to nominal price drift |")
    md.append("")
    md.append("## Top Scale-Free Features by GBM Importance (Drift)")
    md.append("")
    md.append("| Feature | Importance | Pre-W6 mean | W6 mean | mean shift % | Pre std | W6 std | std shift % |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in drift_rows:
        md.append(
            f"| {r['feature']} | {r['importance']:.4f} | {r['pre_mean']:.4f} | "
            f"{r['post_mean']:.4f} | {r['mean_shift_pct']:+.1f}% | "
            f"{r['pre_std']:.4f} | {r['post_std']:.4f} | {r['std_shift_pct']:+.1f}% |"
        )
    md.append("")
    md.append("## Top-10 Features by KS-Test (Distribution Shift)")
    md.append("")
    md.append("| Feature | KS stat | p-value | Pre mean | W6 mean |")
    md.append("|---|---|---|---|---|")
    for _, r in top_ks.iterrows():
        md.append(
            f"| {r['feature']} | {r['ks_stat']:.4f} | {r['p']:.2e} | "
            f"{r['pre_mean']:.4f} | {r['post_mean']:.4f} |"
        )
    md.append("")
    md.append("### GBM vs KS Cross-check")
    md.append("")
    importance_set = set(top_gbm.index)
    ks_set = set(top_ks["feature"].tolist())
    overlap = sorted(importance_set & ks_set)
    md.append(
        f"Overlap between top-importance and top-KS: **{len(overlap)} features** "
        f"({overlap if overlap else 'none'}). High overlap = both methods agree."
    )
    md.append("")
    md.append("## Verdict")
    md.append("")
    md.append(f"**{verdict}** — {action}")
    md.append("")
    md.append("### Decision rule recap")
    md.append("")
    md.append("- AUC <= 0.55: STATIONARY — production robust, close chain.")
    md.append("- 0.55 < AUC <= 0.70: MILD-DRIFT — monitoring only.")
    md.append("- AUC > 0.70: REAL-REGIME-DRIFT — feature engineering response.")
    md.append("")
    md.append("## Methodology")
    md.append("")
    md.append(f"- **Data**: {n_tickers} watchlist tickers x ~{LOOKBACK_YEARS}-yr daily bars = {len(pooled):,} rows.")
    md.append(f"- **Features**: `SCALE_FREE_FEATURES` from `pooled_model.py` ({len(feat_cols)} present).")
    md.append(f"- **Label**: 0 = pre-{CUTOFF.date()}, 1 = W6 holdout era.")
    md.append(f"- **Class balance**: {n_pre:,} pre vs {n_post:,} post.")
    md.append("- **Model**: `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=50)` — identical to exp75.")
    md.append("- **Split**: 80/20 stratified by ticker.")
    md.append("")
    md.append("## Caveats")
    md.append("")
    md.append("- Scale-free features can still drift via macro regime (vol regime, momentum dispersion).")
    md.append("- A low AUC here closes the exp75 alarm but does not certify model performance — exp70/exp68 still govern live-vs-backtest gap interpretation.")
    md.append("- High overlap with KS top features strengthens drift signal; low overlap suggests GBM importance is picking up interaction effects.")
    md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print(f"\nexp76 VERDICT: {verdict}")
    print(f"  AUC (scale-free only): {auc:.4f}")
    print(f"  Exp75 AUC (all features): 0.8844")
    print(f"  Delta: {auc - 0.8844:+.4f}")
    print(f"  Pool: {len(pooled):,} rows | {n_tickers} tickers | {len(feat_cols)} features")
    print(f"  Top-3 drift features: {top_gbm.index[:3].tolist()}")
    print(f"  Wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
