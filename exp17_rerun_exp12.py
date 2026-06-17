#!/usr/bin/env python3
"""Re-run exp12 meta-learner with point-in-time fundamentals replacing constant
yfinance.info-derived quality/value/earnings features.

Baseline (exp12, with constant features):
    LR  AUC ~0.521, IC ~0.085 (composite baseline 0.085)
    GBT AUC ~0.520
Hypothesis: making the fundamental features actually vary week-to-week unlocks
the meta-learner — if AUC > 0.55, NULL is reversed.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

OUTPUT = Path(__file__).parent / "output"


def compute_ic_series(df, score, ret):
    from scipy.stats import spearmanr
    ics = []
    for w, g in df.groupby("week"):
        sub = g[[score, ret]].dropna()
        if len(sub) < 5:
            continue
        c, _ = spearmanr(sub[score], sub[ret])
        if not np.isnan(c):
            ics.append(c)
    a = np.array(ics)
    if len(a) == 0:
        return a, 0.0, 0.0, 0.0, 0
    m = float(a.mean()); s = float(a.std()); n = len(a)
    t = m / (s/np.sqrt(n) + 1e-10)
    return a, m, s, t, n


def boot_ci(ics, n=1000):
    if len(ics) == 0:
        return 0.0, 0.0
    np.random.seed(42)
    means = [np.mean(np.random.choice(ics, len(ics), replace=True)) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    print("=" * 72)
    print("Exp17: Re-run exp12 meta-learner with PIT features")
    print("=" * 72)

    # Load exp12 base features (already has momentum, vix, sector_rs, inst_score_hist)
    base = pd.read_parquet(OUTPUT / "exp12_features.parquet")
    print(f"[1] exp12 base: {len(base)} rows, {base['ticker'].nunique()} tickers, "
          f"{base['week'].nunique()} weeks")

    # Load exp17 PIT panel
    pit = pd.read_parquet(OUTPUT / "exp17_fundamentals_pit.parquet")
    print(f"[2] PIT panel:  {len(pit)} rows, {pit['ticker'].nunique()} tickers, "
          f"{pit['week'].nunique()} weeks")

    pit_cols = ["week", "ticker", "quality_pit", "value_pit", "earnings_pit",
                "roe", "debt_equity", "op_margin", "fcf_margin",
                "rev_growth_yoy", "eps_growth_yoy", "rd_intensity",
                "current_ratio", "pe", "pb"]
    merged = base.merge(pit[pit_cols], on=["week", "ticker"], how="left")

    # Fill PIT NaN with neutral defaults
    fillers = {"quality_pit": 50.0, "value_pit": 50.0, "earnings_pit": 50.0,
               "roe": 0.0, "debt_equity": 1.0, "op_margin": 0.0, "fcf_margin": 0.0,
               "rev_growth_yoy": 0.0, "eps_growth_yoy": 0.0, "rd_intensity": 0.0,
               "current_ratio": 1.0, "pe": 25.0, "pb": 3.0}
    for c, v in fillers.items():
        merged[c] = merged[c].fillna(v)

    print(f"[3] Merged: {len(merged)} rows")

    # Build binary target
    merged["target_4w"] = np.nan
    for wk, g in merged.groupby("week"):
        col = g["fwd_4w"].dropna()
        if len(col) < 4:
            continue
        med = col.median()
        merged.loc[col.index, "target_4w"] = (col > med).astype(float)

    # Feature sets to compare
    BASE_FEATURES = [
        "composite", "quality", "value", "earnings", "smart_money", "momentum",
        "ret21", "ret63", "rsi14", "rel_vol",
        "vix", "sector_rs", "inst_score_hist",
    ]
    # PIT-only: drop constant Q/V/E, add PIT versions + raw PIT signals
    PIT_FEATURES = [
        "smart_money", "momentum",
        "quality_pit", "value_pit", "earnings_pit",
        "roe", "debt_equity", "op_margin", "fcf_margin",
        "rev_growth_yoy", "eps_growth_yoy", "rd_intensity",
        "ret21", "ret63", "rsi14", "rel_vol",
        "vix", "sector_rs", "inst_score_hist",
    ]

    def train_and_score(df, features, name):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import RobustScaler
        from sklearn.metrics import roc_auc_score

        mask = df["target_4w"].notna() & df[features].notna().all(axis=1)
        valid = df[mask].copy().sort_values(["week", "ticker"]).reset_index(drop=True)
        weeks = sorted(valid["week"].unique())
        n_w = len(weeks)
        cut = int(n_w * 0.70)
        train_w = set(weeks[:cut])
        test_w  = set(weeks[cut:])
        tr = valid[valid["week"].isin(train_w)]
        te = valid[valid["week"].isin(test_w)]
        X_tr = tr[features].values.astype(float)
        y_tr = tr["target_4w"].values
        X_te = te[features].values.astype(float)
        y_te = te["target_4w"].values
        sc = RobustScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_tr_s, y_tr)
        lr_p = lr.predict_proba(X_te_s)[:, 1]
        lr_auc = roc_auc_score(y_te, lr_p)
        te2 = te.copy(); te2["score"] = lr_p
        _, lr_ic, _, lr_t, _ = compute_ic_series(te2, "score", "fwd_4w")

        gbt = GradientBoostingClassifier(max_depth=3, n_estimators=50, learning_rate=0.1,
                                         subsample=0.8, random_state=42)
        gbt.fit(X_tr_s, y_tr)
        gbt_p = gbt.predict_proba(X_te_s)[:, 1]
        gbt_auc = roc_auc_score(y_te, gbt_p)
        te2["score"] = gbt_p
        _, gbt_ic, _, gbt_t, _ = compute_ic_series(te2, "score", "fwd_4w")

        # Composite baseline IC on test
        _, c_ic, _, c_t, _ = compute_ic_series(te, "composite", "fwd_4w")

        # Feature importances
        gbt_imp = sorted(zip(features, gbt.feature_importances_),
                         key=lambda x: -x[1])
        lr_imp = sorted(zip(features, np.abs(lr.coef_[0])),
                        key=lambda x: -x[1])

        print(f"\n  ── {name} ──")
        print(f"    n_train={len(tr)}, n_test={len(te)}, features={len(features)}")
        print(f"    LR  AUC={lr_auc:.4f}  IC(4w)={lr_ic:+.4f}  t={lr_t:+.2f}")
        print(f"    GBT AUC={gbt_auc:.4f}  IC(4w)={gbt_ic:+.4f}  t={gbt_t:+.2f}")
        print(f"    Composite test IC: {c_ic:+.4f}  t={c_t:+.2f}")
        print(f"    Top-5 GBT importance:")
        for f, v in gbt_imp[:5]:
            print(f"      {f}: {v:.4f}")

        return {
            "n_features": len(features),
            "features": features,
            "n_train": len(tr), "n_test": len(te),
            "lr":  {"auc": round(lr_auc,4),  "ic_4w": round(lr_ic,4),  "t": round(lr_t,3)},
            "gbt": {"auc": round(gbt_auc,4), "ic_4w": round(gbt_ic,4), "t": round(gbt_t,3)},
            "composite_test_ic": round(c_ic, 4),
            "gbt_importance": [{"feature": f, "importance": round(float(v),4)} for f,v in gbt_imp],
            "lr_abs_coef":     [{"feature": f, "abs_coef":   round(float(v),4)} for f,v in lr_imp],
        }

    print("\n[4] Training models...")
    base_res = train_and_score(merged, BASE_FEATURES, "BASELINE (exp12 features, constant Q/V/E)")
    pit_res  = train_and_score(merged, PIT_FEATURES,  "PIT (time-varying Q/V/E + raw fundamentals)")

    delta_lr  = pit_res["lr"]["auc"]  - base_res["lr"]["auc"]
    delta_gbt = pit_res["gbt"]["auc"] - base_res["gbt"]["auc"]
    delta_lr_ic  = pit_res["lr"]["ic_4w"]  - base_res["lr"]["ic_4w"]
    delta_gbt_ic = pit_res["gbt"]["ic_4w"] - base_res["gbt"]["ic_4w"]

    print(f"\n[5] DELTAS:")
    print(f"    LR  AUC: {base_res['lr']['auc']:.4f} → {pit_res['lr']['auc']:.4f}  (Δ={delta_lr:+.4f})")
    print(f"    GBT AUC: {base_res['gbt']['auc']:.4f} → {pit_res['gbt']['auc']:.4f}  (Δ={delta_gbt:+.4f})")
    print(f"    LR  IC:  {base_res['lr']['ic_4w']:+.4f} → {pit_res['lr']['ic_4w']:+.4f}  (Δ={delta_lr_ic:+.4f})")
    print(f"    GBT IC:  {base_res['gbt']['ic_4w']:+.4f} → {pit_res['gbt']['ic_4w']:+.4f}  (Δ={delta_gbt_ic:+.4f})")

    pit_max_auc = max(pit_res["lr"]["auc"], pit_res["gbt"]["auc"])
    pit_max_ic  = max(pit_res["lr"]["ic_4w"], pit_res["gbt"]["ic_4w"])

    if pit_max_auc >= 0.55 and pit_max_ic >= 0.10:
        verdict = "MAJOR REVERSAL — PIT features unlock the meta-learner (AUC ≥ 0.55, IC ≥ 0.10). exp12 NULL is reversed."
    elif pit_max_auc >= 0.55:
        verdict = "PARTIAL REVERSAL — AUC clears 0.55 but IC remains modest. Meta-learner has signal; needs richer features."
    elif (delta_lr > 0.01 or delta_gbt > 0.01) and pit_max_auc > 0.53:
        verdict = "IMPROVEMENT — PIT features lift AUC meaningfully but stay below 0.55. exp12 null softens."
    else:
        verdict = "NULL STANDS — PIT features do not lift AUC above the random baseline. Fundamentals truly add no edge beyond price/inst_score in this universe."

    print(f"\nVERDICT: {verdict}")

    results = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "baseline": base_res,
        "pit": pit_res,
        "deltas": {
            "lr_auc_delta": round(delta_lr, 4),
            "gbt_auc_delta": round(delta_gbt, 4),
            "lr_ic_delta": round(delta_lr_ic, 4),
            "gbt_ic_delta": round(delta_gbt_ic, 4),
        },
        "verdict": verdict,
    }

    out_path = OUTPUT / "exp17_exp12_rerun.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")

    return results


if __name__ == "__main__":
    main()
