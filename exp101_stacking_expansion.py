"""
exp101 — 4-horizon (3d/5d/10d/20d) ML stacking on full watchlist.

Extends exp99 (5d+20d, 5 tickers, +1.53pp pooled stacking) two ways:
  1. Train 3d and 10d per-ticker GBMs (same recipe as multi_horizon.py 5d).
  2. Stack all 4 horizon probabilities into a meta LogReg with richer features:
     [p_3d, p_5d, p_10d, p_20d, agreement_count, max-min spread, mean].

Target = production 20d Sharpe>252d-median label. OOF via PurgedTimeSeriesSplit
(embargo=20). Same W6 (2022-04-01 → 2025-04-01) holdout as exp99/exp41.

Run: .venv/Scripts/python.exe exp101_stacking_expansion.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

sys.stdout.reconfigure(encoding="utf-8")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from data_pipeline import build_feature_matrix, get_feature_columns, load_per_ticker_hp
from ensemble import predict_ensemble
from model import PurgedTimeSeriesSplit
from multi_horizon import load_5d_model, train_5d_model
from persistence import load_ensemble

logging.basicConfig(level=logging.WARNING)
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("models")

WINDOW_W6 = ("2022-04-01", "2025-04-01")
WARMUP_MONTHS = 14
FORWARD_HORIZON_20D = 20
TRAIN_LOOKBACK_YEARS = 20  # matches runner.py production
THRESHOLD_BUY = 0.55

HORIZONS = [3, 5, 10, 20]
HORIZON_EMBARGO = {3: 3, 5: 5, 10: 10, 20: 20}

META_FEATURE_NAMES = [
    "p_3d", "p_5d", "p_10d", "p_20d",
    "agree_count_55",   # how many >= 0.55
    "spread",           # max - min
    "mean",             # average of 4 probs
]


def _horizon_model_path(ticker: str, horizon: int) -> Path:
    return MODELS_DIR / f"{ticker.replace('^', 'IDX_')}_{horizon}d.joblib"


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Training (3d, 10d)
# ---------------------------------------------------------------------------

def train_horizon_model(ticker: str, horizon: int, start: str, end: str) -> bool:
    """Train per-ticker GBM at given horizon. Mirrors multi_horizon.train_5d_model."""
    path = _horizon_model_path(ticker, horizon)
    if path.exists():
        return True

    try:
        df = build_feature_matrix(ticker, start, end, use_cache=True, horizon=horizon)
        if df.empty or len(df) < 100:
            print(f"  [{ticker}_{horizon}d] insufficient data ({len(df)})", flush=True)
            return False

        feature_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
        X = df[feature_cols].values.astype(np.float64)
        y = df["Target"].values.astype(np.float64)

        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        winsor_lo = np.percentile(X_train, 1.0, axis=0)
        winsor_hi = np.percentile(X_train, 99.0, axis=0)
        X_train_w = np.clip(X_train, winsor_lo, winsor_hi)
        X_test_w = np.clip(X_test, winsor_lo, winsor_hi)

        scaler = RobustScaler()
        X_train_s = scaler.fit_transform(X_train_w)
        X_test_s = scaler.transform(X_test_w)

        _hp = load_per_ticker_hp(ticker)
        gbm = GradientBoostingClassifier(
            n_estimators=_hp.get("n_estimators", 200),
            max_depth=_hp.get("max_depth", 3),
            learning_rate=_hp.get("learning_rate", 0.1),
            min_samples_split=_hp.get("min_samples_split", 2),
            min_samples_leaf=_hp.get("min_samples_leaf", 15),
            subsample=_hp.get("subsample", 1.0),
            random_state=42,
        )
        gbm.fit(X_train_s, y_train)

        train_probs = gbm.predict_proba(X_train_s)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(train_probs, y_train)

        try:
            auc = roc_auc_score(y_test, gbm.predict_proba(X_test_s)[:, 1])
        except ValueError:
            auc = float("nan")

        payload = {
            "gbm": gbm,
            "scaler": scaler,
            "calibrator": calibrator,
            "winsor_lo": winsor_lo,
            "winsor_hi": winsor_hi,
            "feature_cols": feature_cols,
            "horizon": horizon,
            "embargo": HORIZON_EMBARGO[horizon],
            "auc": auc,
        }
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(payload, path)
        print(f"  [{ticker}_{horizon}d] OK AUC={auc:.4f} train={len(X_train)} test={len(X_test)}",
              flush=True)
        return True

    except Exception as e:
        print(f"  [{ticker}_{horizon}d] FAILED: {e}", flush=True)
        return False


def load_horizon_model(ticker: str, horizon: int) -> Optional[dict]:
    if horizon == 5:
        return load_5d_model(ticker)
    path = _horizon_model_path(ticker, horizon)
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        print(f"  [{ticker}_{horizon}d] load failed: {e}", flush=True)
        return None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_horizon(ticker: str, horizon: int, df: pd.DataFrame) -> Optional[np.ndarray]:
    payload = load_horizon_model(ticker, horizon)
    if payload is None:
        return None
    cols = payload["feature_cols"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [{ticker}_{horizon}d] missing features: {missing[:3]}", flush=True)
        return None
    X = df[cols].values.astype(np.float64)
    X = np.clip(X, payload["winsor_lo"], payload["winsor_hi"])
    X = payload["scaler"].transform(X)
    raw = payload["gbm"].predict_proba(X)[:, 1]
    return payload["calibrator"].predict(raw).astype(np.float64)


def _score_20d_ensemble(ticker: str, df: pd.DataFrame) -> Optional[np.ndarray]:
    """Production 20d ensemble (preferred over our trained 20d single-GBM)."""
    model_path = MODELS_DIR / ticker.replace("^", "IDX_") / "ensemble"
    if not model_path.exists():
        return None
    try:
        ens = load_ensemble(path=str(model_path))
    except Exception as e:
        print(f"  [{ticker}] 20d ensemble load failed: {e}", flush=True)
        return None
    cols = ens.feature_columns
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [{ticker}] 20d ensemble missing features: {missing[:3]}", flush=True)
        return None
    return predict_ensemble(ens, df).astype(np.float64)


# ---------------------------------------------------------------------------
# Per-ticker evaluation
# ---------------------------------------------------------------------------

def evaluate_ticker(ticker: str) -> Optional[dict]:
    ws, we = WINDOW_W6
    fetch_start = _warmup_start(ws)
    try:
        feat = build_feature_matrix(
            ticker, fetch_start, we, use_cache=True,
            horizon=FORWARD_HORIZON_20D,
        )
    except Exception as e:
        print(f"  [{ticker}] feature build failed: {e}", flush=True)
        return None

    feat = feat[feat.index >= pd.Timestamp(ws)]
    if len(feat) > FORWARD_HORIZON_20D:
        feat = feat.iloc[:-FORWARD_HORIZON_20D]
    if len(feat) < 100:
        print(f"  [{ticker}] too few rows ({len(feat)})", flush=True)
        return None

    # Score all 4 horizons
    probs = {}
    for h in HORIZONS:
        if h == 20:
            probs[h] = _score_20d_ensemble(ticker, feat)
        else:
            probs[h] = _score_horizon(ticker, h, feat)
        if probs[h] is None:
            print(f"  [{ticker}] missing horizon {h}d — skip ticker", flush=True)
            return None

    # Length align
    n = min(len(feat), *(len(p) for p in probs.values()))
    feat = feat.iloc[-n:]
    for h in HORIZONS:
        probs[h] = probs[h][-n:]

    y = feat["Target"].to_numpy(dtype=np.float64)
    if len(np.unique(y)) < 2:
        print(f"  [{ticker}] degenerate y", flush=True)
        return None

    p3, p5, p10, p20 = probs[3], probs[5], probs[10], probs[20]

    # Meta features
    stacked = np.column_stack([p3, p5, p10, p20])
    agree_55 = (stacked >= 0.55).sum(axis=1).astype(np.float64)
    spread = stacked.max(axis=1) - stacked.min(axis=1)
    mean_ = stacked.mean(axis=1)
    meta_X = np.column_stack([p3, p5, p10, p20, agree_55, spread, mean_])

    # OOF stacking
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=20)
    oof_meta = np.full(len(y), np.nan)
    oof_meta_2h = np.full(len(y), np.nan)  # exp99-style 5d+20d for direct comparison
    fold_coefs = []
    meta_X_2h = np.column_stack([
        p5, p20, p5 * p20, p5 - p20, np.abs(p5 - p20),
    ])
    for tr_idx, te_idx in tscv.split(meta_X):
        if len(tr_idx) < 40 or len(te_idx) < 5:
            continue
        if len(np.unique(y[tr_idx])) < 2:
            continue
        # 4-horizon
        sc = StandardScaler()
        Xtr = sc.fit_transform(meta_X[tr_idx])
        Xte = sc.transform(meta_X[te_idx])
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xtr, y[tr_idx])
        oof_meta[te_idx] = clf.predict_proba(Xte)[:, 1]
        fold_coefs.append(clf.coef_.flatten().tolist())
        # 2-horizon (exp99 replica)
        sc2 = StandardScaler()
        X2tr = sc2.fit_transform(meta_X_2h[tr_idx])
        X2te = sc2.transform(meta_X_2h[te_idx])
        clf2 = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf2.fit(X2tr, y[tr_idx])
        oof_meta_2h[te_idx] = clf2.predict_proba(X2te)[:, 1]

    valid = ~np.isnan(oof_meta)
    if valid.sum() < 50:
        return None

    naive_blend = (p3 + p5 + p10 + p20) / 4.0

    p3_v, p5_v, p10_v, p20_v = p3[valid], p5[valid], p10[valid], p20[valid]
    blend_v = naive_blend[valid]
    meta_v = oof_meta[valid]
    meta_2h_v = oof_meta_2h[valid]
    y_v = y[valid]

    def _hit(prob: np.ndarray):
        sel = prob >= THRESHOLD_BUY
        n = int(sel.sum())
        if n == 0:
            return None, 0
        return float(y_v[sel].mean()), n

    variants = {
        "p_3d_only": p3_v,
        "p_5d_only": p5_v,
        "p_10d_only": p10_v,
        "p_20d_only": p20_v,
        "naive_blend_4h": blend_v,
        "stacking_2h_exp99": meta_2h_v,
        "stacking_4h": meta_v,
    }
    buy_hits, auc = {}, {}
    for name, prob in variants.items():
        hit, nb = _hit(prob)
        buy_hits[name] = {"hit_55": hit, "n_buys": nb}
        try:
            auc[name] = round(float(roc_auc_score(y_v, prob)), 4)
        except Exception:
            auc[name] = None

    return {
        "ticker": ticker,
        "n_valid": int(valid.sum()),
        "base_rate": round(float(y_v.mean()), 4),
        "horizon_means": {h: round(float(probs[h][valid].mean()), 4) for h in HORIZONS},
        "meta_coefs_per_fold": fold_coefs,
        "buy_hits": buy_hits,
        "auc": auc,
        "preds": {  # in-memory only
            "p_3d": p3_v, "p_5d": p5_v, "p_10d": p10_v, "p_20d": p20_v,
            "naive_blend": blend_v,
            "stacking_2h": meta_2h_v,
            "stacking_4h": meta_v,
            "y": y_v,
        },
    }


def pooled_compare(results: list[dict]) -> dict:
    keys = ["p_3d", "p_5d", "p_10d", "p_20d", "naive_blend",
            "stacking_2h", "stacking_4h", "y"]
    pool = {k: [] for k in keys}
    for r in results:
        for k in keys:
            pool[k].append(r["preds"][k])
    pooled = {k: np.concatenate(v) for k, v in pool.items()}

    def _hit(prob):
        sel = prob >= THRESHOLD_BUY
        n = int(sel.sum())
        if n == 0:
            return None, 0
        return float(pooled["y"][sel].mean()), n

    summary = {
        "n_pooled": int(len(pooled["y"])),
        "base_rate": round(float(pooled["y"].mean()), 4),
        "variants": {},
    }
    name_to_key = [
        ("p_3d_only", "p_3d"),
        ("p_5d_only", "p_5d"),
        ("p_10d_only", "p_10d"),
        ("p_20d_only", "p_20d"),
        ("naive_blend_4h", "naive_blend"),
        ("stacking_2h_exp99", "stacking_2h"),
        ("stacking_4h", "stacking_4h"),
    ]
    for name, key in name_to_key:
        hit, n = _hit(pooled[key])
        try:
            auc = float(roc_auc_score(pooled["y"], pooled[key]))
        except Exception:
            auc = None
        summary["variants"][name] = {
            "hit_55": round(hit, 4) if hit is not None else None,
            "n_buys": n,
            "auc": round(auc, 4) if auc is not None else None,
        }
    return summary


def verdict_for(pooled: dict) -> tuple[str, dict]:
    v = pooled["variants"]
    p20 = v["p_20d_only"]["hit_55"] or 0.0
    s2 = v["stacking_2h_exp99"]["hit_55"] or 0.0
    s4 = v["stacking_4h"]["hit_55"] or 0.0
    d_vs_20 = (s4 - p20) * 100.0
    d_vs_2h = (s4 - s2) * 100.0
    if s4 > s2 + 0.01:  # > exp99 by >1pp
        verdict = "SHIP"
    elif abs(d_vs_2h) <= 1.0:
        verdict = "NO-SHIP (simpler 2-horizon stack already captures gain)"
    else:
        verdict = "NO-SHIP"
    return verdict, {
        "p_20d_only_hit_55": p20,
        "stacking_2h_hit_55": s2,
        "stacking_4h_hit_55": s4,
        "delta_4h_vs_20d_pp": round(d_vs_20, 2),
        "delta_4h_vs_2h_pp": round(d_vs_2h, 2),
    }


def write_findings(per_ticker, pooled, verdict, vinfo, train_summary) -> Path:
    lines = [
        "# exp101 — 4-horizon (3d/5d/10d/20d) ML stacking on full watchlist",
        "",
        f"**VERDICT: {verdict}**",
        f"- Pooled 4-horizon stack BUY@0.55 = {vinfo['stacking_4h_hit_55']:.4f}",
        f"- exp99 2-horizon (5d+20d) replica = {vinfo['stacking_2h_hit_55']:.4f} (delta {vinfo['delta_4h_vs_2h_pp']:+.2f}pp)",
        f"- 20d-only baseline = {vinfo['p_20d_only_hit_55']:.4f} (delta {vinfo['delta_4h_vs_20d_pp']:+.2f}pp)",
        "",
        "## Setup",
        "",
        f"- Window: W6 (2022-04-01 → 2025-04-01)",
        f"- Tickers attempted: {train_summary['attempted']}; usable in eval: {train_summary['evaluated']}",
        f"- New per-ticker models trained: 3d={train_summary['new_3d']}, 10d={train_summary['new_10d']}, 5d={train_summary['new_5d']}",
        f"- Base models: production 20d ensemble + per-ticker 3d/5d/10d GBMs (RobustScaler + isotonic)",
        f"- Meta features: {META_FEATURE_NAMES}",
        f"- Meta model: LogisticRegression(L2, C=1.0), StandardScaler",
        f"- OOF: PurgedTimeSeriesSplit(n_splits=5, embargo=20)",
        f"- Target: 20d Sharpe > 252d rolling median (production label)",
        f"- BUY threshold: {THRESHOLD_BUY}",
        "",
        "## Leakage caveat (same as exp99)",
        "",
        "Per-ticker base models are trained on full history overlapping W6.",
        "Absolute hit rates are inflated by the same amount across variants;",
        "the *relative* comparison (4-horizon vs 2-horizon vs 20d-only) is what",
        "this experiment trusts.",
        "",
        "## Pooled results",
        "",
        f"- n pooled rows: {pooled['n_pooled']}",
        f"- base rate: {pooled['base_rate']:.4f}",
        "",
        "| Variant | BUY@0.55 hit | n buys | AUC |",
        "|---|---|---|---|",
    ]
    for name, info in pooled["variants"].items():
        hit = f"{info['hit_55']:.4f}" if info["hit_55"] is not None else "—"
        auc = f"{info['auc']:.4f}" if info["auc"] is not None else "—"
        lines.append(f"| {name} | {hit} | {info['n_buys']} | {auc} |")

    lines += [
        "",
        "## Per-ticker BUY@0.55 hit (n)",
        "",
        "| Ticker | n | base | p20d | p10d | p5d | p3d | blend | stack_2h | stack_4h |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in per_ticker:
        h = r["buy_hits"]
        def fmt(k):
            v = h[k]["hit_55"]
            n = h[k]["n_buys"]
            return f"{v:.3f} ({n})" if v is not None else f"— ({n})"
        lines.append(
            f"| {r['ticker']} | {r['n_valid']} | {r['base_rate']:.3f} | "
            f"{fmt('p_20d_only')} | {fmt('p_10d_only')} | {fmt('p_5d_only')} | {fmt('p_3d_only')} | "
            f"{fmt('naive_blend_4h')} | {fmt('stacking_2h_exp99')} | {fmt('stacking_4h')} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
    ]
    if verdict == "SHIP":
        lines.append(
            f"4-horizon stack beats exp99's 2-horizon stack by {vinfo['delta_4h_vs_2h_pp']:+.2f}pp "
            f"(over 20d-only: {vinfo['delta_4h_vs_20d_pp']:+.2f}pp). Adding 3d and 10d models "
            "supplies marginal signal the LogReg meta layer can extract. Recommend promoting "
            "stack_4h as the BUY confidence prob, with the meta model retrained periodically."
        )
    elif "simpler" in verdict:
        lines.append(
            f"4-horizon stack ({vinfo['stacking_4h_hit_55']:.4f}) is within 1pp of the simpler "
            f"2-horizon exp99 stack ({vinfo['stacking_2h_hit_55']:.4f}). Adding 3d and 10d models "
            "does not provide marginal lift. Ship the simpler 2-horizon stack (exp99) and keep "
            "3d/10d models only as informational. Aligns with exp53/exp61/exp62 finding that "
            "OHLCV-only features have a ~58.9% ceiling for the 20d Sharpe target."
        )
    else:
        lines.append(
            f"4-horizon stack underperforms simpler variants (delta vs 2h "
            f"{vinfo['delta_4h_vs_2h_pp']:+.2f}pp). Extra horizons added noise more than signal. "
            "Keep exp99's 2-horizon stacking, do not promote 4-horizon."
        )

    path = OUT_DIR / "exp101_findings.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _list_universe_tickers() -> list[str]:
    out = []
    for d in sorted(MODELS_DIR.iterdir()):
        if d.is_dir() and (d / "ensemble").exists():
            out.append(d.name)
    return out


def main() -> int:
    tickers = _list_universe_tickers()
    print(f"\n=== exp101: {len(tickers)} tickers with 20d ensembles ===", flush=True)

    train_start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    train_end = datetime.today().strftime("%Y-%m-%d")
    print(f"Training window: {train_start} → {train_end}\n", flush=True)

    summary = {"attempted": len(tickers), "new_5d": 0, "new_3d": 0, "new_10d": 0}

    print("--- Phase 1: train 5d (catch-up for tickers missing it) ---", flush=True)
    for t in tickers:
        if not (MODELS_DIR / f"{t}_5d.joblib").exists():
            print(f"  [5d] training {t}", flush=True)
            ok = train_5d_model(t, train_start, train_end)
            if ok:
                summary["new_5d"] += 1

    print("\n--- Phase 2: train 3d ---", flush=True)
    for t in tickers:
        if train_horizon_model(t, 3, train_start, train_end):
            if not (MODELS_DIR / f"{t}_3d.joblib").exists():
                pass  # already counted above (path check inside)
        # crude: count new files by snapshot
    # recount
    summary["new_3d"] = sum(1 for t in tickers if (MODELS_DIR / f"{t}_3d.joblib").exists())

    print("\n--- Phase 3: train 10d ---", flush=True)
    for t in tickers:
        train_horizon_model(t, 10, train_start, train_end)
    summary["new_10d"] = sum(1 for t in tickers if (MODELS_DIR / f"{t}_10d.joblib").exists())

    print("\n--- Phase 4: stacking eval on W6 ---", flush=True)
    per_ticker = []
    for t in tickers:
        print(f"[{t}]", flush=True)
        r = evaluate_ticker(t)
        if r is not None:
            per_ticker.append(r)

    summary["evaluated"] = len(per_ticker)
    if not per_ticker:
        print("No tickers evaluated.", flush=True)
        return 1

    pooled = pooled_compare(per_ticker)
    verdict, vinfo = verdict_for(pooled)

    print("\n" + "=" * 60, flush=True)
    print(f"POOLED W6 — n={pooled['n_pooled']} base={pooled['base_rate']:.4f}", flush=True)
    for name, info in pooled["variants"].items():
        h = info["hit_55"]
        h_str = f"{h:.4f}" if h is not None else "—"
        print(f"  {name:22s}: BUY@0.55={h_str} (n={info['n_buys']}) AUC={info['auc']}", flush=True)
    print(f"\nVERDICT: {verdict}", flush=True)
    print(f"  4h stack = {vinfo['stacking_4h_hit_55']:.4f}", flush=True)
    print(f"  2h stack = {vinfo['stacking_2h_hit_55']:.4f} (delta {vinfo['delta_4h_vs_2h_pp']:+.2f}pp)", flush=True)
    print(f"  20d only = {vinfo['p_20d_only_hit_55']:.4f} (delta {vinfo['delta_4h_vs_20d_pp']:+.2f}pp)", flush=True)
    print("=" * 60, flush=True)

    json_safe = [{k: v for k, v in r.items() if k != "preds"} for r in per_ticker]
    out = {
        "experiment": "exp101",
        "verdict": verdict,
        "verdict_info": vinfo,
        "window": "W6",
        "tickers_evaluated": [r["ticker"] for r in per_ticker],
        "buy_threshold": THRESHOLD_BUY,
        "meta_features": META_FEATURE_NAMES,
        "train_summary": summary,
        "pooled": pooled,
        "per_ticker": json_safe,
    }
    json_path = OUT_DIR / "exp101_results.json"
    json_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    md_path = write_findings(per_ticker, pooled, verdict, vinfo, summary)
    print(f"\nWrote {json_path}", flush=True)
    print(f"Wrote {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
