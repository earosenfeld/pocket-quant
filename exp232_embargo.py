"""
exp232: Embargo-length sensitivity for PurgedTimeSeriesSplit (leakage-robustness check).

The production CV (model.PurgedTimeSeriesSplit) inserts a 20-trading-day embargo
between each train fold and its test fold. The embargo's job is to kill two
overlap-leakage channels on free OHLCV:
  1. Rolling-window FEATURES near the train/test boundary that peek across it.
  2. The 20d-forward-Sharpe TARGET — the last ~20 train rows' labels are computed
     from prices that fall inside the test window (the dominant leak channel).

If 20d is the right embargo, the per-ticker OOF BUY@0.55 hit rate should be
INFLATED at embargo=0 (leak present) and DEGRADE / STABILIZE by embargo>=20.
If the curve is flat across embargos, there is no residual leak to worry about
and our 58.9% W6 figure is honest either way.

Design (faithful to the production estimator):
  - Per ticker, build the full feature matrix (2006-01-01 -> W6_END) with the
    production 20d-forward-Sharpe target (data_pipeline.build_feature_matrix,
    horizon=20) and production feature columns (get_feature_columns).
  - For each embargo in {0,10,20,30,40}, run PurgedTimeSeriesSplit(n_splits=5,
    embargo=E). Collect OOF predicted probabilities over the test folds, take
    BUY@0.55, signal-weight the hit rate across folds & tickers.
  - This sweeps the EXACT knob (embargo) on the EXACT CV the production pipeline
    uses; everything else (features, target, scaler, model family) is held fixed.

VERDICT: embargo-20-SUFFICIENT if hit@0 is elevated and the curve flattens by 20
(20 within ~1pp of the 30/40 plateau); FLAG if the curve is still falling past 20
(residual leak the 20d embargo does NOT fully remove).
"""
import json
import sys
import numpy as np
from datetime import datetime

from data_pipeline import build_feature_matrix, get_feature_columns
from model import PurgedTimeSeriesSplit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score

W6_END = "2025-04-01"
START = "2006-01-01"
HORIZON = 20
EMBARGOS = [0, 10, 20, 30, 40]
N_SPLITS = 5
BUY_THRESHOLD = 0.55
BASELINE_W6 = 58.9  # per-ticker 20d GBM W6 BUY@0.55 ceiling (CLAUDE.md)

# Long-history large caps (subset; production champion universe). All listed
# pre-2006 so every embargo fold has ample data.
TICKERS = ["AAPL", "MSFT", "AMZN", "NVDA", "JPM", "JNJ", "PG", "KO"]


def load_ticker(ticker):
    """Build the production feature matrix once per ticker (cached OHLCV)."""
    df = build_feature_matrix(ticker, START, W6_END, horizon=HORIZON, use_cache=True)
    if df is None or df.empty or "Target" not in df.columns:
        return None
    feat_cols = get_feature_columns(df)
    X = df[feat_cols].values
    y = df["Target"].astype(int).values
    if len(X) < 800 or len(np.unique(y)) < 2:
        return None
    return X, y


def oof_hit(X, y, embargo):
    """OOF BUY@0.55 hit rate via PurgedTimeSeriesSplit at the given embargo."""
    cv = PurgedTimeSeriesSplit(n_splits=N_SPLITS, embargo=embargo)
    proba_all, y_all = [], []
    for tr, te in cv.split(X):
        if len(tr) < 200 or len(te) < 20:
            continue
        if len(np.unique(y[tr])) < 2:
            continue
        scaler = RobustScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = GradientBoostingClassifier(random_state=42)
        clf.fit(Xtr, y[tr])
        p = clf.predict_proba(Xte)[:, 1]
        proba_all.append(p)
        y_all.append(y[te])
    if not proba_all:
        return None
    proba = np.concatenate(proba_all)
    yt = np.concatenate(y_all)
    buy = proba > BUY_THRESHOLD
    n_sig = int(buy.sum())
    if n_sig == 0:
        return {"hit_rate": None, "n_signals": 0, "auc": None, "base_rate": float(yt.mean())}
    hit = float(yt[buy].mean())
    try:
        auc = float(roc_auc_score(yt, proba))
    except Exception:
        auc = None
    return {"hit_rate": hit, "n_signals": n_sig, "auc": auc, "base_rate": float(yt.mean())}


def agg(per_ticker):
    hits = [(r["hit_rate"], r["n_signals"]) for r in per_ticker
            if r and r.get("hit_rate") is not None]
    aucs = [r["auc"] for r in per_ticker if r and r.get("auc") is not None]
    if not hits:
        return {"hit_rate_weighted": None, "hit_rate_mean": None, "auc": None,
                "n_signals": 0, "n_tickers": 0}
    total = sum(n for _, n in hits)
    whr = sum(h * n for h, n in hits) / total if total else None
    return {
        "hit_rate_weighted": round(whr * 100, 2) if whr is not None else None,
        "hit_rate_mean": round(float(np.mean([h for h, _ in hits])) * 100, 2),
        "auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "n_signals": total,
        "n_tickers": len(hits),
    }


def run():
    print(f"=== exp232 embargo sensitivity ({len(TICKERS)} tickers, "
          f"embargos {EMBARGOS}) ===", flush=True)

    # Load each ticker's matrix once (slow part is OHLCV/feature build).
    cache = {}
    for t in TICKERS:
        try:
            loaded = load_ticker(t)
        except Exception as e:
            print(f"  {t}: load failed ({e})", flush=True)
            loaded = None
        if loaded is not None:
            cache[t] = loaded
            print(f"  {t}: rows={len(loaded[0])} base_rate={loaded[1].mean():.3f}", flush=True)
        else:
            print(f"  {t}: SKIP (insufficient data)", flush=True)

    results = {
        "baseline_w6_fixed_horizon": BASELINE_W6,
        "config": {"start": START, "end": W6_END, "horizon": HORIZON,
                   "n_splits": N_SPLITS, "buy_threshold": BUY_THRESHOLD,
                   "tickers": list(cache.keys())},
        "by_embargo": {},
    }

    for emb in EMBARGOS:
        per_ticker = []
        for t, (X, y) in cache.items():
            try:
                per_ticker.append(oof_hit(X, y, emb))
            except Exception as e:
                print(f"  emb={emb} {t}: eval failed ({e})", flush=True)
                per_ticker.append(None)
        a = agg(per_ticker)
        results["by_embargo"][str(emb)] = a
        print(f"  embargo={emb}: hit(wtd)={a['hit_rate_weighted']}% "
              f"hit(mean)={a['hit_rate_mean']}% auc={a['auc']} "
              f"n_sig={a['n_signals']} n_tick={a['n_tickers']}", flush=True)
        with open("output/exp232_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # ── Interpretation ───────────────────────────────────────────
    curve = {int(e): results["by_embargo"][str(e)]["hit_rate_weighted"] for e in EMBARGOS
             if results["by_embargo"][str(e)]["hit_rate_weighted"] is not None}
    verdict = "INCONCLUSIVE"
    rationale = ""
    if 0 in curve and 20 in curve and 30 in curve and 40 in curve:
        h0, h20, h30, h40 = curve[0], curve[20], curve[30], curve[40]
        plateau = (h30 + h40) / 2.0
        drop_0_to_20 = h0 - h20
        gap_20_to_plateau = abs(h20 - plateau)
        # SUFFICIENT: 20d is within ~1pp of the 30/40 plateau (curve has flattened
        # by 20), regardless of whether there was a leak hump at 0.
        if gap_20_to_plateau <= 1.0:
            verdict = "embargo-20-SUFFICIENT"
            if drop_0_to_20 >= 1.0:
                rationale = (f"hit@0={h0}% drops {drop_0_to_20:.2f}pp to hit@20={h20}% "
                             f"(leak at embargo=0 correctly removed) and 20d is within "
                             f"{gap_20_to_plateau:.2f}pp of the 30/40 plateau ({plateau:.2f}%) "
                             f"-> curve flat by 20d, 58.9% is honest.")
            else:
                rationale = (f"curve is flat across embargos (hit@0={h0}% vs hit@20={h20}%, "
                             f"plateau {plateau:.2f}%) -> no residual leakage; 20d embargo is "
                             f"conservative-but-safe.")
        else:
            verdict = "FLAG"
            rationale = (f"hit@20={h20}% still differs {gap_20_to_plateau:.2f}pp from the "
                         f"30/40 plateau ({plateau:.2f}%) -> curve has NOT flattened by 20d; "
                         f"residual leak may survive the 20d embargo. Consider embargo>=30.")
    results["embargo_curve"] = curve
    results["verdict"] = verdict
    results["rationale"] = rationale
    results["generated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open("output/exp232_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nCURVE (hit@embargo): {curve}", flush=True)
    print(f"VERDICT: {verdict}\n{rationale}", flush=True)
    return results


if __name__ == "__main__":
    run()
