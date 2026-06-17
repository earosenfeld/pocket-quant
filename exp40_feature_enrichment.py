"""
exp40 — Feature enrichment: do 13F / Form 4 signal layers lift ML AUC?

Hypothesis: the per-ticker ML model uses only price/technical features and
scores ~0.5 AUC on the BUY path (47.7% live hit rate). Feeding proven-IC
signals (inst_score, form4_score) as ML features may let it learn non-linear
combinations and lift AUC.

Method: for a sample of W6 tickers, build the feature matrix with and without
``enable_signal_features``, then compare mean PurgedTimeSeriesSplit CV ROC-AUC
using a fast GradientBoosting model. Window W6 = 2022-04-01 .. 2025-04-01.

Note: strategy_backtest.py does NOT consume the trained ML model (it uses a
price-only ``_trailing_ml_proxy``). So BUY hit rate / Sharpe at the strategy
level are unaffected by ML feature enrichment by construction — the only valid
measurement of this change is the ML model's own ROC-AUC. See findings.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data_pipeline import build_feature_matrix, get_feature_columns
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"

W6_START, W6_END = "2022-04-01", "2025-04-01"
FETCH_START = "2021-06-01"  # warmup for SMA_200

# Tickers with coverage in the exp12 inst_score lookup cache.
TICKERS = ["INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "DIS", "BABA"]


def _load_inst_lookup() -> dict:
    p = OUT / "exp12_inst_score_lookup.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _load_form4_lookup() -> dict:
    try:
        from form4_signal import precompute_form4_lookup
        return precompute_form4_lookup(TICKERS, W6_START, W6_END)
    except Exception as e:  # pragma: no cover - network/cache dependent
        logging.warning("form4 lookup failed: %s", e)
        return {}


def _cv_auc(df) -> tuple[float, float]:
    """Return (mean CV ROC-AUC, mean precision at p>=0.55) for the matrix."""
    cols = [c for c in get_feature_columns(df) if not c.startswith("cluster")]
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    splitter = PurgedTimeSeriesSplit(n_splits=4, embargo=20)
    aucs, precs = [], []
    for tr, te in splitter.split(X):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = GradientBoostingClassifier(n_estimators=120, max_depth=3,
                                         random_state=42)
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], prob))
        buys = prob >= 0.55
        precs.append(float(y[te][buys].mean()) if buys.sum() else np.nan)
    return (float(np.mean(aucs)) if aucs else np.nan,
            float(np.nanmean(precs)) if precs else np.nan)


def main() -> None:
    inst_lookup = _load_inst_lookup()
    form4_lookup = _load_form4_lookup()
    print(f"inst_lookup entries: {len(inst_lookup)}  form4_lookup entries: {len(form4_lookup)}")

    rows = []
    for tk in TICKERS:
        try:
            base = build_feature_matrix(tk, FETCH_START, W6_END)
            base = base[base.index >= W6_START]
            enr = build_feature_matrix(
                tk, FETCH_START, W6_END,
                enable_signal_features=True,
                enrichment_lookups={"inst_lookup": inst_lookup,
                                    "form4_lookup": form4_lookup},
            )
            enr = enr[enr.index >= W6_START]
            if len(base) < 200:
                print(f"  {tk}: too few rows ({len(base)}) — skip")
                continue
            b_auc, b_prec = _cv_auc(base)
            e_auc, e_prec = _cv_auc(enr)
            rows.append({"ticker": tk, "n": len(base),
                         "base_auc": b_auc, "enr_auc": e_auc,
                         "base_prec": b_prec, "enr_prec": e_prec})
            print(f"  {tk}: AUC {b_auc:.4f} -> {e_auc:.4f}  "
                  f"(delta {e_auc - b_auc:+.4f})  "
                  f"buy-prec {b_prec:.3f} -> {e_prec:.3f}")
        except Exception as e:
            print(f"  {tk}: FAILED — {e}")

    if rows:
        d_auc = np.mean([r["enr_auc"] - r["base_auc"] for r in rows])
        d_prec = np.nanmean([r["enr_prec"] - r["base_prec"] for r in rows])
        b_auc = np.mean([r["base_auc"] for r in rows])
        e_auc = np.mean([r["enr_auc"] for r in rows])
        print(f"\nAGGREGATE ({len(rows)} tickers): "
              f"base AUC {b_auc:.4f} -> enriched {e_auc:.4f}  "
              f"(mean delta {d_auc:+.4f}, buy-prec delta {d_prec:+.4f})")
        result = {"window": "W6", "tickers": rows,
                  "mean_auc_delta": d_auc, "mean_buy_prec_delta": float(d_prec),
                  "base_auc": b_auc, "enriched_auc": e_auc}
        (OUT / "exp40_results.json").write_text(json.dumps(result, indent=2))
        print(f"\nwrote {OUT / 'exp40_results.json'}")


if __name__ == "__main__":
    main()
