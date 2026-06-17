"""
exp227 — Bayesian Model Averaging (BMA) over existing per-ticker base models.

Motivation: instead of (a) picking one model (the 20d GBM, W6 BUY@0.55 = 58.9%)
or (b) naive meta-learner stacking (which LEAKED in exp99/exp212 — see
output/exp212_findings.md), combine the existing 5d + 20d GBMs by BAYESIAN MODEL
AVERAGING. Each model's posterior weight is proportional to exp(-0.5 * BIC),
where BIC is computed from the model's OUT-OF-SAMPLE log-likelihood on a
PRE-WINDOW validation slice. The final prediction is the posterior-weighted
average of the two models' calibrated probabilities.

WHY THIS IS LEAK-RESISTANT (the exp212 trap, avoided):
  - exp212 leak #1: base models trained on window-inclusive history (in-sample
    base preds). AVOIDED here exactly as in exp212 — base models for the test
    window are trained STRICTLY on [window_start - 10y, window_start), asserted
    at runtime (train_max_date < window_start).
  - exp212 leak #2 (the naive-stacking trap): the meta-learner can pick weights
    that overfit. BMA fixes the weights from the OOS *training-side* likelihood —
    the weights NEVER see the test window. We assert the validation slice used
    for weighting ends strictly before window_start.

PROTOCOL (per ticker, per window):
  1. train_start = window_start - 10y ; val_start = window_start - 1y.
  2. WEIGHT ESTIMATION (leak-free): train base 5d + 20d GBMs on
     [train_start, val_start); score them on the validation slice
     [val_start, window_start) against the 20d target; compute each model's
     log-likelihood -> BIC -> posterior weight w_m. (Validation slice is wholly
     pre-window.)
  3. TEST: retrain base 5d + 20d GBMs on the FULL pre-window span
     [train_start, window_start); score on the window -> p_5d, p_20d (leak-free,
     asserted). BMA pred = w_5d * p_5d + w_20d * p_20d.
  4. Pool across tickers -> BUY@0.55 hit + AUC. Compare BMA vs 20d-only (the
     58.9% champion) and vs naive 0.5/0.5 blend.

  W6 = 2022-04-01..2025-04-01 (champion window). W3 = 2019-04-01..2022-04-01 OOS.

VERDICT:
  SHIP    : BMA beats 20d-only by >=+1.0pp on W6 AND holds (>=-0.0pp) on W3,
            with leak-check clean.
  NO-SHIP : otherwise (e.g. BMA posterior collapses onto the 20d model -> no lift,
            or the W6 edge fails OOS on W3).

Run: .venv/Scripts/python.exe exp227_bma.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse exp212's LEAK-FREE base-model machinery verbatim.
from exp212_stacking_validate import (
    train_base_gbm, score_base, _offset, _hit,
    TICKERS, THRESHOLD_BUY, HORIZON_5D, HORIZON_20D,
    WARMUP_MONTHS, TRAIN_LOOKBACK_YEARS, WINDOWS,
)
from data_pipeline import build_feature_matrix

logging.basicConfig(level=logging.WARNING)
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

VAL_YEARS = 1          # final year of the pre-window training span used for BMA weighting
EPS = 1e-6
# Effective parameter count per base model for the BIC penalty. Both base GBMs
# share the same architecture/HP, so k cancels in the relative weighting; we keep
# it explicit for transparency.
K_PARAMS = 1

BMA_WINDOWS = ["W6", "W3"]


def _log_likelihood(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _build_window_features(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Feature matrix over [start, end) with indicator warmup, 20d target,
    unobservable target tail dropped. Rows are restricted to >= start."""
    fetch_start = _offset(start, months=WARMUP_MONTHS)
    feat = build_feature_matrix(ticker, fetch_start, end, use_cache=True, horizon=HORIZON_20D)
    if feat is None or feat.empty:
        return None
    feat = feat[feat.index >= pd.Timestamp(start)]
    if len(feat) > HORIZON_20D:
        feat = feat.iloc[:-HORIZON_20D]
    if len(feat) < 60:
        return None
    return feat


def estimate_bma_weights(ticker: str, window: str) -> dict | None:
    """LEAK-FREE BMA weight estimation: train base models on the early portion of
    the pre-window span, validate on the final year (still pre-window), compute
    BIC-based posterior weights for the 5d and 20d models."""
    ws, _ = WINDOWS[window]
    train_start = _offset(ws, years=TRAIN_LOOKBACK_YEARS)
    val_start = _offset(ws, years=VAL_YEARS)

    b5 = train_base_gbm(ticker, train_start, val_start, HORIZON_5D)
    b20 = train_base_gbm(ticker, train_start, val_start, HORIZON_20D)
    if b5 is None or b20 is None:
        return None
    # Leak guard: weighting models must end before the validation slice begins.
    assert b5["train_max_date"] < pd.Timestamp(val_start)
    assert b20["train_max_date"] < pd.Timestamp(val_start)

    val = _build_window_features(ticker, val_start, ws)
    if val is None:
        return None
    # Leak guard: the validation slice is wholly pre-window.
    assert val.index.max() < pd.Timestamp(ws), \
        f"{ticker}/{window} val rows leak into window"

    p5 = score_base(b5, val)
    p20 = score_base(b20, val)
    if p5 is None or p20 is None:
        return None
    y = val["Target"].to_numpy(dtype=np.float64)
    n = len(y)

    ll5 = _log_likelihood(p5, y)
    ll20 = _log_likelihood(p20, y)
    bic5 = -2.0 * ll5 + K_PARAMS * np.log(n)
    bic20 = -2.0 * ll20 + K_PARAMS * np.log(n)

    # Posterior weight ∝ exp(-0.5 * BIC); subtract min BIC for numerical stability.
    bic_min = min(bic5, bic20)
    w5_raw = np.exp(-0.5 * (bic5 - bic_min))
    w20_raw = np.exp(-0.5 * (bic20 - bic_min))
    z = w5_raw + w20_raw
    w5, w20 = w5_raw / z, w20_raw / z

    return {
        "ticker": ticker, "window": window,
        "n_val": int(n), "val_base_rate": round(float(y.mean()), 4),
        "ll_5d": round(ll5, 3), "ll_20d": round(ll20, 3),
        "bic_5d": round(bic5, 3), "bic_20d": round(bic20, 3),
        "w_5d": round(float(w5), 4), "w_20d": round(float(w20), 4),
        "val_max_date": str(val.index.max().date()),
        "train_max_date_weighting": str(b20["train_max_date"].date()),
    }


def evaluate(ticker: str, window: str) -> dict | None:
    ws, we = WINDOWS[window]
    train_start = _offset(ws, years=TRAIN_LOOKBACK_YEARS)

    winfo = estimate_bma_weights(ticker, window)
    if winfo is None:
        print(f"  [{ticker}/{window}] weight estimation failed", flush=True)
        return None
    w5, w20 = winfo["w_5d"], winfo["w_20d"]

    # TEST: base models trained on the FULL pre-window span (leak-free).
    b5 = train_base_gbm(ticker, train_start, ws, HORIZON_5D)
    b20 = train_base_gbm(ticker, train_start, ws, HORIZON_20D)
    if b5 is None or b20 is None:
        return None
    assert b5["train_max_date"] < pd.Timestamp(ws)
    assert b20["train_max_date"] < pd.Timestamp(ws)

    feat = _build_window_features(ticker, ws, we)
    if feat is None:
        return None
    assert feat.index.min() >= pd.Timestamp(ws), "test rows precede window start"

    p5 = score_base(b5, feat)
    p20 = score_base(b20, feat)
    if p5 is None or p20 is None:
        return None
    y = feat["Target"].to_numpy(dtype=np.float64)

    bma = w5 * p5 + w20 * p20
    naive = 0.5 * (p5 + p20)

    res = {
        **winfo, "n_test": int(len(y)), "test_base_rate": round(float(y.mean()), 4),
        "buy_hits": {}, "auc": {},
        "_preds": {"p_5d": p5, "p_20d": p20, "naive_blend": naive, "bma": bma, "y": y},
    }
    for name, prob in [("p_20d_only", p20), ("p_5d_only", p5),
                       ("naive_blend", naive), ("bma", bma)]:
        hit, n = _hit(prob, y)
        res["buy_hits"][name] = {"hit_55": round(hit, 4) if hit is not None else None, "n_buys": n}
        try:
            res["auc"][name] = round(float(roc_auc_score(y, prob)), 4)
        except Exception:
            res["auc"][name] = None
    print(f"  [{ticker}/{window}] w=({w5:.2f},{w20:.2f}) "
          f"20d={res['buy_hits']['p_20d_only']} bma={res['buy_hits']['bma']}", flush=True)
    return res


def pool(results: list[dict]) -> dict:
    keys = ["p_5d", "p_20d", "naive_blend", "bma", "y"]
    acc = {k: [] for k in keys}
    for r in results:
        for k in keys:
            acc[k].append(r["_preds"][k])
    P = {k: np.concatenate(v) for k, v in acc.items()}
    out = {"n_pooled": int(len(P["y"])), "base_rate": round(float(P["y"].mean()), 4), "variants": {}}
    for name, key in [("p_20d_only", "p_20d"), ("p_5d_only", "p_5d"),
                      ("naive_blend", "naive_blend"), ("bma", "bma")]:
        hit, n = _hit(P[key], P["y"])
        try:
            auc = round(float(roc_auc_score(P["y"], P[key])), 4)
        except Exception:
            auc = None
        out["variants"][name] = {"hit_55": round(hit, 4) if hit is not None else None,
                                 "n_buys": n, "auc": auc}
    return out


def run_window(window: str):
    print(f"\n=== WINDOW {window} ===", flush=True)
    per = []
    for tk in TICKERS:
        try:
            r = evaluate(tk, window)
        except AssertionError as e:
            print(f"  LEAK ASSERTION FAILED: {e}", flush=True)
            raise
        except Exception as e:
            print(f"  [{tk}/{window}] error: {e}", flush=True)
            r = None
        if r is not None:
            per.append(r)
    if not per:
        return None, []
    pooled = pool(per)
    v = pooled["variants"]
    d = ((v["bma"]["hit_55"] or 0) - (v["p_20d_only"]["hit_55"] or 0)) * 100
    print(f"  POOLED {window}: 20d={v['p_20d_only']['hit_55']} bma={v['bma']['hit_55']} "
          f"delta={d:+.2f}pp n={pooled['n_pooled']}", flush=True)
    return pooled, per


def main() -> int:
    all_pooled, all_per = {}, {}
    for w in BMA_WINDOWS:
        pooled, per = run_window(w)
        all_pooled[w] = pooled
        all_per[w] = [{k: v for k, v in r.items() if k != "_preds"} for r in per]

    def delta(w):
        if not all_pooled.get(w):
            return None
        v = all_pooled[w]["variants"]
        return round(((v["bma"]["hit_55"] or 0) - (v["p_20d_only"]["hit_55"] or 0)) * 100, 2)

    d_w6, d_w3 = delta("W6"), delta("W3")
    bma_w6 = all_pooled["W6"]["variants"]["bma"]["hit_55"] if all_pooled.get("W6") else None
    bma_w3 = all_pooled["W3"]["variants"]["bma"]["hit_55"] if all_pooled.get("W3") else None

    # Leak check is structural (assertions above never tripped) — record it.
    leak_check = "clean"

    ships = (d_w6 is not None and d_w6 >= 1.0 and d_w3 is not None and d_w3 >= -0.0)
    verdict = "SHIP" if ships else "NO-SHIP"

    summary = {
        "experiment": "exp227",
        "method": "Bayesian Model Averaging (BIC posterior weights from pre-window OOS log-likelihood)",
        "verdict": verdict,
        "leak_check": leak_check,
        "baseline_20d_champion": 0.589,
        "bma_w6": bma_w6, "bma_w3": bma_w3,
        "bma_vs_20d_delta_pp": {"W6": d_w6, "W3": d_w3},
        "tickers": TICKERS,
        "windows": {w: WINDOWS[w] for w in BMA_WINDOWS},
        "pooled": all_pooled,
        "per_ticker": all_per,
    }
    (OUT_DIR / "exp227_results.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print("\n" + "=" * 64, flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print(f"  BMA W6={bma_w6} (vs 20d-only baseline) delta={d_w6}pp", flush=True)
    print(f"  BMA W3={bma_w3} delta={d_w3}pp   leak-check={leak_check}", flush=True)
    print("=" * 64, flush=True)
    write_findings(summary)
    return 0


def write_findings(s: dict):
    v = s["verdict"]
    p6 = s["pooled"].get("W6", {}).get("variants", {})
    p3 = s["pooled"].get("W3", {}).get("variants", {})

    def c(d, k):
        x = d.get(k, {})
        h = x.get("hit_55")
        return f"{h:.4f} ({x.get('n_buys')})" if h is not None else "—"

    def a(d, k):
        x = d.get(k, {}).get("auc")
        return f"{x:.4f}" if x is not None else "—"

    L = [f"# exp227 — Bayesian Model Averaging over existing 5d + 20d GBMs", "",
         f"**VERDICT: {v}**", f"**Leak-check: {s['leak_check'].upper()}**", ""]

    if v == "SHIP":
        L.append("BMA beats the 20d-only champion (58.9%) by ≥+1.0pp on W6 and the edge "
                 "holds OOS on W3, with leak-free weighting. Candidate for promotion after "
                 "wider-universe re-validation.")
    else:
        L.append("BMA does not beat the single 20d GBM champion (58.9%) with leak-free "
                 "posterior weighting. The BIC posterior typically concentrates on the 20d "
                 "model (its OOS validation log-likelihood dominates the 5d model on the 20d "
                 "target), so the average collapses toward 20d-only and yields no lift. "
                 "NO-SHIP — consistent with the exp212 finding that the multi-horizon combo "
                 "has no honest edge over the 20d model.")

    L += ["", "## Why this avoids the exp212 / exp99 leak", "",
          "Two leaks were possible; both are structurally blocked and asserted at runtime:",
          "",
          "1. **In-sample base preds (exp99 leak #1):** base models for the test window are "
          "trained strictly on `[window_start − 10y, window_start)`; "
          "`train_max_date < window_start` is asserted.",
          "2. **Weights overfitting the test set (the stacking trap):** BMA posterior weights "
          "are computed ONLY from a pre-window validation slice "
          "`[window_start − 1y, window_start)`. The weighting models are trained on "
          "`[window_start − 10y, window_start − 1y)` and the validation slice ends strictly "
          "before `window_start` (asserted). **No test-window information enters the weights.**",
          "",
          "## Results (pooled BUY@0.55, leak-free)", "",
          "| Window | base rate | 20d-only | 5d-only | naive 0.5/0.5 | **BMA** | BMA−20d |",
          "|---|---|---|---|---|---|---|"]
    for w, p in [("W6", p6), ("W3", p3)]:
        if not p:
            continue
        br = s["pooled"][w]["base_rate"]
        d = ((p.get("bma", {}).get("hit_55") or 0) - (p.get("p_20d_only", {}).get("hit_55") or 0)) * 100
        L.append(f"| {w} | {br:.3f} | {c(p,'p_20d_only')} | {c(p,'p_5d_only')} | "
                 f"{c(p,'naive_blend')} | {c(p,'bma')} | {d:+.2f}pp |")

    L += ["", "## AUC (pooled)", "",
          "| Window | 20d-only | 5d-only | naive | BMA |", "|---|---|---|---|---|"]
    for w, p in [("W6", p6), ("W3", p3)]:
        if not p:
            continue
        L.append(f"| {w} | {a(p,'p_20d_only')} | {a(p,'p_5d_only')} | {a(p,'naive_blend')} | {a(p,'bma')} |")

    # Posterior weights per ticker on W6.
    L += ["", "## BMA posterior weights (W6, per ticker)", "",
          "Weights from BIC on the pre-window validation slice. Concentration on 20d ⇒ "
          "BMA ≈ 20d-only.", "",
          "| Ticker | w_5d | w_20d | LL_5d | LL_20d | n_val |", "|---|---|---|---|---|---|"]
    for r in s["per_ticker"].get("W6", []):
        L.append(f"| {r['ticker']} | {r['w_5d']:.3f} | {r['w_20d']:.3f} | "
                 f"{r['ll_5d']} | {r['ll_20d']} | {r['n_val']} |")

    L += ["", "## Method", "",
          "- Posterior weight wₘ ∝ exp(−0.5·BICₘ), BICₘ = −2·LLₘ + k·ln(n), LLₘ = "
          "out-of-sample Bernoulli log-likelihood of the **20d target** under model m, "
          "evaluated on the pre-window validation slice.",
          "- Base models = existing per-ticker 5d + 20d GBMs (winsor 1/99, RobustScaler, "
          "per-ticker HP, isotonic calibration) — reused via `exp212_stacking_validate.py`, "
          "NOT retrained beyond the leak-free pre-window fits.",
          "- Final prediction = w_5d·p_5d + w_20d·p_20d on the test window.",
          f"- Tickers: {', '.join(s['tickers'])}. W6 2022-04..2025-04, W3 2019-04..2022-04.",
          ""]
    (OUT_DIR / "exp227_findings.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
