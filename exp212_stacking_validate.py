"""
exp212 — Reproduce + rigorously OOS-validate the exp99 multi-horizon stacking
"breakthrough" (W6 BUY@0.55 = 73.6%).

THE exp99 LEAK (documented in its own caveat, never fixed): exp99 loaded base
5d + 20d models that production trains on FULL history — which fully overlaps the
W6 test window (2022-04..2025-04). So p_5d and p_20d fed to the meta-learner were
IN-SAMPLE base predictions. That alone inflates even the p_20d_only baseline to
72.1% vs the honest 58.9% OOF figure. The 73.6% headline is stacking on top of
leaked base preds — not a real edge.

exp212 protocol (LEAK-FREE):
  For each (ticker, window):
    1. Train base 5d GBM and 20d GBM STRICTLY on pre-window data
       [window_start - lookback, window_start). Same recipe as multi_horizon.py
       (winsor 1/99, RobustScaler, GBM w/ per-ticker HP, isotonic calib on train).
    2. Build feature matrix over the window (warmup only for indicator lookback);
       score both base models -> p_5d, p_20d. These are OOS: the base models
       never saw any row dated >= window_start (asserted at runtime).
    3. Meta features [p_5d, p_20d, p5*p20, p5-p20, |p5-p20|]; OOF meta-LogReg via
       PurgedTimeSeriesSplit(n_splits=5, embargo=20), scaler fit per train fold.
    4. Pool BUY@0.55 hit rate across tickers; compare 20d-only vs stacking.

  Windows:
    W6     2022-04-01 .. 2025-04-01  (reproduce exp99's window, honestly)
    W3     2019-04-01 .. 2022-04-01  (OOS #1)
    W_mid  2016-04-01 .. 2019-04-01  (OOS #2)

  Also runs a LEAK-REPRODUCTION control on W6: base models trained on the full
  window-inclusive history, to demonstrate the inflation exp99 suffered.

Verdict logic (stacking vs 20d-only, pooled, per window):
  SHIP    : honest absolute ~ baseline AND stacking beats 20d-only by >=+1.0pp on
            W6 AND holds (>=+1.0pp, or at least non-negative) on BOTH OOS windows.
  OVERFIT : clean (honest absolute, no leak) but does NOT hold OOS.
  LEAK    : the headline depends on look-ahead in base preds (control confirms it).

Run: .venv/Scripts/python.exe exp212_stacking_validate.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from data_pipeline import build_feature_matrix, get_feature_columns, load_per_ticker_hp
from model import PurgedTimeSeriesSplit

logging.basicConfig(level=logging.WARNING)
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

TICKERS = ["NVDA", "MSFT", "AMZN", "META", "JNJ"]  # same set as exp99
THRESHOLD_BUY = 0.55
HORIZON_5D = 5
HORIZON_20D = 20
EMBARGO_5D = 5
EMBARGO_20D = 20
WARMUP_MONTHS = 14        # for indicator lookback in the test feature matrix
TRAIN_LOOKBACK_YEARS = 10  # pre-window training span (adaptive to IPO)
META_FEATURE_NAMES = ["p_5d", "p_20d", "p_5d_x_p_20d", "p_5d_minus_p_20d", "abs_diff"]

WINDOWS = {
    "W6": ("2022-04-01", "2025-04-01"),
    "W3": ("2019-04-01", "2022-04-01"),
    "W_mid": ("2016-04-01", "2019-04-01"),
}


def _offset(date: str, months: int = 0, years: int = 0) -> str:
    ts = pd.Timestamp(date) - pd.DateOffset(months=months, years=years)
    return ts.strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- #
# Base model: train one GBM on a given (start,end) span; return a scorer.
# --------------------------------------------------------------------------- #
def train_base_gbm(ticker: str, train_start: str, train_end: str, horizon: int):
    """Train a single calibrated GBM on [train_start, train_end). Return payload
    dict (gbm, scaler, calibrator, winsor, feature_cols) or None."""
    df = build_feature_matrix(ticker, train_start, train_end, use_cache=True, horizon=horizon)
    if df.empty or len(df) < 150:
        return None
    feature_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
    X = df[feature_cols].values.astype(np.float64)
    y = df["Target"].values.astype(np.float64)
    if len(np.unique(y)) < 2:
        return None

    winsor_lo = np.percentile(X, 1.0, axis=0)
    winsor_hi = np.percentile(X, 99.0, axis=0)
    Xw = np.clip(X, winsor_lo, winsor_hi)
    scaler = RobustScaler()
    Xs = scaler.fit_transform(Xw)

    hp = load_per_ticker_hp(ticker)
    gbm = GradientBoostingClassifier(
        n_estimators=hp.get("n_estimators", 200),
        max_depth=hp.get("max_depth", 3),
        learning_rate=hp.get("learning_rate", 0.1),
        min_samples_split=hp.get("min_samples_split", 2),
        min_samples_leaf=hp.get("min_samples_leaf", 15),
        subsample=hp.get("subsample", 1.0),
        random_state=42,
    )
    gbm.fit(Xs, y)
    train_probs = gbm.predict_proba(Xs)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(train_probs, y)

    return {
        "gbm": gbm, "scaler": scaler, "calibrator": calibrator,
        "winsor_lo": winsor_lo, "winsor_hi": winsor_hi,
        "feature_cols": feature_cols,
        "train_max_date": df.index.max(),
        "n_train": len(df),
    }


def score_base(payload: dict, df: pd.DataFrame) -> np.ndarray | None:
    cols = payload["feature_cols"]
    if any(c not in df.columns for c in cols):
        return None
    X = df[cols].values.astype(np.float64)
    X = np.clip(X, payload["winsor_lo"], payload["winsor_hi"])
    X = payload["scaler"].transform(X)
    raw = payload["gbm"].predict_proba(X)[:, 1]
    return payload["calibrator"].predict(raw).astype(np.float64)


def _hit(prob, y, thr=THRESHOLD_BUY):
    sel = prob >= thr
    n = int(sel.sum())
    if n == 0:
        return None, 0
    return float(y[sel].mean()), n


# --------------------------------------------------------------------------- #
# Evaluate one ticker / window with leak-free base models.
# `leaky=True` reproduces the exp99 bug: base models trained on window-inclusive
# history (the test window leaks into training).
# --------------------------------------------------------------------------- #
def evaluate(ticker: str, window: str, leaky: bool = False) -> dict | None:
    ws, we = WINDOWS[window]
    train_start = _offset(ws, years=TRAIN_LOOKBACK_YEARS)

    if leaky:
        # exp99 bug: train base models over full window-inclusive history.
        b5 = train_base_gbm(ticker, train_start, we, HORIZON_5D)
        b20 = train_base_gbm(ticker, train_start, we, HORIZON_20D)
    else:
        # honest: train strictly before window_start.
        b5 = train_base_gbm(ticker, train_start, ws, HORIZON_5D)
        b20 = train_base_gbm(ticker, train_start, ws, HORIZON_20D)
    if b5 is None or b20 is None:
        print(f"  [{ticker}/{window}] base train failed", flush=True)
        return None

    # Test feature matrix: warmup for indicator lookback, then keep window rows.
    fetch_start = _offset(ws, months=WARMUP_MONTHS)
    feat = build_feature_matrix(ticker, fetch_start, we, use_cache=True, horizon=HORIZON_20D)
    feat = feat[feat.index >= pd.Timestamp(ws)]
    if len(feat) > HORIZON_20D:
        feat = feat.iloc[:-HORIZON_20D]  # drop unobservable target tail
    if len(feat) < 100:
        return None

    # LEAK ASSERTION: honest base models must not have trained on window rows.
    if not leaky:
        assert b5["train_max_date"] < pd.Timestamp(ws), \
            f"{ticker}/{window} 5d train_max {b5['train_max_date']} >= window start {ws}"
        assert b20["train_max_date"] < pd.Timestamp(ws), \
            f"{ticker}/{window} 20d train_max {b20['train_max_date']} >= window start {ws}"
        assert feat.index.min() >= pd.Timestamp(ws), "test rows precede window start"

    p_5d = score_base(b5, feat)
    p_20d = score_base(b20, feat)
    if p_5d is None or p_20d is None:
        return None
    y = feat["Target"].to_numpy(dtype=np.float64)

    meta_X = np.column_stack([p_5d, p_20d, p_5d * p_20d, p_5d - p_20d, np.abs(p_5d - p_20d)])

    # OOF meta-learner: purged TS-CV, scaler fit per training fold (no leak).
    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=EMBARGO_20D)
    oof_meta = np.full(len(y), np.nan)
    coefs = []
    for tr, te in tscv.split(meta_X):
        if len(tr) < 40 or len(te) < 5 or len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler()
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(meta_X[tr]), y[tr])
        oof_meta[te] = clf.predict_proba(sc.transform(meta_X[te]))[:, 1]
        coefs.append(clf.coef_.flatten().tolist())

    valid = ~np.isnan(oof_meta)
    if valid.sum() < 50:
        return None

    p5v, p20v, metav, yv = p_5d[valid], p_20d[valid], oof_meta[valid], y[valid]
    blendv = 0.5 * (p5v + p20v)

    res = {
        "ticker": ticker, "window": window, "leaky": leaky,
        "n_valid": int(valid.sum()), "base_rate": round(float(yv.mean()), 4),
        "n_train_5d": b5["n_train"], "n_train_20d": b20["n_train"],
        "train_max_5d": str(b5["train_max_date"].date()),
        "p_5d_mean": round(float(p5v.mean()), 4),
        "p_20d_mean": round(float(p20v.mean()), 4),
        "meta_coefs_per_fold": coefs,
        "buy_hits": {}, "auc": {},
        "_preds": {"p_5d": p5v, "p_20d": p20v, "naive_blend": blendv, "stacking": metav, "y": yv},
    }
    for name, prob in [("p_20d_only", p20v), ("p_5d_only", p5v),
                       ("naive_blend", blendv), ("stacking", metav)]:
        hit, n = _hit(prob, yv)
        res["buy_hits"][name] = {"hit_55": round(hit, 4) if hit is not None else None, "n_buys": n}
        try:
            res["auc"][name] = round(float(roc_auc_score(yv, prob)), 4)
        except Exception:
            res["auc"][name] = None
    print(f"  [{ticker}/{window}{'/LEAK' if leaky else ''}] n={res['n_valid']} "
          f"base={res['base_rate']:.3f} 20d={res['buy_hits']['p_20d_only']} "
          f"stack={res['buy_hits']['stacking']}", flush=True)
    return res


def pool(results: list[dict]) -> dict:
    keys = ["p_5d", "p_20d", "naive_blend", "stacking", "y"]
    acc = {k: [] for k in keys}
    for r in results:
        for k in keys:
            acc[k].append(r["_preds"][k])
    P = {k: np.concatenate(v) for k, v in acc.items()}
    out = {"n_pooled": int(len(P["y"])), "base_rate": round(float(P["y"].mean()), 4), "variants": {}}
    for name, key in [("p_20d_only", "p_20d"), ("p_5d_only", "p_5d"),
                      ("naive_blend", "naive_blend"), ("stacking", "stacking")]:
        hit, n = _hit(P[key], P["y"])
        try:
            auc = round(float(roc_auc_score(P["y"], P[key])), 4)
        except Exception:
            auc = None
        out["variants"][name] = {"hit_55": round(hit, 4) if hit is not None else None,
                                 "n_buys": n, "auc": auc}
    return out


def run_window(window: str, leaky: bool = False):
    print(f"\n=== WINDOW {window}{' (LEAK CONTROL)' if leaky else ''} ===", flush=True)
    per = []
    for tk in TICKERS:
        try:
            r = evaluate(tk, window, leaky=leaky)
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
    d = ((v["stacking"]["hit_55"] or 0) - (v["p_20d_only"]["hit_55"] or 0)) * 100
    print(f"  POOLED {window}: 20d={v['p_20d_only']['hit_55']} stack={v['stacking']['hit_55']} "
          f"delta={d:+.2f}pp n={pooled['n_pooled']}", flush=True)
    return pooled, per


def main() -> int:
    all_pooled = {}
    all_per = {}
    for w in ["W6", "W3", "W_mid"]:
        pooled, per = run_window(w, leaky=False)
        all_pooled[w] = pooled
        all_per[w] = [{k: v for k, v in r.items() if k != "_preds"} for r in per]

    # Leak-reproduction control on W6.
    leak_pooled, _ = run_window("W6", leaky=True)
    all_pooled["W6_LEAK_CONTROL"] = leak_pooled

    def delta(w):
        if not all_pooled.get(w):
            return None
        v = all_pooled[w]["variants"]
        return round(((v["stacking"]["hit_55"] or 0) - (v["p_20d_only"]["hit_55"] or 0)) * 100, 2)

    d_w6, d_w3, d_wmid = delta("W6"), delta("W3"), delta("W_mid")
    honest_w6_stack = all_pooled["W6"]["variants"]["stacking"]["hit_55"] if all_pooled.get("W6") else None
    leak_w6_stack = (all_pooled["W6_LEAK_CONTROL"]["variants"]["stacking"]["hit_55"]
                     if all_pooled.get("W6_LEAK_CONTROL") else None)

    # Verdict.
    leak_confirmed = (leak_w6_stack is not None and honest_w6_stack is not None
                      and (leak_w6_stack - honest_w6_stack) >= 0.05)  # >=5pp inflation
    holds_oos = (d_w6 is not None and d_w6 >= 1.0
                 and d_w3 is not None and d_w3 >= -0.0
                 and d_wmid is not None and d_wmid >= -0.0)
    if holds_oos:
        verdict = "SHIP"
    elif leak_confirmed and (honest_w6_stack is None or honest_w6_stack < 0.62):
        verdict = "LEAK"
    else:
        verdict = "OVERFIT"

    summary = {
        "experiment": "exp212",
        "verdict": verdict,
        "honest_deltas_pp": {"W6": d_w6, "W3": d_w3, "W_mid": d_wmid},
        "w6_stacking_honest": honest_w6_stack,
        "w6_stacking_leaked": leak_w6_stack,
        "leak_inflation_pp": (round((leak_w6_stack - honest_w6_stack) * 100, 2)
                              if (leak_w6_stack is not None and honest_w6_stack is not None) else None),
        "exp99_claimed_w6": 0.7364,
        "leak_confirmed": leak_confirmed,
        "tickers": TICKERS,
        "windows": WINDOWS,
        "pooled": all_pooled,
        "per_ticker": all_per,
    }
    (OUT_DIR / "exp212_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("\n" + "=" * 64, flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print(f"  honest W6 stacking = {honest_w6_stack}  (exp99 claimed 0.7364)", flush=True)
    print(f"  leaked W6 stacking = {leak_w6_stack}  inflation = {summary['leak_inflation_pp']}pp", flush=True)
    print(f"  stacking vs 20d-only delta: W6={d_w6} W3={d_w3} W_mid={d_wmid}", flush=True)
    print("=" * 64, flush=True)
    write_findings(summary)
    return 0


def write_findings(s: dict):
    v = s["verdict"]
    L = [f"# exp212 — Reproduce + OOS-validate exp99 multi-horizon stacking (73.6%)",
         "",
         f"**VERDICT: {v}**", ""]
    if v == "LEAK":
        L.append("The exp99 73.6% W6 headline is a **look-ahead artifact**. exp99 fed the "
                 "meta-learner base predictions from 5d/20d GBMs that production trains on "
                 "**full history overlapping W6** — so p_5d and p_20d were in-sample. With "
                 "base models trained strictly on pre-window data (leak-free), the absolute "
                 "hit rate collapses back toward the honest ~59% OOF ceiling.")
    elif v == "OVERFIT":
        L.append("With leak-free base models the stacking result is honest in absolute terms "
                 "but the stacking-vs-20d-only edge does NOT hold out-of-sample across W3 and "
                 "W_mid. Not shippable.")
    else:
        L.append("Stacking beats 20d-only by >=+1.0pp on W6 with leak-free base models AND the "
                 "edge holds (non-negative) on both OOS windows. Candidate for promotion after "
                 "wider-universe re-validation.")
    L += ["",
          "## The exp99 leak (root cause)",
          "",
          "exp99 loaded base models from `models/<TKR>/ensemble/` (20d) and "
          "`models/<TKR>_5d.joblib` (5d). Production retrains these on the full price "
          "history, which fully contains the W6 test window (2022-04..2025-04). Scoring "
          "those models on W6 rows yields **in-sample** base predictions. exp99's own "
          "caveat acknowledged this but trusted the *relative* comparison; in fact the "
          "inflation contaminates the absolute headline that was later cited as a "
          "'breakthrough'.",
          "",
          "## Leak control (W6): honest vs leaky base models",
          "",
          "| Base-model training | W6 stacking BUY@0.55 | W6 20d-only |",
          "|---|---|---|"]
    hp = s["pooled"].get("W6", {}).get("variants", {})
    lp = s["pooled"].get("W6_LEAK_CONTROL", {}).get("variants", {})
    def cell(d, k):
        x = d.get(k, {}).get("hit_55")
        return f"{x:.4f}" if x is not None else "—"
    L.append(f"| honest (pre-window only) | {cell(hp,'stacking')} | {cell(hp,'p_20d_only')} |")
    L.append(f"| leaky (window-inclusive, = exp99) | {cell(lp,'stacking')} | {cell(lp,'p_20d_only')} |")
    L.append(f"| exp99 reported | 0.7364 | 0.7211 |")
    if s["leak_inflation_pp"] is not None:
        L += ["", f"Leak inflation (leaky − honest stacking) = **{s['leak_inflation_pp']:+.2f}pp**."]

    L += ["", "## Honest pooled results per window", "",
          "| Window | base | 20d-only | 5d-only | naive blend | stacking | stack−20d |",
          "|---|---|---|---|---|---|---|"]
    for w in ["W6", "W3", "W_mid"]:
        p = s["pooled"].get(w)
        if not p:
            continue
        vv = p["variants"]
        def c(k):
            x = vv[k]["hit_55"]
            return f"{x:.4f} ({vv[k]['n_buys']})" if x is not None else "—"
        d = ((vv["stacking"]["hit_55"] or 0) - (vv["p_20d_only"]["hit_55"] or 0)) * 100
        L.append(f"| {w} | {p['base_rate']:.3f} | {c('p_20d_only')} | {c('p_5d_only')} | "
                 f"{c('naive_blend')} | {c('stacking')} | {d:+.2f}pp |")

    L += ["", "## Method (leak-free)", "",
          "- Base 5d + 20d GBMs trained STRICTLY on `[window_start − 10y, window_start)`.",
          "- Runtime assertion: `base.train_max_date < window_start` and test rows ≥ window_start.",
          "- Same recipe as `multi_horizon.py`: winsor 1/99, RobustScaler, per-ticker HP, isotonic calib on train.",
          "- Meta = LogReg(L2) on [p5, p20, p5·p20, p5−p20, |p5−p20|], OOF via PurgedTimeSeriesSplit(embargo=20).",
          f"- Tickers: {', '.join(s['tickers'])}. Windows: W6 2022-04..2025-04, W3 2019-04..2022-04, W_mid 2016-04..2019-04.",
          ""]
    (OUT_DIR / "exp212_findings.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
