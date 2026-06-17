"""
exp228 — Quantile-regression target formulation vs the 58.9% binary-classification ceiling.

DIFFERENT-LENS IDEA:
Every prior ML experiment (exp41–exp227) framed the target as BINARY classification:
"is the forward-20d risk-adjusted Sharpe in the top half of its rolling distribution?"
That collapses the whole forward-return distribution into one bit. 9 techniques have
failed to beat 58.9% W6 BUY@0.55 under that framing.

exp228 reformulates the TARGET: predict the *distribution* of the forward-20d return via
three GradientBoostingRegressor models with quantile (pinball) loss at alpha=0.1/0.5/0.9
(q10 = downside, q50 = median, q90 = upside). A BUY then fires when the predicted
distribution is favorably skewed — contained downside AND meaningful upside. This is a
genuinely different target lens; it may surface signal the up/down bit discards.

PROTOCOL (mirrors exp223 / exp72 so numbers are comparable):
  - features: data_pipeline.compute_features (production 20d feature matrix) — REUSED, not rebuilt
  - regression target: raw forward-20d return  close.pct_change(20).shift(-20)
  - W6 holdout 2022-04-01..2025-04-01, 12yr train lookback; W3 2019-04-01..2022-04-01 OOS
  - per-ticker, N-weighted
  - APPLES-TO-APPLES HIT METRIC: among BUY-fired test rows, fraction with Target==1
    (the SAME top-half-forward-Sharpe label that defines the documented 58.9%). So a
    quantile-rule BUY hit-rate is directly comparable to the classifier's BUY@0.55.
  - in-experiment GBM classifier (BUY@0.55) trained on identical samples for a fair,
    same-universe baseline (not just the documented 0.589).

BUY RULES tested (on predicted quantiles of 20d return):
  R1  q10 > 0                              high-confidence positive (downside still up)
  R2  q50 > 0 AND (q90-q50) > (q50-q10)    positive median + right-skew (upside > downside)
  R3  q10 > -0.02 AND q90 > 0.05           contained downside + real upside

Rule is SELECTED on W6 (best hit at adequate n), then VALIDATED OOS on W3.

DECISION: SHIP if the chosen quantile rule beats BOTH the in-experiment classifier baseline
AND 0.589 on W6 (Δ≥+0.01) AND holds OOS on W3 (Δ vs W3 classifier ≥ -0.005); else NO-SHIP.

Run: .venv/Scripts/python.exe exp228_quantile.py   (or .venv/bin/python)
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = ["AAPL", "MSFT", "JPM", "KO", "JNJ", "AMZN", "GOOGL", "NVDA", "XOM", "WMT"]

HORIZON = 20
WARMUP_MONTHS = 14
LOOKBACK_YEARS = 12
RANDOM_STATE = 42

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

QUANTILES = [0.1, 0.5, 0.9]

GBM_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)
# regressor shares the same shape; loss/alpha set per-quantile at fit time
REG_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    subsample=1.0, min_samples_split=2, min_samples_leaf=1,
    random_state=RANDOM_STATE,
)

RULES = ["R1_q10_pos", "R2_skew", "R3_contained_upside"]


# ── Data helpers (mirror exp223) ─────────────────────────────────────────────

def _fetch_raw(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    last_err = None
    for _ in range(3):  # cached + retry
        try:
            df = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            last_err = e
    if last_err:
        print(f"  [{ticker}] fetch failed: {last_err}", flush=True)
    return None


def build_matrix(raw: pd.DataFrame, window_start: str) -> pd.DataFrame | None:
    """Production feature matrix + raw forward-20d return target, trimmed to window."""
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None

    # regression target: raw forward-20d return, aligned by index (causal: shift(-h))
    close = raw["Close"].astype(float)
    fwd_ret = close.pct_change(HORIZON).shift(-HORIZON)
    feat = feat.join(fwd_ret.rename("_fwd_ret20"), how="left")

    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna(subset=["_fwd_ret20", "Target"])
    if len(feat) < 80:
        return None
    return feat


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_fwd_ret20", "_ticker")
            and not c.startswith("cluster")]


# ── Fit helpers ──────────────────────────────────────────────────────────────

def _scaler(Xtr):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    return sc, lo, hi


def fit_classifier(Xtr, ytr, Xte):
    sc, lo, hi = _scaler(Xtr)
    clf = GradientBoostingClassifier(**GBM_PARAMS)
    clf.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    return clf.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]


def fit_quantiles(Xtr, ytr_ret, Xte):
    """Fit q10/q50/q90 regressors on the raw forward return. Returns dict alpha->preds."""
    sc, lo, hi = _scaler(Xtr)
    Xtr_s = sc.transform(np.clip(Xtr, lo, hi))
    Xte_s = sc.transform(np.clip(Xte, lo, hi))
    preds = {}
    for a in QUANTILES:
        reg = GradientBoostingRegressor(loss="quantile", alpha=a, **REG_PARAMS)
        reg.fit(Xtr_s, ytr_ret)
        preds[a] = reg.predict(Xte_s)
    # enforce monotone quantiles (q10<=q50<=q90) to fix any crossing
    q10, q50, q90 = preds[0.1], preds[0.5], preds[0.9]
    q10, q90 = np.minimum(q10, q90), np.maximum(q10, q90)
    q50 = np.clip(q50, q10, q90)
    return q10, q50, q90


def buy_mask(rule: str, q10, q50, q90) -> np.ndarray:
    if rule == "R1_q10_pos":
        return q10 > 0.0
    if rule == "R2_skew":
        return (q50 > 0.0) & ((q90 - q50) > (q50 - q10))
    if rule == "R3_contained_upside":
        return (q10 > -0.02) & (q90 > 0.05)
    raise ValueError(rule)


def clf_metrics(y_target, probs) -> dict:
    try:
        auc = float(roc_auc_score(y_target, probs))
    except ValueError:
        auc = float("nan")
    m = probs >= 0.55
    n = int(m.sum())
    hit = float(y_target[m].mean()) if n > 0 else float("nan")
    return {"buy_hit_55": round(hit, 4) if not np.isnan(hit) else None,
            "buy_n_55": n,
            "auc": round(auc, 4) if not np.isnan(auc) else None,
            "base_rate": round(float(y_target.mean()), 4), "n_total": int(len(y_target))}


# ── Window runner ────────────────────────────────────────────────────────────

def run_window(win_start: str, win_end: str, label: str) -> dict:
    train_start = (pd.Timestamp(win_start) - pd.DateOffset(years=LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    print(f"\n{'='*64}\n[{label}] holdout {win_start}..{win_end}  train from {train_start}\n{'='*64}", flush=True)

    per_ticker: dict[str, dict] = {}
    for tk in TICKERS:
        raw_tr = _fetch_raw(tk, train_start, win_start)
        raw_te = _fetch_raw(tk, win_start, win_end)
        if raw_tr is None or raw_te is None:
            print(f"  [{tk}] skipped (raw)", flush=True)
            continue
        df_tr = build_matrix(raw_tr, train_start)
        df_te = build_matrix(raw_te, win_start)
        if df_tr is None or df_te is None:
            print(f"  [{tk}] skipped (matrix)", flush=True)
            continue

        cols = [c for c in feature_cols(df_tr) if c in df_te.columns]
        Xtr = df_tr[cols].to_numpy(np.float64)
        Xte = df_te[cols].to_numpy(np.float64)
        y_tr_cls = df_tr["Target"].to_numpy(np.float64)
        y_te_cls = df_te["Target"].to_numpy(np.float64)   # apples-to-apples hit label
        y_tr_ret = df_tr["_fwd_ret20"].to_numpy(np.float64)
        if len(y_te_cls) < 20:
            continue

        # in-experiment classifier baseline (same universe/samples)
        p_clf = fit_classifier(Xtr, y_tr_cls, Xte)
        m_clf = clf_metrics(y_te_cls, p_clf)

        # quantile regressors
        q10, q50, q90 = fit_quantiles(Xtr, y_tr_ret, Xte)

        rule_metrics = {}
        for rule in RULES:
            mask = buy_mask(rule, q10, q50, q90)
            n = int(mask.sum())
            hit = float(y_te_cls[mask].mean()) if n > 0 else None
            rule_metrics[rule] = {"buy_hit": round(hit, 4) if hit is not None else None,
                                  "buy_n": n}

        per_ticker[tk] = {"classifier": m_clf, "quantile_rules": rule_metrics}
        rl = " ".join(f"{r.split('_')[0]}={rule_metrics[r]['buy_hit']}(n{rule_metrics[r]['buy_n']})" for r in RULES)
        print(f"  [{tk}] CLF@.55={m_clf['buy_hit_55']}(n{m_clf['buy_n_55']}) AUC={m_clf['auc']} | {rl}", flush=True)

    # N-weighted aggregates
    def agg_clf():
        tc, tn, ac, an = 0.0, 0, 0.0, 0
        for d in per_ticker.values():
            m = d["classifier"]
            if m["buy_hit_55"] is not None and m["buy_n_55"] > 0:
                tc += m["buy_hit_55"] * m["buy_n_55"]; tn += m["buy_n_55"]
            if m["auc"] is not None:
                ac += m["auc"] * m["n_total"]; an += m["n_total"]
        return (round(tc / tn, 4) if tn else None, tn, round(ac / an, 4) if an else None)

    def agg_rule(rule):
        tc, tn = 0.0, 0
        for d in per_ticker.values():
            m = d["quantile_rules"][rule]
            if m["buy_hit"] is not None and m["buy_n"] > 0:
                tc += m["buy_hit"] * m["buy_n"]; tn += m["buy_n"]
        return (round(tc / tn, 4) if tn else None, tn)

    clf_agg, clf_n, clf_auc = agg_clf()
    rule_agg = {r: agg_rule(r) for r in RULES}

    print(f"[{label}] CLF agg BUY@.55={clf_agg}(n{clf_n}) AUC={clf_auc}", flush=True)
    for r in RULES:
        print(f"        {r}: hit={rule_agg[r][0]} (n{rule_agg[r][1]})", flush=True)

    return {"label": label, "window": [win_start, win_end], "train_start": train_start,
            "classifier_agg": clf_agg, "classifier_n": clf_n, "classifier_auc": clf_auc,
            "rule_agg": {r: {"hit": rule_agg[r][0], "n": rule_agg[r][1]} for r in RULES},
            "per_ticker": per_ticker}


def main():
    results = {"experiment": "exp228_quantile", "horizon": HORIZON, "quantiles": QUANTILES,
               "rules": RULES, "doc_baseline_w6_buy55": 0.589, "tickers": TICKERS,
               "target": "raw forward-20d return; hit-label = Target (top-half fwd-Sharpe)"}

    w6 = run_window(W6_START, W6_END, "W6")
    w3 = run_window(W3_START, W3_END, "W3")
    results["W6"], results["W3"] = w6, w3

    # Select best rule on W6 (highest hit at n>=50 for reliability), then validate W3.
    elig = [(r, w6["rule_agg"][r]["hit"], w6["rule_agg"][r]["n"])
            for r in RULES if w6["rule_agg"][r]["hit"] is not None and w6["rule_agg"][r]["n"] >= 50]
    if not elig:  # relax n floor if nothing qualifies
        elig = [(r, w6["rule_agg"][r]["hit"], w6["rule_agg"][r]["n"])
                for r in RULES if w6["rule_agg"][r]["hit"] is not None and w6["rule_agg"][r]["n"] > 0]
    best_rule = max(elig, key=lambda x: x[1])[0] if elig else None

    clf_w6 = w6["classifier_agg"] or 0
    clf_w3 = w3["classifier_agg"] or 0
    q_w6 = w6["rule_agg"][best_rule]["hit"] if best_rule else None
    q_w3 = w3["rule_agg"][best_rule]["hit"] if best_rule else None

    beats_w6 = bool(best_rule and q_w6 is not None and q_w6 >= clf_w6 + 0.01 and q_w6 >= 0.589 + 0.01)
    holds_w3 = bool(best_rule and q_w3 is not None and (q_w3 - clf_w3) >= -0.005)
    decision = "SHIP" if (beats_w6 and holds_w3) else "NO-SHIP"

    results["decision"] = {
        "verdict": decision, "best_rule": best_rule,
        "quantile_w6": q_w6, "classifier_w6": clf_w6, "doc_baseline_w6": 0.589,
        "quantile_w3": q_w3, "classifier_w3": clf_w3,
        "delta_w6_vs_clf": round(q_w6 - clf_w6, 4) if q_w6 is not None else None,
        "delta_w6_vs_doc": round(q_w6 - 0.589, 4) if q_w6 is not None else None,
        "delta_w3_vs_clf": round(q_w3 - clf_w3, 4) if q_w3 is not None else None,
        "beats_w6": beats_w6, "holds_w3": holds_w3,
    }

    print(f"\n{'='*64}\n[VERDICT] {decision}  (best rule: {best_rule})", flush=True)
    print(f"  W6: quantile={q_w6} vs in-exp clf={clf_w6} vs doc=0.589", flush=True)
    print(f"  W3: quantile={q_w3} vs in-exp clf={clf_w3}\n{'='*64}", flush=True)

    (OUT / "exp228_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT/'exp228_results.json'}", flush=True)
    return results


if __name__ == "__main__":
    main()
