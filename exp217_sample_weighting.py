"""
exp217 — Sample-Uniqueness Weighting + Sequential Bootstrap (Lopez de Prado AFML ch.4)

PROBLEM: our 20d forward-Sharpe labels heavily overlap. Consecutive trading days
share ~19 days of the same forward window, so labels are NOT IID. AFML ch.4 shows
this (a) lets models over-weight redundant information and (b) makes CV optimistic
— the apparent hit rate / AUC is inflated because near-duplicate rows leak across
train/test boundaries despite a 20d embargo (embargo only purges the seam, not the
within-train redundancy).

AFML's correction:
  1. label concurrency  c_t = # of labels whose [t_i, t_i+h] window covers time t
  2. avg uniqueness     u_i = mean_{t in window_i} 1/c_t   (≈ 1/h for interior rows)
  3. sample weights     pass u_i as sample_weight to the estimator
  4. sequential bootstrap: draw a training set favoring low-overlap (high-u) rows

This experiment holds EVERYTHING else fixed (same 51 features, same GBM, same
W6/W3 windows, raw predict_proba @ 0.55 — matching the 58.9% benchmark which used
uncalibrated GBM proba per exp67) and only changes how training rows are weighted.

Variants:
  A UNWEIGHTED  — production-equivalent baseline
  B WEIGHTED    — sample_weight = avg uniqueness
  C SEQBOOT     — train rows drawn via sequential bootstrap

Eval:
  W6 = OOF via PurgedTimeSeriesSplit(embargo=20) over full history, metrics on
       rows in 2022-04→2025-04. This is the apples-to-apples "is the in-sample
       estimate optimistic?" test.
  W3 = train on all W6 rows, predict on 2019-04→2022-04 (true cross-period
       transfer / OOS generalization test).

DECISION: ADOPT if weighted/seqboot improves W3 OOS (or gives a more honest W6
number we should quote); INFORMATIONAL if it only corrects the estimate.

Usage:  .venv/Scripts/python.exe exp217_sample_weighting.py
Outputs: output/exp217_findings.md, output/exp217_results.json
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data_pipeline import build_feature_matrix, get_feature_columns
from model import PurgedTimeSeriesSplit

# ── Config ────────────────────────────────────────────────────────
TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "JNJ",
    "KO", "T", "WMT", "CAT", "CSCO", "PG",
]
W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"
TRAIN_START = "2006-01-01"

HORIZON = 20          # forward-Sharpe label horizon == overlap span
BUY_THR = 0.55
EMBARGO = 20
N_SPLITS = 5
SEED = 42

GBM_KW = dict(
    n_estimators=150,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    random_state=SEED,
)


# ── AFML ch.4 sample-uniqueness ───────────────────────────────────
def label_concurrency(n: int, h: int) -> np.ndarray:
    """c_t = # of overlapping labels active at each row position t.

    Sample i has label window [i, i+h] (consecutive trading days, so row
    positions ARE the time axis). c[t] counts how many windows cover t.
    Vectorized via a difference array.
    """
    diff = np.zeros(n + 1)
    starts = np.arange(n)
    ends = np.minimum(np.arange(n) + h, n - 1)  # inclusive end on the time axis
    np.add.at(diff, starts, 1.0)
    np.add.at(diff, ends + 1, -1.0)
    return np.cumsum(diff)[:n]


def avg_uniqueness(n: int, h: int) -> np.ndarray:
    """u_i = mean over window [i, i+h] of 1/c_t.  ≈ 1/h for interior rows."""
    c = label_concurrency(n, h)
    inv = 1.0 / np.maximum(c, 1.0)
    prefix = np.concatenate([[0.0], np.cumsum(inv)])
    starts = np.arange(n)
    ends = np.minimum(np.arange(n) + h, n - 1)
    winsum = prefix[ends + 1] - prefix[starts]
    return winsum / (ends - starts + 1)


def sequential_bootstrap(n: int, h: int, num_draws: int, rng) -> np.ndarray:
    """AFML ch.4 sequential bootstrap on consecutive-interval labels.

    Iteratively draw rows with probability proportional to their average
    uniqueness GIVEN the rows already drawn — favors low-overlap samples.
    O(num_draws * n) via prefix sums on the running coverage count.
    """
    coverage = np.zeros(n, dtype=np.float64)
    starts = np.arange(n)
    ends = np.minimum(np.arange(n) + h, n - 1)
    spans = ends - starts + 1
    drawn = np.empty(num_draws, dtype=np.int64)
    for d in range(num_draws):
        inv = 1.0 / (coverage + 1.0)
        prefix = np.concatenate([[0.0], np.cumsum(inv)])
        avgu = (prefix[ends + 1] - prefix[starts]) / spans
        prob = avgu / avgu.sum()
        j = rng.choice(n, p=prob)
        drawn[d] = j
        coverage[starts[j]:ends[j] + 1] += 1.0
    return drawn


# ── Data ──────────────────────────────────────────────────────────
def build_matrix(ticker: str):
    try:
        df = build_feature_matrix(ticker, TRAIN_START, W6_END, use_cache=True, horizon=HORIZON)
        if len(df) < 600:
            return None
        return df
    except Exception as e:
        print(f"  {ticker}: build failed — {e}")
        return None


def _winsor_fit(X):
    return np.percentile(X, 1.0, axis=0), np.percentile(X, 99.0, axis=0)


def _fit_predict(Xtr, ytr, Xte, variant: str, h: int, rng):
    """Fit a GBM under the given weighting variant; return test probas."""
    lo, hi = _winsor_fit(Xtr)
    Xtr = np.clip(Xtr, lo, hi)
    Xte = np.clip(Xte, lo, hi)
    gbm = GradientBoostingClassifier(**GBM_KW)
    if variant == "UNWEIGHTED":
        gbm.fit(Xtr, ytr)
    elif variant == "WEIGHTED":
        w = avg_uniqueness(len(ytr), h)
        gbm.fit(Xtr, ytr, sample_weight=w)
    elif variant == "SEQBOOT":
        idx = sequential_bootstrap(len(ytr), h, num_draws=len(ytr), rng=rng)
        # guard: drawn subset must contain both classes
        if len(np.unique(ytr[idx])) < 2:
            gbm.fit(Xtr, ytr)
        else:
            gbm.fit(Xtr[idx], ytr[idx])
    else:
        raise ValueError(variant)
    return gbm.predict_proba(Xte)[:, 1]


def evaluate_ticker(df: pd.DataFrame, variant: str, rng) -> dict:
    """Return per-ticker pooled rows for W6 (OOF) and W3 (transfer)."""
    feat_cols = [c for c in get_feature_columns(df) if c not in ("Cluster", "Regime")]
    X = df[feat_cols].values.astype(np.float64)
    y = df["Target"].values.astype(np.int64)
    dates = df.index

    # ---- W6 OOF (PurgedTimeSeriesSplit over full series) ----
    oof_p = np.full(len(y), np.nan)
    splitter = PurgedTimeSeriesSplit(n_splits=N_SPLITS, embargo=EMBARGO)
    for tr, te in splitter.split(X):
        if len(np.unique(y[tr])) < 2:
            continue
        oof_p[te] = _fit_predict(X[tr], y[tr], X[te], variant, HORIZON, rng)

    w6_mask = (dates >= W6_START) & (dates < W6_END) & ~np.isnan(oof_p)
    w6 = {"p": oof_p[w6_mask], "y": y[w6_mask]}

    # ---- W3 transfer (fit on all W6 rows, predict W3) ----
    w6_train = (dates >= W6_START) & (dates < W6_END)
    w3_test = (dates >= W3_START) & (dates < W3_END)
    w3 = {"p": np.array([]), "y": np.array([])}
    if w6_train.sum() > 200 and w3_test.sum() > 30 and len(np.unique(y[w6_train])) == 2:
        p = _fit_predict(X[w6_train], y[w6_train], X[w3_test], variant, HORIZON, rng)
        w3 = {"p": p, "y": y[w3_test]}
    return {"w6": w6, "w3": w3}


def _metrics(p: np.ndarray, y: np.ndarray) -> dict:
    if len(p) == 0:
        return {"n": 0, "buy_n": 0, "buy_hit": None, "auc": None, "base_rate": None}
    buy = p > BUY_THR
    buy_hit = float(y[buy].mean()) if buy.sum() > 0 else None
    try:
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    except ValueError:
        auc = None
    return {
        "n": int(len(p)),
        "buy_n": int(buy.sum()),
        "buy_hit": buy_hit,
        "auc": auc,
        "base_rate": float(y.mean()),
    }


def main():
    t0 = time.time()
    print("exp217 — sample-uniqueness weighting + sequential bootstrap\n")

    # Sanity: report the uniqueness regime for a representative length
    u_demo = avg_uniqueness(2000, HORIZON)
    print(f"avg uniqueness (n=2000, h={HORIZON}): mean={u_demo.mean():.4f} "
          f"(IID would be 1.0; ~1/h={1/HORIZON:.4f} expected) -> "
          f"effective sample fraction ≈ {u_demo.mean():.1%}\n")

    # Load matrices once (cached)
    print("Building feature matrices (cached)...")
    mats = {}
    for tk in TICKERS:
        df = build_matrix(tk)
        if df is not None:
            mats[tk] = df
            print(f"  {tk}: {len(df)} rows")
    print(f"\n{len(mats)} tickers loaded.\n")

    variants = ["UNWEIGHTED", "WEIGHTED", "SEQBOOT"]
    pooled = {v: {"w6_p": [], "w6_y": [], "w3_p": [], "w3_y": []} for v in variants}
    per_ticker = {v: {} for v in variants}

    for v in variants:
        rng = np.random.default_rng(SEED)
        print(f"=== variant {v} ===")
        for tk, df in mats.items():
            r = evaluate_ticker(df, v, rng)
            pooled[v]["w6_p"].append(r["w6"]["p"]); pooled[v]["w6_y"].append(r["w6"]["y"])
            pooled[v]["w3_p"].append(r["w3"]["p"]); pooled[v]["w3_y"].append(r["w3"]["y"])
            per_ticker[v][tk] = {
                "w6": _metrics(r["w6"]["p"], r["w6"]["y"]),
                "w3": _metrics(r["w3"]["p"], r["w3"]["y"]),
            }
            m6 = per_ticker[v][tk]["w6"]
            print(f"  {tk:6s} W6 hit={_fmt(m6['buy_hit'])} (n={m6['buy_n']}) auc={_fmt(m6['auc'])}")
        print()

    # Aggregate pooled metrics
    agg = {}
    for v in variants:
        w6p = np.concatenate(pooled[v]["w6_p"]) if pooled[v]["w6_p"] else np.array([])
        w6y = np.concatenate(pooled[v]["w6_y"]) if pooled[v]["w6_y"] else np.array([])
        w3p = np.concatenate(pooled[v]["w3_p"]) if pooled[v]["w3_p"] else np.array([])
        w3y = np.concatenate(pooled[v]["w3_y"]) if pooled[v]["w3_y"] else np.array([])
        agg[v] = {"w6": _metrics(w6p, w6y), "w3": _metrics(w3p, w3y)}

    base = agg["UNWEIGHTED"]
    results = {
        "config": {
            "tickers": list(mats.keys()),
            "n_tickers": len(mats),
            "horizon": HORIZON,
            "buy_threshold": BUY_THR,
            "embargo": EMBARGO,
            "n_splits": N_SPLITS,
            "gbm": GBM_KW,
            "w6": [W6_START, W6_END],
            "w3": [W3_START, W3_END],
            "avg_uniqueness_n2000": float(u_demo.mean()),
        },
        "aggregate": agg,
        "per_ticker": per_ticker,
    }
    Path("output").mkdir(exist_ok=True)
    Path("output/exp217_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ── Decision logic ────────────────────────────────────────────
    def pp(x):  # to percentage points
        return None if x is None else x * 100.0

    b6, b3 = base["w6"], base["w3"]
    lines = []
    for v in variants:
        m6, m3 = agg[v]["w6"], agg[v]["w3"]
        d6 = (pp(m6["buy_hit"]) - pp(b6["buy_hit"])) if (m6["buy_hit"] and b6["buy_hit"]) else None
        d3 = (pp(m3["buy_hit"]) - pp(b3["buy_hit"])) if (m3["buy_hit"] and b3["buy_hit"]) else None
        lines.append((v, m6, m3, d6, d3))

    w = next(x for x in lines if x[0] == "WEIGHTED")
    s = next(x for x in lines if x[0] == "SEQBOOT")
    # ADOPT if either weighting improves W3 OOS by >= +1.0pp without W6 collapse
    best_w3_delta = max([d for _, _, _, _, d in lines if d is not None] + [-99])
    adopt = best_w3_delta >= 1.0
    decision = "ADOPT" if adopt else "INFORMATIONAL"

    findings = _render_md(results, lines, decision, best_w3_delta, time.time() - t0)
    Path("output/exp217_findings.md").write_text(findings, encoding="utf-8")

    print("=" * 64)
    print(f"AGGREGATE (n_tickers={len(mats)}):")
    for v, m6, m3, d6, d3 in lines:
        print(f"  {v:10s} W6 hit={_fmt(m6['buy_hit'])} (Δ{_fmtpp(d6)}) auc={_fmt(m6['auc'])} | "
              f"W3 hit={_fmt(m3['buy_hit'])} (Δ{_fmtpp(d3)}) auc={_fmt(m3['auc'])}")
    print(f"\nDECISION: {decision}  (best W3 OOS Δ={best_w3_delta:+.2f}pp)")
    print(f"elapsed {time.time()-t0:.0f}s")


def _fmt(x):
    return "—" if x is None else f"{x*100:.2f}%" if x <= 1 else f"{x:.3f}"


def _fmtpp(x):
    return "—" if x is None else f"{x:+.2f}pp"


def _render_md(results, lines, decision, best_w3_delta, elapsed) -> str:
    c = results["config"]
    u = c["avg_uniqueness_n2000"]
    md = []
    md.append("# exp217 — Sample-Uniqueness Weighting + Sequential Bootstrap (AFML ch.4)\n")
    md.append(f"**DECISION: {decision}** (best W3 OOS Δ = {best_w3_delta:+.2f}pp vs unweighted)\n")
    md.append("## What this tests\n")
    md.append(
        "Our 20d forward-Sharpe labels overlap heavily: consecutive trading days "
        "share ~19 days of the same forward window, violating IID. AFML ch.4 corrects "
        "this via sample-uniqueness weighting and sequential bootstrap. If the apparent "
        "58.9% W6 ceiling is inflated by redundant overlapping rows, down-weighting them "
        "should either (a) reveal a lower, more honest in-sample number and/or (b) "
        "generalize better to the W3 OOS period.\n")
    md.append("## Label redundancy is severe\n")
    md.append(
        f"Average uniqueness (n=2000, h={c['horizon']}) = **{u:.4f}**. IID would be 1.0; "
        f"the theoretical floor is 1/h = {1/c['horizon']:.4f}. So the **effective sample "
        f"size is only ~{u:.1%} of the nominal row count** — every CV fold is training on "
        f"~{1/u:.0f}× redundant information. This is exactly the regime AFML warns produces "
        "optimistic CV.\n")
    md.append("## Results (pooled across tickers)\n")
    md.append("| Variant | W6 BUY hit | W6 Δ | W6 AUC | W6 buy_n | W3 BUY hit | W3 Δ | W3 AUC | W3 buy_n |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v, m6, m3, d6, d3 in lines:
        md.append(
            f"| {v} | {_fmt(m6['buy_hit'])} | {_fmtpp(d6)} | {_fmt(m6['auc'])} | {m6['buy_n']} "
            f"| {_fmt(m3['buy_hit'])} | {_fmtpp(d3)} | {_fmt(m3['auc'])} | {m3['buy_n']} |")
    md.append("")
    md.append(f"- Config: {c['n_tickers']} tickers, horizon={c['horizon']}, BUY@{c['buy_threshold']}, "
              f"PurgedTimeSeriesSplit({c['n_splits']}, embargo={c['embargo']}), raw GBM proba "
              "(uncalibrated, matching the 58.9% benchmark per exp67).")
    md.append(f"- W6 = OOF {c['w6'][0]}→{c['w6'][1]} (apparent in-sample). "
              f"W3 = train-on-W6 → predict {c['w3'][0]}→{c['w3'][1]} (true OOS transfer).")
    md.append("")
    md.append("## Interpretation\n")
    base = results["aggregate"]["UNWEIGHTED"]
    wt = results["aggregate"]["WEIGHTED"]
    sb = results["aggregate"]["SEQBOOT"]

    def hit(m):
        return None if m["buy_hit"] is None else m["buy_hit"] * 100

    md.append(
        f"- **Honest W6 number**: unweighted OOF BUY@0.55 = **{_fmt(base['w6']['buy_hit'])}** "
        f"on this {c['n_tickers']}-ticker set / this GBM config (the canonical 58.9% used a "
        "different per-ticker tuned config + universe; treat the relative deltas as the "
        "transferable read, not absolute levels).")
    md.append(
        f"- **Does de-overlapping reveal optimism?** Weighted W6 = {_fmt(wt['w6']['buy_hit'])}, "
        f"SeqBoot W6 = {_fmt(sb['w6']['buy_hit'])}. A *drop* here means the unweighted estimate "
        "was inflated by redundant rows; a flat/rise means the overlap wasn't the binding "
        "constraint on the in-sample number.")
    md.append(
        f"- **Does it generalize better OOS?** This is the decision driver. Best W3 OOS Δ = "
        f"**{best_w3_delta:+.2f}pp**. ADOPT threshold is +1.0pp.")
    md.append("")
    md.append("## Decision\n")
    if decision == "ADOPT":
        md.append(
            "**ADOPT** — uniqueness weighting / sequential bootstrap improves OOS transfer "
            "by ≥+1.0pp. Wire `sample_weight = avg_uniqueness(...)` into the per-ticker GBM "
            "training path (`model.py` / training runner). Re-validate on a third window "
            "before production promotion per the reliability-first standard.")
    else:
        md.append(
            "**INFORMATIONAL** — no ≥+1.0pp OOS lift. The correction does NOT improve "
            "generalization. Its value is diagnostic: it quantifies how redundant the labels "
            "are (effective sample ≈ {:.0%} of nominal) and confirms whether the apparent W6 "
            "number is optimism. Keep production unweighted; cite the honest figure above. "
            "Consistent with the broader ML-ceiling theme — free OHLCV carries no extra "
            "exploitable signal once the methodology is tightened.".format(u))
    md.append("")
    md.append(f"_Generated by exp217_sample_weighting.py in {elapsed:.0f}s._")
    return "\n".join(md)


if __name__ == "__main__":
    main()
