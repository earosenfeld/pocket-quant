"""
exp49 — Feature importance pruning: drop noise features, retrain per-ticker 20d.

Context: The pooled model's SCALE_FREE_FEATURES list has 29 features. Many may
be noise. This experiment ranks features by mean RF importance across 14 tickers
(trained on W5 training data, horizon=20) then retrains with top-25/20/15/10
subsets evaluated on W6 holdout (2022-04-01 → 2025-04-01).

SHIP if any pruned set's W6 BUY@0.55 beats the all-29 baseline by >= 1pp.
PARK otherwise.

Baseline: exp41/exp43 W6 BUY@0.55 = 58.9% (per-ticker, all features incl.
non-scale-free). This experiment uses SCALE_FREE_FEATURES only, so the
all-29 baseline is recomputed fresh for a fair apples-to-apples comparison.

Run: .venv/Scripts/python.exe exp49_feature_pruning.py
"""
from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features
from pooled_model import SCALE_FREE_FEATURES

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── windows ────────────────────────────────────────────────────────────────────
# W5 training: used only for importance extraction (before W5 test start)
W5_TEST_START = "2020-04-01"
# W6: primary evaluation window
W6_TEST_START = "2022-04-01"
W6_TEST_END = "2025-04-01"
# Shared lookback
TRAIN_START = "2008-01-01"

# ── config ─────────────────────────────────────────────────────────────────────
HORIZON = 20
TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]
PRUNED_COUNTS = [29, 25, 20, 15, 10]  # 29 = full set (baseline)
MIN_TRAIN_ROWS = 120  # skip ticker/window with too little data

RF_PARAMS = dict(
    n_estimators=200, max_depth=8, min_samples_split=20,
    min_samples_leaf=10, max_features="sqrt", random_state=42, n_jobs=-1,
)

# exp41 W6 per-ticker baseline (all features, not just scale-free).
EXP41_W6_BUY55 = 0.589


def buy_hit(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> tuple[float, int]:
    mask = probs >= threshold
    n = int(mask.sum())
    hit = float(y_true[mask].mean()) if n > 0 else float("nan")
    return hit, n


def load_ticker(ticker: str, end_date: str) -> pd.DataFrame | None:
    """Fetch + compute features for one ticker, return None on failure."""
    try:
        raw = fetch_ohlcv(ticker, TRAIN_START, end_date, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
        return feat
    except Exception as exc:
        print(f"    [{ticker}] fetch/compute failed: {exc}", flush=True)
        return None


# ── Step 1: extract feature importances on W5 training data ───────────────────

def extract_importances() -> list[tuple[str, float]]:
    """Train one RF per ticker on W5 train data; pool (mean) importances.

    Returns features ranked by descending mean importance.
    """
    print(f"Step 1: extracting feature importances on W5 training data "
          f"(before {W5_TEST_START})", flush=True)

    imp_accum: dict[str, list[float]] = defaultdict(list)

    for ticker in TICKERS:
        feat = load_ticker(ticker, W5_TEST_START)
        if feat is None:
            continue

        # Restrict to SCALE_FREE_FEATURES actually present
        cols = [c for c in SCALE_FREE_FEATURES if c in feat.columns]
        if not cols:
            print(f"    [{ticker}] no scale-free features present, skipping", flush=True)
            continue

        sub = feat[cols + ["Target"]].dropna()
        if len(sub) < MIN_TRAIN_ROWS:
            print(f"    [{ticker}] only {len(sub)} rows before {W5_TEST_START}, skipping",
                  flush=True)
            continue

        X = sub[cols].values.astype(np.float64)
        y = sub["Target"].values.astype(int)

        # Winsorize + scale before fitting
        lo = np.percentile(X, 1, axis=0)
        hi = np.percentile(X, 99, axis=0)
        scaler = RobustScaler()
        X_s = scaler.fit_transform(np.clip(X, lo, hi))

        rf = RandomForestClassifier(**RF_PARAMS).fit(X_s, y)

        for i, col in enumerate(cols):
            imp_accum[col].append(rf.feature_importances_[i])

        print(f"    [{ticker}] trained on {len(sub)} rows, "
              f"top feature: {cols[int(np.argmax(rf.feature_importances_))]}", flush=True)

    if not imp_accum:
        raise RuntimeError("No ticker importances extracted — all failed")

    mean_imp = {c: float(np.mean(v)) for c, v in imp_accum.items()}
    ranked = sorted(mean_imp.items(), key=lambda x: -x[1])

    print(f"\nTop 10 features by mean importance:", flush=True)
    for i, (feat_name, imp) in enumerate(ranked[:10]):
        print(f"  {i+1:2d}. {feat_name:25s}  {imp:.4f}", flush=True)

    return ranked


# ── Step 2: evaluate each pruned feature set on W6 holdout ────────────────────

def evaluate_feature_set(feature_subset: list[str]) -> dict:
    """Pool 14 tickers on W6 train/test, train RF, return metrics."""
    n_feat = len(feature_subset)

    all_train_X, all_train_y = [], []
    all_test_X, all_test_y = [], []
    tickers_used = 0

    for ticker in TICKERS:
        feat = load_ticker(ticker, W6_TEST_END)
        if feat is None:
            continue

        cols = [c for c in feature_subset if c in feat.columns]
        if not cols:
            continue

        sub = feat[cols + ["Target"]].dropna()
        ts = sub.index

        train_mask = ts < pd.Timestamp(W6_TEST_START)
        test_mask = (ts >= pd.Timestamp(W6_TEST_START)) & (ts < pd.Timestamp(W6_TEST_END))

        if train_mask.sum() < MIN_TRAIN_ROWS or test_mask.sum() < 20:
            continue

        all_train_X.append(sub.loc[train_mask, cols].values.astype(np.float64))
        all_train_y.append(sub.loc[train_mask, "Target"].values.astype(int))
        all_test_X.append(sub.loc[test_mask, cols].values.astype(np.float64))
        all_test_y.append(sub.loc[test_mask, "Target"].values.astype(int))
        tickers_used += 1

    if not all_train_X:
        raise RuntimeError(f"No usable tickers for n={n_feat} feature set")

    X_train = np.vstack(all_train_X)
    y_train = np.concatenate(all_train_y)
    X_test = np.vstack(all_test_X)
    y_test = np.concatenate(all_test_y)

    # Winsorize + scale
    lo = np.percentile(X_train, 1, axis=0)
    hi = np.percentile(X_train, 99, axis=0)
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(np.clip(X_train, lo, hi))
    X_test_s = scaler.transform(np.clip(X_test, lo, hi))

    rf = RandomForestClassifier(**RF_PARAMS).fit(X_train_s, y_train)
    probs = rf.predict_proba(X_test_s)[:, 1]

    holdout_auc = float(roc_auc_score(y_test, probs))
    hit50, n50 = buy_hit(y_test, probs, 0.50)
    hit55, n55 = buy_hit(y_test, probs, 0.55)
    base_rate = float(y_test.mean())

    return {
        "n_features": n_feat,
        "features": feature_subset,
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
        "tickers_used": tickers_used,
        "holdout_auc": round(holdout_auc, 4),
        "buy_hit_50": round(hit50, 4) if not np.isnan(hit50) else None,
        "buy_n_50": n50,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "test_base_rate": round(base_rate, 4),
    }


# ── Step 3: determine verdict ──────────────────────────────────────────────────

def apply_verdict(results: list[dict]) -> tuple[str, str]:
    """SHIP if any pruned set beats full-29 W6 BUY@0.55 by >= 1pp, else PARK."""
    baseline = next((r for r in results if r["n_features"] == 29), None)
    baseline_hit = baseline["buy_hit_55"] if baseline else None

    best_pruned = max(
        (r for r in results if r["n_features"] < 29),
        key=lambda r: (r["buy_hit_55"] or 0.0),
        default=None,
    )

    if best_pruned is None or baseline_hit is None:
        return "PARK", "insufficient data to decide"

    best_hit = best_pruned["buy_hit_55"] or 0.0
    if best_hit > baseline_hit + 0.01:
        return (
            "SHIP",
            f"Best pruned set (n={best_pruned['n_features']}) "
            f"BUY@0.55={best_hit:.3f} beats all-29 baseline {baseline_hit:.3f} by "
            f"{(best_hit - baseline_hit)*100:.1f}pp",
        )
    return (
        "PARK",
        f"Best pruned set (n={best_pruned['n_features']}) "
        f"BUY@0.55={best_hit:.3f} vs all-29 baseline {baseline_hit:.3f} — "
        f"does not beat by >=1pp",
    )


# ── Step 4: write findings ─────────────────────────────────────────────────────

def write_findings(
    ranked_features: list[tuple[str, float]],
    eval_results: list[dict],
    verdict: str,
    verdict_reason: str,
) -> None:
    from datetime import datetime

    baseline = next((r for r in eval_results if r["n_features"] == 29), None)

    lines = [
        "# exp49 — Feature Importance Pruning (20d horizon, SCALE_FREE_FEATURES)",
        "",
        f"_Run: {datetime.today().strftime('%Y-%m-%d')}_",
        "",
        f"**VERDICT: {verdict}**  — {verdict_reason}",
        "",
        "## Setup",
        "",
        "- Importance extraction: per-ticker RF trained on W5 data (before 2020-04-01), "
        "importances pooled (mean) across 14 tickers.",
        "- Evaluation: pooled RF on W6 holdout (2022-04-01 → 2025-04-01), "
        "horizon=20, SCALE_FREE_FEATURES only.",
        "- Pruned sets tested: top 29 (full), 25, 20, 15, 10.",
        f"- External baseline: exp41/exp43 W6 BUY@0.55 = {EXP41_W6_BUY55:.3f} "
        "(per-ticker, all features incl. non-scale-free).",
        "",
        "## Feature importance ranking (top 15)",
        "",
        "| Rank | Feature | Mean importance |",
        "|---|---|---|",
    ]
    for i, (feat_name, imp) in enumerate(ranked_features[:15]):
        lines.append(f"| {i+1} | {feat_name} | {imp:.4f} |")

    lines += [
        "",
        "## W6 evaluation by feature count",
        "",
        "| N features | Holdout AUC | BUY hit @0.50 (n) | BUY hit @0.55 (n) | Base rate |",
        "|---|---|---|---|---|",
    ]
    for r in eval_results:
        h50 = f"{r['buy_hit_50']:.3f} ({r['buy_n_50']})" if r["buy_hit_50"] is not None else "— (0)"
        h55 = f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})" if r["buy_hit_55"] is not None else "— (0)"
        label = " ← baseline" if r["n_features"] == 29 else ""
        lines.append(
            f"| {r['n_features']}{label} | {r['holdout_auc']:.3f} | {h50} | {h55} | "
            f"{r['test_base_rate']:.3f} |"
        )

    lines += [
        "",
        "## Top 10 features by mean importance",
        "",
    ]
    for i, (feat_name, imp) in enumerate(ranked_features[:10]):
        lines.append(f"{i+1}. **{feat_name}** ({imp:.4f})")

    lines += [
        "",
        "## Bottom features (candidates for removal)",
        "",
    ]
    for i, (feat_name, imp) in enumerate(reversed(ranked_features[-10:])):
        lines.append(f"- {feat_name} ({imp:.5f})")

    if verdict == "SHIP":
        best_pruned = max(
            (r for r in eval_results if r["n_features"] < 29),
            key=lambda r: (r["buy_hit_55"] or 0.0),
        )
        optimal_feats = best_pruned["features"]
        lines += [
            "",
            "## Optimal feature subset (SHIP)",
            "",
            f"Top {best_pruned['n_features']} features promoted to SCALE_FREE_FEATURES "
            f"in pooled_model.py:",
            "",
            "```python",
            "SCALE_FREE_FEATURES = [",
        ]
        for f in optimal_feats:
            lines.append(f'    "{f}",')
        lines += ["```"]
    else:
        lines += [
            "",
            "## No promotion",
            "",
            "Pruning does not consistently improve W6 BUY@0.55 by >= 1pp. "
            "SCALE_FREE_FEATURES unchanged in pooled_model.py.",
        ]

    lines += ["", f"Tickers: {', '.join(TICKERS)}"]

    (OUT / "exp49_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Findings: {OUT / 'exp49_findings.md'}", flush=True)

    payload = {
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "ranked_features": ranked_features,
        "eval_results": eval_results,
        "exp41_w6_buy55_baseline": EXP41_W6_BUY55,
    }
    (OUT / "exp49_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results JSON: {OUT / 'exp49_results.json'}", flush=True)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("exp49: feature importance pruning (horizon=20, SCALE_FREE_FEATURES)", flush=True)
    print(f"  Feature set: {len(SCALE_FREE_FEATURES)} features", flush=True)
    print(f"  Tickers: {len(TICKERS)}", flush=True)

    # Step 1: importance ranking from W5 training data
    ranked = extract_importances()

    # Step 2: evaluate each pruned set on W6
    print(f"\nStep 2: evaluating pruned feature sets on W6 holdout "
          f"({W6_TEST_START} → {W6_TEST_END})", flush=True)

    eval_results = []
    for n_top in PRUNED_COUNTS:
        top_features = [f for f, _ in ranked[:n_top]]
        print(f"\n  Evaluating top-{n_top} features ...", flush=True)
        try:
            res = evaluate_feature_set(top_features)
            eval_results.append(res)
            print(
                f"    n={n_top}: AUC={res['holdout_auc']:.4f} | "
                f"BUY@.55={res['buy_hit_55']} (n={res['buy_n_55']}) | "
                f"base={res['test_base_rate']:.3f}",
                flush=True,
            )
        except Exception as exc:
            print(f"    n={n_top}: FAILED — {exc}", flush=True)

    if not eval_results:
        raise RuntimeError("All feature set evaluations failed")

    # Step 3: verdict
    verdict, verdict_reason = apply_verdict(eval_results)

    # Step 4: write findings
    write_findings(ranked, eval_results, verdict, verdict_reason)

    print(f"\nVERDICT: {verdict} — {verdict_reason}", flush=True)


if __name__ == "__main__":
    main()
