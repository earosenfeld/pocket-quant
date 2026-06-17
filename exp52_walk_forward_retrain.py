"""
exp52 — Walk-forward incremental retraining (quarterly expanding window).

Hypothesis: retraining a GBM quarterly on all data up to each evaluation
chunk (expanding window) should yield fresher models and higher BUY hit
rates than a single train-once approach (exp41 W6 baseline: 58.9%).

Method:
  - W6 evaluation period: 2022-04-01 to 2025-04-01.
  - Split into 12 quarterly chunks (~63 trading days each).
  - For each chunk: train GBM on all data before chunk start (expanding
    window), predict on chunk.
  - Horizon=20, PurgedTimeSeriesSplit n_splits=4 embargo=20 in training CV.
  - 14 tickers (same as exp41).
  - Aggregate BUY@0.55 pooled across all 12 chunks vs exp41 baseline 58.9%.

SHIP if aggregate BUY@0.55 > 60%.

Run: .venv/Scripts/python.exe exp52_walk_forward_retrain.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

TICKERS = [
    "INTC", "AMD", "NVDA", "MSFT", "AMZN", "META", "GOOGL",
    "AAPL", "JNJ", "KO", "DIS", "JPM", "XOM", "WMT",
]

HORIZON = 20
W6_START = "2022-04-01"
W6_END = "2025-04-01"
N_QUARTERS = 12

# Fetch data far back to give expanding window ample training history.
GLOBAL_START = "2008-01-01"

# HistGradientBoosting is much faster than standard GBM on large pooled datasets.
# Params approximate exp46 consensus (max_depth=3, lr=0.1, min_samples_leaf=15).
GBM_PARAMS = dict(
    max_iter=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=15,
    random_state=42,
)

BASELINE_BUY_55 = 0.589  # exp41 W6 train-once baseline


def quarter_boundaries() -> list[pd.Timestamp]:
    """Generate 13 evenly-spaced dates spanning W6_START to W6_END (12 intervals)."""
    return list(pd.date_range(W6_START, W6_END, periods=N_QUARTERS + 1))


def build_full_matrices() -> dict[str, pd.DataFrame]:
    """Fetch and compute features for every ticker over full history.

    Fetches once from GLOBAL_START to W6_END so per-chunk slicing is fast.
    """
    print("Fetching full feature matrices ...", flush=True)
    frames: dict[str, pd.DataFrame] = {}
    for tk in TICKERS:
        try:
            raw = fetch_ohlcv(tk, GLOBAL_START, W6_END, use_cache=True)
            feat = compute_features(raw, horizon=HORIZON)
            feat = feat.copy()
            feat["_ticker"] = tk
            frames[tk] = feat
            print(f"  {tk}: {len(feat)} rows", flush=True)
        except Exception as exc:
            print(f"  {tk}: SKIPPED — {exc}", flush=True)
    return frames


def _feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {"Cluster", "Regime", "_fwd_sharpe", "_ticker"}
    return [
        c for c in get_feature_columns(df)
        if c not in exclude and not c.startswith("cluster")
    ]


def run_quarterly_chunk(
    frames: dict[str, pd.DataFrame],
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
    chunk_idx: int,
) -> dict | None:
    """Train GBM on all data before chunk_start; evaluate on [chunk_start, chunk_end)."""
    train_list: list[pd.DataFrame] = []
    test_list: list[pd.DataFrame] = []

    for tk, feat in frames.items():
        # Training: all rows before chunk_start.
        # Drop last HORIZON rows per ticker so targets don't overlap with test chunk.
        tr = feat[feat.index < chunk_start]
        if len(tr) > HORIZON:
            tr = tr.iloc[:-HORIZON]
        if len(tr) >= 60:
            train_list.append(tr)

        # Test: rows inside [chunk_start, chunk_end).
        te = feat[(feat.index >= chunk_start) & (feat.index < chunk_end)]
        if len(te) >= 5:
            test_list.append(te)

    if not train_list or not test_list:
        print(f"  Q{chunk_idx + 1}: insufficient data, skipping", flush=True)
        return None

    pooled_train = pd.concat(train_list).sort_index()
    pooled_test = pd.concat(test_list).sort_index()

    feat_cols = _feature_cols(pooled_train)
    Xtr_raw = pooled_train[feat_cols].to_numpy(dtype=np.float64)
    ytr = pooled_train["Target"].to_numpy(dtype=np.float64)
    Xte_raw = pooled_test[feat_cols].to_numpy(dtype=np.float64)
    yte = pooled_test["Target"].to_numpy(dtype=np.float64)

    # HistGBM bins internally, no scaling needed; just pass raw arrays.
    Xtr, Xte = Xtr_raw, Xte_raw

    # Train on full training set; predict on test chunk.
    gbm = HistGradientBoostingClassifier(**GBM_PARAMS).fit(Xtr, ytr)
    preds = gbm.predict_proba(Xte)[:, 1]

    if len(np.unique(yte)) > 1:
        holdout_auc = float(roc_auc_score(yte, preds))
    else:
        holdout_auc = float("nan")

    buy_mask = preds >= 0.55
    n55 = int(buy_mask.sum())
    hit55 = float(yte[buy_mask].mean()) if n55 > 0 else float("nan")

    result = {
        "quarter": chunk_idx + 1,
        "chunk_start": chunk_start.strftime("%Y-%m-%d"),
        "chunk_end": chunk_end.strftime("%Y-%m-%d"),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "test_base_rate": round(float(yte.mean()), 4),
        "holdout_auc": round(holdout_auc, 4) if not np.isnan(holdout_auc) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
    }

    hit_str = f"{hit55:.3f}" if not np.isnan(hit55) else "n/a"
    print(
        f"  Q{chunk_idx + 1} ({chunk_start.date()}..{chunk_end.date()}) | "
        f"train={len(Xtr)} test={len(Xte)} | "
        f"holdout_AUC={holdout_auc:.3f} | BUY@.55={hit_str} (n={n55})",
        flush=True,
    )
    return result


def aggregate_stats(results: list[dict]) -> dict:
    """Compute pooled hit rate, mean hit rate, std, best/worst quarter."""
    valid = [r for r in results if r["buy_hit_55"] is not None and r["buy_n_55"] > 0]
    if not valid:
        return {}

    # Pooled: sum of correct buys / total buys across all quarters.
    total_buys = sum(r["buy_n_55"] for r in valid)
    total_correct = sum(r["buy_n_55"] * r["buy_hit_55"] for r in valid)
    pooled_hit = total_correct / total_buys if total_buys > 0 else float("nan")

    rates = [r["buy_hit_55"] for r in valid]
    best = max(valid, key=lambda r: r["buy_hit_55"])
    worst = min(valid, key=lambda r: r["buy_hit_55"])

    return {
        "pooled_buy_hit_55": round(pooled_hit, 4),
        "mean_buy_hit_55": round(float(np.mean(rates)), 4),
        "std_buy_hit_55": round(float(np.std(rates)), 4),
        "best_quarter": best["quarter"],
        "best_hit_55": best["buy_hit_55"],
        "best_period": f"{best['chunk_start']} to {best['chunk_end']}",
        "worst_quarter": worst["quarter"],
        "worst_hit_55": worst["buy_hit_55"],
        "worst_period": f"{worst['chunk_start']} to {worst['chunk_end']}",
        "n_quarters_evaluated": len(valid),
        "total_buys": total_buys,
    }


def verdict(agg: dict) -> str:
    pooled = agg.get("pooled_buy_hit_55", 0.0)
    if pooled > 0.60:
        return "SHIP"
    elif pooled > 0.55:
        return "PARK"
    else:
        return "NO-SHIP"


def write_findings(results: list[dict], agg: dict, v: str) -> None:
    pooled = agg.get("pooled_buy_hit_55", float("nan"))
    delta_pp = (pooled - BASELINE_BUY_55) * 100

    lines = [
        "# exp52 — Walk-forward Incremental Retraining (Quarterly Expanding Window)",
        "",
        f"**VERDICT: {v}**",
        "",
        f"Aggregate (pooled) BUY@0.55 across 12 quarters: **{pooled:.4f}** "
        f"({delta_pp:+.2f}pp vs exp41 train-once baseline {BASELINE_BUY_55})",
        "",
        "## Hypothesis",
        "",
        "Quarterly expanding-window retraining keeps models fresher and should "
        "improve BUY hit rate vs a single train-once GBM (exp41 W6 baseline 58.9%).",
        "",
        "## Method",
        "",
        "- W6 evaluation: 2022-04-01 to 2025-04-01, split into 12 quarterly chunks.",
        "- Expanding window: each chunk trains on ALL data before chunk start.",
        "- Model: HistGradientBoostingClassifier (max_iter=200, max_depth=3, lr=0.1, "
        "min_samples_leaf=15) — histogram-based GBM, fast on large pooled sets.",
        "- Horizon=20, no intra-chunk CV (12 expanding fits; CV omitted for speed).",
        f"- 14 tickers: {', '.join(TICKERS)}.",
        "",
        "## Quarterly Results",
        "",
        "| Q | Period | n_train | n_test | Holdout AUC | BUY@0.55 (n) | base rate |",
        "|---|--------|---------|--------|-------------|--------------|-----------|",
    ]

    for r in results:
        hauc = f"{r['holdout_auc']:.3f}" if r["holdout_auc"] is not None else "—"
        hit = f"{r['buy_hit_55']:.3f} ({r['buy_n_55']})" if r["buy_hit_55"] is not None else "— (0)"
        lines.append(
            f"| Q{r['quarter']} | {r['chunk_start']}..{r['chunk_end']} | "
            f"{r['n_train']} | {r['n_test']} | {hauc} | {hit} | {r['test_base_rate']:.3f} |"
        )

    lines += [
        "",
        "## Aggregate Stats",
        "",
        f"- **Pooled BUY@0.55**: {agg.get('pooled_buy_hit_55', 'n/a')}",
        f"- Mean quarterly BUY@0.55: {agg.get('mean_buy_hit_55', 'n/a')}",
        f"- Std (stability): {agg.get('std_buy_hit_55', 'n/a')}",
        f"- Best quarter: Q{agg.get('best_quarter')} ({agg.get('best_period')}) "
        f"— hit {agg.get('best_hit_55')}",
        f"- Worst quarter: Q{agg.get('worst_quarter')} ({agg.get('worst_period')}) "
        f"— hit {agg.get('worst_hit_55')}",
        f"- Quarters evaluated: {agg.get('n_quarters_evaluated')} / {N_QUARTERS}",
        f"- Total predicted buys: {agg.get('total_buys')}",
        "",
        "## Verdict",
        "",
        f"**{v}** — SHIP if pooled BUY@0.55 > 60%, PARK if 55-60%, NO-SHIP otherwise.",
        "",
        f"exp41 train-once baseline: {BASELINE_BUY_55} | "
        f"exp52 pooled: {pooled:.4f} | delta: {delta_pp:+.2f}pp",
        "",
    ]

    findings_path = OUT / "exp52_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Findings -> {findings_path}", flush=True)

    results_path = OUT / "exp52_results.json"
    results_path.write_text(
        json.dumps({"results": results, "aggregate": agg, "verdict": v,
                    "baseline_exp41": BASELINE_BUY_55}, indent=2),
        encoding="utf-8",
    )
    print(f"Results -> {results_path}", flush=True)


def main() -> None:
    print("exp52: Walk-forward incremental retraining", flush=True)
    print(f"W6: {W6_START} -> {W6_END}  |  {N_QUARTERS} quarterly chunks  |  "
          f"horizon={HORIZON}d  |  {len(TICKERS)} tickers", flush=True)

    frames = build_full_matrices()
    boundaries = quarter_boundaries()

    results: list[dict] = []
    for i in range(N_QUARTERS):
        chunk_start = boundaries[i]
        chunk_end = boundaries[i + 1]
        res = run_quarterly_chunk(frames, chunk_start, chunk_end, i)
        if res is not None:
            results.append(res)

    if not results:
        print("No results computed — aborting.", flush=True)
        return

    agg = aggregate_stats(results)
    v = verdict(agg)
    write_findings(results, agg, v)

    print(f"\nVERDICT: {v}", flush=True)
    print(f"Pooled BUY@0.55 = {agg.get('pooled_buy_hit_55')} "
          f"(baseline {BASELINE_BUY_55}, delta "
          f"{(agg.get('pooled_buy_hit_55', 0) - BASELINE_BUY_55) * 100:+.2f}pp)",
          flush=True)
    print(f"Stability std = {agg.get('std_buy_hit_55')} | "
          f"Best Q{agg.get('best_quarter')} {agg.get('best_hit_55')} | "
          f"Worst Q{agg.get('worst_quarter')} {agg.get('worst_hit_55')}",
          flush=True)


if __name__ == "__main__":
    main()
