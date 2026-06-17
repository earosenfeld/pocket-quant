"""
exp140 — Per-Ticker Max-History Subset Analysis

Refines exp72 by isolating long-life tickers. exp72 found 20yr > 12yr > max on AGGREGATE,
but its 5-ticker sample mixed long-history names with newer ones. Hypothesis: max-history
hurt because pre-IPO synthetic noise dragged some tickers down; for tickers with TRUE
30+yr history, more data may help.

This experiment trains 4 lookback variants (12/20/25/30yr) on ~20 long-life tickers,
evaluates on identical W6 holdout, and identifies any tickers warranting a per-ticker
lookback_years override in config_per_ticker_hp.json.

Run: .venv/Scripts/python.exe exp140_max_history_subset.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────

# Long-life candidates (verified >25yr available data; CSCO starts 1990-02).
CANDIDATE_TICKERS = [
    "AAPL", "MSFT", "KO", "JNJ", "T", "XOM", "IBM", "JPM", "BAC", "DIS",
    "MMM", "PG", "GE", "INTC", "WMT", "MCD", "HD", "BA", "CAT", "ORCL", "CSCO",
]

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42

W6_START = "2022-04-01"
W6_END = "2025-04-01"

# Four training configs (all end at W6_START)
TRAIN_CONFIGS = {
    "12yr": "2010-04-01",
    "20yr": "2002-04-01",  # current production
    "25yr": "1997-04-01",
    "30yr": "1992-04-01",
}

MIN_HISTORY_START_FOR_30YR = "1992-04-01"

DEFAULT_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


# ── Data helpers ──────────────────────────────────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
    except Exception as e:
        print(f"  [{ticker}] fetch failed: {e}", flush=True)
        return None
    if len(raw) == 0:
        return None
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] feature compute failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 100:
        return None
    return feat


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def align_and_scale(df_train: pd.DataFrame, df_test: pd.DataFrame):
    cols_tr = feature_cols(df_train)
    cols_te = feature_cols(df_test)
    common = [c for c in cols_tr if c in cols_te]
    if not common:
        return None, None, None, None
    X_tr = df_train[common].to_numpy(dtype=np.float64)
    y_tr = df_train["Target"].to_numpy(dtype=np.float64)
    X_te = df_test[common].to_numpy(dtype=np.float64)
    y_te = df_test["Target"].to_numpy(dtype=np.float64)
    lo = np.percentile(X_tr, 1, axis=0)
    hi = np.percentile(X_tr, 99, axis=0)
    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.clip(X_tr, lo, hi))
    X_te = scaler.transform(np.clip(X_te, lo, hi))
    return X_tr, y_tr, X_te, y_te


def w6_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = float("nan")
    try:
        brier = float(brier_score_loss(y_true, probs))
    except Exception:
        brier = float("nan")
    try:
        ll = float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
    except Exception:
        ll = float("nan")
    mask55 = probs >= 0.55
    n55 = int(mask55.sum())
    hit55 = float(y_true[mask55].mean()) if n55 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "log_loss": round(ll, 4) if not np.isnan(ll) else None,
        "brier": round(brier, 4) if not np.isnan(brier) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


# ── Per-ticker experiment ─────────────────────────────────────────────────────

def check_history(ticker: str) -> tuple[bool, str]:
    """Verify ticker has data on/before 1992-04-01 (for 30yr lookback)."""
    try:
        raw = fetch_ohlcv(ticker, "1985-01-01", "1993-01-01", use_cache=True)
    except Exception as e:
        return False, f"fetch failed: {e}"
    if len(raw) == 0:
        return False, "no early data"
    first = raw.index[0]
    return first <= pd.Timestamp(MIN_HISTORY_START_FOR_30YR), first.strftime("%Y-%m-%d")


def run_ticker(ticker: str) -> dict | None:
    print(f"\n{'='*60}\n[{ticker}] exp140 start", flush=True)
    df_w6 = build_matrix(ticker, W6_START, W6_END)
    if df_w6 is None:
        print(f"[{ticker}] W6 matrix failed — skipping", flush=True)
        return None

    results_by_config: dict[str, dict] = {}
    for cfg_name, train_start in TRAIN_CONFIGS.items():
        df_train = build_matrix(ticker, train_start, W6_START)
        if df_train is None:
            print(f"[{ticker}/{cfg_name}] train matrix failed", flush=True)
            continue
        n_train = len(df_train)
        train_years = round((pd.Timestamp(W6_START) - pd.Timestamp(train_start)).days / 365.25, 1)

        X_tr, y_tr, X_w6, y_w6 = align_and_scale(df_train, df_w6)
        if X_tr is None:
            continue
        gbm = GradientBoostingClassifier(**DEFAULT_PARAMS)
        gbm.fit(X_tr, y_tr)
        probs_w6 = gbm.predict_proba(X_w6)[:, 1]
        m_w6 = w6_metrics(y_w6, probs_w6)
        print(
            f"  [{ticker}/{cfg_name}] n_train={n_train} "
            f"AUC={m_w6['auc']} BUY@.55={m_w6['buy_hit_55']}(n={m_w6['buy_n_55']}) "
            f"LL={m_w6['log_loss']}",
            flush=True,
        )
        results_by_config[cfg_name] = {
            "train_start": train_start,
            "train_years": train_years,
            "n_train": n_train,
            "w6": m_w6,
        }

    if not results_by_config:
        return None
    return {"ticker": ticker, "configs": results_by_config}


# ── Aggregation ───────────────────────────────────────────────────────────────

def agg_hit55(all_results: list[dict], cfg: str) -> tuple[float | None, int]:
    total_correct = 0.0
    total_n = 0
    for r in all_results:
        m = r["configs"].get(cfg, {}).get("w6", {})
        hit = m.get("buy_hit_55")
        n = m.get("buy_n_55", 0)
        if hit is not None and n > 0:
            total_correct += hit * n
            total_n += n
    if total_n == 0:
        return None, 0
    return total_correct / total_n, total_n


def agg_metric(all_results: list[dict], cfg: str, key: str) -> float | None:
    vals = []
    for r in all_results:
        v = r["configs"].get(cfg, {}).get("w6", {}).get(key)
        if v is not None:
            vals.append(v)
    return round(float(np.mean(vals)), 4) if vals else None


# ── Findings ──────────────────────────────────────────────────────────────────

def per_ticker_best(r: dict) -> str | None:
    """Best config for a ticker by BUY@0.55 (tie-break: lower log_loss)."""
    best_cfg = None
    best = (-1.0, float("inf"))
    for cfg_name, cfg in r["configs"].items():
        w = cfg["w6"]
        hit = w.get("buy_hit_55")
        ll = w.get("log_loss")
        n = w.get("buy_n_55", 0)
        if hit is None or n < 20:
            continue
        key = (hit, -ll if ll is not None else 0.0)
        if key > best:
            best = key
            best_cfg = cfg_name
    return best_cfg


def write_findings(all_results: list[dict], excluded: list[tuple[str, str]]) -> dict:
    lines = [
        "# exp140 — Per-Ticker Max-History Subset Analysis",
        "",
        "**Question:** For tickers with TRUE 30+yr history, does max-history beat the 20yr production cap?",
        "",
        "Refines exp72 (which found 20yr > 12yr > max on aggregate) by isolating long-life tickers — "
        "the hypothesis is that pre-IPO synthetic noise hurt the exp72 'max' bucket for tickers with "
        "<20yr history, but ≥25yr trained models may help long-history names.",
        "",
        f"**Tickers tested:** {', '.join(r['ticker'] for r in all_results)}",
        f"**W6 holdout:** {W6_START} → {W6_END}",
        "**Hyperparams:** production GBM defaults (n_estimators=100, max_depth=3, lr=0.1)",
        "",
    ]
    if excluded:
        lines.append("**Excluded (insufficient pre-1992 history):**")
        for tkr, reason in excluded:
            lines.append(f"- {tkr}: {reason}")
        lines.append("")

    lines += [
        "---",
        "",
        "## Per-ticker W6 BUY@0.55 (and AUC)",
        "",
        "| Ticker | 12yr hit (n) | 20yr hit (n) | 25yr hit (n) | 30yr hit (n) | best | Δ best vs 20yr (pp) |",
        "|--------|-------------|-------------|-------------|-------------|------|-----|",
    ]

    proposed_overrides: dict[str, dict] = {}

    def fmt(cfg: dict | None) -> str:
        if cfg is None:
            return "N/A"
        w = cfg["w6"]
        hit = w.get("buy_hit_55")
        n = w.get("buy_n_55", 0)
        if hit is None:
            return "N/A"
        return f"{hit:.4f} ({n})"

    for r in all_results:
        ticker = r["ticker"]
        row_cells = [fmt(r["configs"].get(c)) for c in ["12yr", "20yr", "25yr", "30yr"]]
        best = per_ticker_best(r) or "-"
        hit20 = r["configs"].get("20yr", {}).get("w6", {}).get("buy_hit_55")
        hit_best = r["configs"].get(best, {}).get("w6", {}).get("buy_hit_55") if best != "-" else None
        delta = ""
        if hit20 is not None and hit_best is not None:
            d = (hit_best - hit20) * 100
            delta = f"{d:+.2f}"
            # Override criterion: best is a non-20yr config AND lift >= 1pp AND n >= 30
            n_best = r["configs"].get(best, {}).get("w6", {}).get("buy_n_55", 0)
            if (best != "20yr" and d >= 1.0 and n_best >= 30):
                proposed_overrides[ticker] = {
                    "lookback_years": int(best.replace("yr", "")),
                    "buy_hit_55_20yr": hit20,
                    "buy_hit_55_best": hit_best,
                    "buy_n_55_best": n_best,
                    "lift_pp": round(d, 2),
                    "rationale": f"exp140: {best} lookback +{d:.2f}pp vs 20yr baseline on W6",
                }
        lines.append(f"| {ticker} | {row_cells[0]} | {row_cells[1]} | {row_cells[2]} | {row_cells[3]} | {best} | {delta} |")

    # Aggregate
    lines += ["", "---", "", "## Aggregate (N-weighted BUY@0.55)", ""]
    lines.append("| Config | Agg BUY@0.55 | Total n | Agg AUC | Agg log_loss | Δ vs 20yr (pp) |")
    lines.append("|--------|-------------|--------|---------|-------------|-----|")
    h20, _ = agg_hit55(all_results, "20yr")
    for cfg in ["12yr", "20yr", "25yr", "30yr"]:
        h, n = agg_hit55(all_results, cfg)
        a = agg_metric(all_results, cfg, "auc")
        ll = agg_metric(all_results, cfg, "log_loss")
        h_str = f"{h:.4f}" if h is not None else "N/A"
        a_str = f"{a:.4f}" if a is not None else "N/A"
        ll_str = f"{ll:.4f}" if ll is not None else "N/A"
        delta = "baseline" if cfg == "20yr" else (
            f"{(h - h20) * 100:+.2f}" if h is not None and h20 is not None else "N/A"
        )
        lines.append(f"| {cfg} | {h_str} | {n} | {a_str} | {ll_str} | {delta} |")

    # Summary / verdict
    lines += ["", "---", "", "## Analysis", ""]
    n_30_wins = sum(1 for r in all_results if per_ticker_best(r) == "30yr")
    n_25_wins = sum(1 for r in all_results if per_ticker_best(r) == "25yr")
    n_20_wins = sum(1 for r in all_results if per_ticker_best(r) == "20yr")
    n_12_wins = sum(1 for r in all_results if per_ticker_best(r) == "12yr")
    lines.append(f"- 30yr wins: {n_30_wins} tickers")
    lines.append(f"- 25yr wins: {n_25_wins} tickers")
    lines.append(f"- 20yr wins: {n_20_wins} tickers (current production cap)")
    lines.append(f"- 12yr wins: {n_12_wins} tickers")
    lines.append("")
    lines.append(f"- Tickers warranting per-ticker override (>=1pp lift over 20yr, n>=30): **{len(proposed_overrides)}**")
    for tkr, p in proposed_overrides.items():
        lines.append(
            f"  - **{tkr}**: {p['lookback_years']}yr (+{p['lift_pp']:.2f}pp, n={p['buy_n_55_best']})"
        )

    # Verdict
    lines += ["", "## VERDICT", ""]
    h25, _ = agg_hit55(all_results, "25yr")
    h30, _ = agg_hit55(all_results, "30yr")
    agg_delta_25 = (h25 - h20) * 100 if h25 is not None and h20 is not None else None
    agg_delta_30 = (h30 - h20) * 100 if h30 is not None and h20 is not None else None

    if proposed_overrides:
        verdict = (
            f"**SHIP per-ticker overrides** — {len(proposed_overrides)} ticker(s) warrant longer "
            f"lookback. Aggregate 30yr vs 20yr: "
            f"{agg_delta_30:+.2f}pp" if agg_delta_30 is not None else "INCONCLUSIVE"
        )
        recommendation = (
            "Add per-ticker `lookback_years` entries to config_per_ticker_hp.json for: "
            + ", ".join(proposed_overrides.keys())
            + ". Keep global TRAIN_LOOKBACK_YEARS=20."
        )
    elif agg_delta_30 is not None and agg_delta_30 >= 0.5:
        verdict = f"**MARGINAL** — aggregate 30yr +{agg_delta_30:.2f}pp but no single ticker meets >=1pp / n>=30 bar."
        recommendation = "Hold TRAIN_LOOKBACK_YEARS=20. Re-test if larger ticker subset becomes available."
    else:
        verdict = "**20yr cap confirmed** — no per-ticker overrides warranted, no aggregate lift from longer history."
        recommendation = "Keep TRAIN_LOOKBACK_YEARS=20. No changes to config_per_ticker_hp.json."

    lines.append(verdict)
    lines.append("")
    lines.append(f"**Recommendation:** {recommendation}")
    lines.append("")
    lines.append(f"- Experiment date: 2026-05-23")
    lines.append(f"- Eval: identical W6 holdout, PurgedTimeSeriesSplit conceptually matches production (single-fit GBM, no CV here — matches exp72 methodology)")

    (OUT / "exp140_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT / 'exp140_findings.md'}", flush=True)

    # JSON dump
    summary = {
        "experiment": "exp140",
        "date": "2026-05-23",
        "w6_holdout": [W6_START, W6_END],
        "configs": {
            cfg: {
                "agg_buy_hit_55": (agg_hit55(all_results, cfg)[0] if agg_hit55(all_results, cfg)[0] is not None else None),
                "agg_n_55": agg_hit55(all_results, cfg)[1],
                "agg_auc": agg_metric(all_results, cfg, "auc"),
                "agg_log_loss": agg_metric(all_results, cfg, "log_loss"),
                "agg_brier": agg_metric(all_results, cfg, "brier"),
            }
            for cfg in ["12yr", "20yr", "25yr", "30yr"]
        },
        "excluded": [{"ticker": t, "reason": r} for t, r in excluded],
        "tickers_tested": [r["ticker"] for r in all_results],
        "per_ticker_best": {r["ticker"]: per_ticker_best(r) for r in all_results},
        "proposed_overrides": proposed_overrides,
        "verdict": verdict,
        "recommendation": recommendation,
        "per_ticker": all_results,
    }
    (OUT / "exp140_results.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (OUT / "exp140_proposed_config_overrides.json").write_text(
        json.dumps(proposed_overrides, indent=2), encoding="utf-8"
    )
    print(f"Wrote {OUT / 'exp140_results.json'}", flush=True)
    print(f"Wrote {OUT / 'exp140_proposed_config_overrides.json'}", flush=True)
    return summary


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"exp140 — Per-Ticker Max-History Subset", flush=True)
    print(f"Candidate tickers: {len(CANDIDATE_TICKERS)}", flush=True)

    qualified = []
    excluded = []
    for t in CANDIDATE_TICKERS:
        ok, info = check_history(t)
        if ok:
            qualified.append(t)
            print(f"  {t}: OK (first={info})", flush=True)
        else:
            excluded.append((t, info))
            print(f"  {t}: EXCLUDED ({info})", flush=True)

    print(f"\nQualified: {len(qualified)} / Excluded: {len(excluded)}", flush=True)

    all_results: list[dict] = []
    for t in qualified:
        r = run_ticker(t)
        if r is not None:
            all_results.append(r)

    if not all_results:
        print("ERROR: no results", flush=True)
        sys.exit(1)

    summary = write_findings(all_results, excluded)
    print("\n--- VERDICT ---", flush=True)
    print(summary["verdict"], flush=True)
    print(summary["recommendation"], flush=True)


if __name__ == "__main__":
    main()
