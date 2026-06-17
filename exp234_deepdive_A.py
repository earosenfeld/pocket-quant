"""
exp234 — Per-ticker best-config deep-dive, GROUP A = {NVDA, MSFT, AMZN}.

Different tickers may have different optimal configs (exp142 found per-ticker
lookbacks help). For each ticker we sweep a small grid of
    lookback_years {12, 20, 25, 30}  x  a few discrete GBM hyperparam sets
and pick the best-achievable config by W6 BUY@0.55, then OOS-validate the winner
on W3. We propose a per-ticker override ONLY if it beats the production default
on BOTH W6 (win) and W3 (holds) at n>=MIN_N — the reliability gate that kills the
in-sample-tuning trap (exp65/exp66/exp142).

Production default reference = lookback 20yr (TRAIN_LOOKBACK_YEARS=20) + default GBM
hyperparams. NOTE: MSFT/AMZN already carry exp63 Optuna overrides in
config_per_ticker_hp.json; we ALSO report how the best grid config compares to the
plain default so the proposal is apples-to-apples with the global default.

No test-set leakage: the grid is scored on W6 only; the W3 window is never used to
pick the winner — it only validates it, and W3 is absent from the W3-eval train set
(true transfer). Outputs are PROPOSED only — the operator reviews before applying.

Run: .venv/Scripts/python.exe exp234_deepdive_A.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# --- Config ---
TICKERS = ["NVDA", "MSFT", "AMZN"]
HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_N = 30                  # min predictions above 0.55 for a hit-rate to be trustworthy
MIN_TRAIN_ROWS = 300
W6_DELTA_WIN = 1.0          # best must beat default by >=+1.00pp on W6 (selection)
W3_DELTA_HOLD = 0.0         # best must hold >= default on W3 (OOS validation)

LOOKBACKS = [12, 20, 25, 30]
DEFAULT_LOOKBACK = 20       # production TRAIN_LOOKBACK_YEARS

# A few discrete GBM hyperparam sets. "default" mirrors production DEFAULT_PARAMS;
# the others reflect the shallow/low-lr/sparse shapes that exp63/exp224 Optuna kept
# converging to for this dataset.
HP_SETS = {
    "default": dict(n_estimators=100, max_depth=3, learning_rate=0.10, subsample=1.0,
                    min_samples_split=2, min_samples_leaf=1),
    "shallow": dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                    min_samples_split=5, min_samples_leaf=3),
    "sparse":  dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.7,
                    min_samples_split=10, min_samples_leaf=5),
    "deep":    dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                    min_samples_split=5, min_samples_leaf=2),
}

# Window definitions. For a lookback L, train start = window_start - L years.
W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"
# Max train span we ever fetch (30yr before the earlier window start), warmup folded in.
W6_TRAIN_END = pd.Timestamp(W6_START)
W3_TRAIN_END = pd.Timestamp(W3_START)


def _train_start(train_end: pd.Timestamp, lookback: int) -> str:
    return (train_end - pd.DateOffset(years=lookback)).strftime("%Y-%m-%d")


# ── Data helpers (verbatim shape from exp224/exp63) ─────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    try:
        raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  [{ticker}] fetch/feature failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    return feat


def feat_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float = 0.55) -> tuple[float | None, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else None
    return hit, n


def fit_eval(df_tr: pd.DataFrame, df_te: pd.DataFrame, params: dict) -> dict | None:
    """Train on df_tr, eval BUY@0.55 + AUC on df_te. Common features, winsor+RobustScaler."""
    if df_tr is None or df_te is None or len(df_tr) < MIN_TRAIN_ROWS or len(df_te) < 20:
        return None
    common = [c for c in feat_cols(df_tr) if c in feat_cols(df_te)]
    if not common:
        return None
    Xtr_raw = df_tr[common].to_numpy(dtype=np.float64)
    ytr = df_tr["Target"].to_numpy(dtype=np.float64)
    Xte_raw = df_te[common].to_numpy(dtype=np.float64)
    yte = df_te["Target"].to_numpy(dtype=np.float64)

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    gbm = GradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    gbm.fit(Xtr, ytr)
    preds = gbm.predict_proba(Xte)[:, 1]
    h, n = buy_hit(preds, yte)
    try:
        auc = float(roc_auc_score(yte, preds))
    except ValueError:
        auc = None
    return {
        "buy_hit_55": round(h, 4) if h is not None else None,
        "buy_n_55": n,
        "auc": round(auc, 4) if auc is not None else None,
        "n_train": int(len(ytr)),
    }


def slice_lookback(df_full: pd.DataFrame, train_end: pd.Timestamp, lookback: int) -> pd.DataFrame:
    start = train_end - pd.DateOffset(years=lookback)
    return df_full[df_full.index >= start].copy()


def run_ticker(ticker: str) -> dict | None:
    t0 = time.time()
    print(f"\n[{ticker}] building matrices", flush=True)
    # Build full train spans once (max lookback), then slice per lookback.
    w6_train_full = build_matrix(ticker, _train_start(W6_TRAIN_END, max(LOOKBACKS)), W6_START)
    w6_test = build_matrix(ticker, W6_START, W6_END)
    w3_train_full = build_matrix(ticker, _train_start(W3_TRAIN_END, max(LOOKBACKS)), W3_START)
    w3_test = build_matrix(ticker, W3_START, W3_END)
    if any(x is None for x in (w6_train_full, w6_test, w3_train_full, w3_test)):
        print(f"[{ticker}] matrix build failed — skip", flush=True)
        return None

    # --- W6 grid ---
    grid = []
    for lb in LOOKBACKS:
        df_tr = slice_lookback(w6_train_full, W6_TRAIN_END, lb)
        for hp_name, hp in HP_SETS.items():
            r = fit_eval(df_tr, w6_test, hp)
            if r is None:
                continue
            entry = {"lookback": lb, "hp": hp_name, **r}
            grid.append(entry)
            print(f"  [{ticker}/W6] lb={lb} hp={hp_name} "
                  f"hit={r['buy_hit_55']} n={r['buy_n_55']} rows={r['n_train']}", flush=True)

    if not grid:
        print(f"[{ticker}] empty W6 grid — skip", flush=True)
        return None

    # default reference (lookback 20, default hp) on W6 and W3
    def_w6 = next((g for g in grid if g["lookback"] == DEFAULT_LOOKBACK and g["hp"] == "default"), None)
    df_tr_w3_def = slice_lookback(w3_train_full, W3_TRAIN_END, DEFAULT_LOOKBACK)
    def_w3 = fit_eval(df_tr_w3_def, w3_test, HP_SETS["default"])

    # best config by W6 hit, guarded by n>=MIN_N
    eligible = [g for g in grid if g["buy_hit_55"] is not None and g["buy_n_55"] >= MIN_N]
    best = max(eligible, key=lambda g: g["buy_hit_55"]) if eligible else None

    # OOS: re-train best config on PRE-W3 with its lookback, eval on W3
    best_w3 = None
    if best is not None:
        df_tr_w3 = slice_lookback(w3_train_full, W3_TRAIN_END, best["lookback"])
        best_w3 = fit_eval(df_tr_w3, w3_test, HP_SETS[best["hp"]])

    def hit(x):
        return x["buy_hit_55"] if x and x.get("buy_hit_55") is not None else None

    w6_delta = w3_delta = None
    survivor = False
    if best and def_w6 and hit(best) is not None and hit(def_w6) is not None:
        w6_delta = round((hit(best) - hit(def_w6)) * 100, 2)
    if best_w3 and def_w3 and hit(best_w3) is not None and hit(def_w3) is not None:
        w3_delta = round((hit(best_w3) - hit(def_w3)) * 100, 2)
    if (w6_delta is not None and w3_delta is not None
            and best_w3 and best_w3["buy_n_55"] >= MIN_N and def_w3 and def_w3["buy_n_55"] >= MIN_N):
        survivor = (w6_delta >= W6_DELTA_WIN) and (w3_delta >= W3_DELTA_HOLD)

    # Is the winner just the default config? (then there's nothing to propose)
    is_default_cfg = bool(best and best["lookback"] == DEFAULT_LOOKBACK and best["hp"] == "default")
    if is_default_cfg:
        survivor = False

    print(f"[{ticker}] best=lb{best['lookback']}/{best['hp']} W6Δ={w6_delta}pp W3Δ={w3_delta}pp "
          f"SURVIVOR={survivor} ({time.time()-t0:.0f}s)" if best else f"[{ticker}] no eligible best", flush=True)

    return {
        "ticker": ticker,
        "default_w6": def_w6,
        "default_w3": def_w3,
        "best": best,
        "best_w3": best_w3,
        "w6_delta_pp": w6_delta,
        "w3_delta_pp": w3_delta,
        "best_is_default": is_default_cfg,
        "survivor": survivor,
        "grid": grid,
    }


def proposed_config(r: dict) -> dict:
    b = r["best"]
    hp = dict(HP_SETS[b["hp"]])
    return {
        "lookback_years": b["lookback"],
        "n_estimators": hp["n_estimators"],
        "max_depth": hp["max_depth"],
        "learning_rate": hp["learning_rate"],
        "subsample": hp["subsample"],
        "min_samples_split": hp["min_samples_split"],
        "min_samples_leaf": hp["min_samples_leaf"],
        "_hp_set": b["hp"],
    }


def write_outputs(results: list[dict]) -> None:
    (OUT / "exp234_results.json").write_text(
        json.dumps({"results": results,
                    "config": {"lookbacks": LOOKBACKS, "hp_sets": HP_SETS,
                               "min_n": MIN_N, "w6_delta_win": W6_DELTA_WIN,
                               "w3_delta_hold": W3_DELTA_HOLD}}, indent=2),
        encoding="utf-8",
    )

    survivors = [r for r in results if r["survivor"]]
    proposed = {r["ticker"]: proposed_config(r) for r in survivors}
    (OUT / "exp234_proposed.json").write_text(json.dumps(proposed, indent=2), encoding="utf-8")

    def hh(x):
        return f"{x['buy_hit_55']:.4f}" if x and x.get("buy_hit_55") is not None else "n/a"

    def nn(x):
        return str(x["buy_n_55"]) if x and x.get("buy_n_55") is not None else "—"

    def dd(v):
        return f"{v:+.2f}" if v is not None else "n/a"

    L = ["# exp234 — Per-Ticker Best-Config Deep-Dive (GROUP A: NVDA / MSFT / AMZN)", ""]
    verdict = "SHIP" if survivors else "NO-SHIP"
    L += [f"**VERDICT: {verdict}** — {len(survivors)} of {len(results)} tickers beat the production "
          "default on BOTH W6 and W3.", ""]
    L += [
        "## Method",
        "",
        f"- Grid per ticker: lookback {LOOKBACKS} x HP sets {list(HP_SETS)} (16 configs), "
        "scored on W6 BUY@0.55 only.",
        f"- Production default reference = lookback {DEFAULT_LOOKBACK}yr + default GBM hyperparams.",
        f"- Winner = highest W6 hit at n>={MIN_N}; OOS-validated by re-training on PRE-W3 "
        "(W3 absent from train) and evaluating on W3.",
        f"- Survival gate (reliability-first): W6 delta >= +{W6_DELTA_WIN:.1f}pp AND "
        f"W3 delta >= +{W3_DELTA_HOLD:.1f}pp, both at n>={MIN_N}, and winner != default config.",
        f"- Features/scaling identical to exp224 (winsor 1/99 + RobustScaler, {HORIZON}d target). "
        "No W3 leakage into selection.",
        "",
        "## Per-Ticker Summary",
        "",
        "| Ticker | default W6 hit (n) | best cfg | best W6 hit (n) | W6 Δpp | default W3 hit (n) | best W3 hit (n) | W3 Δpp | survives? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        b = r["best"]
        cfg = f"lb{b['lookback']}/{b['hp']}" if b else "—"
        L.append(
            f"| {r['ticker']} | {hh(r['default_w6'])} ({nn(r['default_w6'])}) | {cfg} | "
            f"{hh(b)} ({nn(b)}) | {dd(r['w6_delta_pp'])} | "
            f"{hh(r['default_w3'])} ({nn(r['default_w3'])}) | {hh(r['best_w3'])} ({nn(r['best_w3'])}) | "
            f"{dd(r['w3_delta_pp'])} | {'**YES**' if r['survivor'] else 'no'} |"
        )

    L += ["", "## Recommended Per-Ticker Configs", ""]
    if survivors:
        for r in survivors:
            p = proposed_config(r)
            L.append(
                f"- **{r['ticker']}**: lookback={p['lookback_years']}yr, hp={p['_hp_set']} "
                f"(n_est={p['n_estimators']}, depth={p['max_depth']}, lr={p['learning_rate']}, "
                f"sub={p['subsample']}) — W6 {r['w6_delta_pp']:+.2f}pp / W3 {r['w3_delta_pp']:+.2f}pp."
            )
        L += ["", "See `output/exp234_proposed.json`. **Do NOT auto-apply — the operator reviews "
              "(same as exp63/exp224).**"]
    else:
        L += ["None. No ticker beat the default on BOTH windows at n>=%d — consistent with the "
              "ML-ceiling theme; the production default (lookback %dyr + default GBM) is already "
              "near-optimal for NVDA/MSFT/AMZN, and grid winners on W6 fail to transfer to W3." %
              (MIN_N, DEFAULT_LOOKBACK)]
        # surface the W6-only near-misses for transparency
        nm = [r for r in results if r["w6_delta_pp"] is not None and r["w6_delta_pp"] >= W6_DELTA_WIN
              and not r["survivor"]]
        if nm:
            L += ["", "W6-only near-misses (failed W3 OOS — do NOT apply):"]
            for r in nm:
                b = r["best"]
                L.append(f"- {r['ticker']}: lb{b['lookback']}/{b['hp']} W6 {dd(r['w6_delta_pp'])}pp "
                         f"but W3 {dd(r['w3_delta_pp'])}pp"
                         + (" (W3 produced <1 BUY@0.55 for this config — unmeasurable OOS)"
                            if r['w3_delta_pp'] is None else ""))

    L += ["", "## Caveats", "",
          "- Single W6 selection window + single W3 OOS window; BUY@0.55 hit on overlapping 20d "
          "targets, not portfolio Sharpe.",
          "- NVDA at lookback 25/30 is capped by its 1999 IPO (yfinance returns from listing), so "
          "those rows ~= max-available history.",
          "- exp187 invariant: per-ticker ML hyperparams/lookbacks do NOT move the strategy_backtest "
          "harness (it uses `_trailing_ml_proxy`, never trained models) — impact is on the live "
          "runner.py per-ticker model only.",
          ""]

    (OUT / "exp234_findings.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nWrote findings ({len(survivors)} survivors). Verdict={verdict}", flush=True)


def main() -> None:
    print(f"exp234: per-ticker deep-dive GROUP A {TICKERS}", flush=True)
    results: list[dict] = []
    for t in TICKERS:
        try:
            r = run_ticker(t)
        except Exception as e:
            print(f"[{t}] ERROR: {e}", flush=True)
            r = None
        if r is not None:
            results.append(r)
            # checkpoint after each ticker
            (OUT / "exp234_results.json").write_text(
                json.dumps({"results": results, "partial": True}, indent=2), encoding="utf-8")
    if not results:
        print("No results.", flush=True)
        return
    write_outputs(results)
    n_surv = sum(r["survivor"] for r in results)
    print(f"\n{'='*60}\nDONE: {n_surv}/{len(results)} configs beat default OOS", flush=True)


if __name__ == "__main__":
    main()
