"""
exp236 — Per-ticker best-config deep-dive, GROUP C = {TSLA, AMD, PLTR, COST}

Mirror of exp234/exp235 for Group C. For each ticker, grid-search
  lookback_years ∈ {12, 20, 25, 30}  ×  GBM hyperparam set ∈ {default, deep, reg}
on the W6 holdout (2022-04-01..2025-04-01), pick the config with the best
N-weighted BUY@0.55 hit-rate (n>=MIN_N), then OOS-validate on W3
(2019-04-01..2022-04-01).

Reliability-first standard (exp142): a per-ticker override is PROPOSED only if
its best W6 config beats the DEFAULT config (lookback=20, default GBM) on BOTH
W6 AND W3 by >= MIN_LIFT_PP. Otherwise treat as W6-overfit noise -> do not ship.

Protocol matches exp233/exp215/exp72:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - per-ticker GBM, RobustScaler + 1/99 winsorization
  - N-weighted BUY@0.55 hit-rate + AUC
  - default = lookback 20yr + default GBM (production baseline)

Efficiency: fetch raw OHLCV once per (ticker, window) at max lookback (30yr) +
3-retry cache, then slice the feature frame by date for each candidate lookback.

Run: .venv/Scripts/python.exe exp236_deepdive_C.py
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

from data_pipeline import compute_features, fetch_ohlcv, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────────
TICKERS = ["TSLA", "AMD", "PLTR", "COST"]

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_N = 15          # minimum BUY@0.55 signals to trust a config
MIN_LIFT_PP = 1.0   # required lift vs default on BOTH windows (pp)

DEFAULT_LOOKBACK = 20
LOOKBACKS = [12, 20, 25, 30]
MAX_LOOKBACK = max(LOOKBACKS)

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

GBM_SETS = {
    "default": dict(n_estimators=100, max_depth=3, learning_rate=0.1,
                    subsample=1.0, min_samples_leaf=1, random_state=RANDOM_STATE),
    "deep":    dict(n_estimators=150, max_depth=4, learning_rate=0.05,
                    subsample=0.8, min_samples_leaf=5, random_state=RANDOM_STATE),
    "reg":     dict(n_estimators=200, max_depth=2, learning_rate=0.05,
                    subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE),
}
DEFAULT_HP = "default"


# ── Data helpers ──────────────────────────────────────────────────────────────

def _fetch_raw(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            df = fetch_ohlcv(ticker, start, end, use_cache=True)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"  [{ticker}] fetch attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    return None


def build_matrix(raw: pd.DataFrame, window_start: str) -> pd.DataFrame | None:
    try:
        feat = compute_features(raw, horizon=HORIZON)
    except Exception as e:
        print(f"  build failed: {e}", flush=True)
        return None
    feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]  # last HORIZON rows: forward return not observable
    feat = feat.dropna()
    if len(feat) < 60:
        return None
    return feat


def base_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in get_feature_columns(df)
            if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker", "Target")
            and not c.startswith("cluster")]


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    m55 = probs >= 0.55
    n55 = int(m55.sum())
    hit55 = float(y_true[m55].mean()) if n55 > 0 else float("nan")
    return {
        "auc": round(auc, 4) if not np.isnan(auc) else None,
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


def fit_gbm(Xtr, ytr, Xte, params):
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    sc = RobustScaler().fit(np.clip(Xtr, lo, hi))
    gbm = GradientBoostingClassifier(**params)
    gbm.fit(sc.transform(np.clip(Xtr, lo, hi)), ytr)
    return gbm.predict_proba(sc.transform(np.clip(Xte, lo, hi)))[:, 1]


# ── Per-window evaluation across the full grid ────────────────────────────────

def eval_ticker_window(tk: str, win_start: str, win_end: str) -> dict | None:
    """Returns {config_key: metrics} for all lookback×hp configs, or None."""
    train_start_max = (pd.Timestamp(win_start) - pd.DateOffset(years=MAX_LOOKBACK)).strftime("%Y-%m-%d")
    fetch_start = (pd.Timestamp(train_start_max) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")

    raw_tr = _fetch_raw(tk, fetch_start, win_start)
    raw_te = _fetch_raw(tk, (pd.Timestamp(win_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d"), win_end)
    if raw_tr is None or raw_te is None:
        print(f"  [{tk}] skipped (missing raw)", flush=True)
        return None

    # Build the full-train feature frame ONCE (at max lookback), slice per lookback.
    df_tr_full = build_matrix(raw_tr, train_start_max)
    df_te = build_matrix(raw_te, win_start)
    if df_tr_full is None or df_te is None:
        print(f"  [{tk}] skipped (missing matrix)", flush=True)
        return None

    cols = [c for c in base_feature_cols(df_tr_full) if c in df_te.columns]
    y_te = df_te["Target"].to_numpy(np.float64)
    Xte = df_te[cols].to_numpy(np.float64)
    if len(y_te) < 20:
        print(f"  [{tk}] skipped (test n<20)", flush=True)
        return None

    results: dict[str, dict] = {}
    for lb in LOOKBACKS:
        tr_start = (pd.Timestamp(win_start) - pd.DateOffset(years=lb)).strftime("%Y-%m-%d")
        df_tr = df_tr_full[df_tr_full.index >= pd.Timestamp(tr_start)]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        if len(y_tr) < 80 or len(np.unique(y_tr)) < 2:
            continue
        Xtr = df_tr[cols].to_numpy(np.float64)
        for hp_name, params in GBM_SETS.items():
            try:
                p = fit_gbm(Xtr, y_tr, Xte, params)
            except Exception as e:
                print(f"  [{tk}] fit failed lb={lb} hp={hp_name}: {e}", flush=True)
                continue
            m = metrics(y_te, p)
            m["train_n"] = int(len(y_tr))
            results[f"lb{lb}_{hp_name}"] = m
    return results


def main():
    grid: dict[str, dict] = {}          # tk -> {"W6": {cfg:m}, "W3": {cfg:m}}
    for tk in TICKERS:
        print(f"\n{'='*64}\n[{tk}] grid search\n{'='*64}", flush=True)
        w6 = eval_ticker_window(tk, W6_START, W6_END)
        w3 = eval_ticker_window(tk, W3_START, W3_END)
        grid[tk] = {"W6": w6 or {}, "W3": w3 or {}}

    # ── Pick best W6 config per ticker; OOS-validate on W3 vs default ──────────
    default_cfg = f"lb{DEFAULT_LOOKBACK}_{DEFAULT_HP}"
    table_rows = []
    proposed = {}

    for tk in TICKERS:
        w6 = grid[tk]["W6"]
        w3 = grid[tk]["W3"]
        if not w6:
            table_rows.append((tk, "NO_DATA", None, None, None, None, "NO_DATA"))
            continue

        # default baseline metrics
        def_w6 = w6.get(default_cfg)
        def_w3 = w3.get(default_cfg)
        def_w6_hit = def_w6["buy_hit_55"] if def_w6 and def_w6["buy_hit_55"] is not None else None
        def_w3_hit = def_w3["buy_hit_55"] if def_w3 and def_w3["buy_hit_55"] is not None else None

        # best W6 config (require n>=MIN_N, hit defined)
        cand = [(k, m) for k, m in w6.items()
                if m["buy_hit_55"] is not None and m["buy_n_55"] >= MIN_N]
        if not cand:
            table_rows.append((tk, "NO_QUALIFYING_W6", None, def_w6_hit, def_w3_hit, None, "NO_CONFIG"))
            continue
        best_key, best_m = max(cand, key=lambda kv: kv[1]["buy_hit_55"])

        best_w3 = w3.get(best_key)
        best_w3_hit = best_w3["buy_hit_55"] if best_w3 and best_w3["buy_hit_55"] is not None else None
        best_w3_n = best_w3["buy_n_55"] if best_w3 else 0

        # verdict
        verdict = "NOISE"
        if best_key == default_cfg:
            verdict = "DEFAULT_BEST"
        elif def_w6_hit is None or def_w3_hit is None:
            verdict = "NO_DEFAULT_BASELINE"
        elif best_w3_hit is None or best_w3_n < MIN_N:
            verdict = "OOS_THIN_N"
        else:
            w6_lift = (best_m["buy_hit_55"] - def_w6_hit) * 100
            w3_lift = (best_w3_hit - def_w3_hit) * 100
            if w6_lift >= MIN_LIFT_PP and w3_lift >= MIN_LIFT_PP:
                verdict = "SURVIVES"
                lb = int(best_key.split("_")[0].replace("lb", ""))
                hp = best_key.split("_", 1)[1]
                proposed[tk] = {
                    "lookback_years": lb,
                    "gbm_set": hp,
                    "gbm_params": GBM_SETS[hp],
                    "w6_hit_55": best_m["buy_hit_55"], "w6_n": best_m["buy_n_55"],
                    "w6_lift_pp": round(w6_lift, 2),
                    "w3_hit_55": best_w3_hit, "w3_n": best_w3_n,
                    "w3_lift_pp": round(w3_lift, 2),
                    "default_w6_hit": def_w6_hit, "default_w3_hit": def_w3_hit,
                }
            else:
                verdict = "NOISE"

        table_rows.append((
            tk, best_key,
            f"{best_m['buy_hit_55']:.4f} ({best_m['buy_n_55']})",
            f"{def_w6_hit:.4f}" if def_w6_hit is not None else "—",
            f"{def_w3_hit:.4f}" if def_w3_hit is not None else "—",
            f"{best_w3_hit:.4f} ({best_w3_n})" if best_w3_hit is not None else f"thin({best_w3_n})",
            verdict,
        ))

    # ── Write findings ────────────────────────────────────────────────────────
    lines = []
    lines.append("# exp236 — Per-ticker best-config deep-dive, GROUP C (TSLA/AMD/PLTR/COST)\n")
    lines.append(f"Grid: lookback {LOOKBACKS} × GBM sets {list(GBM_SETS)} "
                 f"(default = lb{DEFAULT_LOOKBACK}_{DEFAULT_HP}).\n")
    lines.append(f"Survivor rule: best-W6 config beats default on BOTH W6 AND W3 by ≥{MIN_LIFT_PP}pp, "
                 f"n≥{MIN_N} on both. Reliability-first (exp142).\n")
    lines.append("\n## Per-ticker result\n")
    lines.append("| Ticker | Best W6 cfg | W6 hit (n) | Default W6 | Default W3 | W6-cfg on W3 (n) | Verdict |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in table_rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2] or '—'} | {r[3] or '—'} | {r[4] or '—'} | {r[5] or '—'} | {r[6]} |")

    n_surv = len(proposed)
    lines.append(f"\n## Aggregate\n\n- **{n_surv}/4 configs beat default OOS (SURVIVE)**")
    if proposed:
        lines.append("\n**PROPOSED overrides (OOS-validated — the operator reviews before applying):**")
        for tk, p in proposed.items():
            lines.append(f"- **{tk}**: lookback={p['lookback_years']}yr, gbm={p['gbm_set']} "
                         f"(W6 {p['w6_hit_55']:.4f} n={p['w6_n']} +{p['w6_lift_pp']}pp; "
                         f"W3 {p['w3_hit_55']:.4f} n={p['w3_n']} +{p['w3_lift_pp']}pp)")
    else:
        lines.append("\n**No OOS-survivors.** Default config (lb20, default GBM) stands for all 4 tickers. "
                     "Any W6 wins were W6-overfit noise.")
    lines.append("\n## Notes\n")
    lines.append("- PLTR IPO'd 2020-09; W3 (2019-04→2022-04) train window has near-zero history → "
                 "expect NO_DATA / thin-n. Treat PLTR W3 as untrustworthy.")
    lines.append("- `proposed.json` contains only SURVIVES rows. Do NOT apply non-survivors.")
    lines.append(f"- Full grid metrics: see `output/exp236_grid.json`.")

    (OUT / "exp236_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp236_proposed.json").write_text(json.dumps(proposed, indent=2), encoding="utf-8")
    (OUT / "exp236_grid.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")

    print("\n" + "\n".join(lines), flush=True)
    print(f"\n[done] {n_surv}/4 survive OOS. Wrote findings + proposed + grid.", flush=True)


if __name__ == "__main__":
    main()
