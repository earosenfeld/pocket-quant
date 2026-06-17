"""
exp238 — Conviction-Holds Fine-Grid Best-Config Deep-Dive
         = example high-conviction positions {INTC, POET, SYRE}

These are treated as example high-conviction holds, so they get a FINER grid than the
group deep-dives (exp234-237): lookback ∈ {10,12,15,20,25,30}yr (6 vs 4) × a
broader GBM hyperparam grid (n_estimators × max_depth × learning_rate).

For each ticker: grid-search on the W6 holdout (2022-04-01..2025-04-01), pick the
config with the best BUY@0.55 hit-rate (n>=MIN_N, tie-break AUC), then
OOS-validate the winner on W3 (2019-04-01..2022-04-01).

Reliability-first standard (exp142): a per-ticker override is PROPOSED only if its
best W6 config beats the DEFAULT config (lookback=20, default GBM) on BOTH W6 AND
W3 by >= MIN_LIFT_PP. Otherwise treat as W6-overfit noise -> do not ship.

Protocol matches exp236/exp233/exp72:
  - forward-20d risk-adjusted-Sharpe target (data_pipeline.compute_features)
  - per-ticker GBM, RobustScaler + 1/99 winsorization
  - boundary purge: last HORIZON rows of each matrix trimmed (label can't peek)
  - single fetch per (ticker,window) at MAX lookback + 3-retry cache, then slice.

POET (POET Technologies) and SYRE (Spyre Therapeutics — reborn ticker ~2023) have
SHORT price history. Lookbacks longer than available history collapse to the IPO
date, and W3 (2019-2022) may have near-zero data. Such configs are skipped and
documented; we do NOT fabricate a recommendation on thin data.

Propose only; does NOT auto-apply to config_per_ticker_hp.json.

Run: .venv/Scripts/python.exe exp238_conviction_deepdive.py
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
TICKERS = ["INTC", "POET", "SYRE"]   # example conviction-hold tickers

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_N = 15          # minimum BUY@0.55 signals to trust a W6 config
MIN_N_OOS = 12      # minimum BUY@0.55 signals to trust a W3 OOS check (thin-history tolerant)
MIN_LIFT_PP = 1.0   # required lift vs default on BOTH windows (pp)

DEFAULT_LOOKBACK = 20
LOOKBACKS = [10, 12, 15, 20, 25, 30]   # FINER than group deep-dives (6 vs 4)
MAX_LOOKBACK = max(LOOKBACKS)

W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"

# Finer GBM hyperparam grid (Optuna-lite): n_estimators × max_depth × learning_rate.
# Hand-picked diverse cells around the production default rather than a full sweep,
# to keep the time-box. default first = production baseline.
GBM_SETS = {
    "default":      dict(n_estimators=100, max_depth=3, learning_rate=0.10,
                         subsample=1.0, min_samples_leaf=1,  random_state=RANDOM_STATE),
    "shallow_slow": dict(n_estimators=120, max_depth=2, learning_rate=0.05,
                         subsample=0.8, min_samples_leaf=10, random_state=RANDOM_STATE),
    "deep_slow":    dict(n_estimators=120, max_depth=4, learning_rate=0.05,
                         subsample=0.8, min_samples_leaf=5,  random_state=RANDOM_STATE),
    "deep_fast":    dict(n_estimators=120, max_depth=4, learning_rate=0.10,
                         subsample=0.9, min_samples_leaf=3,  random_state=RANDOM_STATE),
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

def eval_ticker_window(tk: str, win_start: str, win_end: str) -> tuple[dict, dict]:
    """Returns ({config_key: metrics}, diag) for all lookback×hp configs."""
    diag = {"win": f"{win_start}->{win_end}", "history_start": None,
            "lookbacks_run": [], "lookbacks_skipped": [], "note": None}

    train_start_max = (pd.Timestamp(win_start) - pd.DateOffset(years=MAX_LOOKBACK)).strftime("%Y-%m-%d")
    fetch_start = (pd.Timestamp(train_start_max) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")

    raw_tr = _fetch_raw(tk, fetch_start, win_start)
    te_fetch = (pd.Timestamp(win_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    raw_te = _fetch_raw(tk, te_fetch, win_end)
    if raw_tr is None or raw_te is None:
        diag["note"] = "missing raw OHLCV (insufficient history)"
        print(f"  [{tk}] {diag['win']} skipped (missing raw)", flush=True)
        return {}, diag

    diag["history_start"] = str(raw_tr.index.min().date())

    df_tr_full = build_matrix(raw_tr, train_start_max)
    df_te = build_matrix(raw_te, win_start)
    if df_tr_full is None or df_te is None:
        diag["note"] = "matrix < 60 rows (insufficient history)"
        print(f"  [{tk}] {diag['win']} skipped (thin matrix)", flush=True)
        return {}, diag

    cols = [c for c in base_feature_cols(df_tr_full) if c in df_te.columns]
    y_te = df_te["Target"].to_numpy(np.float64)
    Xte = df_te[cols].to_numpy(np.float64)
    if len(y_te) < 20:
        diag["note"] = f"test n<20 ({len(y_te)})"
        print(f"  [{tk}] {diag['win']} skipped (test n<20)", flush=True)
        return {}, diag

    results: dict[str, dict] = {}
    for lb in LOOKBACKS:
        tr_start = (pd.Timestamp(win_start) - pd.DateOffset(years=lb)).strftime("%Y-%m-%d")
        df_tr = df_tr_full[df_tr_full.index >= pd.Timestamp(tr_start)]
        y_tr = df_tr["Target"].to_numpy(np.float64)
        if len(y_tr) < 80 or len(np.unique(y_tr)) < 2:
            diag["lookbacks_skipped"].append(lb)
            continue
        Xtr = df_tr[cols].to_numpy(np.float64)
        ran_any = False
        for hp_name, params in GBM_SETS.items():
            try:
                p = fit_gbm(Xtr, y_tr, Xte, params)
            except Exception as e:
                print(f"  [{tk}] fit failed lb={lb} hp={hp_name}: {e}", flush=True)
                continue
            m = metrics(y_te, p)
            m["train_n"] = int(len(y_tr))
            results[f"lb{lb}_{hp_name}"] = m
            ran_any = True
        diag["lookbacks_run"].append(lb) if ran_any else diag["lookbacks_skipped"].append(lb)

    n_eff_lb = len(set(diag["lookbacks_run"]))
    print(f"  [{tk}] {diag['win']} hist={diag['history_start']} "
          f"effective lookbacks={diag['lookbacks_run']} ({len(results)} configs)", flush=True)
    return results, diag


def main():
    grid: dict[str, dict] = {}
    diags: dict[str, dict] = {}
    for tk in TICKERS:
        print(f"\n{'='*64}\n[{tk}] fine-grid search (conviction hold)\n{'='*64}", flush=True)
        w6, d6 = eval_ticker_window(tk, W6_START, W6_END)
        w3, d3 = eval_ticker_window(tk, W3_START, W3_END)
        grid[tk] = {"W6": w6, "W3": w3}
        diags[tk] = {"W6": d6, "W3": d3}

    default_cfg = f"lb{DEFAULT_LOOKBACK}_{DEFAULT_HP}"
    table_rows = []
    proposed = {}

    for tk in TICKERS:
        w6 = grid[tk]["W6"]
        w3 = grid[tk]["W3"]
        if not w6:
            note = diags[tk]["W6"].get("note") or "insufficient W6 data"
            table_rows.append((tk, "NO_DATA", None, None, None, None, f"NO_DATA: {note}"))
            continue

        def_w6 = w6.get(default_cfg)
        def_w3 = w3.get(default_cfg)
        def_w6_hit = def_w6["buy_hit_55"] if def_w6 and def_w6["buy_hit_55"] is not None else None
        def_w3_hit = def_w3["buy_hit_55"] if def_w3 and def_w3["buy_hit_55"] is not None else None

        # best W6 config (require n>=MIN_N, hit defined; tie-break on AUC)
        cand = [(k, m) for k, m in w6.items()
                if m["buy_hit_55"] is not None and m["buy_n_55"] >= MIN_N]
        if not cand:
            table_rows.append((tk, "NO_QUALIFYING_W6", None, def_w6_hit, def_w3_hit, None,
                               f"NO_CONFIG (no W6 cfg with n>={MIN_N})"))
            continue
        best_key, best_m = max(cand, key=lambda kv: (kv[1]["buy_hit_55"], kv[1]["auc"] or 0.0))

        best_w3 = w3.get(best_key)
        best_w3_hit = best_w3["buy_hit_55"] if best_w3 and best_w3["buy_hit_55"] is not None else None
        best_w3_n = best_w3["buy_n_55"] if best_w3 else 0

        verdict = "NOISE"
        if best_key == default_cfg:
            verdict = "DEFAULT_BEST"
        elif def_w6_hit is None or def_w3_hit is None:
            verdict = "NO_DEFAULT_BASELINE (thin W3 history)"
        elif best_w3_hit is None or best_w3_n < MIN_N_OOS:
            verdict = f"OOS_THIN_N (W3 n={best_w3_n}<{MIN_N_OOS})"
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
                    "gbm_params": {k: v for k, v in GBM_SETS[hp].items() if k != "random_state"},
                    "w6_hit_55": best_m["buy_hit_55"], "w6_n": best_m["buy_n_55"],
                    "w6_lift_pp": round(w6_lift, 2),
                    "w3_hit_55": best_w3_hit, "w3_n": best_w3_n,
                    "w3_lift_pp": round(w3_lift, 2),
                    "default_w6_hit": def_w6_hit, "default_w3_hit": def_w3_hit,
                    "rationale": (f"exp238: lb{lb}+{hp} beats default on W6 (+{w6_lift:.2f}pp) "
                                  f"and W3 OOS (+{w3_lift:.2f}pp)"),
                }
            else:
                verdict = f"NOISE (W6 {w6_lift:+.2f}pp / W3 {w3_lift:+.2f}pp)"

        table_rows.append((
            tk, best_key,
            f"{best_m['buy_hit_55']:.4f} ({best_m['buy_n_55']})",
            f"{def_w6_hit:.4f}" if def_w6_hit is not None else "—",
            f"{def_w3_hit:.4f}" if def_w3_hit is not None else "—",
            f"{best_w3_hit:.4f} ({best_w3_n})" if best_w3_hit is not None else f"thin({best_w3_n})",
            verdict,
        ))

    # ── Write findings ────────────────────────────────────────────────────────
    n_surv = len(proposed)
    lines = []
    lines.append("# exp238 — Conviction-Holds Fine-Grid Deep-Dive (INTC / POET / SYRE)\n")
    lines.append("**Date:** 2026-05-28  |  example high-conviction holds — finer grid than the "
                 "group deep-dives (exp234-237).\n")
    lines.append(f"Grid: lookback {LOOKBACKS} ({len(LOOKBACKS)} cells) × GBM sets {list(GBM_SETS)} "
                 f"({len(GBM_SETS)} cells) = up to {len(LOOKBACKS)*len(GBM_SETS)} configs/window. "
                 f"Default = `lb{DEFAULT_LOOKBACK}_{DEFAULT_HP}` (n100/d3/lr0.1). NOTE: INTC's "
                 f"actual production lookback is 12yr (exp142) — see INTC caveat below.\n")
    lines.append(f"Survivor rule (reliability-first, exp142): best-W6 config must beat the default "
                 f"on BOTH W6 AND W3 by ≥{MIN_LIFT_PP}pp, with W6 n≥{MIN_N} and W3 n≥{MIN_N_OOS}. "
                 f"Otherwise = W6-overfit noise → do NOT ship.\n")
    lines.append("Protocol: forward-20d risk-adjusted-Sharpe target, per-ticker GBM, RobustScaler + "
                 "1/99 winsorization, boundary purge (last HORIZON rows trimmed). Single fetch at "
                 "max lookback + 3-retry cache, sliced per lookback.\n")
    lines.append(f"**W6 holdout:** {W6_START} → {W6_END}.  **W3 OOS:** {W3_START} → {W3_END}.\n")

    lines.append("\n## Per-ticker result\n")
    lines.append("| Ticker | Best W6 cfg | W6 hit (n) | Default W6 | Default W3 | W6-cfg on W3 (n) | Verdict |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in table_rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2] or '—'} | {r[3] or '—'} | {r[4] or '—'} | {r[5] or '—'} | {r[6]} |")

    lines.append(f"\n## Aggregate\n\n- **{n_surv}/{len(TICKERS)} configs beat default OOS (SURVIVE).**")
    if proposed:
        lines.append("\n**PROPOSED overrides (OOS-validated — the operator reviews before applying):**")
        for tk, p in proposed.items():
            lines.append(f"- **{tk}**: lookback={p['lookback_years']}yr, gbm=`{p['gbm_set']}` "
                         f"(W6 {p['w6_hit_55']:.4f} n={p['w6_n']} +{p['w6_lift_pp']}pp; "
                         f"W3 {p['w3_hit_55']:.4f} n={p['w3_n']} +{p['w3_lift_pp']}pp)")
    else:
        lines.append("\n**No OOS-survivors.** Production default (lb20, default GBM) stands for all "
                     "conviction holds. Any W6 wins were W6-overfit noise or rest on thin history.")

    lines.append("\n## Data-history notes\n")
    for tk in TICKERS:
        d6 = diags[tk]["W6"]; d3 = diags[tk]["W3"]
        lines.append(f"- **{tk}**: history starts {d6.get('history_start') or 'N/A'}. "
                     f"W6 effective lookbacks {d6.get('lookbacks_run') or '[]'}"
                     f"{' (note: '+d6['note']+')' if d6.get('note') else ''}; "
                     f"W3 effective lookbacks {d3.get('lookbacks_run') or '[]'}"
                     f"{' (note: '+d3['note']+')' if d3.get('note') else ''}.")
    lines.append("\nPOET / SYRE are recent listings: longer lookbacks collapse to the IPO date "
                 "(no extra data), and W3 (2019-2022) may be empty → such tickers cannot be "
                 "OOS-validated and default to NO recommendation, by design.")
    lines.append("\n- `exp238_proposed.json` contains only SURVIVES rows. Do NOT apply non-survivors.")
    lines.append("- Full grid metrics + diagnostics: `output/exp238_grid.json`.")

    (OUT / "exp238_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp238_proposed.json").write_text(
        json.dumps({"experiment": "exp238", "date": "2026-05-28",
                    "tickers": TICKERS, "n_survivors": n_surv,
                    "proposed": proposed}, indent=2, default=str),
        encoding="utf-8")
    (OUT / "exp238_grid.json").write_text(
        json.dumps({"grid": grid, "diagnostics": diags}, indent=2, default=str),
        encoding="utf-8")

    print("\n" + "\n".join(lines), flush=True)
    print(f"\n[done] {n_surv}/{len(TICKERS)} survive OOS. Wrote findings + proposed + grid.", flush=True)


if __name__ == "__main__":
    main()
