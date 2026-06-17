"""
exp235 — Per-Ticker Best-Config Deep-Dive (GROUP B = META, GOOGL, AVGO, AAPL)

Sibling to exp234/236/237 (other ticker groups). For each ticker, grid-search
lookback {12,20,25,30}yr x a handful of GBM hyperparam sets, pick the best by
W6 BUY@0.55, then OOS-validate the winner on W3 (2019-04 -> 2022-04). A config is
proposed ONLY if it beats the production default on BOTH W6 and W3 BUY@0.55.

Default (production) = 20yr lookback + GBM defaults (n100/d3/lr0.1).

Methodology mirrors exp140/exp72: single-fit GBM trained on [train_start, W*_START)
then scored on the [W*_START, W*_END) holdout. The last HORIZON rows of the train
matrix are trimmed so the forward-Sharpe label cannot peek into the holdout
(acts as a purge/embargo at the boundary, matching PurgedTimeSeriesSplit intent).

Propose only; does NOT auto-apply to config_per_ticker_hp.json.

Run: .venv/Scripts/python.exe exp235_deepdive_B.py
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

TICKERS = ["META", "GOOGL", "AVGO", "AAPL"]

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_BUY_N = 20      # min BUY@0.55 signals for W6 selection to count
MIN_BUY_N_OOS = 15  # min BUY@0.55 signals for W3 OOS validation to count

W6_START = "2022-04-01"
W6_END = "2025-04-01"
W3_START = "2019-04-01"
W3_END = "2022-04-01"

# Lookback variants -> train_start offset from each window's start.
# Years before window start. yfinance returns from IPO when start predates listing.
LOOKBACKS = [12, 20, 25, 30]  # 20 = production default

# GBM hyperparam grid (a few sets; default first).
PARAM_SETS = {
    "default": dict(n_estimators=100, max_depth=3, learning_rate=0.1,
                    subsample=1.0, min_samples_split=2, min_samples_leaf=1),
    "shallow_slow": dict(n_estimators=200, max_depth=2, learning_rate=0.05,
                         subsample=0.8, min_samples_split=5, min_samples_leaf=3),
    "deeper_reg": dict(n_estimators=150, max_depth=4, learning_rate=0.05,
                       subsample=0.8, min_samples_split=10, min_samples_leaf=5),
    "regularized": dict(n_estimators=300, max_depth=3, learning_rate=0.03,
                        subsample=0.7, min_samples_split=10, min_samples_leaf=5),
}

DEFAULT_CONFIG = ("default", 20)  # (param_set, lookback_years) = production baseline


def train_start_for(window_start: str, lookback_years: int) -> str:
    return (pd.Timestamp(window_start) - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")


# ── Data helpers (mirror exp140) ────────────────────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    for attempt in range(3):
        try:
            raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
            break
        except Exception as e:
            if attempt == 2:
                print(f"  [{ticker}] fetch failed after 3: {e}", flush=True)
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
        feat = feat.iloc[:-HORIZON]  # purge boundary so label can't peek into holdout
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


def hit_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = float("nan")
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
        "buy_hit_55": round(hit55, 4) if not np.isnan(hit55) else None,
        "buy_n_55": n55,
        "base_rate": round(float(y_true.mean()), 4),
        "n_total": int(len(y_true)),
    }


def eval_config(ticker: str, param_set: str, lookback: int,
                window_start: str, window_end: str,
                df_hold: pd.DataFrame) -> dict | None:
    """Train on [train_start, window_start) and score on the holdout matrix."""
    ts = train_start_for(window_start, lookback)
    df_train = build_matrix(ticker, ts, window_start)
    if df_train is None:
        return None
    X_tr, y_tr, X_te, y_te = align_and_scale(df_train, df_hold)
    if X_tr is None:
        return None
    gbm = GradientBoostingClassifier(random_state=RANDOM_STATE, **PARAM_SETS[param_set])
    gbm.fit(X_tr, y_tr)
    probs = gbm.predict_proba(X_te)[:, 1]
    m = hit_metrics(y_te, probs)
    m["n_train"] = len(df_train)
    m["train_start"] = ts
    return m


# ── Per-ticker run ──────────────────────────────────────────────────────────────

def run_ticker(ticker: str) -> dict | None:
    print(f"\n{'='*60}\n[{ticker}] exp235 start", flush=True)
    df_w6 = build_matrix(ticker, W6_START, W6_END)
    if df_w6 is None:
        print(f"[{ticker}] W6 matrix failed — skipping", flush=True)
        return None

    # Grid over W6 to pick best config.
    grid: dict[str, dict] = {}
    for ps in PARAM_SETS:
        for lb in LOOKBACKS:
            key = f"{ps}|{lb}yr"
            m = eval_config(ticker, ps, lb, W6_START, W6_END, df_w6)
            if m is None:
                continue
            grid[key] = {"param_set": ps, "lookback": lb, "w6": m}
            print(f"  [{ticker}] {key:<22} W6 BUY@.55={m['buy_hit_55']} "
                  f"(n={m['buy_n_55']}) AUC={m['auc']} n_tr={m['n_train']}", flush=True)

    if not grid:
        return None

    # Default (production) W6 baseline.
    def_key = f"{DEFAULT_CONFIG[0]}|{DEFAULT_CONFIG[1]}yr"
    def_w6 = grid.get(def_key, {}).get("w6")
    def_hit_w6 = def_w6.get("buy_hit_55") if def_w6 else None

    # Pick best config by W6 BUY@0.55 (n>=MIN_BUY_N), tie-break lower log_loss.
    best_key = None
    best_score = (-1.0, float("inf"))
    for key, g in grid.items():
        w = g["w6"]
        hit, n, ll = w.get("buy_hit_55"), w.get("buy_n_55", 0), w.get("log_loss")
        if hit is None or n < MIN_BUY_N:
            continue
        score = (hit, -(ll if ll is not None else 0.0))
        if score > best_score:
            best_score = score
            best_key = key

    result = {
        "ticker": ticker,
        "default_key": def_key,
        "default_w6_hit": def_hit_w6,
        "best_key": best_key,
        "grid": grid,
    }

    if best_key is None:
        print(f"[{ticker}] no W6 grid winner with n>={MIN_BUY_N}", flush=True)
        return result

    best_g = grid[best_key]
    best_hit_w6 = best_g["w6"]["buy_hit_55"]
    print(f"[{ticker}] W6 winner: {best_key} hit={best_hit_w6} (default {def_key}={def_hit_w6})", flush=True)

    # If winner IS the default, nothing to propose.
    if best_key == def_key:
        result["oos_survives"] = False
        result["oos_reason"] = "best config IS production default"
        return result

    # OOS-validate on W3: winner AND default both scored on W3 holdout.
    df_w3 = build_matrix(ticker, W3_START, W3_END)
    if df_w3 is None:
        result["oos_survives"] = False
        result["oos_reason"] = "W3 matrix failed"
        return result

    best_w3 = eval_config(ticker, best_g["param_set"], best_g["lookback"], W3_START, W3_END, df_w3)
    def_w3 = eval_config(ticker, DEFAULT_CONFIG[0], DEFAULT_CONFIG[1], W3_START, W3_END, df_w3)
    result["best_w3"] = best_w3
    result["default_w3"] = def_w3

    if best_w3 is None or def_w3 is None:
        result["oos_survives"] = False
        result["oos_reason"] = "W3 eval failed"
        return result

    bh3, dh3 = best_w3.get("buy_hit_55"), def_w3.get("buy_hit_55")
    bn3 = best_w3.get("buy_n_55", 0)
    print(f"  [{ticker}] W3 best={bh3}(n={bn3}) default={dh3}", flush=True)

    # Survive criterion: best beats default on BOTH W6 and W3, and W3 n>=MIN_BUY_N_OOS.
    survives = (
        def_hit_w6 is not None and best_hit_w6 is not None and best_hit_w6 > def_hit_w6
        and bh3 is not None and dh3 is not None and bh3 > dh3
        and bn3 >= MIN_BUY_N_OOS
    )
    result["oos_survives"] = bool(survives)
    result["w6_lift_pp"] = round((best_hit_w6 - def_hit_w6) * 100, 2) if def_hit_w6 is not None else None
    result["w3_lift_pp"] = round((bh3 - dh3) * 100, 2) if (bh3 is not None and dh3 is not None) else None
    if not survives:
        reasons = []
        if not (best_hit_w6 and def_hit_w6 and best_hit_w6 > def_hit_w6):
            reasons.append("no W6 lift")
        if not (bh3 and dh3 and bh3 > dh3):
            reasons.append("no W3 lift")
        if bn3 < MIN_BUY_N_OOS:
            reasons.append(f"W3 n<{MIN_BUY_N_OOS}")
        result["oos_reason"] = "; ".join(reasons) or "failed"
    print(f"[{ticker}] OOS survives: {survives} "
          f"(W6 +{result['w6_lift_pp']}pp, W3 +{result['w3_lift_pp']}pp)", flush=True)
    return result


# ── Findings ──────────────────────────────────────────────────────────────────

def write_outputs(results: list[dict]) -> None:
    proposed: dict[str, dict] = {}
    lines = [
        "# exp235 — Per-Ticker Best-Config Deep-Dive (GROUP B: META, GOOGL, AVGO, AAPL)",
        "",
        "**Date:** 2026-05-28  |  Sibling to exp234/236/237 (other ticker groups).",
        "",
        "Grid: lookback {12,20,25,30}yr x GBM param sets "
        "{default, shallow_slow, deeper_reg, regularized}. Best picked by W6 "
        f"BUY@0.55 (n>={MIN_BUY_N}, tie-break log_loss). Winner OOS-validated on W3 "
        f"({W3_START}->{W3_END}): proposed ONLY if it beats production default on "
        f"BOTH W6 and W3 (W3 n>={MIN_BUY_N_OOS}).",
        "",
        f"**Default (production):** {DEFAULT_CONFIG[0]} params + {DEFAULT_CONFIG[1]}yr lookback.",
        f"**W6 holdout:** {W6_START} -> {W6_END}.",
        "",
        "Methodology mirrors exp140/exp72: single-fit GBM, train ends at holdout "
        "start, last HORIZON rows of train trimmed (boundary purge).",
        "",
        "---",
        "",
        "## Per-ticker results",
        "",
        "| Ticker | Default W6 hit | Best config | Best W6 hit | W6 Δpp | Best W3 hit | Def W3 hit | W3 Δpp | OOS survives | Recommended |",
        "|--------|---------------|-------------|-------------|--------|-------------|------------|--------|--------------|-------------|",
    ]

    for r in results:
        t = r["ticker"]
        dw6 = r.get("default_w6_hit")
        bk = r.get("best_key") or "-"
        bg = r.get("grid", {}).get(bk, {})
        bw6 = bg.get("w6", {}).get("buy_hit_55") if bk != "-" else None
        bw3 = (r.get("best_w3") or {}).get("buy_hit_55")
        dw3 = (r.get("default_w3") or {}).get("buy_hit_55")
        surv = r.get("oos_survives", False)
        w6d = r.get("w6_lift_pp")
        w3d = r.get("w3_lift_pp")
        rec = "—"
        if surv and bk != "-":
            rec = f"{bg['param_set']} + {bg['lookback']}yr"
            entry = {"param_set": bg["param_set"], "lookback_years": bg["lookback"],
                     "w6_lift_pp": w6d, "w3_lift_pp": w3d,
                     "best_w6_hit": bw6, "best_w3_hit": bw3,
                     "rationale": f"exp235: {rec} beats default on W6 (+{w6d}pp) and W3 (+{w3d}pp)"}
            # Only carry GBM hyperparams if param_set != default (lookback handled separately).
            if bg["param_set"] != "default":
                entry["gbm_params"] = PARAM_SETS[bg["param_set"]]
            proposed[t] = entry

        def f(x):
            return f"{x:.4f}" if isinstance(x, (int, float)) else "N/A"
        lines.append(
            f"| {t} | {f(dw6)} | {bk} | {f(bw6)} | "
            f"{('%+.2f' % w6d) if w6d is not None else '—'} | {f(bw3)} | {f(dw3)} | "
            f"{('%+.2f' % w3d) if w3d is not None else '—'} | "
            f"{'YES' if surv else 'no'} | {rec} |"
        )

    n_surv = sum(1 for r in results if r.get("oos_survives"))
    lines += [
        "",
        "---",
        "",
        "## Verdict",
        "",
        f"**{n_surv}/{len(results)} configs beat the production default OOS (W6 AND W3).**",
        "",
    ]
    if proposed:
        lines.append("Proposed per-ticker overrides (propose only — NOT auto-applied):")
        for t, p in proposed.items():
            extra = f", GBM={p['param_set']}" if p["param_set"] != "default" else ""
            lines.append(f"- **{t}**: lookback={p['lookback_years']}yr{extra} "
                         f"(W6 +{p['w6_lift_pp']}pp, W3 +{p['w3_lift_pp']}pp)")
    else:
        lines.append("No config survived OOS validation — keep production defaults for all 4 tickers.")
    lines += [
        "",
        "Per the reliability-first standard, OOS non-survivors are NOT proposed "
        "(W6-only wins are treated as overfit noise, cf. exp142 killing 5/13).",
        "",
        "**Next step:** the operator reviews; if applied, add `lookback_years` (and any "
        "`gbm_params`) to config_per_ticker_hp.json for survivors only.",
    ]

    (OUT / "exp235_findings.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "exp235_proposed.json").write_text(
        json.dumps({"experiment": "exp235", "date": "2026-05-28",
                    "group": TICKERS, "n_survivors": n_surv,
                    "proposed": proposed}, indent=2, default=str),
        encoding="utf-8")
    print(f"\nWrote {OUT/'exp235_findings.md'}", flush=True)
    print(f"Wrote {OUT/'exp235_proposed.json'}", flush=True)
    print(f"\n--- VERDICT: {n_surv}/{len(results)} configs beat default OOS ---", flush=True)


def main() -> None:
    print("exp235 — Per-Ticker Deep-Dive GROUP B", flush=True)
    results = []
    for t in TICKERS:
        r = run_ticker(t)
        if r is not None:
            results.append(r)
    if not results:
        print("ERROR: no results", flush=True)
        sys.exit(1)
    write_outputs(results)


if __name__ == "__main__":
    main()
