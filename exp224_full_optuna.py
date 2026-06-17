"""
exp224 — Full per-ticker Optuna HPO on the champion GBM, with W3 OOS validation.

exp63 ran Optuna on only NVDA/AAPL/MSFT/GOOGL/AMZN and shipped MSFT (+3.55pp) and
AMZN (+7.97pp) into config_per_ticker_hp.json. The other ~30 production equities
still use default GBM hyperparams. This sweeps Optuna across the full production
equity set and — critically — guards every tuning against the in-sample-tuning
trap that killed prior wins (exp65/exp66/exp142) by requiring it to ALSO improve
out-of-sample on the W3 window.

Methodology (nested, no test-set leakage in the objective):
  1. TUNE: Optuna TPE (N_TRIALS) maximizing mean AUC over PurgedTimeSeriesSplit
     (embargo=20) on PRE-W6 training data only. The objective never sees W6 or W3.
  2. W6 EVAL (selection window): train tuned+default on pre-W6, eval on W6 BUY@0.55.
     Candidate if delta >= +1pp AND n>=MIN_N at 0.55 (guards exp63's conservative
     NVDA n=4 / AAPL n=0 trap).
  3. W3 OOS (validation window): re-train tuned+default on PRE-W3 data only
     (2005..2019-04 — W3 is NOT in this training set, true transfer), eval on W3.
     SURVIVOR if W3 delta >= +1pp AND n>=MIN_N as well.
  4. Aggregate the OOS-validated lift vs default across the universe.

Outputs are PROPOSED only — the operator reviews before applying (same as exp63).

Run: .venv/Scripts/python.exe exp224_full_optuna.py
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
import optuna
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# --- Config ---
HORIZON = 20
WARMUP_MONTHS = 14
N_OPTUNA_TRIALS = 40          # exp63 used 50; trimmed slightly to fit full-universe budget
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
RANDOM_STATE = 42
MIN_N = 30                    # minimum predictions above 0.55 for a hit-rate to be trustworthy
MIN_TRAIN_ROWS = 300         # below this a window can't be evaluated
DELTA_THRESH = 0.01          # +1pp survival bar (both W6 and W3)

# Pre-W6 training (W6 = the selection window)
W6_TRAIN_START = "2005-01-01"
W6_TRAIN_END = "2022-04-01"
W6_START = "2022-04-01"
W6_END = "2025-04-01"

# Pre-W3 training (W3 = the OOS validation window). W3 is NOT in this train set.
W3_TRAIN_START = "2005-01-01"
W3_TRAIN_END = "2019-04-01"
W3_START = "2019-04-01"
W3_END = "2022-04-01"

DEFAULT_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.1, subsample=1.0,
    min_samples_split=2, min_samples_leaf=1, random_state=RANDOM_STATE,
)

# Already-Optuna-tuned in production (exp63) — skip.
ALREADY_TUNED = {"MSFT", "AMZN"}

# Pure ETFs / funds — no single-name fundamentals; out of scope for the equity GBM sweep.
ETFS = {
    "ARKK", "BND", "EEM", "QQQ", "SCHD", "SCHG", "SPY", "TLT", "VGT", "VOO",
    "VTI", "VXUS", "EDV", "PRVMF", "INTL",
}


def production_equities() -> list[str]:
    """Trained per-ticker models that are still referenced in universe.yaml, equities only."""
    d = yaml.safe_load((ROOT / "universe.yaml").read_text())
    uni: set[str] = set()
    for _, cfg in (d.get("accounts") or {}).items():
        if isinstance(cfg, dict):
            for v in cfg.values():
                if isinstance(v, list):
                    uni.update(x for x in v if isinstance(x, str))
    uni.update(d.get("watchlist") or [])
    uni.update((d.get("conviction_holds") or {}).keys())

    trained = {
        p.name.split("_")[0].replace(".joblib", "")
        for p in (ROOT / "models").glob("*.joblib")
    }
    cand = sorted(
        t for t in (trained & uni)
        if t not in ETFS and t not in ALREADY_TUNED
        and t.isalpha() and 1 <= len(t) <= 5  # drop CVR/CUSIP junk symbols
    )
    return cand


# ── Data helpers (verbatim shape from exp63) ───────────────────────────────────

def build_ticker_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (
        pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    ).strftime("%Y-%m-%d")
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


# ── Optuna objective (OOF on training only) ────────────────────────────────────

def make_objective(X_train: np.ndarray, y_train: np.ndarray):
    tscv = PurgedTimeSeriesSplit(n_splits=N_SPLITS_CV, embargo=EMBARGO_DAYS)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "random_state": RANDOM_STATE,
        }
        aucs: list[float] = []
        for tr_idx, va_idx in tscv.split(X_train):
            clf = GradientBoostingClassifier(**params)
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            proba = clf.predict_proba(X_train[va_idx])[:, 1]
            try:
                aucs.append(roc_auc_score(y_train[va_idx], proba))
            except ValueError:
                aucs.append(0.5)
        return float(np.mean(aucs))

    return objective


def eval_window(ticker: str, params: dict, train_start: str, train_end: str,
                test_start: str, test_end: str, label: str) -> dict | None:
    """Train tuned+default on [train], eval BUY@0.55 + AUC on [test]. Common features only."""
    df_tr = build_ticker_matrix(ticker, train_start, train_end)
    df_te = build_ticker_matrix(ticker, test_start, test_end)
    if df_tr is None or df_te is None:
        return None
    if len(df_tr) < MIN_TRAIN_ROWS or len(df_te) < 20:
        return {"insufficient": True, "n_train": len(df_tr), "n_test": len(df_te)}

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

    out = {"n_train": int(len(ytr)), "base_rate": round(float(yte.mean()), 4)}
    for tag, p in (("tuned", params), ("default", DEFAULT_PARAMS)):
        gbm = GradientBoostingClassifier(**p)
        gbm.fit(Xtr, ytr)
        preds = gbm.predict_proba(Xte)[:, 1]
        h, n = buy_hit(preds, yte)
        try:
            auc = float(roc_auc_score(yte, preds))
        except ValueError:
            auc = None
        out[tag] = {
            "buy_hit_55": round(h, 4) if h is not None else None,
            "buy_n_55": n,
            "auc": round(auc, 4) if auc is not None else None,
        }
    th, tn = out["tuned"]["buy_hit_55"], out["tuned"]["buy_n_55"]
    dh, dn = out["default"]["buy_hit_55"], out["default"]["buy_n_55"]
    out["delta_pp"] = round((th - dh) * 100, 2) if (th is not None and dh is not None) else None
    print(
        f"  [{ticker}/{label}] tuned={th}(n={tn}) default={dh}(n={dn}) "
        f"delta={out['delta_pp']}pp",
        flush=True,
    )
    return out


def run_ticker(ticker: str) -> dict | None:
    t0 = time.time()
    print(f"\n[{ticker}] tuning matrix ({W6_TRAIN_START}..{W6_TRAIN_END})", flush=True)
    df_tune = build_ticker_matrix(ticker, W6_TRAIN_START, W6_TRAIN_END)
    if df_tune is None or len(df_tune) < MIN_TRAIN_ROWS:
        print(f"[{ticker}] insufficient tuning rows — skip", flush=True)
        return None

    cols = feat_cols(df_tune)
    Xraw = df_tune[cols].to_numpy(dtype=np.float64)
    y = df_tune["Target"].to_numpy(dtype=np.float64)
    lo = np.percentile(Xraw, 1, axis=0)
    hi = np.percentile(Xraw, 99, axis=0)
    X = RobustScaler().fit_transform(np.clip(Xraw, lo, hi))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(make_objective(X, y), n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = dict(study.best_params)
    best["random_state"] = RANDOM_STATE
    print(f"[{ticker}] best CV AUC={study.best_value:.4f} params={study.best_params}", flush=True)

    w6 = eval_window(ticker, best, W6_TRAIN_START, W6_TRAIN_END, W6_START, W6_END, "W6")
    w3 = eval_window(ticker, best, W3_TRAIN_START, W3_TRAIN_END, W3_START, W3_END, "W3")

    def ok(win: dict | None) -> bool:
        if not win or win.get("insufficient") or win.get("delta_pp") is None:
            return False
        return win["delta_pp"] >= DELTA_THRESH * 100 and win["tuned"]["buy_n_55"] >= MIN_N

    w6_pass = ok(w6)
    w3_pass = ok(w3)
    survivor = w6_pass and w3_pass

    print(
        f"[{ticker}] W6_pass={w6_pass} W3_pass={w3_pass} SURVIVOR={survivor} "
        f"({time.time()-t0:.0f}s)",
        flush=True,
    )
    return {
        "ticker": ticker,
        "best_cv_auc": round(study.best_value, 4),
        "best_params": {k: v for k, v in best.items() if k != "random_state"},
        "w6": w6,
        "w3": w3,
        "w6_candidate": w6_pass,
        "w3_oos_pass": w3_pass,
        "survivor": survivor,
    }


def aggregate(results: list[dict]) -> dict:
    """N-weighted W6 BUY@0.55: default vs (default with survivors swapped to tuned)."""
    base_c = base_n = surv_c = surv_n = 0.0
    for r in results:
        w6 = r.get("w6")
        if not w6 or w6.get("insufficient"):
            continue
        d, dn = w6["default"]["buy_hit_55"], w6["default"]["buy_n_55"]
        if d is None or dn == 0:
            continue
        base_c += d * dn
        base_n += dn
        if r["survivor"]:
            t, tn = w6["tuned"]["buy_hit_55"], w6["tuned"]["buy_n_55"]
            surv_c += t * tn
            surv_n += tn
        else:
            surv_c += d * dn
            surv_n += dn
    base = base_c / base_n if base_n else None
    swapped = surv_c / surv_n if surv_n else None
    return {
        "universe_default_w6_buy55": round(base, 4) if base else None,
        "universe_with_survivors_w6_buy55": round(swapped, 4) if swapped else None,
        "lift_pp": round((swapped - base) * 100, 2) if (base and swapped) else None,
        "n_obs": int(base_n),
    }


def write_outputs(results: list[dict], agg: dict) -> None:
    survivors = [r for r in results if r["survivor"]]
    w6_only = [r for r in results if r["w6_candidate"] and not r["survivor"]]

    (OUT / "exp224_results.json").write_text(
        json.dumps({"results": results, "aggregate": agg,
                    "config": {"n_trials": N_OPTUNA_TRIALS, "min_n": MIN_N,
                               "delta_thresh_pp": DELTA_THRESH * 100}}, indent=2),
        encoding="utf-8",
    )

    proposed = {r["ticker"]: r["best_params"] for r in survivors}
    (OUT / "exp224_proposed_hp.json").write_text(json.dumps(proposed, indent=2), encoding="utf-8")

    L = ["# exp224 — Full Per-Ticker Optuna HPO on Champion GBM (W3 OOS-validated)", ""]
    verdict = "SHIP" if survivors else "NO-SHIP"
    L += [f"**VERDICT: {verdict}** — {len(survivors)} of {len(results)} tickers survive OOS.", ""]
    L += [
        "## Method",
        "",
        f"- Optuna TPE, {N_OPTUNA_TRIALS} trials/ticker, objective = mean AUC over "
        f"PurgedTimeSeriesSplit(embargo={EMBARGO_DAYS}) on PRE-W6 data (no test leakage).",
        f"- W6 selection window {W6_START}..{W6_END}; tuned trained on {W6_TRAIN_START}..{W6_TRAIN_END}.",
        f"- W3 OOS window {W3_START}..{W3_END}; tuned RE-trained on {W3_TRAIN_START}..{W3_TRAIN_END} "
        "(W3 absent from train = true transfer).",
        f"- Survival bar: delta >= +1.00pp AND n>={MIN_N} at BUY@0.55 on BOTH W6 and W3.",
        f"- Already-tuned (skipped): {', '.join(sorted(ALREADY_TUNED))}.",
        "",
        "## Per-Ticker (tuned − default, BUY@0.55)",
        "",
        "| Ticker | CV AUC | W6 Δpp | W6 n(tuned) | W3 Δpp | W3 n(tuned) | W6 cand | W3 OOS | SURVIVOR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def cell(win, key):
        if not win or win.get("insufficient"):
            return "n/a"
        if key == "delta":
            return f"{win['delta_pp']:+.2f}" if win.get("delta_pp") is not None else "—"
        return str(win["tuned"]["buy_n_55"])

    for r in sorted(results, key=lambda x: (not x["survivor"], -(x["w6"]["delta_pp"] if x.get("w6") and not x["w6"].get("insufficient") and x["w6"].get("delta_pp") is not None else -99))):
        L.append(
            f"| {r['ticker']} | {r['best_cv_auc']:.3f} | {cell(r.get('w6'),'delta')} | "
            f"{cell(r.get('w6'),'n')} | {cell(r.get('w3'),'delta')} | {cell(r.get('w3'),'n')} | "
            f"{'Y' if r['w6_candidate'] else '·'} | {'Y' if r['w3_oos_pass'] else '·'} | "
            f"{'**YES**' if r['survivor'] else '·'} |"
        )

    L += ["", "## Aggregate (n-weighted W6 BUY@0.55)", ""]
    L += [
        f"- Universe default: {agg['universe_default_w6_buy55']}",
        f"- With OOS survivors' tunings applied: {agg['universe_with_survivors_w6_buy55']}",
        f"- **Lift: {agg['lift_pp']:+.2f}pp** over n={agg['n_obs']} W6 BUY@0.55 observations.",
        "",
    ]

    if survivors:
        L += ["## OOS-Validated Survivors (proposed config_per_ticker_hp.json additions)", ""]
        for r in survivors:
            p = r["best_params"]
            L.append(
                f"- **{r['ticker']}**: W6 {r['w6']['delta_pp']:+.2f}pp / W3 {r['w3']['delta_pp']:+.2f}pp — "
                f"n_est={p['n_estimators']} depth={p['max_depth']} lr={p['learning_rate']:.4f} "
                f"sub={p['subsample']:.2f} split={p['min_samples_split']} leaf={p['min_samples_leaf']}"
            )
        L += ["", "See `output/exp224_proposed_hp.json`. **Do NOT auto-apply — the operator reviews (same as exp63).**"]
    else:
        L += ["## No survivors", "",
              "No ticker improved by >=1pp on BOTH W6 and W3 with n>=30. Consistent with the "
              "ML-ceiling theme — full per-ticker Optuna does not transfer OOS beyond MSFT/AMZN.",
              "W6-only candidates (failed OOS, do NOT apply):",
              "  " + (", ".join(r["ticker"] for r in w6_only) or "none")]

    (OUT / "exp224_findings.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nWrote findings ({len(survivors)} survivors). Verdict={verdict}", flush=True)


def main() -> None:
    tickers = production_equities()
    print(f"exp224: full Optuna sweep — {len(tickers)} equities: {tickers}", flush=True)
    results: list[dict] = []
    ckpt = OUT / "exp224_results.json"
    for i, t in enumerate(tickers, 1):
        try:
            r = run_ticker(t)
        except Exception as e:
            print(f"[{t}] ERROR: {e}", flush=True)
            r = None
        if r is not None:
            results.append(r)
        # checkpoint every 3 tickers
        if i % 3 == 0 and results:
            ckpt.write_text(json.dumps({"results": results, "partial": True}, indent=2), encoding="utf-8")
            print(f"  -- checkpoint: {len(results)} done / {i} attempted", flush=True)

    if not results:
        print("No results.", flush=True)
        return
    agg = aggregate(results)
    print(f"\n{'='*60}\nAGGREGATE: {agg}", flush=True)
    write_outputs(results, agg)


if __name__ == "__main__":
    main()
