"""
exp63 — Bayesian hyperparameter search (Optuna) on per-ticker GBM, 20d horizon.

Hypothesis: Optuna's TPE sampler explores the hyperparameter space more
efficiently than RandomizedSearchCV (exp46 — PARK, 55.54% W6 BUY@0.55),
potentially breaking the 58.9% ceiling.

Key differences from exp46:
- Bayesian TPE vs uniform random search
- Continuous log-uniform space for n_estimators/learning_rate
- min_samples_split added to search space
- 5 data-rich tickers: NVDA, AAPL, MSFT, GOOGL, AMZN
- Objective = mean AUC over PurgedTimeSeriesSplit on pre-W6 training data
- W6 (2022-04-01..2025-04-01) is the held-out test, not tuned against

Run: .venv/Scripts/python.exe exp63_optuna_hpo.py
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
import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns
from model import PurgedTimeSeriesSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# --- Config ---
TICKERS = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN"]
HORIZON = 20
WARMUP_MONTHS = 14
N_OPTUNA_TRIALS = 50
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
RANDOM_STATE = 42

# Training window: all data before W6 (roughly W1..W5 combined).
# Warmup start extended further back to allow SMA_200 and 252d rolling median.
TRAIN_START = "2009-01-01"
TRAIN_END = "2022-04-01"

# W6 holdout (never seen during optimization)
W6_START = "2022-04-01"
W6_END = "2025-04-01"

# Default GBM params for fair baseline comparison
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

def build_ticker_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    """Fetch + compute features for one ticker in a date window."""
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
    # Drop last HORIZON rows — forward return not observable
    if len(feat) > HORIZON:
        feat = feat.iloc[:-HORIZON]
    if len(feat) < 120:
        print(f"  [{ticker}] insufficient rows ({len(feat)} < 120)", flush=True)
        return None
    return feat


def get_X_y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    feat_cols = [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["Target"].to_numpy(dtype=np.float64)
    return X, y


def winsorize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(X, 1, axis=0)
    hi = np.percentile(X, 99, axis=0)
    return lo, hi


# ── Optuna objective ──────────────────────────────────────────────────────────

def make_objective(X_train: np.ndarray, y_train: np.ndarray) -> object:
    """Return Optuna objective function closed over training data."""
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
        fold_aucs: list[float] = []
        for tr_idx, va_idx in tscv.split(X_train):
            clf = GradientBoostingClassifier(**params)
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            proba = clf.predict_proba(X_train[va_idx])[:, 1]
            try:
                auc = roc_auc_score(y_train[va_idx], proba)
            except ValueError:
                auc = 0.5
            fold_aucs.append(auc)
        return float(np.mean(fold_aucs))

    return objective


# ── Per-ticker HPO + evaluation ───────────────────────────────────────────────

def run_ticker(ticker: str) -> dict | None:
    print(f"\n[{ticker}] Building training matrix ({TRAIN_START}..{TRAIN_END}) ...", flush=True)
    df_train = build_ticker_matrix(ticker, TRAIN_START, TRAIN_END)
    if df_train is None:
        return None

    print(f"[{ticker}] Building W6 holdout matrix ({W6_START}..{W6_END}) ...", flush=True)
    df_w6 = build_ticker_matrix(ticker, W6_START, W6_END)
    if df_w6 is None:
        return None

    # Align feature columns
    feat_cols_tr = [
        c for c in get_feature_columns(df_train)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]
    feat_cols_w6 = [
        c for c in get_feature_columns(df_w6)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]
    common = [c for c in feat_cols_tr if c in feat_cols_w6]
    if not common:
        print(f"[{ticker}] No common features — skipped", flush=True)
        return None

    X_tr_raw = df_train[common].to_numpy(dtype=np.float64)
    y_tr = df_train["Target"].to_numpy(dtype=np.float64)
    X_w6_raw = df_w6[common].to_numpy(dtype=np.float64)
    y_w6 = df_w6["Target"].to_numpy(dtype=np.float64)

    # Winsorize + scale using train stats only
    lo, hi = winsorize_fit(X_tr_raw)
    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.clip(X_tr_raw, lo, hi))
    X_w6 = scaler.transform(np.clip(X_w6_raw, lo, hi))

    # ── Optuna HPO ────────────────────────────────────────────────────────────
    print(f"[{ticker}] Optuna HPO ({N_OPTUNA_TRIALS} trials) ...", flush=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(make_objective(X_tr, y_tr), n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best_params = study.best_params
    best_cv_auc = study.best_value
    best_params["random_state"] = RANDOM_STATE
    print(f"[{ticker}] Best CV AUC={best_cv_auc:.4f} | params={best_params}", flush=True)

    # ── Train final models on full training set ───────────────────────────────
    gbm_tuned = GradientBoostingClassifier(**best_params)
    gbm_tuned.fit(X_tr, y_tr)

    gbm_default = GradientBoostingClassifier(**DEFAULT_PARAMS)
    gbm_default.fit(X_tr, y_tr)

    # ── Evaluate on W6 ────────────────────────────────────────────────────────
    def w6_metrics(preds: np.ndarray, label: str) -> dict:
        try:
            auc = float(roc_auc_score(y_w6, preds))
        except ValueError:
            auc = float("nan")

        def buy_hit(thresh: float) -> tuple[float, int]:
            mask = preds >= thresh
            n = int(mask.sum())
            hit = float(y_w6[mask].mean()) if n > 0 else float("nan")
            return hit, n

        h50, n50 = buy_hit(0.50)
        h55, n55 = buy_hit(0.55)
        print(
            f"  [{ticker}/{label}] AUC={auc:.4f} "
            f"BUY@.50={h50:.4f}(n={n50}) BUY@.55={h55:.4f}(n={n55})",
            flush=True,
        )
        return {
            "holdout_auc": round(auc, 4) if not np.isnan(auc) else None,
            "buy_hit_50": round(h50, 4) if not np.isnan(h50) else None,
            "buy_n_50": n50,
            "buy_hit_55": round(h55, 4) if not np.isnan(h55) else None,
            "buy_n_55": n55,
            "base_rate": round(float(y_w6.mean()), 4),
            "n_w6": int(len(y_w6)),
        }

    tuned_m = w6_metrics(gbm_tuned.predict_proba(X_w6)[:, 1], "TUNED")
    default_m = w6_metrics(gbm_default.predict_proba(X_w6)[:, 1], "DEFAULT")

    return {
        "ticker": ticker,
        "n_train": int(len(y_tr)),
        "best_params": {k: v for k, v in best_params.items() if k != "random_state"},
        "best_cv_auc": round(best_cv_auc, 4),
        "tuned": tuned_m,
        "default": default_m,
    }


# ── Aggregate + verdict ───────────────────────────────────────────────────────

def aggregate_hit55(results: list[dict], key: str) -> float | None:
    """Mean BUY@0.55 weighted by n_w6 across tickers."""
    total_correct = 0.0
    total_n = 0
    for r in results:
        m = r[key]
        hit = m.get("buy_hit_55")
        n = m.get("buy_n_55", 0)
        if hit is not None and n > 0:
            total_correct += hit * n
            total_n += n
    if total_n == 0:
        return None
    return total_correct / total_n


def verdict(agg_tuned_55: float | None, agg_default_55: float | None) -> str:
    if agg_tuned_55 is None:
        return "NO-SHIP"
    if agg_tuned_55 > 0.60:
        return "SHIP"
    elif agg_tuned_55 >= 0.59:
        return "PARK"
    return "NO-SHIP"


# ── Findings writer ───────────────────────────────────────────────────────────

def write_findings(results: list[dict], agg_tuned: float | None, agg_default: float | None, v: str) -> None:
    lines = [
        "# exp63 — Bayesian HPO (Optuna TPE) on Per-Ticker GBM, 20d Horizon",
        "",
        f"**VERDICT: {v}**",
        "",
        "## Setup",
        "",
        f"- Tickers: {', '.join(TICKERS)}",
        f"- Horizon: {HORIZON}d (production default)",
        f"- Optuna TPE sampler, {N_OPTUNA_TRIALS} trials per ticker",
        f"- Objective: mean AUC across PurgedTimeSeriesSplit(n_splits={N_SPLITS_CV}, embargo={EMBARGO_DAYS}) on training data",
        f"- Training window: {TRAIN_START}..{TRAIN_END} (all pre-W6 data)",
        f"- W6 holdout: {W6_START}..{W6_END} (never used during optimization)",
        "- Search space: n_estimators [50,500] log, max_depth [2,6], learning_rate [0.01,0.3] log,",
        "  subsample [0.5,1.0], min_samples_split [2,20], min_samples_leaf [1,10]",
        "",
        "## Per-Ticker Results",
        "",
        "| Ticker | Train rows | Best CV AUC | Default W6 BUY@0.55 | Tuned W6 BUY@0.55 | Delta |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        d55 = r["default"].get("buy_hit_55")
        t55 = r["tuned"].get("buy_hit_55")
        delta = f"{(t55 - d55)*100:+.2f}pp" if (d55 is not None and t55 is not None) else "—"
        lines.append(
            f"| {r['ticker']} | {r['n_train']} | {r['best_cv_auc']:.4f} | "
            f"{d55 if d55 else '—'} | {t55 if t55 else '—'} | {delta} |"
        )

    d_agg = f"{agg_default:.4f}" if agg_default is not None else "—"
    t_agg = f"{agg_tuned:.4f}" if agg_tuned is not None else "—"
    delta_agg = f"{(agg_tuned - agg_default)*100:+.2f}pp" if (agg_tuned is not None and agg_default is not None) else "—"

    lines += [
        "",
        f"**Aggregate W6 BUY@0.55 (n-weighted mean):**",
        f"- Default (baseline): {d_agg}",
        f"- Tuned (Optuna): {t_agg}",
        f"- Delta: {delta_agg}",
        "",
        "## Best Hyperparameters Per Ticker",
        "",
        "| Ticker | n_estimators | max_depth | lr | subsample | min_split | min_leaf |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        p = r["best_params"]
        lines.append(
            f"| {r['ticker']} | {p.get('n_estimators','—')} | {p.get('max_depth','—')} | "
            f"{p.get('learning_rate','—'):.4f} | {p.get('subsample','—'):.2f} | "
            f"{p.get('min_samples_split','—')} | {p.get('min_samples_leaf','—')} |"
        )

    lines += [
        "",
        "## Verdict Rule",
        "",
        "- **SHIP** if aggregate W6 BUY@0.55 > 60.0% (breaks ceiling by >1pp)",
        "- **PARK** if 59.0-60.0%",
        "- **NO-SHIP** if <59.0%",
        "",
        f"Aggregate tuned W6 BUY@0.55: **{t_agg}** → **{v}**",
        "",
        "## Notes",
        "",
        "- exp46 (RandomizedSearch, 14 tickers, W5→W6): tuned 55.54%, default 55.47% (PARK)",
        "- exp41 baseline (within-W6 80/20 split, pooled 14 tickers): 58.9% (different eval methodology)",
        "- This exp uses broader training data (all pre-W6) and Bayesian vs random search",
        "- If PARK/NO-SHIP: W6 BUY@0.55 ceiling appears structural — free OHLCV data limit",
    ]

    if v == "SHIP":
        lines += [
            "",
            "## Implementation Path",
            "",
            "See `config_per_ticker_hp.json` for tuned params (requires the operator review before production).",
            "Apply by passing `best_params` to GradientBoostingClassifier in data_pipeline.py training loop.",
        ]

    (OUT / "exp63_findings.md").write_text("\n".join(lines), encoding="utf-8")

    (OUT / "exp63_results.json").write_text(
        json.dumps(
            {
                "results": results,
                "aggregate_tuned_w6_buy55": agg_tuned,
                "aggregate_default_w6_buy55": agg_default,
                "verdict": v,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nFindings: {OUT / 'exp63_findings.md'}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"exp63: Optuna Bayesian HPO — {len(TICKERS)} tickers, {N_OPTUNA_TRIALS} trials each", flush=True)
    results: list[dict] = []
    for ticker in TICKERS:
        r = run_ticker(ticker)
        if r is not None:
            results.append(r)

    if not results:
        print("No results — all tickers failed.", flush=True)
        return

    agg_tuned = aggregate_hit55(results, "tuned")
    agg_default = aggregate_hit55(results, "default")
    v = verdict(agg_tuned, agg_default)

    print(f"\n{'='*60}", flush=True)
    print(f"Aggregate W6 BUY@0.55 — Default: {agg_default:.4f}  Tuned: {agg_tuned:.4f}", flush=True)
    print(f"VERDICT: {v}", flush=True)

    write_findings(results, agg_tuned, agg_default, v)

    if v == "SHIP":
        # Write per-ticker best hyperparams for the operator's review
        config = {
            ticker_result["ticker"]: ticker_result["best_params"]
            for ticker_result in results
        }
        (Path(__file__).parent / "config_per_ticker_hp.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        print("Per-ticker best params written to config_per_ticker_hp.json", flush=True)


if __name__ == "__main__":
    main()
