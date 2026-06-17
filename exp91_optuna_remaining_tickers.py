"""
exp91 — Optuna HPO on remaining watchlist tickers (exp63 covered only MSFT + AMZN).

Hypothesis: each ticker has different optimal HPs. Tuning all watchlist tickers
may extract additional alpha beyond MSFT/AMZN. Variance in optimal HPs across
tickers may explain part of the 58.9% structural ceiling.

Run: .venv/Scripts/python.exe exp91_optuna_remaining_tickers.py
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
import yaml
import optuna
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
N_OPTUNA_TRIALS = 30   # exp63 used 50; reduced to keep budget manageable
N_SPLITS_CV = 5
EMBARGO_DAYS = 20
RANDOM_STATE = 42
EXCLUDED = {"MSFT", "AMZN"}  # already tuned in exp63
SHIP_HIT_FLOOR = 0.56  # tuned must beat 56% on W6 BUY@0.55
SHIP_DELTA_FLOOR = 0.00  # and must beat default (any positive delta)

TRAIN_START = "2009-01-01"
TRAIN_END = "2022-04-01"
W6_START = "2022-04-01"
W6_END = "2025-04-01"

DEFAULT_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


def load_watchlist() -> list[str]:
    with (ROOT / "universe.yaml").open() as f:
        u = yaml.safe_load(f)
    return [t for t in u["watchlist"] if t not in EXCLUDED]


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
    if len(feat) < 120:
        print(f"  [{ticker}] insufficient rows ({len(feat)} < 120)", flush=True)
        return None
    return feat


def winsorize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)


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
        aucs = []
        for tr_idx, va_idx in tscv.split(X_train):
            clf = GradientBoostingClassifier(**params)
            clf.fit(X_train[tr_idx], y_train[tr_idx])
            proba = clf.predict_proba(X_train[va_idx])[:, 1]
            try:
                auc = roc_auc_score(y_train[va_idx], proba)
            except ValueError:
                auc = 0.5
            aucs.append(auc)
        return float(np.mean(aucs))

    return objective


def run_ticker(ticker: str) -> dict | None:
    t0 = time.time()
    print(f"\n[{ticker}] Train matrix ...", flush=True)
    df_tr = build_ticker_matrix(ticker, TRAIN_START, TRAIN_END)
    if df_tr is None:
        return None
    df_w6 = build_ticker_matrix(ticker, W6_START, W6_END)
    if df_w6 is None:
        return None

    feat_cols_tr = [c for c in get_feature_columns(df_tr)
                    if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                    and not c.startswith("cluster")]
    feat_cols_w6 = [c for c in get_feature_columns(df_w6)
                    if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
                    and not c.startswith("cluster")]
    common = [c for c in feat_cols_tr if c in feat_cols_w6]
    if not common:
        return None

    X_tr_raw = df_tr[common].to_numpy(dtype=np.float64)
    y_tr = df_tr["Target"].to_numpy(dtype=np.float64)
    X_w6_raw = df_w6[common].to_numpy(dtype=np.float64)
    y_w6 = df_w6["Target"].to_numpy(dtype=np.float64)

    lo, hi = winsorize_fit(X_tr_raw)
    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.clip(X_tr_raw, lo, hi))
    X_w6 = scaler.transform(np.clip(X_w6_raw, lo, hi))

    print(f"[{ticker}] Optuna {N_OPTUNA_TRIALS} trials (n_train={len(y_tr)}) ...", flush=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(make_objective(X_tr, y_tr), n_trials=N_OPTUNA_TRIALS,
                   show_progress_bar=False, n_jobs=1)
    best_params = dict(study.best_params)
    best_params["random_state"] = RANDOM_STATE

    gbm_tuned = GradientBoostingClassifier(**best_params).fit(X_tr, y_tr)
    gbm_def = GradientBoostingClassifier(**DEFAULT_PARAMS).fit(X_tr, y_tr)

    def metrics(proba):
        try:
            auc = float(roc_auc_score(y_w6, proba))
        except ValueError:
            auc = float("nan")
        mask = proba >= 0.55
        n = int(mask.sum())
        hit = float(y_w6[mask].mean()) if n > 0 else float("nan")
        return {
            "auc": None if np.isnan(auc) else round(auc, 4),
            "buy_hit_55": None if np.isnan(hit) else round(hit, 4),
            "buy_n_55": n,
        }

    tuned_m = metrics(gbm_tuned.predict_proba(X_w6)[:, 1])
    def_m = metrics(gbm_def.predict_proba(X_w6)[:, 1])
    elapsed = time.time() - t0
    print(
        f"  [{ticker}] tuned BUY@.55={tuned_m['buy_hit_55']}(n={tuned_m['buy_n_55']}) "
        f"vs default={def_m['buy_hit_55']}(n={def_m['buy_n_55']}) [{elapsed:.0f}s]",
        flush=True,
    )
    return {
        "ticker": ticker,
        "n_train": int(len(y_tr)),
        "n_w6": int(len(y_w6)),
        "best_params": {k: v for k, v in best_params.items() if k != "random_state"},
        "best_cv_auc": round(float(study.best_value), 4),
        "tuned": tuned_m,
        "default": def_m,
        "elapsed_s": round(elapsed, 1),
    }


def ship_decision(r: dict) -> str:
    t = r["tuned"]["buy_hit_55"]
    d = r["default"]["buy_hit_55"]
    n = r["tuned"]["buy_n_55"]
    if t is None or d is None:
        return "SKIP_NO_SIGNAL"
    if n < 10:
        return "SKIP_LOW_N"
    if t < SHIP_HIT_FLOOR:
        return "SKIP_BELOW_FLOOR"
    if (t - d) <= SHIP_DELTA_FLOOR:
        return "SKIP_NO_LIFT"
    return "SHIP"


def write_findings(results: list[dict]) -> None:
    rows = []
    n_ship = 0
    n_skip = 0
    delta_2pp = 0
    for r in results:
        decision = ship_decision(r)
        if decision == "SHIP":
            n_ship += 1
        else:
            n_skip += 1
        t = r["tuned"]["buy_hit_55"]
        d = r["default"]["buy_hit_55"]
        delta = (t - d) if (t is not None and d is not None) else None
        if delta is not None and delta >= 0.02:
            delta_2pp += 1
        rows.append({
            "ticker": r["ticker"],
            "n_train": r["n_train"],
            "n_w6_55": r["tuned"]["buy_n_55"],
            "default_55": d,
            "tuned_55": t,
            "delta_pp": None if delta is None else round(delta * 100, 2),
            "decision": decision,
        })

    if delta_2pp >= 5:
        verdict = "SHIP"
    elif n_ship >= 1:
        verdict = "PARTIAL_SHIP"
    else:
        verdict = "NO-SHIP"

    lines = [
        "# exp91 — Optuna HPO on Remaining Watchlist Tickers",
        "",
        f"**VERDICT: {verdict}**",
        "",
        f"- {n_ship} / {len(results)} tickers meet SHIP criteria "
        f"(tuned > default AND tuned ≥ {SHIP_HIT_FLOOR*100:.0f}% W6 BUY@0.55 AND n ≥ 10)",
        f"- {delta_2pp} / {len(results)} tickers improve by ≥2pp",
        f"- Optuna trials per ticker: {N_OPTUNA_TRIALS} (TPE), training: {TRAIN_START}..{TRAIN_END}, eval: W6 {W6_START}..{W6_END}",
        "",
        "## Per-Ticker Results",
        "",
        "| Ticker | n_train | n_w6 (BUY≥0.55) | default | tuned | Δ (pp) | decision |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (x["delta_pp"] is None, -(x["delta_pp"] or -1e9))):
        lines.append(
            f"| {r['ticker']} | {r['n_train']} | {r['n_w6_55']} | "
            f"{r['default_55']} | {r['tuned_55']} | {r['delta_pp']} | {r['decision']} |"
        )

    lines += [
        "",
        "## Best Hyperparameters (SHIP tickers only)",
        "",
        "| Ticker | n_estimators | max_depth | lr | subsample | min_split | min_leaf |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if ship_decision(r) != "SHIP":
            continue
        p = r["best_params"]
        lines.append(
            f"| {r['ticker']} | {p.get('n_estimators')} | {p.get('max_depth')} | "
            f"{p.get('learning_rate'):.4f} | {p.get('subsample'):.2f} | "
            f"{p.get('min_samples_split')} | {p.get('min_samples_leaf')} |"
        )

    lines += [
        "",
        "## Verdict Rule",
        "",
        "- **SHIP**: ≥5 tickers improve by ≥2pp",
        "- **PARTIAL_SHIP**: ≥1 ticker meets SHIP criteria (delta>0, hit≥56%, n≥10)",
        "- **NO-SHIP**: no ticker meets SHIP criteria",
        "",
        "## Notes",
        "",
        "- exp63 covered MSFT+AMZN (already in `config_per_ticker_hp.json`); this sweep covers the watchlist.",
        "- Merge proposal at `output/exp91_merge_proposal.json` combines existing MSFT/AMZN with new SHIPs.",
        "- the operator: `cp output/exp91_merge_proposal.json config_per_ticker_hp.json` to apply.",
    ]
    (OUT / "exp91_findings.md").write_text("\n".join(lines), encoding="utf-8")

    (OUT / "exp91_results.json").write_text(
        json.dumps({"results": results, "verdict": verdict,
                    "n_ship": n_ship, "n_skip": n_skip, "delta_2pp": delta_2pp},
                   indent=2),
        encoding="utf-8",
    )

    # exp91_tuned_params.json — SHIPs only
    tuned_params = {
        r["ticker"]: r["best_params"]
        for r in results if ship_decision(r) == "SHIP"
    }
    (OUT / "exp91_tuned_params.json").write_text(
        json.dumps(tuned_params, indent=2), encoding="utf-8",
    )

    # exp91_merge_proposal.json — existing MSFT+AMZN + new SHIPs
    existing = {}
    cfg_path = ROOT / "config_per_ticker_hp.json"
    if cfg_path.exists():
        existing = json.loads(cfg_path.read_text())
    merged = {**existing, **tuned_params}
    (OUT / "exp91_merge_proposal.json").write_text(
        json.dumps(merged, indent=2), encoding="utf-8",
    )

    print(f"\n{'='*60}", flush=True)
    print(f"VERDICT: {verdict} | SHIP={n_ship} SKIP={n_skip} (≥2pp lift: {delta_2pp})", flush=True)
    print(f"Findings: {OUT / 'exp91_findings.md'}", flush=True)


def main() -> None:
    tickers = load_watchlist()
    print(f"exp91: Optuna sweep on {len(tickers)} watchlist tickers (excl. MSFT/AMZN)", flush=True)
    print(f"Budget: ~{len(tickers) * N_OPTUNA_TRIALS}s base + W6 eval overhead", flush=True)
    results: list[dict] = []
    t_start = time.time()
    for i, t in enumerate(tickers, 1):
        elapsed_min = (time.time() - t_start) / 60
        print(f"\n--- [{i}/{len(tickers)}] {t} (elapsed: {elapsed_min:.1f}min) ---", flush=True)
        r = run_ticker(t)
        if r is not None:
            results.append(r)
            # Save partial results every 10 tickers — survive timeouts
            if i % 10 == 0:
                (OUT / "exp91_results_partial.json").write_text(
                    json.dumps({"results": results, "completed": i, "total": len(tickers)},
                               indent=2), encoding="utf-8")

    if not results:
        print("No results.", flush=True)
        return

    write_findings(results)


if __name__ == "__main__":
    main()
