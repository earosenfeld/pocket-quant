"""
exp142 — Out-of-sample validation of exp140's per-ticker lookback overrides.

exp140 selected 13 per-ticker lookback overrides by best W6 BUY@0.55 hit rate.
W6 was the only holdout used for selection, so per-ticker "wins" may be noise.

This experiment retrains each of the 13 overrides AND its 20yr baseline,
evaluates BOTH on W3 (2019-04-01 → 2022-04-01) — a window NOT used for
exp140 selection — and asks: does the override survive OOS?

Verdict per ticker:
  SURVIVES     — override beats 20yr on W3 by >=0.5pp
  NOISE        — override loses on W3 by >=0.5pp
  INCONCLUSIVE — within +/-0.5pp

Run: .venv/Scripts/python.exe exp142_oos_validate.py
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

OVERRIDES_PATH = OUT / "exp140_proposed_config_overrides.json"

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42

# W3 holdout (NOT used for exp140 selection)
W3_START = "2019-04-01"
W3_END = "2022-04-01"

# Baseline production lookback
BASELINE_YEARS = 20

# Override vs baseline must differ by >=0.5pp BUY@0.55 to count as survives/noise
DECISION_THRESHOLD_PP = 0.5

DEFAULT_PARAMS = dict(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
)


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


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    try:
        auc = float(roc_auc_score(y_true, probs))
    except Exception:
        auc = float("nan")
    try:
        ll = float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
    except Exception:
        ll = float("nan")
    try:
        brier = float(brier_score_loss(y_true, probs))
    except Exception:
        brier = float("nan")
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


def train_eval(ticker: str, lookback_years: int, df_w3: pd.DataFrame) -> dict | None:
    train_start = (
        pd.Timestamp(W3_START) - pd.DateOffset(years=lookback_years)
    ).strftime("%Y-%m-%d")
    df_train = build_matrix(ticker, train_start, W3_START)
    if df_train is None:
        print(f"  [{ticker}/{lookback_years}yr] train matrix failed", flush=True)
        return None
    n_train = len(df_train)
    X_tr, y_tr, X_te, y_te = align_and_scale(df_train, df_w3)
    if X_tr is None:
        return None
    gbm = GradientBoostingClassifier(**DEFAULT_PARAMS)
    gbm.fit(X_tr, y_tr)
    probs = gbm.predict_proba(X_te)[:, 1]
    m = metrics(y_te, probs)
    m["train_start"] = train_start
    m["n_train"] = n_train
    m["lookback_years"] = lookback_years
    print(
        f"  [{ticker}/{lookback_years}yr] n_train={n_train} "
        f"AUC={m['auc']} BUY@.55={m['buy_hit_55']}(n={m['buy_n_55']}) LL={m['log_loss']}",
        flush=True,
    )
    return m


def verdict_for(override_hit: float | None, baseline_hit: float | None, n_override: int) -> tuple[str, float | None]:
    if override_hit is None or baseline_hit is None:
        return "NO_DATA", None
    delta_pp = (override_hit - baseline_hit) * 100
    if n_override < 20:
        return f"INCONCLUSIVE_SMALL_N(n={n_override})", round(delta_pp, 2)
    if delta_pp >= DECISION_THRESHOLD_PP:
        return "SURVIVES", round(delta_pp, 2)
    if delta_pp <= -DECISION_THRESHOLD_PP:
        return "NOISE", round(delta_pp, 2)
    return "INCONCLUSIVE", round(delta_pp, 2)


def main() -> None:
    print(f"exp142 — OOS validation of exp140 overrides", flush=True)
    print(f"W3 holdout: {W3_START} → {W3_END}", flush=True)

    overrides = json.loads(OVERRIDES_PATH.read_text())
    print(f"Loaded {len(overrides)} overrides from {OVERRIDES_PATH.name}", flush=True)

    results: dict[str, dict] = {}
    for ticker, cfg in overrides.items():
        print(f"\n{'='*60}\n[{ticker}] override={cfg['lookback_years']}yr vs baseline=20yr", flush=True)
        df_w3 = build_matrix(ticker, W3_START, W3_END)
        if df_w3 is None:
            print(f"[{ticker}] W3 matrix failed — skipping", flush=True)
            results[ticker] = {"error": "w3_matrix_failed"}
            continue
        m_override = train_eval(ticker, cfg["lookback_years"], df_w3)
        m_baseline = train_eval(ticker, BASELINE_YEARS, df_w3)
        if m_override is None or m_baseline is None:
            results[ticker] = {"error": "train_failed",
                               "override": m_override, "baseline": m_baseline}
            continue
        v, dpp = verdict_for(
            m_override.get("buy_hit_55"),
            m_baseline.get("buy_hit_55"),
            m_override.get("buy_n_55", 0),
        )
        results[ticker] = {
            "exp140_w6": {
                "lookback_years": cfg["lookback_years"],
                "buy_hit_55_override": cfg["buy_hit_55_best"],
                "buy_hit_55_20yr": cfg["buy_hit_55_20yr"],
                "buy_n_55_override": cfg["buy_n_55_best"],
                "lift_pp": cfg["lift_pp"],
            },
            "w3_override": m_override,
            "w3_baseline_20yr": m_baseline,
            "w3_delta_pp": dpp,
            "verdict": v,
        }
        print(f"  ==> verdict={v} (W3 Δ={dpp}pp; W6 was +{cfg['lift_pp']}pp)", flush=True)

    # ── Build revised / killed sets ──────────────────────────────────────────
    revised: dict[str, dict] = {}
    killed: dict[str, dict] = {}
    inconclusive: dict[str, dict] = {}
    for ticker, r in results.items():
        v = r.get("verdict", "NO_DATA")
        if v == "SURVIVES":
            # carry forward original exp140 override entry
            revised[ticker] = overrides[ticker] | {
                "w3_delta_pp": r["w3_delta_pp"],
                "w3_buy_hit_55_override": r["w3_override"]["buy_hit_55"],
                "w3_buy_hit_55_20yr": r["w3_baseline_20yr"]["buy_hit_55"],
                "w3_buy_n_55_override": r["w3_override"]["buy_n_55"],
                "oos_verdict": "SURVIVES",
            }
        elif v == "NOISE":
            killed[ticker] = overrides[ticker] | {
                "w3_delta_pp": r["w3_delta_pp"],
                "w3_buy_hit_55_override": r["w3_override"]["buy_hit_55"],
                "w3_buy_hit_55_20yr": r["w3_baseline_20yr"]["buy_hit_55"],
                "oos_verdict": "NOISE",
            }
        else:
            inconclusive[ticker] = overrides[ticker] | {
                "w3_delta_pp": r.get("w3_delta_pp"),
                "oos_verdict": v,
            }

    # ── Write JSON outputs ───────────────────────────────────────────────────
    (OUT / "exp142_results.json").write_text(
        json.dumps({"w3_holdout": [W3_START, W3_END], "results": results,
                    "revised": revised, "killed": killed, "inconclusive": inconclusive},
                   indent=2, default=str), encoding="utf-8")
    (OUT / "exp142_revised_overrides.json").write_text(json.dumps(revised, indent=2), encoding="utf-8")
    (OUT / "exp142_killed_overrides.json").write_text(json.dumps(killed, indent=2), encoding="utf-8")

    # ── Findings markdown ────────────────────────────────────────────────────
    lines = [
        "# exp142 — OOS validation of exp140 per-ticker lookback overrides",
        "",
        f"**Date:** 2026-05-25  ",
        f"**W3 holdout (NEW, not used for exp140 selection):** {W3_START} → {W3_END}  ",
        f"**Comparison:** exp140 override lookback vs 20yr production baseline, evaluated on W3.  ",
        f"**Decision threshold:** ±{DECISION_THRESHOLD_PP}pp BUY@0.55  ",
        "",
        "## Per-ticker results",
        "",
        "| Ticker | Override (yr) | W6 lift (exp140) | W3 override hit (n) | W3 20yr hit (n) | W3 Δ (pp) | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for ticker, r in results.items():
        cfg = overrides[ticker]
        if "error" in r:
            lines.append(f"| {ticker} | {cfg['lookback_years']} | +{cfg['lift_pp']:.2f} | ERR | ERR | ERR | {r['error']} |")
            continue
        wo = r["w3_override"]; wb = r["w3_baseline_20yr"]
        ov_hit = wo.get("buy_hit_55"); ov_n = wo.get("buy_n_55", 0)
        bl_hit = wb.get("buy_hit_55"); bl_n = wb.get("buy_n_55", 0)
        ov_str = f"{ov_hit:.4f} ({ov_n})" if ov_hit is not None else f"N/A ({ov_n})"
        bl_str = f"{bl_hit:.4f} ({bl_n})" if bl_hit is not None else f"N/A ({bl_n})"
        lines.append(
            f"| {ticker} | {cfg['lookback_years']} | +{cfg['lift_pp']:.2f} | "
            f"{ov_str} | {bl_str} | {r['w3_delta_pp']:+.2f} | {r['verdict']} |"
        )

    n_surv = len(revised); n_kill = len(killed); n_inc = len(inconclusive)
    n_total = len(overrides)
    lines += [
        "",
        "## Aggregate",
        "",
        f"- **{n_surv}/{n_total} SURVIVE** OOS (W3 override beats 20yr by ≥{DECISION_THRESHOLD_PP}pp)",
        f"- **{n_kill}/{n_total} NOISE** (W3 override loses to 20yr by ≥{DECISION_THRESHOLD_PP}pp)",
        f"- **{n_inc}/{n_total} INCONCLUSIVE** (within ±{DECISION_THRESHOLD_PP}pp or small-n)",
        "",
    ]
    if revised:
        lines.append("**SURVIVING overrides (keep):** " + ", ".join(revised.keys()))
    if killed:
        lines.append("**KILLED overrides (drop — were W6-overfit):** " + ", ".join(killed.keys()))
    if inconclusive:
        lines.append("**INCONCLUSIVE (flag for further work):** " + ", ".join(inconclusive.keys()))
    lines.append("")

    # Small-n highlight from exp140 (XOM n=6, ORCL n=5, JPM n=15 at 20yr baseline — flagged in task brief)
    small_n_concern = []
    for tkr in ("XOM", "ORCL", "JPM"):
        if tkr in results and "verdict" in results[tkr]:
            small_n_concern.append(f"{tkr}={results[tkr]['verdict']} (W3 Δ {results[tkr]['w3_delta_pp']:+.2f}pp)")
    if small_n_concern:
        lines += ["", "## Small-n watch (from exp140 brief)", "", "- " + "; ".join(small_n_concern), ""]

    # Verdict
    if n_surv == 0:
        verdict = (
            "**NO-SHIP — all 13 exp140 overrides FAIL OOS validation.** "
            "The W6 'wins' were noise mining on a single holdout. "
            "Keep TRAIN_LOOKBACK_YEARS=20 globally; do NOT apply any per-ticker overrides."
        )
    elif n_surv <= n_total // 3:
        verdict = (
            f"**SHIP REVISED (small subset)** — only {n_surv}/{n_total} overrides survive OOS. "
            f"Most exp140 picks were W6-overfit. Apply only the survivors: {', '.join(revised.keys())}."
        )
    else:
        verdict = (
            f"**SHIP REVISED** — {n_surv}/{n_total} overrides survive W3 OOS. "
            f"Apply survivors: {', '.join(revised.keys())}. Drop: {', '.join(killed.keys())}."
        )
    lines += ["## VERDICT", "", verdict, ""]

    (OUT / "exp142_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT/'exp142_findings.md'}", flush=True)
    print(f"Wrote {OUT/'exp142_revised_overrides.json'}", flush=True)
    print(f"Wrote {OUT/'exp142_killed_overrides.json'}", flush=True)
    print(f"Wrote {OUT/'exp142_results.json'}", flush=True)
    print(f"\n--- {n_surv}/{n_total} SURVIVE | {n_kill}/{n_total} NOISE | {n_inc}/{n_total} INCONCLUSIVE ---", flush=True)


if __name__ == "__main__":
    main()
